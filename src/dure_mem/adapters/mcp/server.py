"""FastAPI host app that serves the MCP Streamable HTTP route next to its own routes, and dure-serve, the command
that wires it to Postgres and runs it.

The bearer middleware wraps the whole host, so the MCP route and REST routes pass the same token verifier.
Only /healthz is public. The time limit wraps the bearer check too, so a slow token lookup counts against it, and the
request cap wraps both, so a request over it costs no token lookup and starts no time limit. The request id wraps all
three, so each of their log lines carries it, and so does the line the HTTP server writes when the app raises.
The host's own routes are async, and DureMCPServer registers only async tools with async resolvers and no resources or
prompts: the SDK, and FastAPI for a sync route, would hand anything sync to a worker thread.
The MCP route checks its own Host and Origin headers and body size, from the same settings.

dure-serve's logging is one handler on the root logger, which writes every line to standard error in one format.
Libraries log through the root logger at WARNING: at INFO they write a line for every request, the MCP SDK when it ends
a stateless session and the HTTP client for each model call. The engine's own loggers (dure_mem and below) and the HTTP
server's (uvicorn) log at the level of the DURE_LOG_LEVEL setting. uvicorn is given no logging configuration of its
own, so its lines, a traceback from the app included, take the same handler.
"""

import argparse
import asyncio
import logging
import sys
from collections.abc import AsyncGenerator, Callable, Sequence
from contextlib import asynccontextmanager

import anyio
import uvicorn
import uvicorn.config
from fastapi import FastAPI, Response
from mcp.server.transport_security import TransportSecuritySettings

from dure_mem.adapters.exit_status import DB_UNAVAILABLE, OK, SETUP, ExitStatus, db_connect_status, help_text
from dure_mem.adapters.mcp.auth import BearerAuthMiddleware, TokenVerifier
from dure_mem.adapters.mcp.call_writes import note_write_committed
from dure_mem.adapters.mcp.entry import DureMCPServer
from dure_mem.adapters.mcp.request_cap import RequestCapMiddleware
from dure_mem.adapters.mcp.request_id import RequestIdMiddleware
from dure_mem.adapters.mcp.time_limit import RequestTimeLimitMiddleware
from dure_mem.config import (
    APP_URL_ENV,
    DEFAULT_LOG_LEVEL,
    LOG_LEVEL_ENV,
    DbSettings,
    LogLevel,
    PoolSettings,
    ServerSettings,
)
from dure_mem.errors import DbConnectError, DbRoleError
from dure_mem.infra.postgres.entry_audit import pg_entry_audit
from dure_mem.infra.postgres.pool import AsyncPool, close_pool, open_pool
from dure_mem.infra.postgres.role_check import check_app_role
from dure_mem.infra.postgres.token_store import pg_token_lookup
from dure_mem.infra.postgres.uow import PgStore
from dure_mem.ports.audit import AuditPort
from dure_mem.ports.request_id import REQUEST_ID

logger = logging.getLogger(__name__)

PUBLIC_PATHS = frozenset({"/healthz"})
MCP_PATH = "/mcp"


def create_app(verifier: TokenVerifier, mcp: DureMCPServer, settings: ServerSettings | None = None) -> FastAPI:
    """mcp is a DureMCPServer, not any MCPServer: the scope, role and argument checks live in its call_tool."""
    if settings is None:
        settings = ServerSettings()
    mcp_app = mcp.streamable_http_app(
        streamable_http_path=MCP_PATH,
        stateless_http=True,
        json_response=True,
        host=settings.host,
        transport_security=_transport_security(settings),
        max_request_body_size=settings.max_request_body_bytes,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None]:
        async with mcp.session_manager.run():
            yield

    # No docs or schema pages: the service is called through MCP, and these pages would only list the routes.
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    # Take the MCP route itself rather than mounting the MCP app: a root mount would shadow REST routes added
    # later, and a /mcp prefix mount answers POST /mcp with a redirect. Copying only the routes drops any
    # middleware the SDK app carries, so refuse to start if it has some.
    if mcp_app.user_middleware:
        raise RuntimeError("the MCP app has middleware of its own, which copying its routes would drop")
    # The server is stateless and has nothing to push, so it opens no event stream. 405 is the answer the MCP
    # transport defines for that; a client that got a stream instead would hold it open until the time limit cut
    # it, and open it again. This route comes before the MCP route, so it answers GET first.
    @app.get(MCP_PATH, include_in_schema=False)
    async def no_event_stream() -> Response:
        return Response(status_code=405, headers={"Allow": "POST"})

    app.router.routes.extend(mcp_app.routes)
    # Each middleware added wraps the ones before it, so read bottom to top: the request id, the cap, the time limit,
    # the bearer check.
    app.add_middleware(BearerAuthMiddleware, verifier=verifier, public_paths=PUBLIC_PATHS)
    app.add_middleware(RequestTimeLimitMiddleware, limit_s=settings.request_time_limit_s)
    app.add_middleware(RequestCapMiddleware, limit=settings.max_concurrent_requests, public_paths=PUBLIC_PATHS)
    app.add_middleware(RequestIdMiddleware)
    return app


def _transport_security(settings: ServerSettings) -> TransportSecuritySettings | None:
    """None keeps the SDK's own check, which on the loopback bind accepts only loopback Host and Origin headers.
    Behind a reverse proxy the Host header is the deployment name, so the deployment's values replace the loopback
    ones rather than join them: a request that did not come through the proxy has no reason to reach the route."""
    if not settings.allowed_hosts:
        return None
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=list(settings.allowed_hosts),
        allowed_origins=list(settings.allowed_origins),
    )


_DESCRIPTION = f"""Serve the engine over MCP Streamable HTTP, in one process, on 127.0.0.1 and DURE_PORT.

environment:
  {APP_URL_ENV}  the dure_app role's connection string (required)
  DURE_PORT, DURE_ALLOWED_HOSTS, DURE_ALLOWED_ORIGINS, DURE_MAX_REQUEST_BODY_BYTES, DURE_REQUEST_TIME_LIMIT_S,
  DURE_MAX_CONCURRENT_REQUESTS, {LOG_LEVEL_ENV}
    see docs/operations/team-deployment.md

{help_text((OK, SETUP, DB_UNAVAILABLE))}"""


# The request id, or "-" for a line written outside any request or run.
_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s [%(request_id)s]: %(message)s"
_NO_REQUEST_ID = "-"
# The loggers that log at the configured level; every other one is a library's and inherits the root's WARNING.
_LEVELLED_LOGGERS = ("dure_mem", "uvicorn")


def configure_logging() -> None:
    """Replaces whatever handlers the root logger has with the engine's one, and sets the levels: WARNING for the
    root, and the setting's default for the engine until set_log_level sets the configured one. The settings are read
    after this, so that a setting that cannot be read is logged too."""
    handler = logging.StreamHandler()
    # The default is for a record the filter below did not see, which the format could not otherwise write.
    handler.setFormatter(logging.Formatter(_LOG_FORMAT, defaults={"request_id": _NO_REQUEST_ID}))
    # On the handler, not on the root logger: a logger's filters are not applied to a record that propagates up from a
    # child logger, and nearly every record does.
    handler.addFilter(_with_request_id)
    logging.basicConfig(level=logging.WARNING, handlers=[handler], force=True)
    set_log_level(DEFAULT_LOG_LEVEL)


def set_log_level(level: LogLevel) -> None:
    """The level of the engine's own lines and the HTTP server's. The root logger, and so every library, keeps its
    WARNING."""
    for name in _LEVELLED_LOGGERS:
        logging.getLogger(name).setLevel(level)


def _with_request_id(record: logging.LogRecord) -> bool:
    """Puts the request id on the record, where the format reads it. Never drops a record."""
    request_id = REQUEST_ID.get()
    record.request_id = _NO_REQUEST_ID if request_id is None else request_id
    return True


def _stop(status: ExitStatus, message: str) -> int:
    """The reason is logged, so it has a time and a level in the journal, and then printed. Both go to standard
    error, so the log line holds nothing the printed one does not. When the reason has more than one line, as the
    driver's text after a failed connection can, the later lines have no time or level."""
    logger.error("dure-serve stopped before serving: exit_status=%s reason=%s", status.code, message)
    print(f"dure-serve: {message}", file=sys.stderr)
    return status.code


def main(argv: Sequence[str] | None = None) -> int:
    """dure-serve. It is not a subcommand of the dure operator commands: those run with the migration role, and the
    serving process must never hold that role's credentials."""
    # First, so that every line has the engine's format, a line about a setting that cannot be read too. Left to the
    # server's construction, the root logger would be configured by the MCP SDK, which does so when it finds no handler
    # there, with a format that has no time, level or logger name. The arguments are read after it and not logged:
    # argparse prints the usage and the reason itself and ends the process, and it does so for --help as well.
    configure_logging()
    parser = argparse.ArgumentParser(
        prog="dure-serve", description=_DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    _ = parser.parse_args(argv)
    try:
        settings = ServerSettings.from_env()
        db = DbSettings.from_env()
        pool_settings = PoolSettings()
    except ValueError as e:
        return _stop(SETUP, str(e))
    set_log_level(settings.log_level)
    if (warning := settings.time_limit_warning()) is not None:
        logger.warning("%s", warning)
    # Before the event loop, on one connection of its own: the pool opens only for a role that passed.
    try:
        check_app_role(db.app.text, pool_settings)
    except DbRoleError as e:
        return _stop(SETUP, str(e))
    except DbConnectError as e:
        return _stop(db_connect_status(e), str(e))
    try:
        return anyio.run(_serve, db.app.text, pool_settings, settings)
    except KeyboardInterrupt:
        # Ctrl-C. uvicorn stops gracefully and then hands the signal on, which ends the event loop's run with
        # KeyboardInterrupt once _serve has closed the store's pool: the server stopped as asked.
        return OK.code


async def _serve(url: str, pool_settings: PoolSettings, settings: ServerSettings) -> int:
    """Open the store's pool on this event loop and serve on it until the server stops."""
    try:
        pool = await open_pool(url, pool_settings)
    except DbConnectError as e:
        return _stop(db_connect_status(e), str(e))
    try:
        # One process. The LLM adapter keeps the cost budget and the per-key concurrency slots in process memory,
        # so a second worker would double the budget cap and the per-key call limit, and each process would open
        # its own pool. Server.serve runs this one process on this loop, which the pool above is bound to, and starts
        # no workers. Restarts are the host's job (systemd, a container restart policy).
        # The proxy keeps the access log; uvicorn's would show query strings. No proxy headers are trusted:
        # identity comes from the token, and the proxy sends none. log_config=None keeps uvicorn from putting a
        # handler and a format of its own on its loggers, so its lines go through the engine's handler.
        config = uvicorn.Config(
            build_app(pool, pool_settings, settings),
            host=settings.host,
            port=settings.port,
            access_log=False,
            log_config=None,
            proxy_headers=False,
            server_header=False,
            # Server.serve never reads workers, but without it uvicorn.Config parses WEB_CONCURRENCY, which some
            # platforms set, with int(): an empty or non-numeric value would stop the server after its pool opened.
            workers=1,
        )
        await uvicorn.Server(config).serve()
    except SystemExit as e:
        # uvicorn ends the process itself, with its own status, when it cannot start: the port is in use, or the
        # app's startup failed. It has logged the reason. Starting again does not fix either, and that number is
        # another failure in the engine's table. Any other exit is not uvicorn's startup failure and goes on.
        if e.code != uvicorn.config.STARTUP_FAILURE:
            raise
        return _stop(SETUP, "the server could not start; the log line above says why")
    finally:
        await _close_out_of_reach_of_ctrl_c(pool)
    return OK.code


async def _close_out_of_reach_of_ctrl_c(pool: AsyncPool) -> None:
    """Close the store's pool, also when Ctrl-C arrives meanwhile. On SIGINT, which uvicorn hands on after its graceful
    stop, asyncio cancels this task natively, and an anyio shield does not stop a native cancel; so the close runs in a
    task of its own, and the cancel, once the close has finished, goes on."""
    closing = asyncio.ensure_future(close_pool(pool))
    interrupted: asyncio.CancelledError | None = None
    while not closing.done():
        try:
            await asyncio.shield(closing)
        except asyncio.CancelledError as e:
            interrupted = e
    logger.info("the store's connection pool is closed")
    if interrupted is not None:
        raise interrupted


# Registers tools on the server, built on the app's store and entry audit.
type RegisterTools = Callable[[DureMCPServer, PgStore, AuditPort], None]


def _no_tools(mcp: DureMCPServer, store: PgStore, audit: AuditPort) -> None:
    """dure-serve registers no tool until the tools' own work wires them here."""


def build_app(
    pool: AsyncPool, pool_settings: PoolSettings, settings: ServerSettings, register_tools: RegisterTools = _no_tools
) -> FastAPI:
    """The app on the Postgres store, the token lookup and the entry audit, all on pool, with the tools register_tools
    adds."""
    # The store reports each committed write to the entry, which then does not invite the caller to resend.
    store = PgStore(
        pool, transaction_timeout_s=pool_settings.transaction_timeout_s, write_committed=note_write_committed
    )
    audit = pg_entry_audit(store, pool_settings)
    mcp = DureMCPServer(audit)
    register_tools(mcp, store, audit)
    return create_app(TokenVerifier(pg_token_lookup(pool)), mcp, settings)
