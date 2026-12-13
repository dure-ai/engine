"""FastAPI host app with the MCP Streamable HTTP app mounted under it (11.1).

The bearer middleware wraps the whole host, so MCP routes and REST routes pass the same token verifier.
Only /healthz is public.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from mcp.server.mcpserver import Context, MCPServer

from dure_mem.adapters.mcp.auth import BearerAuthMiddleware, TokenVerifier
from dure_mem.config import ServerSettings
from dure_mem.domain.models import CallerPrincipal

PUBLIC_PATHS = frozenset({"/healthz"})
MCP_PATH = "/mcp"


def create_mcp() -> MCPServer:
    return MCPServer(name="dure-mem")


def tool_caller(ctx: Context) -> CallerPrincipal:
    """The authenticated caller of an MCP tool call, as the bearer middleware resolved it. Tools take identity
    from here only, never from their arguments or from clientInfo."""
    request = ctx.request_context.request
    caller = getattr(getattr(request, "state", None), "caller", None)
    if not isinstance(caller, CallerPrincipal):
        raise TypeError("tool called without an authenticated caller; is BearerAuthMiddleware installed?")
    return caller


def create_app(
    verifier: TokenVerifier, mcp: MCPServer | None = None, settings: ServerSettings | None = None
) -> FastAPI:
    mcp = mcp or create_mcp()
    settings = settings or ServerSettings()
    mcp_app = mcp.streamable_http_app(
        streamable_http_path=MCP_PATH, stateless_http=True, json_response=True, host=settings.host
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        async with mcp.session_manager.run():
            yield

    # No docs or schema pages: they would be unauthenticated.
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)

    @app.get("/healthz")
    def healthz() -> dict[str, str]:  # pyright: ignore[reportUnusedFunction]
        return {"status": "ok"}

    # Take the MCP route itself rather than mounting the MCP app: a root mount would shadow REST routes added
    # later, and a /mcp prefix mount answers POST /mcp with a redirect. The MCP app has no middleware of its own.
    assert not mcp_app.user_middleware
    app.router.routes.extend(mcp_app.routes)
    app.add_middleware(BearerAuthMiddleware, verifier=verifier, public_paths=PUBLIC_PATHS)
    return app
