"""dure-serve: it builds the app on Postgres with the settings from the environment, hands uvicorn the app object
(so one process) on the loopback bind, and stops before serving when a setting or the database role is wrong."""

import logging
import os
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import AsyncGenerator, Awaitable, Callable
from dataclasses import dataclass, field

import anyio
import psycopg
import pytest
import uvicorn
from fastapi import FastAPI
from httpx2 import AsyncClient

from dure_mem.adapters import cli
from dure_mem.adapters.mcp import server
from dure_mem.adapters.mcp.server import MCP_PATH
from dure_mem.config import MIGRATOR_URL_ENV, PoolSettings
from dure_mem.domain.tokens import IssuedToken
from dure_mem.errors import DbConnectError
from dure_mem.infra.postgres import connection, role_check
from tests.db import DbUnderTest
from tests.logging_state import ENGINE_FORMAT, LOG_TIME, root_handler_formats, root_without_handlers
from tests.mcp_http_client import HEADERS, INITIALIZE, apost, serving

SERVE_ENV = (
    "DURE_DB_URL",
    "DURE_PORT",
    "DURE_ALLOWED_HOSTS",
    "DURE_ALLOWED_ORIGINS",
    "DURE_MAX_REQUEST_BODY_BYTES",
    "DURE_REQUEST_TIME_LIMIT_S",
    "DURE_MAX_CONCURRENT_REQUESTS",
    "DURE_LOG_LEVEL",
    "WEB_CONCURRENCY",
)
# The start of a line the engine's handler writes: the time, then the level, the logger and the request id.
SERVER_LOGGER = "dure_mem.adapters.mcp.server"
# The dure_app password the test databases use.
APP_PASSWORD = "dure-app-test-password"


async def _idle(_app: FastAPI) -> None:
    pass


@dataclass
class FakeUvicorn:
    """Stands in for uvicorn.Server: records the config of each server and, while the app is "running" on the event
    loop dure-serve opened its pool in, sends it requests."""

    exercise: Callable[[FastAPI], Awaitable[None]] = _idle
    configs: list[uvicorn.Config] = field(default_factory=list)

    def server(self, config: uvicorn.Config) -> FakeUvicorn.Server:
        self.configs.append(config)
        return FakeUvicorn.Server(self, config)

    @dataclass
    class Server:
        fake: FakeUvicorn
        config: uvicorn.Config

        async def serve(self) -> None:
            app = self.config.app
            assert isinstance(app, FastAPI)
            await self.fake.exercise(app)


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name in SERVE_ENV:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


@pytest.fixture
def fake_uvicorn(monkeypatch: pytest.MonkeyPatch) -> FakeUvicorn:
    fake = FakeUvicorn()
    monkeypatch.setattr(uvicorn, "Server", fake.server)
    return fake


def issue_admin_token(db: DbUnderTest, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> str:
    monkeypatch.setenv(MIGRATOR_URL_ENV, db.migrator_url)
    assert cli.main(["seed-org", "--org", "acme", "--admin", "ada", "--team", "core"]) == 0
    token = capsys.readouterr().out.strip().splitlines()[-1]
    monkeypatch.delenv(MIGRATOR_URL_ENV)  # the serving process never has it
    return token


# Platforms that set WEB_CONCURRENCY for every process; uvicorn.Config parses it unless workers is passed.
@pytest.mark.parametrize("web_concurrency", [None, "2", "", "auto"], ids=["unset", "two", "empty", "not-a-number"])
def test_serve_serves_one_process_on_the_loopback_bind_with_the_settings(
    fresh_db: DbUnderTest,
    env: pytest.MonkeyPatch,
    fake_uvicorn: FakeUvicorn,
    capsys: pytest.CaptureFixture[str],
    web_concurrency: str | None,
) -> None:
    token = issue_admin_token(fresh_db, env, capsys)
    if web_concurrency is not None:
        env.setenv("WEB_CONCURRENCY", web_concurrency)
    env.setenv("DURE_DB_URL", fresh_db.app_url)
    env.setenv("DURE_PORT", "8123")
    env.setenv("DURE_ALLOWED_HOSTS", "mem.example.com")
    statuses: dict[str, int] = {}

    async def exercise(app: FastAPI) -> None:
        async with serving(app, "https://mem.example.com") as client:
            statuses["token"] = (await apost(client, INITIALIZE, token)).status_code
            statuses["no token"] = (await apost(client, INITIALIZE, None)).status_code
            statuses["other host"] = (await apost(client, INITIALIZE, token, Host="evil.example")).status_code

    fake_uvicorn.exercise = exercise
    assert server.main([]) == 0
    [config] = fake_uvicorn.configs
    # An app object, not an import string: uvicorn starts worker processes only from an import string.
    assert isinstance(config.app, FastAPI)
    assert (config.host, config.port, config.access_log, config.proxy_headers, config.server_header) == (
        "127.0.0.1",
        8123,
        False,
        False,
        False,
    )
    # No logging configuration of uvicorn's own: its lines go through the engine's handler.
    assert config.log_config is None
    assert statuses == {"token": 200, "no token": 401, "other host": 421}
    # One worker whatever WEB_CONCURRENCY says, and the server got this far for each value.
    assert config.workers == 1


def test_serve_checks_the_token_against_the_database_on_each_request(
    fresh_db: DbUnderTest, env: pytest.MonkeyPatch, fake_uvicorn: FakeUvicorn, capsys: pytest.CaptureFixture[str]
) -> None:
    token = issue_admin_token(fresh_db, env, capsys)
    env.setenv("DURE_DB_URL", fresh_db.app_url)
    statuses: list[int] = []

    async def exercise(app: FastAPI) -> None:
        async with serving(app) as client:
            statuses.append((await apost(client, INITIALIZE, token)).status_code)
            env.setenv(MIGRATOR_URL_ENV, fresh_db.migrator_url)
            token_id = _token_id(fresh_db, token)
            assert cli.main(["token", "revoke", "--org", "acme", "--token-id", token_id]) == 0
            statuses.append((await apost(client, INITIALIZE, token)).status_code)

    fake_uvicorn.exercise = exercise
    assert server.main([]) == 0
    assert statuses == [200, 401]


def _token_id(db: DbUnderTest, token: str) -> str:
    [(token_id,)] = db.query("SELECT token_id FROM api_tokens WHERE token_hash = %s", IssuedToken.digest_of(token))
    return str(token_id)


def test_serve_caps_the_requests_in_flight_at_the_setting(
    fresh_db: DbUnderTest, env: pytest.MonkeyPatch, fake_uvicorn: FakeUvicorn, capsys: pytest.CaptureFixture[str]
) -> None:
    """With a cap of one, a second request while the first waits for the rest of its body is refused."""
    token = issue_admin_token(fresh_db, env, capsys)
    env.setenv("DURE_DB_URL", fresh_db.app_url)
    env.setenv("DURE_MAX_CONCURRENT_REQUESTS", "1")
    statuses: dict[str, int] = {}

    async def exercise(app: FastAPI) -> None:
        release = anyio.Event()

        async def body() -> AsyncGenerator[bytes]:
            yield b'{"jsonrpc": "2.0", "id": 1, '
            await release.wait()
            yield b'"method": "ping"}'

        async def held(client: AsyncClient) -> None:
            headers = dict(HEADERS, Authorization=f"Bearer {token}")
            statuses["held"] = (await client.post(MCP_PATH, content=body(), headers=headers)).status_code

        async with serving(app) as client, anyio.create_task_group() as tg:
            tg.start_soon(held, client)
            await anyio.wait_all_tasks_blocked()
            statuses["over"] = (await apost(client, INITIALIZE, token)).status_code
            release.set()

    fake_uvicorn.exercise = exercise
    assert server.main([]) == 0
    assert statuses == {"over": 503, "held": 200}


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        ("DURE_DB_URL", ""),
        ("DURE_PORT", "0"),
        ("DURE_ALLOWED_HOSTS", "Mem.example.com"),
        ("DURE_MAX_CONCURRENT_REQUESTS", "0"),
    ],
    ids=["no-db-url", "port", "host", "request-cap"],
)
def test_serve_stops_with_exit_2_on_a_bad_setting_and_names_it(
    env: pytest.MonkeyPatch, fake_uvicorn: FakeUvicorn, capsys: pytest.CaptureFixture[str], variable: str, value: str
) -> None:
    env.setenv("DURE_DB_URL", "postgresql://dure_app@127.0.0.1:1/dure")
    env.setenv(variable, value)
    assert server.main([]) == 2
    assert variable in capsys.readouterr().err
    assert fake_uvicorn.configs == []


def test_serve_warns_at_startup_of_a_request_time_limit_that_leaves_a_chat_call_no_time(
    env: pytest.MonkeyPatch, fake_uvicorn: FakeUvicorn, capsys: pytest.CaptureFixture[str]
) -> None:
    """The warning comes before the database is reached, so an unreachable one is enough here."""
    env.setenv("DURE_DB_URL", "postgresql://dure_app@127.0.0.1:1/dure?connect_timeout=1")
    env.setenv("DURE_REQUEST_TIME_LIMIT_S", "4")
    assert server.main([]) == 5
    (warning,) = [line for line in capsys.readouterr().err.splitlines() if f" WARNING {SERVER_LOGGER} " in line]
    assert re.match(
        LOG_TIME + rf" WARNING {SERVER_LOGGER} \[-\]: DURE_REQUEST_TIME_LIMIT_S=4\.0 is not above the 5\.0 s a chat call"
        " needs",
        warning,
    )


BAD_LOG_LEVEL = "invalid server settings: DURE_LOG_LEVEL must be one of DEBUG, INFO, WARNING, ERROR, CRITICAL, got 'LOUD'"


def logged_before_printed(err: str, status: int, reason: str) -> bool:
    """Standard error has one log record of the stop, with this status and a reason that starts so, and after it
    the one printed line with that reason."""
    lines = err.splitlines()
    start = re.escape(f" ERROR {SERVER_LOGGER} [-]: dure-serve stopped before serving: exit_status={status} reason=")
    (logged,) = [n for n, line in enumerate(lines) if re.match(LOG_TIME + start + re.escape(reason), line)]
    (printed,) = [n for n, line in enumerate(lines) if line.startswith(f"dure-serve: {reason}")]
    return logged < printed


@pytest.mark.parametrize(
    ("setting", "status", "reason"),
    [
        (("DURE_PORT", "0"), 2, "invalid server settings: DURE_PORT must be between 1 and 65535, got 0"),
        (("DURE_LOG_LEVEL", "LOUD"), 2, BAD_LOG_LEVEL),
        (("DURE_PORT", "8000"), 5, "cannot connect to dure_app@127.0.0.1:1/dure: "),
    ],
    ids=["bad-setting", "bad-log-level", "no-database"],
)
@pytest.mark.usefixtures("fake_uvicorn")
def test_a_startup_failure_is_a_log_record_before_it_is_the_printed_reason(
    env: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], setting: tuple[str, str], status: int, reason: str
) -> None:
    env.setenv("DURE_DB_URL", "postgresql://dure_app@127.0.0.1:1/dure?connect_timeout=1")
    env.setenv(*setting)
    assert server.main([]) == status
    assert logged_before_printed(capsys.readouterr().err, status, reason)


def test_serve_configures_logging_before_it_builds_the_server(
    fresh_db: DbUnderTest, env: pytest.MonkeyPatch, fake_uvicorn: FakeUvicorn
) -> None:
    """The MCP SDK configures a root logger that has no handler when its server is built."""
    formats: list[list[str | None]] = []
    build_app = server.build_app

    def noting(*args: object, **kwargs: object) -> FastAPI:
        formats.append(root_handler_formats())
        return build_app(*args, **kwargs)  # pyright: ignore[reportArgumentType] - passed on as given

    env.setenv("DURE_DB_URL", fresh_db.app_url)
    env.setattr(server, "build_app", noting)
    assert server.main([]) == 0
    assert formats == [[ENGINE_FORMAT]]


@pytest.mark.parametrize("argv", [["--help"], ["--workers", "2"]], ids=["help", "wrong-argument"])
def test_serve_configures_logging_before_it_reads_its_arguments(argv: list[str]) -> None:
    with root_without_handlers():
        with pytest.raises(SystemExit):
            _ = server.main(argv)
        formats = root_handler_formats()
    assert formats == [ENGINE_FORMAT]


@pytest.mark.parametrize(
    ("value", "engine_level"),
    [(None, logging.INFO), ("", logging.INFO), ("debug", logging.DEBUG), ("ERROR", logging.ERROR)],
    ids=["unset", "empty", "debug", "error"],
)
def test_serve_logs_the_engine_at_the_level_setting_and_libraries_at_warning(
    fresh_db: DbUnderTest, env: pytest.MonkeyPatch, fake_uvicorn: FakeUvicorn, value: str | None, engine_level: int
) -> None:
    levels: list[tuple[int, int]] = []

    async def note(_app: FastAPI) -> None:
        levels.append((logging.getLogger().level, logging.getLogger("dure_mem").level))

    fake_uvicorn.exercise = note
    env.setenv("DURE_DB_URL", fresh_db.app_url)
    if value is not None:
        env.setenv("DURE_LOG_LEVEL", value)
    assert server.main([]) == 0
    assert levels == [(logging.WARNING, engine_level)]


@pytest.mark.parametrize(("libraries_at_info", "session_lines"), [(False, 0), (True, 1)], ids=["as-served", "at-info"])
def test_a_served_request_writes_no_library_info_line(  # noqa: PLR0913, PLR0917 - four fixtures and the case
    fresh_db: DbUnderTest,
    env: pytest.MonkeyPatch,
    fake_uvicorn: FakeUvicorn,
    capsys: pytest.CaptureFixture[str],
    libraries_at_info: bool,
    session_lines: int,
) -> None:
    """With stateless HTTP the MCP SDK logs "Terminating session: None" at INFO for every request. The at-info case
    puts the root logger back at INFO for the same request, to show that the line is there to be left out."""
    token = issue_admin_token(fresh_db, env, capsys)
    env.setenv("DURE_DB_URL", fresh_db.app_url)
    statuses: list[int] = []

    async def exercise(app: FastAPI) -> None:
        if libraries_at_info:
            logging.getLogger().setLevel(logging.INFO)
        async with serving(app) as client:
            statuses.append((await apost(client, INITIALIZE, token)).status_code)

    fake_uvicorn.exercise = exercise
    assert server.main([]) == 0
    assert statuses == [200]
    lines = capsys.readouterr().err.splitlines()
    assert len([line for line in lines if "Terminating session" in line]) == session_lines


def test_serve_stops_with_exit_5_when_the_database_cannot_be_reached(
    env: pytest.MonkeyPatch, fake_uvicorn: FakeUvicorn, capsys: pytest.CaptureFixture[str]
) -> None:
    env.setenv("DURE_DB_URL", "postgresql://dure_app:s3cret-pw@127.0.0.1:1/dure?connect_timeout=1")
    assert server.main([]) == 5
    err = capsys.readouterr().err
    assert "cannot connect" in err
    assert "s3cret-pw" not in err
    assert fake_uvicorn.configs == []


def test_serve_stops_with_exit_5_when_the_role_check_cannot_run(
    fresh_db: DbUnderTest, env: pytest.MonkeyPatch, fake_uvicorn: FakeUvicorn, capsys: pytest.CaptureFixture[str]
) -> None:
    failure = psycopg.OperationalError("server closed the connection: host secret-detail")

    def fail(conn: object) -> None:
        raise failure

    env.setenv("DURE_DB_URL", fresh_db.app_url)
    env.setattr(role_check, "verify_db_role", fail)
    assert server.main([]) == 5
    err = capsys.readouterr().err
    assert "cannot check the database role on dure_app@" in err
    assert "(OperationalError, sqlstate None)" in err
    assert "secret-detail" not in err
    assert APP_PASSWORD not in err
    assert fake_uvicorn.configs == []


def test_serve_stops_with_exit_2_when_the_database_refuses_the_role_check_for_good(
    fresh_db: DbUnderTest, env: pytest.MonkeyPatch, fake_uvicorn: FakeUvicorn, capsys: pytest.CaptureFixture[str]
) -> None:
    """A missing privilege (42501) does not go away on a restart, so a service manager must not loop on it."""

    def refused(conn: object) -> None:
        raise psycopg.errors.InsufficientPrivilege("permission denied for table api_tokens")

    env.setenv("DURE_DB_URL", fresh_db.app_url)
    env.setattr(role_check, "verify_db_role", refused)
    assert server.main([]) == 2
    err = capsys.readouterr().err
    assert "(InsufficientPrivilege, sqlstate 42501)" in err
    assert "permission denied" not in err
    assert fake_uvicorn.configs == []


def test_serve_stops_with_exit_2_when_the_database_refuses_the_server_timeouts_for_good(
    fresh_db: DbUnderTest, env: pytest.MonkeyPatch, fake_uvicorn: FakeUvicorn, capsys: pytest.CaptureFixture[str]
) -> None:
    """The statement that sets the timeouts on the role check's connection fails with a missing function (42883),
    which a restart does not bring back."""
    env.setenv("DURE_DB_URL", fresh_db.app_url)
    env.setattr(connection, "SET_SERVER_LIMITS", "SELECT no_such_function(%s::text[], %s::text[])")
    assert server.main([]) == 2
    err = capsys.readouterr().err
    assert "cannot set the server timeouts on dure_app@" in err
    assert "(UndefinedFunction)" in err
    assert fake_uvicorn.configs == []


def test_serve_stops_with_exit_2_when_the_store_pool_fails_in_a_way_a_restart_does_not_fix(
    fresh_db: DbUnderTest, env: pytest.MonkeyPatch, fake_uvicorn: FakeUvicorn, capsys: pytest.CaptureFixture[str]
) -> None:
    async def refused(url: str, settings: PoolSettings, *, open_wait_s: float | None = None) -> object:
        raise DbConnectError("cannot connect to <unparseable database url>", retryable=False)

    env.setenv("DURE_DB_URL", fresh_db.app_url)
    env.setattr(server, "open_pool", refused)
    assert server.main([]) == 2
    assert "cannot connect to <unparseable database url>" in capsys.readouterr().err
    assert fake_uvicorn.configs == []


def test_serve_stops_with_exit_2_when_its_port_is_in_use(
    fresh_db: DbUnderTest, env: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The real uvicorn: it exits the process itself with its own status 3 when it cannot bind."""
    with socket.socket() as holder:
        holder.bind(("127.0.0.1", 0))
        holder.listen(1)
        env.setenv("DURE_DB_URL", fresh_db.app_url)
        env.setenv("DURE_PORT", str(holder.getsockname()[1]))
        assert server.main([]) == 2
    err = capsys.readouterr().err
    assert logged_before_printed(err, 2, "the server could not start; the log line above says why")
    lines = err.splitlines()
    printed = lines.index("dure-serve: the server could not start; the log line above says why")
    # uvicorn's own line about the port has the engine's format: the time, the level and the logger.
    (bind_failure,) = [n for n, line in enumerate(lines) if " ERROR uvicorn.error " in line]
    assert re.match(LOG_TIME + r" ERROR uvicorn\.error \[-\]: \[Errno \d+\] ", lines[bind_failure])
    assert bind_failure < printed


@pytest.mark.parametrize("code", [0, 1, 7, "stopped by a library"], ids=["zero", "one", "seven", "text"])
def test_serve_passes_on_an_exit_that_is_not_the_servers_startup_failure(
    fresh_db: DbUnderTest, env: pytest.MonkeyPatch, fake_uvicorn: FakeUvicorn, capsys: pytest.CaptureFixture[str], code: int | str
) -> None:
    async def leave(_app: FastAPI) -> None:
        raise SystemExit(code)

    fake_uvicorn.exercise = leave
    env.setenv("DURE_DB_URL", fresh_db.app_url)
    with pytest.raises(SystemExit) as exited:
        _ = server.main([])
    assert exited.value.code == code
    assert "the server could not start" not in capsys.readouterr().err


def test_serve_stops_with_exit_2_on_a_role_that_is_not_dure_app(
    fresh_db: DbUnderTest, env: pytest.MonkeyPatch, fake_uvicorn: FakeUvicorn, capsys: pytest.CaptureFixture[str]
) -> None:
    env.setenv("DURE_DB_URL", fresh_db.migrator_url)
    assert server.main([]) == 2
    err = capsys.readouterr().err
    assert "unsafe database role" in err
    (reason,) = [line.removeprefix("dure-serve: ") for line in err.splitlines() if line.startswith("dure-serve: ")]
    assert logged_before_printed(err, 2, reason)
    assert fake_uvicorn.configs == []


def test_serve_has_no_option_to_start_more_processes(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        _ = server.main(["--workers", "2"])
    assert "unrecognized arguments: --workers 2" in capsys.readouterr().err


def test_serve_stops_with_exit_5_when_the_store_pool_cannot_open(
    fresh_db: DbUnderTest, env: pytest.MonkeyPatch, fake_uvicorn: FakeUvicorn, capsys: pytest.CaptureFixture[str]
) -> None:
    # The role check passes on its own connection; the store's pool, opened on the serving loop, does not.
    async def unreachable(url: str, settings: PoolSettings, *, open_wait_s: float | None = None) -> object:
        raise DbConnectError("cannot connect to dure_app@db.example: no connection within 5.0 s", retryable=True)

    env.setenv("DURE_DB_URL", fresh_db.app_url)
    env.setattr(server, "open_pool", unreachable)
    assert server.main([]) == 5
    err = capsys.readouterr().err
    assert logged_before_printed(err, 5, "cannot connect to dure_app@db.example: no connection within 5.0 s")
    assert fake_uvicorn.configs == []


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port: int = probe.getsockname()[1]
        return port


def _wait_until_healthy(port: int, proc: subprocess.Popen[str]) -> None:
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        assert proc.poll() is None, proc.communicate()[1]
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=1) as response:
                if response.status == 200:
                    return
        except OSError:
            time.sleep(0.1)
    pytest.fail("dure-serve did not answer /healthz")


def test_ctrl_c_stops_dure_serve_with_status_0_after_closing_its_pool(fresh_db: DbUnderTest) -> None:
    port = _free_port()
    env = {name: value for name, value in os.environ.items() if not name.startswith("DURE_")}
    env |= {"DURE_DB_URL": fresh_db.app_url, "DURE_PORT": str(port)}
    proc = subprocess.Popen(
        [sys.executable, "-c", "import sys; from dure_mem.adapters.mcp.server import main; sys.exit(main())"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_until_healthy(port, proc)
        proc.send_signal(signal.SIGINT)
        _, err = proc.communicate(timeout=20)
    finally:
        proc.kill()

    assert proc.returncode == 0, err
    assert "Traceback" not in err
    assert "the store's connection pool is closed" in err
