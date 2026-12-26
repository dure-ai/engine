"""The id that ties a log line to one request or one run: taken from the proxy's header only when it is 32 hex
characters, made by the engine otherwise, set for the whole request, and replaced by work that runs for no request."""

import asyncio
import contextlib
import logging
import re

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from httpx2 import AsyncClient
from mcp.server.mcpserver import Context
from starlette.types import Message, Receive, Scope, Send

from dure_mem.adapters.mcp.entry import READ, TOOL_RULES, DureMCPServer
from dure_mem.adapters.mcp.request_id import RequestIdMiddleware
from dure_mem.adapters.mcp.server import configure_logging, create_app
from dure_mem.ports.request_id import REQUEST_ID, new_request_id, run_id
from tests.auth_world import MemoryAudit, World
from tests.logging_state import SAMPLE_ID
from tests.mcp_http_client import post, rpc
from tests.served_engine import served

HEX_32 = re.compile(r"[0-9a-f]{32}")


def seen_by(client_headers: list[tuple[bytes, bytes]]) -> str | None:
    """The request id a route sees for a request with these headers."""
    app = FastAPI()

    @app.get("/id")
    async def read_id() -> dict[str, str | None]:
        return {"id": REQUEST_ID.get()}

    app.add_middleware(RequestIdMiddleware)
    with TestClient(app) as client:
        seen: str | None = client.get("/id", headers=client_headers).json()["id"]
    return seen


def test_a_new_request_id_is_32_lowercase_hex_characters() -> None:
    assert HEX_32.fullmatch(new_request_id()) is not None


def test_two_new_request_ids_differ() -> None:
    assert new_request_id() != new_request_id()


@pytest.mark.parametrize(
    "sent",
    [SAMPLE_ID, "0123456789ABCDEF0123456789ABCDEF", "ffffffffffffffffffffffffffffffff"],
    ids=["lowercase", "uppercase", "all-f"],
)
def test_32_hex_characters_from_the_proxy_are_the_request_id(sent: str) -> None:
    assert seen_by([(b"X-Request-Id", sent.encode())]) == sent


@pytest.mark.parametrize(
    "sent",
    [
        b"",
        b"0123456789abcdef0123456789abcde",
        b"0123456789abcdef0123456789abcdef0",
        b"0123456789abcdef0123456789abcdeg",
        b"01234567-89ab-cdef-0123-456789abcdef",
        b" 0123456789abcdef0123456789abcdef",
        b"0123456789abcdef0123456789abcdef ",
        b"retry-0123456789abcdef0123456789abcdef",
        b"\xff" * 32,
        b"0123456789abcdef0123456789abcde\xb2",
        b"token=dure_secret auth rejected: x",
    ],
    ids=[
        "empty",
        "31",
        "33",
        "not-hex",
        "uuid-with-dashes",
        "leading-space",
        "trailing-space",
        "run-prefix",
        "32-bytes-outside-ascii",
        "superscript-two",
        "log-text",
    ],
)
def test_any_other_header_value_is_replaced_with_an_id_the_engine_makes(sent: bytes) -> None:
    seen = seen_by([(b"X-Request-Id", sent)])
    assert seen is not None
    assert HEX_32.fullmatch(seen) is not None
    assert seen.encode() != sent.strip()


def test_a_request_without_the_header_gets_an_id_the_engine_makes() -> None:
    seen = seen_by([])
    assert seen is not None
    assert HEX_32.fullmatch(seen) is not None


def test_two_headers_are_replaced_even_when_each_is_well_formed() -> None:
    other = "ffffffffffffffffffffffffffffffff"
    seen = seen_by([(b"X-Request-Id", SAMPLE_ID.encode()), (b"X-Request-Id", other.encode())])
    assert seen is not None
    assert HEX_32.fullmatch(seen) is not None
    assert seen not in {SAMPLE_ID, other}


def test_two_requests_without_the_header_get_different_ids() -> None:
    assert seen_by([]) != seen_by([])


async def _no_receive() -> Message:
    raise AssertionError("the app under test reads no body")


async def _no_send(message: Message) -> None:
    pass


@pytest.mark.parametrize(("fails", "left"), [(False, None), (True, SAMPLE_ID)], ids=["answered", "raised"])
def test_the_id_is_gone_once_the_request_is_answered_and_stays_when_the_app_raised(
    fails: bool, left: str | None
) -> None:
    """It stays after a failure for the line the HTTP server then logs about it, in the request's own task."""
    seen: list[str | None] = []

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        seen.append(REQUEST_ID.get())
        if fails:
            raise RuntimeError("the app failed")

    async def one_request() -> str | None:
        scope: Scope = {"type": "http", "headers": [(b"x-request-id", SAMPLE_ID.encode())]}
        with contextlib.suppress(RuntimeError):
            await RequestIdMiddleware(app)(scope, _no_receive, _no_send)
        return REQUEST_ID.get()

    after = asyncio.run(one_request())
    assert seen == [SAMPLE_ID]
    assert after == left


@pytest.mark.anyio
async def test_the_http_servers_line_about_an_exception_carries_the_id_and_the_next_request_its_own(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Under the real uvicorn, which logs "Exception in ASGI application" once the app has raised."""
    configure_logging()
    other = "ffffffffffffffffffffffffffffffff"
    app = FastAPI()

    @app.get("/boom")
    async def boom() -> None:
        raise RuntimeError("a bug in a route")

    @app.get("/fine")
    async def fine() -> dict[str, str]:
        logging.getLogger("dure_mem.app.some_service").warning("the next request")
        return {}

    app.add_middleware(RequestIdMiddleware)
    # uvicorn closes the connection after the failure, so the second request comes on a new one, in a new task.
    async with served(app) as port, AsyncClient(base_url=f"http://127.0.0.1:{port}") as client:
        statuses = [
            (await client.get("/boom", headers={"X-Request-Id": SAMPLE_ID})).status_code,
            (await client.get("/fine", headers={"X-Request-Id": other})).status_code,
        ]
        outside = REQUEST_ID.get()
    lines = capsys.readouterr().err.splitlines()
    assert statuses == [500, 200]
    assert [line.split(" ", 2)[2] for line in lines if "Exception in ASGI application" in line] == [
        f"ERROR uvicorn.error [{SAMPLE_ID}]: Exception in ASGI application"
    ]
    assert [line.split(" ", 2)[2] for line in lines if "the next request" in line] == [
        f"WARNING dure_mem.app.some_service [{other}]: the next request"
    ]
    assert outside is None


def test_a_scope_that_is_not_http_is_passed_on_without_an_id() -> None:
    seen: list[str | None] = []

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        seen.append(REQUEST_ID.get())

    asyncio.run(RequestIdMiddleware(app)({"type": "lifespan"}, _no_receive, _no_send))
    assert seen == [None]


@pytest.mark.parametrize(
    ("method", "path", "status"),
    [("GET", "/healthz", 200), ("POST", "/mcp", 401), ("GET", "/nowhere", 401)],
    ids=["health", "refused", "no-route"],
)
def test_the_id_is_not_returned_to_the_caller(world: World, method: str, path: str, status: int) -> None:
    app = create_app(world.verifier, DureMCPServer(MemoryAudit()))
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        response = client.request(method, path, headers={"X-Request-Id": SAMPLE_ID})
    assert response.status_code == status
    assert SAMPLE_ID not in str(response.headers) + response.text
    assert "request-id" not in " ".join(response.headers.keys()).lower()


def test_the_id_is_not_returned_with_a_tools_answer(world: World) -> None:
    with TestClient(create_app(world.verifier, DureMCPServer(MemoryAudit())), base_url="http://127.0.0.1:8000") as client:
        response = post(client, rpc("tools/list", {}), world.issue(), **{"X-Request-Id": SAMPLE_ID})
    assert response.status_code == 200
    assert SAMPLE_ID not in str(response.headers) + response.text


# A test that reads the engine's lines configures logging in its own body: the handler takes the standard error of that
# moment, and capsys reads the one the test body runs with.


def test_the_bearer_checks_refusal_line_carries_the_proxys_id(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging()
    app = create_app(world.verifier, DureMCPServer(MemoryAudit()))
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        response = client.post("/mcp", headers={"X-Request-Id": SAMPLE_ID})
    assert response.status_code == 401
    (line,) = [line for line in capsys.readouterr().err.splitlines() if "auth rejected" in line]
    assert f" WARNING dure_mem.security [{SAMPLE_ID}]: auth rejected: TOKEN_MISSING" in line


def test_a_line_a_tool_logs_carries_the_request_id(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    """The tool runs in the MCP session's task, which is started from the request's and copies its context."""
    configure_logging()
    mcp = DureMCPServer(MemoryAudit(), {**TOOL_RULES, "noisy": READ})

    @mcp.tool()
    async def noisy(ctx: Context) -> dict[str, object]:
        logging.getLogger("dure_mem.app.some_service").warning("from inside a tool")
        return {}

    with TestClient(create_app(world.verifier, mcp), base_url="http://127.0.0.1:8000") as client:
        response = post(
            client, rpc("tools/call", {"name": "noisy", "arguments": {}}), world.issue(), **{"X-Request-Id": SAMPLE_ID}
        )
    assert response.status_code == 200
    (line,) = [line for line in capsys.readouterr().err.splitlines() if "from inside a tool" in line]
    assert line.endswith(f" WARNING dure_mem.app.some_service [{SAMPLE_ID}]: from inside a tool")


# ---- Work that runs for no request.


@pytest.mark.parametrize("kind", ["retry", "job"])
def test_a_run_sets_an_id_with_its_kind_as_the_prefix(kind: str) -> None:
    with run_id(kind) as made:  # pyright: ignore[reportArgumentType] - each parameter is one of the kinds
        seen = REQUEST_ID.get()
    assert seen == made
    assert re.fullmatch(kind + r"-[0-9a-f]{32}", made) is not None


def test_two_runs_get_different_ids() -> None:
    with run_id("retry") as first:
        pass
    with run_id("retry") as second:
        pass
    assert first != second


def test_a_run_started_from_inside_a_request_replaces_the_id_it_inherited() -> None:
    """asyncio copies the context into a new task, so a run started by a request would otherwise log under that
    request's id."""
    seen: dict[str, str | None] = {}

    async def retry_pass() -> None:
        seen["inherited"] = REQUEST_ID.get()
        with run_id("retry"):
            seen["in the run"] = REQUEST_ID.get()

    async def request() -> None:
        token = REQUEST_ID.set(SAMPLE_ID)
        try:
            await asyncio.create_task(retry_pass())
            seen["request afterwards"] = REQUEST_ID.get()
        finally:
            REQUEST_ID.reset(token)

    asyncio.run(request())
    in_the_run = seen.pop("in the run")
    assert seen == {"inherited": SAMPLE_ID, "request afterwards": SAMPLE_ID}
    assert in_the_run is not None
    assert in_the_run.startswith("retry-")
    assert SAMPLE_ID not in in_the_run


def test_the_id_before_a_run_is_back_after_it() -> None:
    token = REQUEST_ID.set(SAMPLE_ID)
    try:
        with run_id("job"):
            pass
        after = REQUEST_ID.get()
    finally:
        REQUEST_ID.reset(token)
    assert after == SAMPLE_ID


def test_the_id_before_a_run_is_back_after_the_run_raises() -> None:
    with pytest.raises(RuntimeError), run_id("job"):
        raise RuntimeError("the job failed")
    assert REQUEST_ID.get() is None


def test_a_line_logged_in_a_run_carries_the_runs_id(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging()
    with run_id("retry") as made:
        logging.getLogger("dure_mem.app.judging_retry").warning("a record was retried")
    assert capsys.readouterr().err.endswith(f" WARNING dure_mem.app.judging_retry [{made}]: a record was retried\n")
