"""The cap on concurrent requests: a request over it is answered 503 at once, without waiting for a place, before its
token is looked up and before its time limit starts, and every request gives its place back however it ends. /healthz
is never counted or refused."""

import logging
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass

import anyio
import anyio.lowlevel
import pytest
from fastapi import FastAPI
from httpx2 import ASGITransport, AsyncClient, Response
from mcp.server.mcpserver import Context
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from dure_mem.adapters.mcp import time_limit
from dure_mem.adapters.mcp.auth import BearerAuthMiddleware, TokenVerifier
from dure_mem.adapters.mcp.entry import READ, TOOL_RULES, DureMCPServer, tool_caller
from dure_mem.adapters.mcp.request_cap import REFUSAL_LOG_INTERVAL_S, RequestCapMiddleware
from dure_mem.adapters.mcp.request_id import RequestIdMiddleware
from dure_mem.adapters.mcp.server import configure_logging, create_app
from dure_mem.adapters.mcp.time_limit import RequestTimeLimitMiddleware
from dure_mem.config import ServerSettings
from dure_mem.ports.tokens import TokenMatch
from tests.auth_world import MemoryAudit, World
from tests.blocking import WAIT_S, Blocker
from tests.logging_state import SAMPLE_ID
from tests.mcp_http_client import BASE_URL, HEADERS, apost, rpc

pytestmark = pytest.mark.anyio

# The time limit of the cases that need one to fire; the others keep the default, so a loaded machine cannot cut them.
SHORT_LIMIT_S = 0.3
BODY_LIMIT = 4096


class Hold:
    """The hold tool waits at blocker; calls counts the calls that reached the tool."""

    def __init__(self) -> None:
        self.blocker: Blocker = Blocker()
        self.calls: int = 0


class CountingLookup:
    """The world's token lookup, counting the lookups that reached it."""

    def __init__(self, world: World) -> None:
        self.world: World = world
        self.calls: int = 0

    async def __call__(self, token_hash: bytes) -> TokenMatch | None:
        self.calls += 1
        return await self.world.store.find_token(token_hash)


def cap_mcp(hold: Hold) -> DureMCPServer:
    mcp = DureMCPServer(MemoryAudit(), {**TOOL_RULES, **dict.fromkeys(("hold", "whoami", "crash"), READ)})

    @mcp.tool(name="hold")
    async def hold_tool(ctx: Context) -> dict[str, str]:
        hold.calls += 1
        await hold.blocker.hold()
        return {}

    @mcp.tool()
    async def whoami(ctx: Context) -> dict[str, str]:
        return {"principal": tool_caller(ctx).principal_id}

    @mcp.tool()
    async def crash(ctx: Context) -> dict[str, str]:
        raise RuntimeError("a bug in the tool")

    return mcp


def capped_app(world: World, hold: Hold, cap: int, time_limit_s: float, lookup: CountingLookup | None) -> FastAPI:
    verifier = TokenVerifier(lookup if lookup is not None else world.store.find_token, clock=lambda: world.now)
    settings = ServerSettings(
        max_concurrent_requests=cap, request_time_limit_s=time_limit_s, max_request_body_bytes=BODY_LIMIT
    )
    app = create_app(verifier, cap_mcp(hold), settings)

    @app.get("/broken")
    async def broken() -> dict[str, str]:  # a route whose exception unwinds through every middleware
        raise RuntimeError("a bug in a route")

    return app


@asynccontextmanager
async def capped(  # noqa: PLR0913 - each is a knob a test turns
    world: World,
    hold: Hold,
    cap: int,
    *,
    time_limit_s: float = 60.0,
    lookup: CountingLookup | None = None,
    outside: Callable[[ASGIApp], ASGIApp] = lambda app: app,
) -> AsyncGenerator[AsyncClient]:
    """A client for the app with cap places, in the test's loop with the app's lifespan running. outside wraps the
    whole app, outside the cap. An exception the app raises is answered 500, as uvicorn does, not raised here."""
    app = capped_app(world, hold, cap, time_limit_s, lookup)
    transport = ASGITransport(app=outside(app), raise_app_exceptions=False)
    async with app.router.lifespan_context(app), AsyncClient(transport=transport, base_url=BASE_URL) as client:
        yield client


async def call(client: AsyncClient, token: str, name: str, **headers: str) -> Response:
    return await apost(client, rpc("tools/call", {"name": name, "arguments": {}}), token, **headers)


async def reached(hold: Hold, count: int) -> None:
    with anyio.fail_after(WAIT_S):
        while hold.calls < count:
            await anyio.sleep(0.01)


@asynccontextmanager
async def holding(client: AsyncClient, token: str, hold: Hold, places: int) -> AsyncGenerator[list[Response]]:
    """places requests to the hold tool, each in flight in the tool until the block ends; then they are released and
    their responses are in the list."""
    responses: list[Response] = []
    hold.blocker = Blocker()
    target = hold.calls + places

    async def one() -> None:
        responses.append(await call(client, token, "hold"))

    async with anyio.create_task_group() as tg:
        for _ in range(places):
            tg.start_soon(one)
        await reached(hold, target)
        try:
            yield responses
        finally:
            hold.blocker.release()


async def test_a_request_over_the_cap_is_answered_503_with_retry_after(world: World) -> None:
    hold = Hold()
    token = world.issue()
    async with capped(world, hold, cap=2) as client, holding(client, token, hold, places=2):
        response = await call(client, token, "whoami")
    assert (response.status_code, response.json(), response.headers["retry-after"]) == (
        503,
        {"error": "unavailable"},
        "1",
    )


async def test_the_last_place_under_the_cap_is_admitted_and_the_next_is_refused(world: World) -> None:
    hold = Hold()
    token = world.issue()
    async with capped(world, hold, cap=3) as client:
        async with holding(client, token, hold, places=2):
            under = await call(client, token, "whoami")
        async with holding(client, token, hold, places=3):
            over = await call(client, token, "whoami")
    assert (under.status_code, under.json()["result"]["structuredContent"]) == (200, {"principal": "alice"})
    assert over.status_code == 503


async def test_a_request_over_the_cap_looks_up_no_token_and_runs_no_tool(world: World) -> None:
    hold = Hold()
    token = world.issue()
    lookup = CountingLookup(world)
    async with capped(world, hold, cap=1, lookup=lookup) as client, holding(client, token, hold, places=1):
        lookups_before = lookup.calls
        response = await call(client, token, "hold")
        assert (response.status_code, lookup.calls, hold.calls) == (503, lookups_before, 1)


class Arrivals:
    """Wraps the whole app and counts the requests that have reached it."""

    def __init__(self, app: ASGIApp) -> None:
        self.app: ASGIApp = app
        self.count: int = 0

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            self.count += 1
        await self.app(scope, receive, send)


async def test_a_request_over_the_cap_does_not_wait_for_a_place(world: World) -> None:
    """The holder lets go of its place as soon as the second request has arrived. A cap that waited for a place, even
    briefly, would then admit the second request; one that refuses at once has already answered it 503."""
    hold = Hold()
    token = world.issue()
    arrivals: list[Arrivals] = []

    def counted(app: ASGIApp) -> ASGIApp:
        arrivals.append(Arrivals(app))
        return arrivals[0]

    statuses: dict[str, int] = {}
    async with capped(world, hold, cap=1, outside=counted) as client, holding(client, token, hold, places=1):

        async def second() -> None:
            statuses["second"] = (await call(client, token, "whoami")).status_code

        async with anyio.create_task_group() as tg:
            tg.start_soon(second)
            with anyio.fail_after(WAIT_S):
                while arrivals[0].count < 2:
                    await anyio.lowlevel.checkpoint()
            hold.blocker.release()
    assert statuses == {"second": 503}


async def test_a_refused_request_starts_no_time_limit(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    """The cap is outside the time limit: a request it refuses never reaches the time limit's middleware."""
    started: list[str] = []
    limit_call = RequestTimeLimitMiddleware.__call__

    async def counted(self: RequestTimeLimitMiddleware, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            started.append(scope["path"])
        await limit_call(self, scope, receive, send)

    monkeypatch.setattr(time_limit.RequestTimeLimitMiddleware, "__call__", counted)
    hold = Hold()
    token = world.issue()
    async with capped(world, hold, cap=1) as client, holding(client, token, hold, places=1):
        refused = await call(client, token, "whoami")
        assert (refused.status_code, started) == (503, ["/mcp"])  # the holder's time limit only


class HeldTimeout:
    """Wraps the whole app and holds a 504's first message at blocker, so the test can look while the 504 is being
    sent."""

    def __init__(self, app: ASGIApp) -> None:
        self.app: ASGIApp = app
        self.blocker: Blocker = Blocker()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def held_send(message: Message) -> None:
            if message["type"] == "http.response.start" and message["status"] == 504:
                await self.blocker.hold()
            await send(message)

        await self.app(scope, receive, held_send)


async def test_a_request_cut_by_the_time_limit_keeps_its_place_while_its_504_is_sent(world: World) -> None:
    """The time limit is inside the cap, so the place is given back only once the 504 has been sent."""
    hold = Hold()
    token = world.issue()
    held: list[HeldTimeout] = []

    def holding_504s(app: ASGIApp) -> ASGIApp:
        held.append(HeldTimeout(app))
        return held[0]

    statuses: dict[str, int] = {}
    async with capped(world, hold, cap=1, time_limit_s=SHORT_LIMIT_S, outside=holding_504s) as client:

        async def cut() -> None:
            statuses["cut"] = (await call(client, token, "hold")).status_code

        async with anyio.create_task_group() as tg:
            tg.start_soon(cut)
            await held[0].blocker.entered()  # the time limit has fired and its 504 is being sent
            statuses["while-sending"] = (await call(client, token, "whoami")).status_code
            held[0].blocker.release()
        statuses["after"] = (await call(client, token, "whoami")).status_code
    assert statuses == {"while-sending": 503, "cut": 504, "after": 200}


async def test_the_first_refusal_is_logged_with_the_limit_and_the_path(
    world: World, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger="dure_mem.http")
    hold = Hold()
    token = world.issue()
    async with capped(world, hold, cap=1) as client, holding(client, token, hold, places=1):
        _ = await call(client, token, "whoami")
    assert [r.getMessage() for r in caplog.records if r.name == "dure_mem.http"] == [
        "request cap reached: limit=1 refused=1 path='/mcp'"
    ]


# ---- The request id on the lines about a refused, a cut and a failed request, which is not sent back with the answer.
# Each test configures logging in its own body: the handler takes the standard error of that moment.


def line_about(err: str, text: str) -> str:
    """The one line of the engine's log with this text, from its level on."""
    (line,) = [line for line in err.splitlines() if text in line]
    return line.split(" ", 2)[2]


def shows_the_id(response: Response) -> bool:
    return SAMPLE_ID in str(response.headers) + response.text or "request-id" in " ".join(response.headers).lower()


async def test_the_caps_refusal_line_carries_the_refused_requests_id_and_the_503_does_not(
    world: World, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_logging()
    hold = Hold()
    token = world.issue()
    async with capped(world, hold, cap=1) as client, holding(client, token, hold, places=1):
        response = await call(client, token, "whoami", **{"X-Request-Id": SAMPLE_ID})
    assert response.status_code == 503
    assert line_about(capsys.readouterr().err, "request cap reached") == (
        f"WARNING dure_mem.http [{SAMPLE_ID}]: request cap reached: limit=1 refused=1 path='/mcp'"
    )
    assert not shows_the_id(response)


async def test_the_time_limits_line_carries_the_cut_requests_id_and_the_504_does_not(
    world: World, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_logging()
    async with capped(world, Hold(), cap=1, time_limit_s=SHORT_LIMIT_S) as client:
        response = await call(client, world.issue(), "hold", **{"X-Request-Id": SAMPLE_ID})
    assert response.status_code == 504
    assert line_about(capsys.readouterr().err, "request time limit reached") == (
        f"WARNING dure_mem.http [{SAMPLE_ID}]: request time limit reached: limit_s={SHORT_LIMIT_S} path='/mcp'"
    )
    assert not shows_the_id(response)


async def test_the_500_for_a_bug_in_a_route_does_not_show_the_id(world: World) -> None:
    async with capped(world, Hold(), cap=1) as client:
        response = await client.get("/broken", headers={"Authorization": f"Bearer {world.issue()}", "X-Request-Id": SAMPLE_ID})
    assert response.status_code == 500
    assert not shows_the_id(response)


@dataclass
class Clock:
    now: float = 0.0

    def __call__(self) -> float:
        return self.now


async def test_refusals_are_logged_at_most_once_per_interval_with_their_count(caplog: pytest.LogCaptureFixture) -> None:
    """Under a flood each refusal would write the same line on the loop; one line per interval says how many."""
    caplog.set_level(logging.WARNING, logger="dure_mem.http")
    blocker = Blocker()

    async def held(scope: Scope, receive: Receive, send: Send) -> None:
        await blocker.hold()

    clock = Clock()
    cap = RequestCapMiddleware(held, limit=1, public_paths=frozenset(), clock=clock)

    async def receive() -> Message:
        return {"type": "http.disconnect"}

    async def send(message: Message) -> None:
        pass

    def request(path: str) -> Scope:
        return {"type": "http", "path": path, "method": "POST", "headers": []}

    async with anyio.create_task_group() as tg:
        tg.start_soon(cap, request("/held"), receive, send)
        await anyio.wait_all_tasks_blocked()
        for path in ("/a", "/b", "/c"):
            await cap(request(path), receive, send)
        clock.now = REFUSAL_LOG_INTERVAL_S
        await cap(request("/d"), receive, send)
        blocker.release()
    assert [r.getMessage() for r in caplog.records if r.name == "dure_mem.http"] == [
        "request cap reached: limit=1 refused=1 path='/a'",
        "request cap reached: limit=1 refused=3 path='/d'",
    ]


async def post_slowly(client: AsyncClient, token: str | None, release: anyio.Event) -> Response:
    """A tools/call whose body stops halfway until release is set, as a client sending its body slowly does."""

    async def body() -> AsyncGenerator[bytes]:
        yield b'{"jsonrpc": "2.0", "id": 1, '
        await release.wait()
        yield b'"method": "ping"}'

    headers = dict(HEADERS) if token is None else dict(HEADERS, Authorization=f"Bearer {token}")
    return await client.post("/mcp", content=body(), headers=headers)


async def test_a_slow_body_without_a_valid_token_is_refused_401_at_once_and_holds_no_place(world: World) -> None:
    """The bearer check reads only the headers, so a request without a valid token is answered before its body has
    arrived, and gives its place back: such a client cannot hold places by sending bodies slowly."""
    hold = Hold()
    release = anyio.Event()
    async with capped(world, hold, cap=1) as client:
        with anyio.fail_after(WAIT_S):  # the body never finishes, so this would hang if it were waited for
            missing = await post_slowly(client, None, release)
            forged = await post_slowly(client, "not-a-token", release)
        admitted = await call(client, world.issue(), "whoami")
        release.set()
    assert (missing.status_code, forged.status_code, admitted.status_code) == (401, 401, 200)


async def test_a_slow_body_with_a_valid_token_holds_its_place_until_the_body_arrives(world: World) -> None:
    """A token holder's request passes the bearer check and waits on its body inside the MCP route, so only a token
    holder can hold places by sending bodies slowly, until the time limit cuts the request."""
    hold = Hold()
    release = anyio.Event()
    token = world.issue()
    statuses: dict[str, int] = {}
    async with capped(world, hold, cap=1) as client:

        async def slow() -> None:
            statuses["slow"] = (await post_slowly(client, token, release)).status_code

        async with anyio.create_task_group() as tg:
            tg.start_soon(slow)
            await anyio.wait_all_tasks_blocked()
            statuses["meanwhile"] = (await call(client, token, "whoami")).status_code
            release.set()
    assert statuses == {"meanwhile": 503, "slow": 200}


async def test_healthz_is_neither_counted_nor_refused_when_the_cap_is_full(world: World) -> None:
    hold = Hold()
    token = world.issue()
    async with capped(world, hold, cap=1) as client:
        async with holding(client, token, hold, places=1):
            health = await client.get("/healthz")
            refused = await call(client, token, "whoami")
        # Had the health check taken the place and not given it back, this call would be refused.
        _ = await client.get("/healthz")
        admitted = await call(client, token, "whoami")
    assert (health.status_code, refused.status_code, admitted.status_code) == (200, 503, 200)


async def ends_answered(client: AsyncClient, token: str, hold: Hold) -> int:
    return (await call(client, token, "whoami")).status_code


async def ends_unauthorized(client: AsyncClient, token: str, hold: Hold) -> int:
    return (await call(client, "not-a-token", "whoami")).status_code


async def ends_in_a_tool_crash(client: AsyncClient, token: str, hold: Hold) -> int:
    """The SDK answers a crashed tool itself, so nothing is raised through the cap."""
    return (await call(client, token, "crash")).status_code


async def ends_in_an_exception_through_the_cap(client: AsyncClient, token: str, hold: Hold) -> int:
    return (await client.get("/broken", headers={"Authorization": f"Bearer {token}"})).status_code


async def ends_with_a_body_too_large(client: AsyncClient, token: str, hold: Hold) -> int:
    headers = dict(HEADERS, Authorization=f"Bearer {token}")
    return (await client.post("/mcp", content=b"x" * (BODY_LIMIT + 1), headers=headers)).status_code


async def ends_with_a_foreign_host(client: AsyncClient, token: str, hold: Hold) -> int:
    return (await call(client, token, "whoami", Host="evil.example")).status_code


async def ends_at_the_time_limit(client: AsyncClient, token: str, hold: Hold) -> int:
    return (await call(client, token, "hold")).status_code


async def ends_cancelled(client: AsyncClient, token: str, hold: Hold) -> int:
    """The request's task is cancelled while it is in the tool, which unwinds a cancel through the cap."""
    async with anyio.create_task_group() as tg:
        tg.start_soon(call, client, token, "hold")
        await reached(hold, 1)
        tg.cancel_scope.cancel()
    return 0


@dataclass(frozen=True)
class Ending:
    run: Callable[[AsyncClient, str, Hold], Awaitable[int]]
    status: int
    time_limit_s: float = 60.0


ENDINGS: dict[str, Ending] = {
    "answered": Ending(ends_answered, 200),
    "unauthorized": Ending(ends_unauthorized, 401),
    "tool-crash": Ending(ends_in_a_tool_crash, 200),
    "exception": Ending(ends_in_an_exception_through_the_cap, 500),
    "body-too-large": Ending(ends_with_a_body_too_large, 413),
    "foreign-host": Ending(ends_with_a_foreign_host, 421),
    "time-limit": Ending(ends_at_the_time_limit, 504, SHORT_LIMIT_S),
    "cancelled": Ending(ends_cancelled, 0),
}


@pytest.mark.parametrize("name", list(ENDINGS), ids=list(ENDINGS))
async def test_a_place_is_freed_when_its_request_ends(world: World, name: str) -> None:
    """With one place, a request that did not give its place back would get the next one refused."""
    ending = ENDINGS[name]
    hold = Hold()
    token = world.issue()
    async with capped(world, hold, cap=1, time_limit_s=ending.time_limit_s) as client:
        status = await ending.run(client, token, hold)
        hold.blocker.release()
        response = await call(client, token, "whoami")
    assert (status, response.status_code) == (ending.status, 200)


async def test_of_two_requests_sent_together_at_a_cap_of_one_one_is_served_and_the_other_refused(
    world: World,
) -> None:
    hold = Hold()
    token = world.issue()
    statuses: list[int] = []
    async with capped(world, hold, cap=1) as client:

        async def one() -> None:
            statuses.append((await call(client, token, "hold")).status_code)

        async with anyio.create_task_group() as tg:
            tg.start_soon(one)
            tg.start_soon(one)
            with anyio.fail_after(WAIT_S):
                while len(statuses) < 1:
                    await anyio.sleep(0.01)
            hold.blocker.release()
    assert (sorted(statuses), hold.calls) == ([200, 503], 1)


def test_the_middleware_order_is_the_request_id_the_cap_the_time_limit_then_the_bearer_check(world: World) -> None:
    app = create_app(world.verifier, cap_mcp(Hold()), ServerSettings())
    assert [m.cls for m in app.user_middleware] == [
        RequestIdMiddleware,
        RequestCapMiddleware,
        RequestTimeLimitMiddleware,
        BearerAuthMiddleware,
    ]


@pytest.mark.parametrize("limit", [0, -1])
def test_a_cap_below_one_is_refused_when_it_is_built(limit: int) -> None:
    """A cap of 0 would refuse every request."""

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        pass

    with pytest.raises(ValueError, match="at least 1"):
        _ = RequestCapMiddleware(app, limit=limit, public_paths=frozenset())
