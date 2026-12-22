"""The cap on concurrent requests: a request over it is answered 503 at once, before its token is looked up, and
every request gives its place back however it ends. /healthz is never counted or refused."""

import logging
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager

import anyio
import pytest
from httpx2 import AsyncClient, Response
from mcp.server.mcpserver import Context

from dure_mem.adapters.mcp.auth import TokenVerifier
from dure_mem.adapters.mcp.entry import READ, TOOL_RULES, DureMCPServer, tool_caller
from dure_mem.adapters.mcp.request_cap import RequestCapMiddleware
from dure_mem.adapters.mcp.server import create_app
from dure_mem.config import ServerSettings
from dure_mem.ports.tokens import TokenMatch
from tests.auth_world import MemoryAudit, World
from tests.mcp_http_client import apost, rpc, serving

pytestmark = pytest.mark.anyio

# Long enough that a request which should be held is still held when the test looks; short enough to fail fast.
WAIT_S = 5.0


class Hold:
    """The hold tool waits on release; entered counts the calls that reached the tool."""

    def __init__(self) -> None:
        self.release: anyio.Event = anyio.Event()
        self.entered: int = 0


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
        hold.entered += 1
        await hold.release.wait()
        return {}

    @mcp.tool()
    async def whoami(ctx: Context) -> dict[str, str]:
        return {"principal": tool_caller(ctx).principal_id}

    @mcp.tool()
    async def crash(ctx: Context) -> dict[str, str]:
        raise RuntimeError("a bug in the tool")

    return mcp


@asynccontextmanager
async def capped(
    world: World, hold: Hold, cap: int, *, time_limit_s: float = 60.0, lookup: CountingLookup | None = None
) -> AsyncGenerator[AsyncClient]:
    verifier = TokenVerifier(lookup if lookup is not None else world.store.find_token, clock=lambda: world.now)
    settings = ServerSettings(max_concurrent_requests=cap, request_time_limit_s=time_limit_s)
    async with serving(create_app(verifier, cap_mcp(hold), settings)) as client:
        yield client


def tool(name: str) -> dict[str, object]:
    return rpc("tools/call", {"name": name, "arguments": {}})


async def call(client: AsyncClient, token: str, name: str) -> Response:
    return await apost(client, tool(name), token)


@asynccontextmanager
async def holding(client: AsyncClient, token: str, hold: Hold, places: int) -> AsyncGenerator[list[Response]]:
    """places requests to the hold tool, each in flight in the tool until the block ends; then they are released and
    their responses are in the list."""
    responses: list[Response] = []
    hold.release = anyio.Event()
    entered = hold.entered + places

    async def one() -> None:
        responses.append(await call(client, token, "hold"))

    async with anyio.create_task_group() as tg:
        for _ in range(places):
            tg.start_soon(one)
        with anyio.fail_after(WAIT_S):
            while hold.entered < entered:
                await anyio.sleep(0.01)
        try:
            yield responses
        finally:
            hold.release.set()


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
        assert (response.status_code, lookup.calls, hold.entered) == (503, lookups_before, 1)


async def test_a_request_over_the_cap_is_logged_with_the_limit_and_the_path(
    world: World, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger="dure_mem.http")
    hold = Hold()
    token = world.issue()
    async with capped(world, hold, cap=1) as client, holding(client, token, hold, places=1):
        _ = await call(client, token, "whoami")
    assert [r.getMessage() for r in caplog.records if r.name == "dure_mem.http"] == [
        "request cap reached: limit=1 path='/mcp'"
    ]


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


async def ends_answered(client: AsyncClient, token: str, hold: Hold) -> None:
    assert (await call(client, token, "whoami")).status_code == 200


async def ends_unauthorized(client: AsyncClient, token: str, hold: Hold) -> None:
    assert (await call(client, "not-a-token", "whoami")).status_code == 401


async def ends_in_a_tool_crash(client: AsyncClient, token: str, hold: Hold) -> None:
    _ = await call(client, token, "crash")


async def ends_at_the_time_limit(client: AsyncClient, token: str, hold: Hold) -> None:
    assert (await call(client, token, "hold")).status_code == 504


async def ends_with_the_client_gone(client: AsyncClient, token: str, hold: Hold) -> None:
    async with anyio.create_task_group() as tg:
        tg.start_soon(call, client, token, "hold")
        with anyio.fail_after(WAIT_S):
            while hold.entered < 1:
                await anyio.sleep(0.01)
        tg.cancel_scope.cancel()


ENDINGS: dict[str, Callable[[AsyncClient, str, Hold], Awaitable[None]]] = {
    "answered": ends_answered,
    "unauthorized": ends_unauthorized,
    "tool-crash": ends_in_a_tool_crash,
    "time-limit": ends_at_the_time_limit,
    "client-gone": ends_with_the_client_gone,
}


@pytest.mark.parametrize("ending", list(ENDINGS), ids=list(ENDINGS))
async def test_a_place_is_freed_when_its_request_ends(world: World, ending: str) -> None:
    """With one place, a request that did not give its place back would get the next one refused."""
    hold = Hold()
    token = world.issue()
    async with capped(world, hold, cap=1, time_limit_s=0.3) as client:
        await ENDINGS[ending](client, token, hold)
        response = await call(client, token, "whoami")
    assert response.status_code == 200


async def test_a_request_cut_by_the_time_limit_keeps_its_place_until_its_504_is_sent(world: World) -> None:
    hold = Hold()
    token = world.issue()
    statuses: dict[str, int] = {}
    async with capped(world, hold, cap=1, time_limit_s=1.0) as client:

        async def cut() -> None:
            statuses["cut"] = (await call(client, token, "hold")).status_code

        async with anyio.create_task_group() as tg:
            tg.start_soon(cut)
            with anyio.fail_after(WAIT_S):
                while hold.entered < 1:
                    await anyio.sleep(0.01)
            statuses["during"] = (await call(client, token, "whoami")).status_code
        statuses["after"] = (await call(client, token, "whoami")).status_code
    assert statuses == {"during": 503, "cut": 504, "after": 200}


async def test_a_cap_of_one_admits_concurrent_requests_one_at_a_time(world: World) -> None:
    """Of two requests sent together while one place is free, one is served and the other refused."""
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
            hold.release.set()
    assert (sorted(statuses), hold.entered) == ([200, 503], 1)


def test_the_cap_is_the_outermost_middleware(world: World) -> None:
    """Outside the time limit, so a refused request starts no deadline, and outside the bearer check, so it looks up
    no token."""
    app = create_app(world.verifier, cap_mcp(Hold()), ServerSettings())
    assert app.user_middleware[0].cls is RequestCapMiddleware
