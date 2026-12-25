"""The request's time limit reaches a paid call that an MCP tool makes.

The tool runs in the MCP session's own task group, outside RequestTimeLimitMiddleware's cancel scope, so the limit
reaches it only through ports.deadline.REQUEST_DEADLINE. These tests go through create_app, as a deployment does.
"""

import json
from dataclasses import dataclass
from datetime import UTC, datetime

import anyio
from fastapi.testclient import TestClient
from mcp.server.mcpserver import Context

from dure_mem.adapters.mcp.entry import READ, TOOL_RULES, DureMCPServer
from dure_mem.adapters.mcp.server import create_app
from dure_mem.config import ServerSettings
from dure_mem.domain.models import ScopeRef
from dure_mem.errors import LlmUnavailableError, NoTimeForCallError
from dure_mem.infra.upstage.paid_call import Endpoint, PaidCalls, PaidRequest, paid_request
from dure_mem.infra.upstage.pricing import PriceBand
from dure_mem.infra.upstage.transport import HttpResponse, Unreadable
from dure_mem.ports.ledger import TokenUsage
from tests.auth_world import MemoryAudit, World
from tests.mcp_http_client import post, rpc
from tests.solar_doubles import PROMPT_HMAC, Gate, Script, rig

NOW = datetime(2026, 12, 20, 3, 0, tzinfo=UTC)
ANSWER = HttpResponse(200, {}, b"{}")
BAND = PriceBand("test/flat", None, None, 1.0, 2.0, 0.5)
ONE_EACH = TokenUsage(1, 1)


@dataclass(frozen=True)
class Reply:
    model_id: str | None = None
    usage: TokenUsage = ONE_EACH


def read(body: bytes) -> Reply | Unreadable:
    return Reply()


def request(min_seconds_left: float, org: str) -> PaidRequest:
    endpoint = Endpoint("Test", "https://api.upstage.ai/v1/test", 5.0, (BAND,), min_seconds_left)
    return paid_request(
        endpoint,
        "{}",
        scope=ScopeRef(org, "team", "t"),
        record_id=None,
        purpose="embed",
        model="m",
        max_output_tokens=1,
        prompt_hmac=PROMPT_HMAC,
    )


async def outcome(calls: PaidCalls, req: PaidRequest) -> str:
    try:
        _ = await calls.run(req, read)
    except LlmUnavailableError as e:
        return e.reason
    except NoTimeForCallError:
        return "no time"
    return "answered"


def tool_result(world: World, mcp: DureMCPServer, limit_s: float) -> dict[str, object]:
    """Calls the tool "paid" through create_app with a request time limit of limit_s, and returns what it answered."""
    app = create_app(world.verifier, mcp, ServerSettings(request_time_limit_s=limit_s))
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        response = post(client, rpc("tools/call", {"name": "paid", "arguments": {}}), world.issue())
    assert response.status_code == 200
    return json.loads(response.json()["result"]["content"][0]["text"])


def mcp_with_tool() -> DureMCPServer:
    return DureMCPServer(MemoryAudit(), {**TOOL_RULES, "paid": READ})


def test_a_tools_call_with_too_little_time_before_the_request_limit_is_refused_before_a_slot(world: World) -> None:
    """A 6 s limit leaves under the 10 s this endpoint needs, so the call is refused and nothing is sent."""
    script = Script(ANSWER)
    calls = rig(script, now=NOW).calls
    mcp = mcp_with_tool()

    @mcp.tool()
    async def paid(ctx: Context) -> dict[str, object]:
        return {"outcome": await outcome(calls, request(10.0, "org-1"))}

    assert tool_result(world, mcp, limit_s=6.0) == {"outcome": "no time"}
    assert script.sent == []


def test_a_tools_call_with_enough_time_before_the_request_limit_is_sent(world: World) -> None:
    script = Script(ANSWER)
    calls = rig(script, now=NOW).calls
    mcp = mcp_with_tool()

    @mcp.tool()
    async def paid(ctx: Context) -> dict[str, object]:
        return {"outcome": await outcome(calls, request(1.0, "org-1"))}

    assert tool_result(world, mcp, limit_s=6.0) == {"outcome": "answered"}
    assert len(script.sent) == 1


def test_a_tools_call_queued_until_too_close_to_the_request_limit_is_not_sent(world: World) -> None:
    """With an 8 s limit and a 7.5 s minimum, the second call may wait for the one key slot, but once it has waited
    a second it has too little time left, so it is refused when the slot comes free and never sent."""
    gate = Gate(lambda body: "org-1", lambda body: ANSWER)
    calls = rig(gate, now=NOW, per_key=1).calls
    mcp = mcp_with_tool()

    @mcp.tool()
    async def paid(ctx: Context) -> dict[str, object]:
        outcomes: dict[str, object] = {}

        async def one(name: str, org: str) -> None:
            outcomes[name] = await outcome(calls, request(7.5, org))

        async with anyio.create_task_group() as tg:
            tg.start_soon(one, "first", "org-1")
            await anyio.wait_all_tasks_blocked()  # the first call holds the key slot at the gate
            tg.start_soon(one, "second", "org-2")
            await anyio.wait_all_tasks_blocked()  # the second call waits for the key slot
            await anyio.sleep(1)
            gate.blocker.release()
        return outcomes

    assert tool_result(world, mcp, limit_s=8.0) == {"first": "answered", "second": "no time"}
    assert gate.peak_total == 1


def test_a_tools_call_is_not_retried_after_a_429_when_the_wait_would_run_too_close_to_the_request_limit(
    world: World,
) -> None:
    """With an 8 s limit and a 5 s minimum, a 429 asking for 5 s would leave 3 s, so the call ends unretried and
    uncharged instead of being sent with seconds left and cut off at the limit."""
    retry_in_5 = HttpResponse(429, {"x-upstage-ratelimit-retry-after-tokens": str(int(NOW.timestamp()) + 5)}, b"{}")
    script = Script(retry_in_5, ANSWER)
    r = rig(script, now=NOW)
    mcp = mcp_with_tool()

    @mcp.tool()
    async def paid(ctx: Context) -> dict[str, object]:
        return {"outcome": await outcome(r.calls, request(5.0, "org-1"))}

    assert tool_result(world, mcp, limit_s=8.0) == {"outcome": "no time"}
    assert len(script.sent) == 1
    assert (r.rows, r.sleeps, r.budget.spent_usd) == ([], [], 0.0)
