"""The MCP Streamable HTTP route in the FastAPI host, behind the same bearer check as REST routes, and the tool
entry checks."""

import re
from collections.abc import Iterator, Mapping
from types import SimpleNamespace
from typing import Annotated, Any, cast, get_args, override

import anyio
import psycopg
import pytest
from fastapi.testclient import TestClient
from mcp.server.mcpserver import Context, Resolve
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError
from mcp.server.mcpserver.prompts import Prompt
from mcp.server.mcpserver.resources import FunctionResource
from mcp.shared.exceptions import MCPError
from mcp.types import CallToolResult
from pydantic import BaseModel
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.gzip import GZipMiddleware
from starlette.requests import Request

from dure_mem.adapters.mcp.entry import (
    ACTION_RULES,
    READ,
    TOOL_RULES,
    DureMCPServer,
    EntryRule,
    tool_caller,
)
from dure_mem.adapters.mcp.server import create_app
from dure_mem.config import ServerSettings
from dure_mem.domain.models import CallerPrincipal
from dure_mem.domain.principals import PrincipalRecord
from dure_mem.domain.tokens import ALL_SCOPES, Role, Scope
from dure_mem.errors import (
    RETRYABLE,
    RETRYABLE_BY_CAUSE,
    ConnectionLostError,
    DureError,
    ErrorCode,
    LockTimeoutError,
    StoreError,
    StoreUnavailableError,
)
from dure_mem.ports.audit import AuditPort, EntryRefusal, EntryRejection
from tests.auth_world import NOW, AuditRow, MemoryAudit, World
from tests.blocking import Blocker, assert_healthz_answers
from tests.db import DbUnderTest
from tests.mcp_http_client import INITIALIZE, apost, post, rpc, serving
from tests.migration_sql import sql_check_values
from tests.untyped import JsonObject, json_list, json_object

WRITE_SCOPES: frozenset[Scope] = frozenset({"memory:write:personal", "memory:write:team", "memory:write:org"})


@pytest.fixture
def audit() -> MemoryAudit:
    return MemoryAudit()


class Strict(BaseModel):
    n: int


# What the store_failure tool raises, by its kind argument.
STORE_FAILURES: Mapping[str, StoreError] = {
    "pool-timeout": StoreUnavailableError("no database connection became free in time", retryable=True),
    "lock-timeout": LockTimeoutError("a lock wait passed lock_timeout; the transaction cannot commit"),
    "lost-write": ConnectionLostError("the database connection was lost", retryable=False),
    "plain": StoreError("the database refused the request (UndefinedTable)"),
}


def build_mcp(audit: AuditPort) -> DureMCPServer:
    # Test-only tools next to the real rules. memory_policy and memory_delete keep their real entry rules.
    rules = {
        **TOOL_RULES,
        **dict.fromkeys(("whoami", "echo_count", "stale", "crash", "expected_failure", "protocol_error", "store_failure"), READ),
    }
    mcp = DureMCPServer(audit, rules)

    @mcp.tool()
    async def whoami(ctx: Context) -> dict[str, str]:
        caller = tool_caller(ctx)
        return {"principal": caller.principal_id, "team": caller.team_id, "role": caller.role}

    @mcp.tool()
    async def echo_count(count: int, ctx: Context) -> dict[str, int]:
        return {"count": count}

    @mcp.tool()
    async def stale(ctx: Context) -> dict[str, str]:
        raise DureError("STALE_CHANGE_SET", "the proposal changed", new_change_set_id=42)

    @mcp.tool()
    async def crash(ctx: Context) -> dict[str, str]:
        _ = Strict.model_validate({"n": "not a number"})  # a bug in our code, not the caller's input
        return {}

    @mcp.tool()
    async def expected_failure(ctx: Context) -> dict[str, str]:
        raise ToolError("the tool chose to fail")

    @mcp.tool()
    async def protocol_error(ctx: Context) -> dict[str, str]:
        raise MCPError(-32042, "the tool raised a protocol error")

    @mcp.tool()
    async def memory_policy(ctx: Context) -> dict[str, str]:
        return {"policy": "ok"}

    @mcp.tool()
    async def memory_delete(action: str, ctx: Context) -> dict[str, str]:
        return {"ran": action}

    @mcp.tool()
    async def memory_decide(ctx: Context) -> dict[str, str]:
        return {"decided": "yes"}

    return mcp


@pytest.fixture
def client(world: World, audit: MemoryAudit) -> Iterator[TestClient]:
    # The MCP app checks the Host header against the loopback bind address (DNS rebinding protection).
    with TestClient(create_app(world.verifier, build_mcp(audit)), base_url="http://127.0.0.1:8000") as c:
        yield c


def call(client: TestClient, token: str, tool: str, arguments: Mapping[str, object]) -> JsonObject:
    response = post(client, rpc("tools/call", {"name": tool, "arguments": arguments}, 3), token)
    assert response.status_code == 200
    return json_object(response.json()["result"])


def envelope(result: JsonObject) -> JsonObject:
    assert result["isError"] is True
    return json_object(result["structuredContent"])


def test_initialize_answers_at_the_mcp_path_with_a_valid_token(client: TestClient, world: World) -> None:
    response = post(client, INITIALIZE, world.issue())
    assert response.status_code == 200
    assert response.history == []  # answered at /mcp itself, not through a redirect
    assert response.json()["result"]["serverInfo"]["name"] == "dure-mem"


def test_tools_call_runs_with_a_valid_token(client: TestClient, world: World) -> None:
    result = call(client, world.issue(), "whoami", {})
    assert result["structuredContent"] == {"principal": "alice", "team": "team-a", "role": "reviewer"}


def test_identity_comes_from_the_token_not_from_headers(client: TestClient, world: World) -> None:
    # clientInfo is sent only with initialize, and stateless HTTP does not tie it to a later tools/call, so the
    # headers are the input a caller could try here.
    response = post(
        client,
        rpc("tools/call", {"name": "whoami", "arguments": {}}, 2),
        world.issue(),
        **{"X-Dure-Team": "team-z", "X-Dure-Role": "admin"},
    )
    assert response.json()["result"]["structuredContent"] == {"principal": "alice", "team": "team-a", "role": "reviewer"}


@pytest.mark.parametrize("token", [None, "dure_forged"])
def test_mcp_route_rejects_missing_or_forged_tokens(client: TestClient, token: str | None) -> None:
    response = post(client, INITIALIZE, token)
    assert response.status_code == 401
    assert response.json() == {"error": "unauthorized"}


def test_revocation_applies_to_the_next_mcp_request(client: TestClient, world: World) -> None:
    token = world.issue()
    assert post(client, INITIALIZE, token).status_code == 200
    world.store.revoke(world.token_id_of(token), NOW)
    assert post(client, INITIALIZE, token).status_code == 401


def test_healthz_is_public_next_to_the_mcp_route(client: TestClient) -> None:
    assert client.get("/healthz").status_code == 200


def test_default_host_is_loopback() -> None:
    assert ServerSettings().host == "127.0.0.1"


def test_a_foreign_host_header_is_refused_on_loopback(client: TestClient, world: World) -> None:
    response = post(client, INITIALIZE, world.issue(), Host="evil.example")
    assert response.status_code == 421


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1"])
def test_each_allowed_loopback_host_keeps_the_host_check(world: World, audit: MemoryAudit, host: str) -> None:
    app = create_app(world.verifier, build_mcp(audit), ServerSettings(host=host))
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        assert post(client, INITIALIZE, world.issue(), Host="evil.example:8000").status_code == 421


# Each would make the SDK skip its Host check while looking like a loopback address, or like no setting at all.
@pytest.mark.parametrize("host", ["", " ", "LOCALHOST", "localhost.", "[::1]", "127.0.0.2", " 127.0.0.1", "0:0:0:0:0:0:0:1"])
def test_a_host_that_would_turn_the_host_check_off_unnoticed_is_refused(host: str) -> None:
    with pytest.raises(ValueError, match=r"ServerSettings\.host"):
        _ = ServerSettings(host=host)


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1", "0.0.0.0", "mem.example.com"])
def test_an_exact_loopback_or_a_non_loopback_host_is_accepted(host: str) -> None:
    assert ServerSettings(host=host).host == host


def test_the_host_setting_reaches_the_mcp_app(world: World, audit: MemoryAudit) -> None:
    # Off loopback the SDK does no Host check, so the same foreign Host header gets through.
    app = create_app(world.verifier, build_mcp(audit), ServerSettings(host="0.0.0.0"))
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        assert post(client, INITIALIZE, world.issue(), Host="evil.example").status_code == 200


@pytest.mark.parametrize("field", ["user_id", "role", "team_id", "org_id"])
def test_identity_fields_are_invalid_arguments_and_not_audited(
    client: TestClient, world: World, audit: MemoryAudit, field: str
) -> None:
    result = call(client, world.issue(), "whoami", {field: "admin"})
    assert envelope(result) == {
        "error_code": "INVALID_ARGUMENT",
        "message": f"unknown argument {field}",
        "retryable": False,
        "details": {"new_change_set_id": None, "retry_after_s": None, "field": field},
    }
    assert audit.rows == []


def test_unknown_arguments_are_checked_before_scope(client: TestClient, world: World, audit: MemoryAudit) -> None:
    token = world.issue(scopes=frozenset({"memory:read"}))  # no memory:policy
    body = envelope(call(client, token, "memory_policy", {"role": "admin"}))
    assert body["error_code"] == "INVALID_ARGUMENT"
    assert audit.rows == []


def test_a_schema_violation_names_the_field(client: TestClient, world: World, audit: MemoryAudit) -> None:
    body = envelope(call(client, world.issue(), "echo_count", {"count": "many"}))
    assert (body["error_code"], json_object(body["details"])["field"]) == ("INVALID_ARGUMENT", "count")
    assert audit.rows == []


def test_missing_scope_is_insufficient_scope_and_audited(
    client: TestClient, world: World, audit: MemoryAudit
) -> None:
    token = world.issue(scopes=frozenset({"memory:read"}))
    body = envelope(call(client, token, "memory_policy", {}))
    assert body["error_code"] == "INSUFFICIENT_SCOPE"
    assert audit.rows == [
        AuditRow(
            org_id="org-1",
            actor_principal_id="alice",
            actor_role="reviewer",
            tool="memory_policy",
            target_kind="query",
            target_id="-",
            result="rejected_scope",
            error_code="INSUFFICIENT_SCOPE",
        )
    ]


def test_an_admin_scope_on_a_non_admin_token_is_capped_away_before_the_role_check(
    client: TestClient, world: World, audit: MemoryAudit
) -> None:
    token = world.issue(scopes=frozenset({"memory:read", "memory:policy"}))  # alice is a reviewer
    body = envelope(call(client, token, "memory_policy", {}))
    assert body["error_code"] == "INSUFFICIENT_SCOPE"
    assert [r.result for r in audit.rows] == ["rejected_scope"]


@pytest.mark.parametrize(
    ("kind", "code"),
    [("pool-timeout", "STORE_UNAVAILABLE"), ("lock-timeout", "LOCK_TIMEOUT"), ("lost-write", None), ("plain", None)],
)
def test_a_store_failure_in_a_tool_gets_a_retryable_code_only_when_it_may_be_sent_again(
    world: World, audit: MemoryAudit, kind: str, code: str | None
) -> None:
    mcp = build_mcp(audit)

    @mcp.tool()
    async def store_failure(kind: str, ctx: Context) -> dict[str, str]:
        raise STORE_FAILURES[kind]

    with TestClient(create_app(world.verifier, mcp), base_url="http://127.0.0.1:8000") as client:
        result = call(client, world.issue(), "store_failure", {"kind": kind})
    assert result["isError"] is True
    if code is None:
        assert json_object(json_list(result["content"])[0])["text"] == "Error executing tool store_failure"
    else:
        assert (envelope(result)["error_code"], envelope(result)["retryable"]) == (code, True)


ADMIN_ONLY = EntryRule(frozenset({"memory:policy"}), admin_only=True)


@pytest.mark.parametrize(
    ("role", "scopes", "refusal"),
    [
        ("reviewer", frozenset({"memory:read"}), EntryRefusal("rejected_scope", "INSUFFICIENT_SCOPE", "the token does not carry the scope this tool needs")),
        ("reviewer", frozenset({"memory:policy"}), EntryRefusal("rejected_role", "PERMISSION_DENIED", "this tool needs the admin role")),
        ("admin", frozenset({"memory:read"}), EntryRefusal("rejected_scope", "INSUFFICIENT_SCOPE", "the token does not carry the scope this tool needs")),
        ("admin", frozenset({"memory:policy"}), None),
    ],
    ids=["no-scope", "scope-without-role", "role-without-scope", "both"],
)
def test_an_entry_rule_decides_its_own_refusal(
    role: Role, scopes: frozenset[Scope], refusal: EntryRefusal | None
) -> None:
    caller = CallerPrincipal("org-1", "alice", "team-a", role, "human", scopes)
    assert ADMIN_ONLY.refusal(caller) == refusal


def context_for(caller: CallerPrincipal) -> Context:
    """A tool context whose HTTP request carries caller, as the bearer middleware would leave it."""
    request = Request({"type": "http", "state": {"caller": caller}})
    return cast(Context, cast(object, SimpleNamespace(request_context=SimpleNamespace(request=request))))


def test_admin_tool_with_scope_but_without_role_is_permission_denied(audit: MemoryAudit) -> None:
    """The verifier caps scopes to the role, so no token yields this caller; the role check stays as the second
    line for a caller built any other way."""
    reviewer = CallerPrincipal("org-1", "alice", "team-a", "reviewer", "human", frozenset({"memory:policy"}))
    no_arguments: dict[str, object] = {}
    result = anyio.run(build_mcp(audit).call_tool, "memory_policy", no_arguments, context_for(reviewer))
    assert isinstance(result, CallToolResult)
    assert result.structured_content is not None
    assert result.structured_content["error_code"] == "PERMISSION_DENIED"
    assert [r.result for r in audit.rows] == ["rejected_role"]


# The scope and role each tool needs, written here on their own so that a change to the code's table fails.
EXPECTED_RULES: dict[str, tuple[frozenset[Scope], bool]] = {
    "memory_record": (WRITE_SCOPES, False),
    "propose": (WRITE_SCOPES, False),
    "memory_recall": (frozenset({"memory:read"}), False),
    "memory_check_current": (frozenset({"memory:read"}), False),
    "memory_pending": (frozenset({"memory:read"}), False),
    "report_feedback": (frozenset({"memory:read"}), False),
    "memory_decide": (frozenset({"memory:decide"}), False),
    "memory_retract": (frozenset({"memory:retract"}), False),
    "memory_delete": (frozenset({"memory:delete"}), True),
    "memory_policy": (frozenset({"memory:policy"}), True),
    "memory_admin": (frozenset({"memory:admin"}), True),
}


@pytest.mark.parametrize(("tool", "expected"), EXPECTED_RULES.items())
def test_each_tool_has_its_scope_and_role(tool: str, expected: tuple[frozenset[Scope], bool]) -> None:
    any_of, admin_only = expected
    assert TOOL_RULES[tool] == EntryRule(any_of, admin_only)


def test_the_scope_table_covers_exactly_the_listed_tools() -> None:
    assert set(TOOL_RULES) == set(EXPECTED_RULES)


def test_request_delete_needs_only_a_write_scope() -> None:
    assert dict(ACTION_RULES) == {("memory_delete", "request_delete"): EntryRule(WRITE_SCOPES)}


def test_every_scope_in_the_tables_is_a_known_scope() -> None:
    rules = [*TOOL_RULES.values(), *ACTION_RULES.values()]
    assert set().union(*(r.any_of for r in rules)) <= ALL_SCOPES


@pytest.mark.parametrize("arguments", [{}, {"action": "delete"}, {"action": "DELETE"}, {"action": " request_delete"}, {"action": ["request_delete"]}])
def test_memory_delete_needs_the_delete_scope_unless_the_action_is_exactly_request_delete(
    client: TestClient, world: World, audit: MemoryAudit, arguments: dict[str, object]
) -> None:
    token = world.issue(scopes=frozenset({"memory:write:personal"}))
    body = envelope(call(client, token, "memory_delete", arguments))
    assert body["error_code"] == "INSUFFICIENT_SCOPE"
    assert [r.result for r in audit.rows] == ["rejected_scope"]


def test_a_demoted_reviewer_token_cannot_decide_on_the_next_request(
    client: TestClient, world: World, audit: MemoryAudit
) -> None:
    token = world.issue(kind="human", scopes=frozenset({"memory:read", "memory:decide"}))
    assert call(client, token, "memory_decide", {})["structuredContent"] == {"decided": "yes"}
    world.store.add_principal("org-1", PrincipalRecord("alice", "team-a", "member"))
    assert envelope(call(client, token, "memory_decide", {}))["error_code"] == "INSUFFICIENT_SCOPE"
    assert [r.result for r in audit.rows] == ["rejected_scope"]


def test_memory_delete_request_delete_runs_with_a_write_scope(client: TestClient, world: World) -> None:
    token = world.issue(scopes=frozenset({"memory:write:personal"}))
    result = call(client, token, "memory_delete", {"action": "request_delete"})
    assert result["structuredContent"] == {"ran": "request_delete"}


def test_a_dure_error_from_a_tool_uses_the_envelope(client: TestClient, world: World) -> None:
    body = envelope(call(client, world.issue(), "stale", {}))
    assert body == {
        "error_code": "STALE_CHANGE_SET",
        "message": "the proposal changed",
        "retryable": True,
        "details": {"new_change_set_id": 42, "retry_after_s": None, "field": None},
    }


def test_a_validation_error_inside_a_tool_is_a_server_error_not_invalid_argument(
    client: TestClient, world: World
) -> None:
    result = call(client, world.issue(), "crash", {})
    assert result["isError"] is True
    assert result.get("structuredContent") is None
    assert json_object(json_list(result["content"])[0])["text"] == "Error executing tool crash"


def test_a_tool_error_from_a_tool_passes_through_without_the_envelope(client: TestClient, world: World) -> None:
    result = call(client, world.issue(), "expected_failure", {})
    assert result["isError"] is True
    assert result.get("structuredContent") is None
    assert json_object(json_list(result["content"])[0])["text"] == "Error executing tool expected_failure: the tool chose to fail"


def test_an_unknown_tool_gets_the_sdk_answer(client: TestClient, world: World) -> None:
    result = call(client, world.issue(), "nope", {})
    assert result["isError"] is True
    assert result.get("structuredContent") is None
    assert json_object(json_list(result["content"])[0])["text"] == "Unknown tool: nope"


def test_a_protocol_error_from_a_tool_reaches_the_client_as_a_protocol_error(client: TestClient, world: World) -> None:
    response = post(client, rpc("tools/call", {"name": "protocol_error", "arguments": {}}, 3), world.issue())
    assert response.json()["error"] == {"code": -32042, "message": "the tool raised a protocol error"}


def test_tool_caller_refuses_a_request_that_is_not_an_http_request() -> None:
    caller = CallerPrincipal("org-1", "alice", "team-a", "admin", "human", frozenset({"memory:read"}))
    # Not a Starlette Request, though it carries a caller where the middleware would put one.
    ctx = SimpleNamespace(request_context=SimpleNamespace(request=SimpleNamespace(state=SimpleNamespace(caller=caller))))
    with pytest.raises(TypeError, match="outside an HTTP request"):
        _ = tool_caller(cast(Context, cast(object, ctx)))


def test_an_mcp_app_with_middleware_of_its_own_is_refused(
    world: World, audit: MemoryAudit, monkeypatch: pytest.MonkeyPatch
) -> None:
    mcp = build_mcp(audit)
    build_app = mcp.streamable_http_app

    # Passes the keyword arguments through to the real streamable_http_app unchanged.
    def with_middleware(**kwargs: Any) -> Starlette:  # pyright: ignore[reportExplicitAny]
        app = build_app(**kwargs)
        app.user_middleware.append(Middleware(GZipMiddleware))
        return app

    monkeypatch.setattr(mcp, "streamable_http_app", with_middleware)
    with pytest.raises(RuntimeError, match="middleware of its own"):
        _ = create_app(world.verifier, mcp)


class SlowAudit(MemoryAudit):
    """Waits in its write until released, like a database write that hangs."""

    def __init__(self) -> None:
        super().__init__()
        self.blocker: Blocker = Blocker()

    @override
    async def __call__(self, caller: CallerPrincipal, tool: str, refusal: EntryRefusal) -> None:
        await self.blocker.hold()
        await super().__call__(caller, tool, refusal)


@pytest.mark.anyio
async def test_a_slow_audit_write_does_not_hold_up_other_requests(world: World) -> None:
    audit = SlowAudit()
    token = world.issue(scopes=frozenset({"memory:read"}))
    refused: list[JsonObject] = []
    # One loop, as in a server: the audit write waits on the loop without blocking it.
    async with serving(create_app(world.verifier, build_mcp(audit))) as client, anyio.create_task_group() as tg:

        async def call_refused() -> None:
            body = rpc("tools/call", {"name": "memory_policy", "arguments": {}}, 3)
            response = await apost(client, body, token)
            assert response.status_code == 200
            refused.append(json_object(response.json()["result"]))

        tg.start_soon(call_refused)
        await audit.blocker.entered()
        await assert_healthz_answers(client)
        await anyio.wait_all_tasks_blocked()
        assert refused == []  # the call is still held in the audit write
        audit.blocker.release()
    assert [envelope(result)["error_code"] for result in refused] == ["INSUFFICIENT_SCOPE"]
    assert [row.result for row in audit.rows] == ["rejected_scope"]


def test_the_tool_table_matches_the_audit_log_tool_check(fresh_db: DbUnderTest) -> None:
    # Read from a migrated database, not from 001: a later migration replaces the constraint.
    with psycopg.connect(fresh_db.migrator_url) as conn:
        [(definition,)] = conn.execute(
            "SELECT pg_get_constraintdef(oid) FROM pg_constraint"
            " WHERE conrelid = 'decision_audit_log'::regclass AND conname = 'decision_audit_log_tool_check'"
        ).fetchall()
    assert set(TOOL_RULES) == set(re.findall(r"'([^']+)'", str(definition)))


def test_every_entry_rejection_is_an_audit_log_result() -> None:
    assert set(get_args(EntryRejection)) <= sql_check_values("decision_audit_log", "result")


async def failing_audit(caller: CallerPrincipal, tool: str, refusal: EntryRefusal) -> None:
    raise RuntimeError('connection to server at "db.internal" (10.0.0.7) failed')


def test_a_failing_audit_store_keeps_its_text_on_the_server(world: World) -> None:
    with TestClient(create_app(world.verifier, build_mcp(failing_audit)), base_url="http://127.0.0.1:8000") as c:
        result = call(c, world.issue(scopes=frozenset({"memory:read"})), "memory_policy", {})
    assert result["isError"] is True
    assert json_object(json_list(result["content"])[0])["text"] == "Error executing tool memory_policy"


@pytest.mark.parametrize(
    ("failure", "code"),
    [
        (StoreUnavailableError("no database connection became free in time", retryable=True), "STORE_UNAVAILABLE"),
        (LockTimeoutError("a lock wait passed lock_timeout; the transaction cannot commit"), "LOCK_TIMEOUT"),
        (StoreUnavailableError("the ledger row did not finish within 20.0 s", retryable=False), None),
    ],
    ids=["pool-timeout", "lock-timeout", "not-retryable"],
)
def test_a_refused_call_whose_audit_row_fails_gets_the_store_failure_answer(
    world: World, failure: StoreError, code: str | None
) -> None:
    """The same answer a tool's own store failure gets: retryable only when the failure says so. The tool never
    runs either way."""

    async def failing(caller: CallerPrincipal, tool: str, refusal: EntryRefusal) -> None:
        raise failure

    with TestClient(create_app(world.verifier, build_mcp(failing)), base_url="http://127.0.0.1:8000") as c:
        result = call(c, world.issue(scopes=frozenset({"memory:read"})), "memory_policy", {})
    assert result["isError"] is True
    if code is None:
        assert json_object(json_list(result["content"])[0])["text"] == "Error executing tool memory_policy"
    else:
        assert (envelope(result)["error_code"], envelope(result)["retryable"]) == (code, True)


def test_a_known_tool_called_without_a_request_context_does_not_run(audit: MemoryAudit) -> None:
    mcp = build_mcp(audit)
    with pytest.raises(UnexpectedToolError):
        no_arguments: dict[str, object] = {}
        _ = anyio.run(mcp.call_tool, "memory_policy", no_arguments, None)  # its body never reads the caller


def test_a_tool_without_an_entry_rule_cannot_be_registered(audit: MemoryAudit) -> None:
    mcp = DureMCPServer(audit)
    with pytest.raises(RuntimeError, match="no entry rule"):

        @mcp.tool()
        async def unruled() -> dict[str, str]:
            return {}


def test_a_sync_tool_cannot_be_registered(audit: MemoryAudit) -> None:
    """The SDK would run a sync tool in a worker thread; on the event loop every tool awaits instead."""
    mcp = DureMCPServer(audit, {**TOOL_RULES, "blocking": READ})
    with pytest.raises(RuntimeError, match="blocking is not async"):

        @mcp.tool()
        def blocking() -> dict[str, str]:
            return {}

    assert [t.name for t in anyio.run(mcp.list_tools)] == []


def sync_team(ctx: Context) -> str:
    return "team-a"


async def async_team(ctx: Context) -> str:
    return "team-a"


def test_a_tool_with_a_sync_resolver_cannot_be_registered(audit: MemoryAudit) -> None:
    """The SDK would run the resolver in a worker thread before the tool."""
    mcp = DureMCPServer(audit, {**TOOL_RULES, "resolved": READ})
    with pytest.raises(RuntimeError, match=r"resolved has sync resolvers \['sync_team'\]"):

        @mcp.tool()
        async def resolved(team: Annotated[str, Resolve(sync_team)]) -> dict[str, str]:
            return {"team": team}

    assert [t.name for t in anyio.run(mcp.list_tools)] == []


def test_a_tool_with_an_async_resolver_can_be_registered(audit: MemoryAudit) -> None:
    mcp = DureMCPServer(audit, {**TOOL_RULES, "resolved": READ})

    @mcp.tool()
    async def resolved(team: Annotated[str, Resolve(async_team)]) -> dict[str, str]:
        return {"team": team}

    assert [t.name for t in anyio.run(mcp.list_tools)] == ["resolved"]


def test_no_resource_can_be_registered(audit: MemoryAudit) -> None:
    """The SDK would run a sync resource in a worker thread, and the engine serves none."""
    mcp = DureMCPServer(audit)
    with pytest.raises(RuntimeError, match="tools only"):

        @mcp.resource("memory://status")
        async def status() -> str:
            return "ok"

    with pytest.raises(RuntimeError, match="tools only"):

        @mcp.resource("memory://item/{item_id}")
        async def item(item_id: str) -> str:
            return item_id

    with pytest.raises(RuntimeError, match="tools only"):
        mcp.add_resource(FunctionResource.from_function(lambda: "ok", uri="memory://direct", name="direct"))


def test_no_prompt_can_be_registered(audit: MemoryAudit) -> None:
    mcp = DureMCPServer(audit)
    with pytest.raises(RuntimeError, match="tools only"):

        @mcp.prompt()
        async def ask() -> str:
            return "?"

    with pytest.raises(RuntimeError, match="tools only"):
        mcp.add_prompt(Prompt.from_function(lambda: "?", name="direct"))



# Whether a caller may send the same call again, per code, written here on its own.
EXPECTED_RETRYABLE: dict[ErrorCode, bool] = {
    "INVALID_ARGUMENT": False,
    "INSUFFICIENT_SCOPE": False,
    "PERMISSION_DENIED": False,
    "NOT_FOUND_OR_HIDDEN": False,
    "CHANGE_SET_NOT_PENDING": False,
    "SELF_APPROVAL_FORBIDDEN": False,
    "JUDGE_INCONSISTENT": False,
    "DIFF_HASH_MISMATCH": False,
    "STALE_CHANGE_SET": True,
    "QUOTE_NOT_RESTORED": False,
    "CONFIRMATION_MISMATCH": False,
    "POLICY_SCOPE_INVALID": False,
    "POLICY_THRESHOLD_REQUIRED": False,
    "SUPPRESSED_CONTENT": False,
    "RATE_LIMIT_EXCEEDED": True,
    "DELETE_RESIDUAL_FOUND": True,
    "DELETE_FAILED": True,
    "LOCK_TIMEOUT": True,
    "STORE_UNAVAILABLE": True,
    "NOT_ENOUGH_TIME": True,
}


@pytest.mark.parametrize(("code", "retryable"), EXPECTED_RETRYABLE.items())
def test_each_error_code_says_whether_it_is_retryable(code: ErrorCode, retryable: bool) -> None:
    assert DureError(code, "m").envelope()["retryable"] is retryable


def test_the_retryable_table_covers_every_error_code() -> None:
    assert set(get_args(ErrorCode)) == set(EXPECTED_RETRYABLE) | {"EMBEDDING_UNAVAILABLE"}


def test_a_code_is_retryable_by_its_cause_or_by_the_fixed_table_never_both() -> None:
    assert RETRYABLE.isdisjoint(RETRYABLE_BY_CAUSE)
    assert {"EMBEDDING_UNAVAILABLE"} == RETRYABLE_BY_CAUSE


@pytest.mark.parametrize("retryable", [True, False])
def test_embedding_unavailable_says_what_its_cause_allows(retryable: bool) -> None:
    error = DureError("EMBEDDING_UNAVAILABLE", "m", retryable=retryable)
    assert error.envelope()["retryable"] is retryable


def test_embedding_unavailable_needs_to_be_told_whether_it_is_retryable() -> None:
    with pytest.raises(ValueError, match="EMBEDDING_UNAVAILABLE"):
        _ = DureError("EMBEDDING_UNAVAILABLE", "m")


def test_a_code_with_a_fixed_answer_refuses_a_retryable_flag() -> None:
    with pytest.raises(ValueError, match="NOT_ENOUGH_TIME"):
        _ = DureError("NOT_ENOUGH_TIME", "m", retryable=False)


