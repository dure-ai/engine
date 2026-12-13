"""E02a: the MCP Streamable HTTP app mounted in FastAPI, behind the same bearer check as REST routes."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient
from mcp.server.mcpserver import Context

from dure_mem.adapters.mcp.entry import READ, tool_caller
from dure_mem.adapters.mcp.errors import DureToolError
from dure_mem.adapters.mcp.server import MCP_PATH, create_app, create_mcp
from dure_mem.config import ServerSettings
from dure_mem.infra.memory.audit import AuditRow, MemoryAudit
from tests.test_token_auth import NOW, World

HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}


def rpc(method: str, params: dict[str, Any], id_: int = 1) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": id_, "method": method, "params": params}


INITIALIZE = rpc(
    "initialize",
    {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "admin-impersonator", "version": "1"}},
)


@pytest.fixture
def world() -> World:
    return World()


@pytest.fixture
def audit() -> MemoryAudit:
    return MemoryAudit()


@pytest.fixture
def client(world: World, audit: MemoryAudit):
    mcp = create_mcp(audit)

    # Test-only tools until the first memory tools exist. memory_policy keeps its real entry rule.
    @mcp.tool()
    def whoami(ctx: Context) -> dict[str, str]:  # pyright: ignore[reportUnusedFunction]
        caller = tool_caller(ctx)
        return {"principal": caller.principal_id, "team": caller.team_id, "role": caller.role}

    @mcp.tool()
    def echo_count(count: int, ctx: Context) -> dict[str, int]:  # pyright: ignore[reportUnusedFunction]
        return {"count": count}

    @mcp.tool()
    def stale(ctx: Context) -> dict[str, str]:  # pyright: ignore[reportUnusedFunction]
        raise DureToolError("STALE_CHANGE_SET", "the proposal changed", new_change_set_id=42)

    @mcp.tool()
    def memory_policy(ctx: Context) -> dict[str, str]:  # pyright: ignore[reportUnusedFunction]
        return {"policy": "ok"}

    @mcp.tool()
    def unruled(ctx: Context) -> dict[str, str]:  # pyright: ignore[reportUnusedFunction]
        return {"ran": "yes"}

    for name in ("whoami", "echo_count", "stale"):
        mcp.add_entry_rule(name, READ)

    # The MCP app checks the Host header against the loopback bind address (DNS rebinding protection).
    with TestClient(create_app(world.verifier, mcp), base_url="http://127.0.0.1:8000") as c:
        yield c


def post(client: TestClient, body: dict[str, Any], token: str | None, **extra: str):
    headers = dict(HEADERS, **extra)
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    return client.post(MCP_PATH, json=body, headers=headers)


def test_initialize_and_tools_call_return_200_with_a_valid_token(client: TestClient, world: World) -> None:
    token = world.issue()
    init = post(client, INITIALIZE, token)
    assert init.status_code == 200
    assert init.history == []  # answered at /mcp itself, not through a redirect
    assert init.json()["result"]["serverInfo"]["name"] == "dure-mem"

    call = post(client, rpc("tools/call", {"name": "whoami", "arguments": {}}, 2), token)
    assert call.status_code == 200
    result = call.json()["result"]
    assert result["structuredContent"] == {"principal": "alice", "team": "team-a", "role": "reviewer"}


def test_identity_comes_from_the_token_not_from_headers_or_client_info(client: TestClient, world: World) -> None:
    token = world.issue()
    call = post(
        client,
        rpc("tools/call", {"name": "whoami", "arguments": {}}, 2),
        token,
        **{"X-Dure-Team": "team-z", "X-Dure-Role": "admin"},
    )
    assert call.json()["result"]["structuredContent"]["role"] == "reviewer"


@pytest.mark.parametrize("token", [None, "dure_forged"])
def test_mcp_route_rejects_missing_or_forged_tokens(client: TestClient, token: str | None) -> None:
    response = post(client, INITIALIZE, token)
    assert response.status_code == 401
    assert response.json() == {"error": "unauthorized"}


def test_revocation_applies_to_the_next_mcp_request(client: TestClient, world: World) -> None:
    token = world.issue(token_id="tok-1")
    assert post(client, INITIALIZE, token).status_code == 200
    world.store.revoke("tok-1", NOW)
    assert post(client, INITIALIZE, token).status_code == 401


def test_healthz_is_public_next_to_the_mcp_mount(client: TestClient) -> None:
    assert client.get("/healthz").status_code == 200


def test_default_bind_address_is_loopback() -> None:
    assert ServerSettings().host == "127.0.0.1"


def test_a_foreign_host_header_is_refused(client: TestClient, world: World) -> None:
    response = post(client, INITIALIZE, world.issue(), Host="evil.example")
    assert response.status_code == 421


def call(client: TestClient, token: str, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
    response = post(client, rpc("tools/call", {"name": tool, "arguments": arguments}, 3), token)
    assert response.status_code == 200
    return response.json()["result"]


def envelope(result: dict[str, Any]) -> dict[str, Any]:
    assert result["isError"] is True
    return result["structuredContent"]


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


def test_a_schema_violation_names_the_field(client: TestClient, world: World, audit: MemoryAudit) -> None:
    body = envelope(call(client, world.issue(), "echo_count", {"count": "many"}))
    assert (body["error_code"], body["details"]["field"]) == ("INVALID_ARGUMENT", "count")
    assert audit.rows == []


def test_missing_scope_is_insufficient_scope_and_audited(
    client: TestClient, world: World, audit: MemoryAudit
) -> None:
    token = world.issue(scopes=frozenset({"memory:read"}))
    body = envelope(call(client, token, "memory_policy", {}))
    assert body["error_code"] == "INSUFFICIENT_SCOPE"
    assert audit.rows == [
        AuditRow("org-1", "alice", "reviewer", "memory_policy", "query", "-", "rejected_scope", "INSUFFICIENT_SCOPE")
    ]


def test_admin_tool_with_scope_but_without_role_is_permission_denied(
    client: TestClient, world: World, audit: MemoryAudit
) -> None:
    token = world.issue(scopes=frozenset({"memory:policy"}))  # alice is a reviewer
    body = envelope(call(client, token, "memory_policy", {}))
    assert body["error_code"] == "PERMISSION_DENIED"
    assert [r.result for r in audit.rows] == ["rejected_role"]


def test_tool_errors_use_the_envelope(client: TestClient, world: World) -> None:
    body = envelope(call(client, world.issue(), "stale", {}))
    assert body["error_code"] == "STALE_CHANGE_SET"
    assert body["retryable"] is True
    assert body["details"]["new_change_set_id"] == 42


def test_a_tool_without_an_entry_rule_does_not_run(client: TestClient, world: World) -> None:
    result = call(client, world.issue(scopes=frozenset({"memory:read", "memory:admin"})), "unruled", {})
    assert result["isError"] is True
    assert "yes" not in str(result)
