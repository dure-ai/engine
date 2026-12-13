"""E02a: the MCP Streamable HTTP app mounted in FastAPI, behind the same bearer check as REST routes."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient
from mcp.server.mcpserver import Context

from dure_mem.adapters.mcp.server import MCP_PATH, create_app, create_mcp, tool_caller
from dure_mem.config import ServerSettings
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
def client(world: World):
    mcp = create_mcp()

    # Test-only tool until the first memory tool exists.
    @mcp.tool()
    def whoami(ctx: Context) -> dict[str, str]:  # pyright: ignore[reportUnusedFunction]
        caller = tool_caller(ctx)
        return {"principal": caller.principal_id, "team": caller.team_id, "role": caller.role}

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
