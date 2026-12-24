"""Requests to the MCP route as a client sends them, shared by the MCP HTTP tests."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.testclient import TestClient
from httpx2 import ASGITransport, AsyncClient, Response

from dure_mem.adapters.mcp.server import MCP_PATH
from tests.untyped import JsonObject, json_object

HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}


def rpc(method: str, params: dict[str, object], id_: int = 1) -> dict[str, object]:
    return {"jsonrpc": "2.0", "id": id_, "method": method, "params": params}


INITIALIZE = rpc(
    "initialize",
    {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "admin-impersonator", "version": "1"}},
)


def post(client: TestClient, body: dict[str, object], token: str | None, **extra: str) -> Response:
    headers = dict(HEADERS, **extra)
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    return client.post(MCP_PATH, json=body, headers=headers)


@asynccontextmanager
async def serving(app: FastAPI, base_url: str | None = None) -> AsyncGenerator[AsyncClient]:
    """A client for app in the test's own event loop, with the app's lifespan running. An app on the async store
    needs it: the store's pool belongs to the loop it was opened in, and TestClient runs the app in another."""
    transport = ASGITransport(app=app)
    base = BASE_URL if base_url is None else base_url
    async with app.router.lifespan_context(app), AsyncClient(transport=transport, base_url=base) as client:
        yield client


BASE_URL = "http://127.0.0.1:8000"


async def apost(client: AsyncClient, body: dict[str, object], token: str | None, **extra: str) -> Response:
    """post, for a client from serving."""
    headers = dict(HEADERS, **extra)
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    return await client.post(MCP_PATH, json=body, headers=headers)


async def call_tool(tool: str, client: AsyncClient, token: str, arguments: dict[str, object]) -> JsonObject:
    """The result of one tools/call of tool. A test binds its tool once: call = partial(call_tool, "memory_record")."""
    response = await apost(client, rpc("tools/call", {"name": tool, "arguments": arguments}, 3), token)
    assert response.status_code == 200
    return json_object(response.json()["result"])


def answer(result: JsonObject) -> JsonObject:
    """The structured answer of a tool call that succeeded."""
    assert result.get("isError") is not True, result
    return json_object(result["structuredContent"])


def tool_error(result: JsonObject) -> JsonObject:
    """The error envelope of a tool call that failed."""
    assert result["isError"] is True
    return json_object(result["structuredContent"])
