"""The memory_recall tool over MCP Streamable HTTP: its schema, its answer and its errors, on the database."""

from collections.abc import AsyncIterator

import psycopg
import pytest
from httpx2 import AsyncClient

from dure_mem.adapters.mcp.entry import DureMCPServer
from dure_mem.adapters.mcp.recall_tool import add_recall_tool
from dure_mem.adapters.mcp.server import create_app
from dure_mem.app.recall_service import RecallService
from dure_mem.domain.models import ScopeRef
from dure_mem.infra.hash_embedder import HashEmbedder
from dure_mem.infra.postgres.uow import PgStore
from dure_mem.ports.llm import Condition
from tests.auth_world import MemoryAudit, World
from tests.db import DbUnderTest
from tests.mcp_http_client import apost, rpc, serving
from tests.recall_db import add_passage, confirm, confirmed, publish, start_org
from tests.store_db import open_store
from tests.untyped import JsonObject, json_list, json_object

pytestmark = pytest.mark.anyio

ORG = "org-1"  # the World's org; alice is a reviewer on team-a
TEAM_A = ScopeRef(ORG, "team", "team-a")
ALICE = ScopeRef(ORG, "personal", "alice")
WHOLE_ORG = ScopeRef(ORG, "org", "*")
HIDDEN = (
    ScopeRef(ORG, "team", "team-b"),
    ScopeRef(ORG, "personal", "zed"),
    ScopeRef("org-2", "team", "team-a"),
    ScopeRef("org-2", "org", "*"),
)
ITEM_KEYS = {
    "knowledge_id",
    "revision_id",
    "claim_text",
    "quote_text",
    "scope",
    "conditions",
    "source_record_ids",
    "external_source_ids",
    "decision_mode",
    "canon_ahead",
}


@pytest.fixture
def visible(fresh_db: DbUnderTest) -> dict[str, int]:
    """A matching passage in each of alice's scopes and in four scopes she may not see."""
    with psycopg.connect(fresh_db.migrator_url) as conn:
        for org in (ORG, "org-2"):
            _ = start_org(conn, org)
        for scope in HIDDEN:
            _ = confirmed(conn, scope, "deploy freeze friday")
        release = confirm(conn, TEAM_A, mode="auto")
        team = add_passage(
            conn,
            TEAM_A,
            "deploy freeze friday",
            release=release,
            conditions=(Condition("env", "prod", "in prod"),),
            records=[11],
            external=["doc-1"],
        )
        publish(conn, ORG, release)
        return {
            "team": team,
            "personal": confirmed(conn, ALICE, "deploy freeze on friday"),
            "org": confirmed(conn, WHOLE_ORG, "deploy window"),
        }


@pytest.fixture
def audit() -> MemoryAudit:
    return MemoryAudit()


@pytest.fixture
async def pg_store(fresh_db: DbUnderTest) -> AsyncIterator[PgStore]:
    async with open_store(fresh_db.app_url) as (store, _):
        yield store


@pytest.fixture
async def client(world: World, audit: MemoryAudit, pg_store: PgStore) -> AsyncIterator[AsyncClient]:
    mcp = DureMCPServer(audit)
    add_recall_tool(mcp, RecallService(pg_store, HashEmbedder()))
    async with serving(create_app(world.verifier, mcp)) as c:
        yield c


async def call(client: AsyncClient, token: str, arguments: dict[str, object]) -> JsonObject:
    response = await apost(client, rpc("tools/call", {"name": "memory_recall", "arguments": arguments}, 3), token)
    assert response.status_code == 200
    return json_object(response.json()["result"])


def answer(result: JsonObject) -> JsonObject:
    assert result.get("isError") is not True, result
    return json_object(result["structuredContent"])


def error(result: JsonObject) -> JsonObject:
    assert result["isError"] is True
    return json_object(result["structuredContent"])


async def test_the_tool_takes_query_scope_and_k(client: AsyncClient, world: World) -> None:
    response = await apost(client, rpc("tools/list", {}, 2), world.issue())
    tool = next(t for t in json_list(response.json()["result"]["tools"]) if json_object(t)["name"] == "memory_recall")
    schema = json_object(json_object(tool)["inputSchema"])

    assert (set(json_object(schema["properties"])), schema["required"]) == ({"query", "scope", "k"}, ["query"])


async def test_a_member_gets_only_their_visible_scopes_with_every_field(
    client: AsyncClient, world: World, visible: dict[str, int]
) -> None:
    result = answer(await call(client, world.issue(), {"query": "deploy freeze friday", "k": 50}))
    items = [json_object(item) for item in json_list(result["items"])]

    assert sorted(int(str(item["revision_id"])) for item in items) == sorted(visible.values())
    assert {key for item in items for key in item} == ITEM_KEYS
    team = next(item for item in items if item["revision_id"] == visible["team"])
    assert {k: team[k] for k in ITEM_KEYS - {"knowledge_id", "revision_id"}} == {
        "claim_text": "deploy freeze friday",
        "quote_text": "deploy freeze friday",
        "scope": "team",
        "conditions": [{"key": "env", "value": "prod", "quote_text": "in prod"}],
        "source_record_ids": [11],
        "external_source_ids": ["doc-1"],
        "decision_mode": "auto",
        "canon_ahead": None,
    }
    assert (result["abstained"], type(result["release_id"])) == (False, int)


async def test_k_defaults_to_six(client: AsyncClient, world: World, fresh_db: DbUnderTest) -> None:
    with psycopg.connect(fresh_db.migrator_url) as conn:
        _ = start_org(conn, ORG)
        for n in range(8):
            _ = confirmed(conn, TEAM_A, f"deploy note {n}")
    result = answer(await call(client, world.issue(), {"query": "deploy"}))

    assert len(json_list(result["items"])) == 6


async def test_nothing_to_find_abstains(client: AsyncClient, world: World, fresh_db: DbUnderTest) -> None:
    with psycopg.connect(fresh_db.migrator_url) as conn:
        _ = start_org(conn, ORG)
    result = answer(await call(client, world.issue(), {"query": "deploy"}))

    assert (result["abstained"], result["items"]) == (True, [])


@pytest.mark.parametrize(
    ("arguments", "field"),
    [
        ({"query": ""}, "query"),
        ({"query": "   "}, "query"),
        ({"query": "x" * 2001}, "query"),
        ({"query": "deploy", "k": 0}, "k"),
        ({"query": "deploy", "k": 51}, "k"),
        ({"query": "deploy", "k": "6"}, "k"),
        ({"query": "deploy", "k": True}, "k"),
        ({"query": "deploy", "scope": "all"}, "scope"),
        ({"query": "deploy", "release_id": 1}, "release_id"),
        ({"query": "deploy", "owner_id": "zed"}, "owner_id"),
    ],
    ids=["empty", "blank", "too-long", "k-0", "k-51", "k-string", "k-bool", "scope", "release-id", "owner-id"],
)
async def test_invalid_arguments_are_refused(
    client: AsyncClient, world: World, visible: dict[str, int], arguments: dict[str, object], field: str
) -> None:
    refused = error(await call(client, world.issue(), arguments))

    assert (refused["error_code"], json_object(refused["details"])["field"]) == ("INVALID_ARGUMENT", field)


async def test_a_query_of_the_longest_length_is_taken(
    client: AsyncClient, world: World, visible: dict[str, int]
) -> None:
    assert answer(await call(client, world.issue(), {"query": "x" * 2000}))["abstained"] is False


async def test_a_token_without_read_is_refused_and_audited(
    client: AsyncClient, world: World, audit: MemoryAudit, visible: dict[str, int]
) -> None:
    refused = error(await call(client, world.issue(scopes=frozenset({"memory:write:team"})), {"query": "deploy"}))

    assert refused["error_code"] == "INSUFFICIENT_SCOPE"
    assert [(row.tool, row.result) for row in audit.rows] == [("memory_recall", "rejected_scope")]


async def test_a_successful_recall_writes_no_audit_row(
    client: AsyncClient, world: World, audit: MemoryAudit, visible: dict[str, int]
) -> None:
    _ = answer(await call(client, world.issue(), {"query": "deploy"}))

    assert audit.rows == []


async def test_an_embedding_failure_reaches_the_caller_as_an_envelope(
    world: World, audit: MemoryAudit, pg_store: PgStore, visible: dict[str, int]
) -> None:
    mcp = DureMCPServer(audit)
    add_recall_tool(mcp, RecallService(pg_store, HashEmbedder(fail_with="llm_rate_limited")))
    async with serving(create_app(world.verifier, mcp)) as c:
        refused = error(await call(c, world.issue(), {"query": "deploy"}))

    assert (refused["error_code"], refused["retryable"]) == ("EMBEDDING_UNAVAILABLE", True)
