"""The memory_pending tool over MCP Streamable HTTP: its schema, its answer and its refusals, on the database."""

from collections.abc import AsyncIterator

import psycopg
import pytest
from httpx2 import AsyncClient

from dure_mem.adapters.mcp.entry import DureMCPServer
from dure_mem.adapters.mcp.pending_tool import add_pending_tool
from dure_mem.adapters.mcp.server import create_app
from dure_mem.app.decision_service import DecisionService
from dure_mem.domain.models import ScopeRef
from dure_mem.domain.principals import PrincipalRecord
from dure_mem.domain.tokens import Scope
from dure_mem.infra.postgres.uow import PgStore
from tests.auth_world import MemoryAudit, World
from tests.db import DbUnderTest
from tests.mcp_http_client import apost, rpc, serving
from tests.proposal_db import waiting
from tests.store_db import Seeded, add_org, migrator_rows, open_store
from tests.untyped import JsonObject, json_list, json_object

pytestmark = pytest.mark.anyio

READER: frozenset[Scope] = frozenset({"memory:read"})

TEAM_A = ScopeRef("org-1", "team", "team-a")  # alice reviews it
TEAM_B = ScopeRef("org-1", "team", "team-b")


@pytest.fixture
def audit() -> MemoryAudit:
    return MemoryAudit()


@pytest.fixture
def org(fresh_db: DbUnderTest, world: World) -> Seeded:
    """The world's org on the database, with an admin and a member beside alice the reviewer."""
    with psycopg.connect(fresh_db.migrator_url) as conn:
        _ = add_org(conn, "org-1")
    world.store.add_principal("org-1", PrincipalRecord("ada", "team-a", "admin"))
    world.store.add_principal("org-1", PrincipalRecord("mel", "team-a", "member"))
    return Seeded(fresh_db, {})


@pytest.fixture
async def pg_store(org: Seeded) -> AsyncIterator[PgStore]:
    async with open_store(org.db.app_url) as (store, _):
        yield store


@pytest.fixture
async def client(world: World, audit: MemoryAudit, pg_store: PgStore) -> AsyncIterator[AsyncClient]:
    mcp = DureMCPServer(audit)
    add_pending_tool(mcp, DecisionService(pg_store, audit))
    async with serving(create_app(world.verifier, mcp)) as c:
        yield c


async def call(client: AsyncClient, token: str, arguments: dict[str, object] | None = None) -> JsonObject:
    body = rpc("tools/call", {"name": "memory_pending", "arguments": arguments or {}}, 3)
    response = await apost(client, body, token)
    assert response.status_code == 200
    return json_object(response.json()["result"])


def answer(result: JsonObject) -> JsonObject:
    assert result.get("isError") is not True, result
    return json_object(result["structuredContent"])


def error_code(result: JsonObject) -> object:
    assert result["isError"] is True
    return json_object(result["structuredContent"])["error_code"]


def shown(result: JsonObject) -> list[object]:
    return [json_object(one)["change_set_id"] for one in json_list(answer(result)["pending_change_sets"])]


async def test_the_tool_takes_an_optional_scope_and_a_limit(client: AsyncClient, world: World) -> None:
    response = await apost(client, rpc("tools/list", {}, 2), world.issue(scopes=READER))
    tool = next(t for t in json_list(response.json()["result"]["tools"]) if json_object(t)["name"] == "memory_pending")
    schema = json_object(json_object(tool)["inputSchema"])
    limit = json_object(json_object(schema["properties"])["limit"])

    assert (set(json_object(schema["properties"])), schema.get("required", [])) == ({"scope", "limit"}, [])
    assert (limit["minimum"], limit["maximum"], limit["default"]) == (1, 100, 20)


async def test_a_reviewer_is_answered_with_what_waits_in_their_team(
    client: AsyncClient, world: World, org: Seeded
) -> None:
    own = waiting(org, TEAM_A, "update")
    _ = waiting(org, TEAM_B, "contradict")

    result = answer(await call(client, world.issue(scopes=READER)))

    [one] = json_list(result["pending_change_sets"])
    assert set(result) == {"held_revisions", "pending_change_sets"}
    assert (result["held_revisions"], json_object(one)["change_set_id"], json_object(one)["owner_id"]) == (
        [],
        own,
        "team-a",
    )


async def test_an_admin_is_answered_with_other_teams_proposals_and_leaves_a_row_for_each(
    client: AsyncClient, world: World, org: Seeded
) -> None:
    own = waiting(org, TEAM_A, "update")
    other = waiting(org, TEAM_B, "contradict")

    result = await call(client, world.issue(principal_id="ada", scopes=READER))

    assert shown(result) == [other, own]
    assert migrator_rows(
        org.db, "SELECT actor_principal_id, tool, target_kind, target_id, result FROM decision_audit_log"
    ) == [("ada", "memory_pending", "change_set", str(other), "admin_review_used")]


async def test_the_limit_bounds_the_answer(client: AsyncClient, world: World, org: Seeded) -> None:
    first = waiting(org, TEAM_A, "contradict")
    _ = waiting(org, TEAM_A, "new")

    assert shown(await call(client, world.issue(scopes=READER), {"limit": 1})) == [first]


async def test_a_member_is_refused_and_the_refusal_is_audited(
    client: AsyncClient, world: World, org: Seeded, audit: MemoryAudit
) -> None:
    _ = waiting(org, TEAM_A)

    result = await call(client, world.issue(principal_id="mel", scopes=READER))

    assert error_code(result) == "PERMISSION_DENIED"
    assert [(row.actor_principal_id, row.tool, row.result) for row in audit.rows] == [
        ("mel", "memory_pending", "rejected_role")
    ]


async def test_a_refusal_names_nothing_that_waits(client: AsyncClient, world: World, org: Seeded) -> None:
    change_set_id = waiting(org, TEAM_A)

    result = await call(client, world.issue(principal_id="mel", scopes=READER))

    assert json_object(result["structuredContent"]) == {
        "error_code": "PERMISSION_DENIED",
        "message": "the member role reads no review queue",
        "retryable": False,
        "details": {"field": None, "new_change_set_id": None, "retry_after_s": None},
    }
    assert str(change_set_id) not in str(result["content"])


async def test_a_reviewer_who_asks_for_the_org_scope_is_refused(client: AsyncClient, world: World) -> None:
    assert error_code(await call(client, world.issue(scopes=READER), {"scope": "org"})) == "PERMISSION_DENIED"


async def test_a_token_without_the_read_scope_is_refused(client: AsyncClient, world: World) -> None:
    result = await call(client, world.issue(scopes=frozenset[Scope]({"memory:write:team"})))

    assert error_code(result) == "INSUFFICIENT_SCOPE"


@pytest.mark.parametrize(
    "arguments",
    [
        {"limit": 0},
        {"limit": 101},
        {"limit": True},
        {"limit": "5"},
        {"limit": 5.0},
        {"scope": "everything"},
        {"owner_id": "team-b"},
        {"admin_review": True},
    ],
    ids=["limit-0", "limit-101", "limit-true", "limit-text", "limit-float", "unknown-scope", "an-owner", "a-review-flag"],
)
async def test_an_argument_the_schema_does_not_allow_is_refused(
    client: AsyncClient, world: World, arguments: dict[str, object]
) -> None:
    result = await call(client, world.issue(principal_id="ada", scopes=READER), arguments)

    assert error_code(result) == "INVALID_ARGUMENT"
