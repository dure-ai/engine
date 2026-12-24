"""An admin's review of the records that wait for judging: the store and service against the database, and the
memory_admin tool over MCP Streamable HTTP."""

from collections.abc import AsyncIterator, Sequence
from dataclasses import replace
from datetime import datetime

import psycopg
import pytest
from httpx2 import AsyncClient

from dure_mem.adapters.mcp.admin_tool import add_admin_tool
from dure_mem.adapters.mcp.entry import DureMCPServer
from dure_mem.adapters.mcp.record_tool import add_record_tool
from dure_mem.adapters.mcp.server import create_app
from dure_mem.app.ingest_service import IngestService, RecordOutcome
from dure_mem.app.record_admin import RecordAdmin
from dure_mem.domain.models import CallerPrincipal, HmacKey, ScopeRef
from dure_mem.domain.principals import PrincipalRecord
from dure_mem.domain.tokens import Role, Scope
from dure_mem.errors import DureError, LlmFailureReason, StoreAccessError
from dure_mem.infra.hash_embedder import HashEmbedder
from dure_mem.infra.postgres.uow import PgStore
from dure_mem.infra.upstage.fake import FakeLlm
from dure_mem.ports.llm import ExtractedClaimDraft
from dure_mem.ports.store import Opened
from tests.auth_world import MemoryAudit, World
from tests.db import DbUnderTest
from tests.mcp_http_client import apost, rpc, serving
from tests.store_db import Seeded, caller, open_store
from tests.untyped import JsonObject, json_list, json_object

pytestmark = pytest.mark.anyio

KEY = HmacKey("test-key-1", b"k" * 32)
TEXT = "Deploys stop on Thursdays. Hotfixes are the exception."
WRITES: frozenset[Scope] = frozenset({"memory:read", "memory:write:personal", "memory:write:team"})
ADMIN_SCOPES: frozenset[Scope] = frozenset({"memory:read", "memory:admin"})


def writer(principal: str = "bob", org: str = "acme-org") -> CallerPrincipal:
    return replace(caller(org=org, principal=principal), scopes=WRITES)


def admin_of(org: str = "acme-org") -> CallerPrincipal:
    """alice is the seeded admin of each org."""
    return replace(caller(org=org, principal="alice"), scopes=ADMIN_SCOPES)


@pytest.fixture
async def store(seeded: Seeded) -> AsyncIterator[PgStore]:
    async with open_store(seeded.db.app_url) as (pg_store, _):
        yield pg_store


async def waiting_record(
    store: PgStore,
    failure: LlmFailureReason = "invalid_response",
    who: CallerPrincipal | None = None,
    scope: str = "team",
) -> int:
    result = await IngestService(store, FakeLlm(fail_with=failure), HashEmbedder(), MemoryAudit(), KEY).record(
        who or writer(), TEXT, scope_type=scope
    )
    if not isinstance(result, RecordOutcome) or result.outcome != "queued_for_judging":
        raise AssertionError(f"the record does not wait: {result!r}")
    return result.record_id


def sql(seeded: Seeded, query: str, params: Sequence[object] = ()) -> list[tuple[object, ...]]:
    with psycopg.connect(seeded.db.migrator_url) as conn:
        return conn.execute(query, params).fetchall()  # pyright: ignore[reportArgumentType]


# Listing


async def test_records_waiting_for_an_admin_are_listed_before_those_due_later(store: PgStore) -> None:
    due_later = await waiting_record(store, "llm_error")
    for_admin = await waiting_record(store, "invalid_response", scope="personal")

    listed = await RecordAdmin(store).waiting(admin_of())

    assert [(r.record_id, r.code, r.due_at is None) for r in listed] == [
        (for_admin, "invalid_response", True),
        (due_later, "llm_error", False),
    ]


async def test_an_admin_sees_records_of_every_scope_in_their_org(store: PgStore) -> None:
    ids = {
        await waiting_record(store, who=writer("dave")),
        await waiting_record(store, who=writer("dave"), scope="personal"),
    }

    listed = await RecordAdmin(store).waiting(admin_of())

    assert {r.record_id for r in listed} == ids


async def test_an_admin_does_not_see_another_orgs_records(store: PgStore) -> None:
    _ = await waiting_record(store, who=writer(org="globex-org"))

    assert await RecordAdmin(store).waiting(admin_of()) == []


async def test_a_listed_record_names_its_scope(store: PgStore) -> None:
    _ = await waiting_record(store, who=writer("dave"))

    [listed] = await RecordAdmin(store).waiting(admin_of())

    assert listed.scope == ScopeRef("acme-org", "team", "team-b")


async def test_a_record_that_is_not_waiting_is_not_listed(store: PgStore) -> None:
    admitted = await IngestService(
        store, FakeLlm(claims=[ExtractedClaimDraft("c", "Deploys stop on Thursdays.", ())]), HashEmbedder(), MemoryAudit(), KEY
    ).record(writer(), TEXT)
    assert not isinstance(admitted, RecordOutcome)

    assert await RecordAdmin(store).waiting(admin_of()) == []


@pytest.mark.parametrize("limit", [0, 201])
async def test_a_limit_outside_the_range_is_refused(store: PgStore, limit: int) -> None:
    with pytest.raises(DureError) as caught:
        _ = await RecordAdmin(store).waiting(admin_of(), limit=limit)

    assert (caught.value.error_code, caught.value.field) == ("INVALID_ARGUMENT", "limit")


# Retrying


async def test_a_retried_record_is_due_now_with_its_timed_retries_reset(seeded: Seeded, store: PgStore) -> None:
    record_id = await waiting_record(store)
    _ = sql(seeded, "UPDATE raw_records SET retry_count = 3 RETURNING record_id")

    await RecordAdmin(store).retry(admin_of(), record_id)

    assert sql(seeded, "SELECT next_retry_at <= now(), retry_count FROM raw_records") == [(True, 0)]


async def test_a_retried_record_is_reported_again_if_it_comes_back(seeded: Seeded, store: PgStore) -> None:
    record_id = await waiting_record(store)
    _ = sql(
        seeded,
        "UPDATE raw_records SET provenance = provenance || '{\"admin_notified_at\": \"x\"}' RETURNING record_id",
    )

    await RecordAdmin(store).retry(admin_of(), record_id)

    assert sql(seeded, "SELECT provenance ? 'admin_notified_at' FROM raw_records") == [(False,)]


# Discarding


async def test_a_discarded_record_keeps_the_reason_and_the_admin(seeded: Seeded, store: PgStore) -> None:
    record_id = await waiting_record(store)

    await RecordAdmin(store).discard(admin_of(), record_id, "unprocessable")

    assert sql(
        seeded,
        "SELECT ingest_status, next_retry_at, provenance ->> 'discard_reason', provenance ->> 'discarded_by'"
        " FROM raw_records",
    ) == [("discarded", None, "unprocessable", "alice")]


async def test_the_same_text_sent_after_a_discard_makes_a_new_record(store: PgStore) -> None:
    record_id = await waiting_record(store)
    await RecordAdmin(store).discard(admin_of(), record_id, "other")

    again = await waiting_record(store)

    assert again != record_id


# The audit log


def reviewed(seeded: Seeded) -> list[tuple[object, ...]]:
    return sql(
        seeded,
        "SELECT actor_principal_id, actor_role, tool, target_kind, target_id, result, error_code"
        " FROM decision_audit_log ORDER BY audit_id",
    )


def row_for(record_id: int) -> tuple[object, ...]:
    return ("alice", "admin", "memory_admin", "record", str(record_id), "admin_review_used", "NONE")


async def test_a_listing_is_audited_for_each_record_outside_the_admins_own_scopes(
    seeded: Seeded, store: PgStore
) -> None:
    _ = await waiting_record(store)  # alice's own team
    others = [await waiting_record(store, scope="personal"), await waiting_record(store, who=writer("dave"))]

    _ = await RecordAdmin(store).waiting(admin_of())

    assert reviewed(seeded) == [row_for(record_id) for record_id in others]


async def test_a_retry_outside_the_admins_own_scopes_is_audited(seeded: Seeded, store: PgStore) -> None:
    record_id = await waiting_record(store, who=writer("dave"))

    await RecordAdmin(store).retry(admin_of(), record_id)

    assert reviewed(seeded) == [row_for(record_id)]


async def test_a_discard_outside_the_admins_own_scopes_is_audited(seeded: Seeded, store: PgStore) -> None:
    record_id = await waiting_record(store, who=writer("dave"))

    await RecordAdmin(store).discard(admin_of(), record_id, "other")

    assert reviewed(seeded) == [row_for(record_id)]


async def test_a_change_in_the_admins_own_team_is_not_audited(seeded: Seeded, store: PgStore) -> None:
    record_id = await waiting_record(store)

    await RecordAdmin(store).retry(admin_of(), record_id)
    await RecordAdmin(store).discard(admin_of(), record_id, "other")

    assert reviewed(seeded) == []


async def test_a_change_that_finds_no_record_is_not_audited(seeded: Seeded, store: PgStore) -> None:
    record_id = await waiting_record(store, who=writer(org="globex-org"))

    with pytest.raises(DureError):
        await RecordAdmin(store).discard(admin_of(), record_id, "other")

    assert reviewed(seeded) == []


async def test_the_store_refuses_an_admin_review_row_without_admin_review(store: PgStore) -> None:
    async def note() -> None:
        async with store.write_tx(admin_of()) as uow:
            await uow.audit.add_admin_review("memory_admin", [Opened("record", 1)])

    with pytest.raises(StoreAccessError):
        await note()


# What an admin cannot reach


async def test_a_record_a_request_is_working_on_is_not_found(store: PgStore) -> None:
    admitted = await IngestService(
        store, FakeLlm(claims=[ExtractedClaimDraft("c", "Deploys stop on Thursdays.", ())]), HashEmbedder(), MemoryAudit(), KEY
    ).record(writer(), TEXT)
    assert not isinstance(admitted, RecordOutcome)

    with pytest.raises(DureError) as caught:
        await RecordAdmin(store).discard(admin_of(), admitted.record_id, "other")

    assert caught.value.error_code == "NOT_FOUND_OR_HIDDEN"


async def test_another_orgs_record_is_not_found(seeded: Seeded, store: PgStore) -> None:
    record_id = await waiting_record(store, who=writer(org="globex-org"))

    with pytest.raises(DureError) as caught:
        await RecordAdmin(store).retry(admin_of(), record_id)

    assert (caught.value.error_code, sql(seeded, "SELECT retry_count FROM raw_records")) == (
        "NOT_FOUND_OR_HIDDEN",
        [(0,)],
    )


async def test_a_discarded_record_cannot_be_discarded_again(store: PgStore) -> None:
    record_id = await waiting_record(store)
    await RecordAdmin(store).discard(admin_of(), record_id, "other")

    with pytest.raises(DureError) as caught:
        await RecordAdmin(store).discard(admin_of(), record_id, "other")

    assert caught.value.error_code == "NOT_FOUND_OR_HIDDEN"


@pytest.mark.parametrize("role", ["member", "reviewer"])
async def test_only_an_admin_reviews_waiting_records(store: PgStore, role: Role) -> None:
    who = replace(admin_of(), role=role)

    with pytest.raises(DureError) as caught:
        _ = await RecordAdmin(store).waiting(who)

    assert caught.value.error_code == "PERMISSION_DENIED"


async def test_the_store_refuses_waiting_records_without_admin_review(store: PgStore) -> None:
    with pytest.raises(StoreAccessError):
        _ = await store.read(admin_of(), lambda uow: uow.waiting_records.waiting(limit=5))


# The memory_admin tool


@pytest.fixture
def admin_world(world: World) -> World:
    world.store.add_principal("org-1", PrincipalRecord("root", "team-a", "admin"))
    return world


@pytest.fixture
async def client(admin_world: World, fresh_db: DbUnderTest) -> AsyncIterator[AsyncClient]:
    """memory_record whose extraction gives an invalid response, so every record waits for an admin, and
    memory_admin, both on the database."""
    async with open_store(fresh_db.app_url) as (pg_store, _):
        audit = MemoryAudit()
        mcp = DureMCPServer(audit)
        ingest = IngestService(pg_store, FakeLlm(fail_with="invalid_response"), HashEmbedder(), audit, KEY)
        add_record_tool(mcp, ingest, _no_proposal)
        add_admin_tool(mcp, RecordAdmin(pg_store))
        async with serving(create_app(admin_world.verifier, mcp)) as c:
            yield c


async def _no_proposal(*_: object) -> RecordOutcome:
    raise AssertionError("no record is admitted in these tests")


async def call(client: AsyncClient, token: str, name: str, arguments: dict[str, object]) -> JsonObject:
    response = await apost(client, rpc("tools/call", {"name": name, "arguments": arguments}, 3), token)
    assert response.status_code == 200
    return json_object(response.json()["result"])


async def recorded(client: AsyncClient, world: World) -> int:
    result = await call(client, world.issue(scopes=WRITES), "memory_record", {"text": TEXT})
    record_id = json_object(result["structuredContent"])["record_id"]
    assert isinstance(record_id, int)
    return record_id


def admin_token(world: World) -> str:
    return world.issue(principal_id="root", kind="human", scopes=ADMIN_SCOPES)


async def test_the_tool_lists_a_waiting_record_without_its_text(client: AsyncClient, admin_world: World) -> None:
    record_id = await recorded(client, admin_world)

    result = await call(client, admin_token(admin_world), "memory_admin", {"action": "waiting"})

    assert json_object(result["structuredContent"])["records"] == [
        {
            "record_id": record_id,
            "scope": {"type": "team", "owner_id": "team-a"},
            "code": "invalid_response",
            "timed_retries": 0,
            "due_at": None,
        }
    ]


async def test_the_tool_retries_a_record(client: AsyncClient, admin_world: World) -> None:
    record_id = await recorded(client, admin_world)

    result = await call(client, admin_token(admin_world), "memory_admin", {"action": "retry", "record_id": record_id})

    assert result["structuredContent"] == {"record_id": record_id, "status": "judging_pending", "due": "now"}


async def test_the_tool_discards_a_record(client: AsyncClient, admin_world: World) -> None:
    record_id = await recorded(client, admin_world)

    result = await call(
        client,
        admin_token(admin_world),
        "memory_admin",
        {"action": "discard", "record_id": record_id, "reason": "not_knowledge"},
    )

    assert result["structuredContent"] == {"record_id": record_id, "status": "discarded"}


@pytest.mark.parametrize(
    ("arguments", "field"),
    [
        ({"action": "retry"}, "record_id"),
        ({"action": "discard", "record_id": 1}, "reason"),
        ({"action": "discard"}, "record_id"),
        ({"action": "retry", "record_id": 1, "reason": "other"}, "reason"),
        ({"action": "waiting", "record_id": 1}, "record_id"),
        ({"action": "waiting", "reason": "other"}, "reason"),
    ],
)
async def test_arguments_that_do_not_fit_the_action_are_refused(
    client: AsyncClient, admin_world: World, arguments: dict[str, object], field: str
) -> None:
    result = await call(client, admin_token(admin_world), "memory_admin", arguments)

    error = json_object(result["structuredContent"])
    assert (error["error_code"], json_object(error["details"])["field"]) == ("INVALID_ARGUMENT", field)


async def test_a_reason_outside_the_list_is_refused(client: AsyncClient, admin_world: World) -> None:
    result = await call(
        client, admin_token(admin_world), "memory_admin", {"action": "discard", "record_id": 1, "reason": "spam"}
    )

    assert json_object(result["structuredContent"])["error_code"] == "INVALID_ARGUMENT"


async def test_a_token_without_memory_admin_is_refused(client: AsyncClient, admin_world: World) -> None:
    token = admin_world.issue(principal_id="root", kind="human", scopes=frozenset({"memory:read"}))

    result = await call(client, token, "memory_admin", {"action": "waiting"})

    assert json_object(result["structuredContent"])["error_code"] == "INSUFFICIENT_SCOPE"


async def test_a_record_id_that_does_not_wait_is_not_found(client: AsyncClient, admin_world: World) -> None:
    result = await call(client, admin_token(admin_world), "memory_admin", {"action": "retry", "record_id": 999})

    assert json_object(result["structuredContent"])["error_code"] == "NOT_FOUND_OR_HIDDEN"


async def test_a_record_due_later_lists_when_it_is_due(client: AsyncClient, admin_world: World) -> None:
    record_id = await recorded(client, admin_world)
    token = admin_token(admin_world)
    _ = await call(client, token, "memory_admin", {"action": "retry", "record_id": record_id})

    result = await call(client, token, "memory_admin", {"action": "waiting"})

    [listed] = json_list(json_object(result["structuredContent"])["records"])
    due_at = json_object(listed)["due_at"]
    assert isinstance(due_at, str) and datetime.fromisoformat(due_at).tzinfo is not None
