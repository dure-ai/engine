"""The memory_record tool over MCP Streamable HTTP: its schema, its answer and its refusals, on the database."""

import logging
from collections.abc import AsyncIterator

import anyio
import psycopg
import pytest
from httpx2 import AsyncClient

from dure_mem.adapters.mcp.entry import DureMCPServer
from dure_mem.adapters.mcp.record_tool import add_record_tool
from dure_mem.adapters.mcp.server import create_app
from dure_mem.app.ingest_service import Admitted, CandidateView, IngestService, RecordOutcome
from dure_mem.config import ServerSettings
from dure_mem.domain.models import CallerPrincipal, HmacKey
from dure_mem.domain.text_norm import content_hmac
from dure_mem.domain.tokens import Scope
from dure_mem.infra.postgres.uow import PgStore
from dure_mem.infra.upstage.fake import FakeLlm
from dure_mem.ports.llm import ExtractedClaimDraft
from tests.auth_world import MemoryAudit, World
from tests.db import DbUnderTest
from tests.mcp_http_client import apost, rpc, serving
from tests.store_db import open_store
from tests.untyped import JsonObject, json_list, json_object

pytestmark = pytest.mark.anyio

KEY = HmacKey("test-key-1", b"k" * 32)
TEXT = "Deploys stop on Thursdays."
WRITER: frozenset[Scope] = frozenset({"memory:read", "memory:write:personal", "memory:write:team"})
WRITE_ORG: frozenset[Scope] = frozenset({"memory:write:org"})
KEYS = {
    "outcome",
    "reason",
    "reasons",
    "record_id",
    "change_set_id",
    "release_id",
    "diff_hash",
    "effective_confidence",
    "threshold_used",
    "candidates",
}


class Judged:
    """A stand-in for judging: every admitted record needs a decision, on its first candidate."""

    def __init__(self) -> None:
        self.seen: list[tuple[CallerPrincipal, Admitted]] = []

    async def __call__(self, caller: CallerPrincipal, admitted: Admitted) -> RecordOutcome:
        self.seen.append((caller, admitted))
        draft = admitted.candidates[0].draft
        view = CandidateView(1, draft.claim_text, draft.quote_text, draft.conditions, "new", 0.6, None, None, None)
        return RecordOutcome(
            "needs_decision",
            admitted.record_id,
            reason="below_threshold",
            reasons=("below_threshold",),
            change_set_id=9,
            diff_hash="sha256:" + "0" * 64,
            effective_confidence=0.6,
            threshold_used=0.8,
            candidates=(view,),
        )


CLAIM = ExtractedClaimDraft("No deploys on Thursday", TEXT, ())


@pytest.fixture
def llm(request: pytest.FixtureRequest) -> FakeLlm:
    """One claim quoting TEXT, unless a test passes its own FakeLlm with indirect parametrization."""
    given: object = getattr(request, "param", None)
    return given if isinstance(given, FakeLlm) else FakeLlm(claims=[CLAIM])


def with_llm(fake: FakeLlm) -> pytest.MarkDecorator:
    return pytest.mark.parametrize("llm", [fake], indirect=True, ids=[""])


@pytest.fixture
def judge() -> Judged:
    return Judged()


@pytest.fixture
def audit() -> MemoryAudit:
    return MemoryAudit()


@pytest.fixture
async def pg_store(fresh_db: DbUnderTest) -> AsyncIterator[PgStore]:
    async with open_store(fresh_db.app_url) as (store, _):
        yield store


@pytest.fixture
async def client(
    world: World, audit: MemoryAudit, pg_store: PgStore, llm: FakeLlm, judge: Judged
) -> AsyncIterator[AsyncClient]:
    mcp = DureMCPServer(audit)
    add_record_tool(mcp, IngestService(pg_store, llm, audit, KEY), judge)
    async with serving(create_app(world.verifier, mcp)) as c:
        yield c


async def call(client: AsyncClient, token: str, arguments: dict[str, object]) -> JsonObject:
    response = await apost(client, rpc("tools/call", {"name": "memory_record", "arguments": arguments}, 3), token)
    assert response.status_code == 200
    return json_object(response.json()["result"])


def answer(result: JsonObject) -> JsonObject:
    assert result.get("isError") is not True, result
    return json_object(result["structuredContent"])


def error_code(result: JsonObject) -> object:
    assert result["isError"] is True
    return json_object(result["structuredContent"])["error_code"]


async def test_the_tool_takes_text_scope_and_external_doc_id(client: AsyncClient, world: World) -> None:
    response = await apost(client, rpc("tools/list", {}, 2), world.issue(scopes=WRITER))
    tool = next(t for t in json_list(response.json()["result"]["tools"]) if json_object(t)["name"] == "memory_record")
    schema = json_object(json_object(tool)["inputSchema"])

    assert (set(json_object(schema["properties"])), schema["required"]) == (
        {"text", "scope", "external_doc_id"},
        ["text"],
    )


async def test_the_scope_argument_lists_the_three_scope_types(client: AsyncClient, world: World) -> None:
    response = await apost(client, rpc("tools/list", {}, 2), world.issue(scopes=WRITER))
    tool = next(t for t in json_list(response.json()["result"]["tools"]) if json_object(t)["name"] == "memory_record")
    scope = json_object(json_object(json_object(json_object(tool)["inputSchema"])["properties"])["scope"])

    assert (scope["enum"], scope["default"]) == (["personal", "team", "org"], "team")


async def test_an_admitted_record_is_answered_by_the_judge(client: AsyncClient, world: World, judge: Judged) -> None:
    result = answer(await call(client, world.issue(scopes=WRITER), {"text": TEXT}))

    assert (result["outcome"], result["reason"], [c.principal_id for c, _ in judge.seen]) == (
        "needs_decision",
        "below_threshold",
        ["alice"],
    )


async def test_a_judge_that_fails_is_logged_with_the_record_id_and_not_the_text(
    world: World, audit: MemoryAudit, pg_store: PgStore, fresh_db: DbUnderTest, caplog: pytest.LogCaptureFixture
) -> None:
    async def fail(_: CallerPrincipal, admitted: Admitted) -> RecordOutcome:
        raise RuntimeError(f"cannot judge {admitted.text}")

    mcp = DureMCPServer(audit)
    add_record_tool(mcp, IngestService(pg_store, FakeLlm(claims=[CLAIM]), audit, KEY), fail)
    async with serving(create_app(world.verifier, mcp)) as c:
        result = await call(c, world.issue(scopes=WRITER), {"text": TEXT})

    with psycopg.connect(fresh_db.migrator_url) as conn:
        stored = conn.execute("SELECT record_id FROM raw_records").fetchall()
    # The MCP SDK logs the traceback on its own logger; only the engine's own lines are checked here.
    lines = [
        (r.getMessage(), r.exc_info)
        for r in caplog.records
        if r.name.startswith("dure_mem") and r.levelno == logging.ERROR
    ]
    assert result["isError"] is True
    assert lines == [(f"memory_record failed on stored record {stored[0][0]}: RuntimeError", None)]


async def test_a_judged_answer_has_the_ten_keys(client: AsyncClient, world: World) -> None:
    result = answer(await call(client, world.issue(scopes=WRITER), {"text": TEXT}))

    assert set(result) == KEYS


@with_llm(FakeLlm())
async def test_a_no_change_answer_has_the_same_ten_keys(client: AsyncClient, world: World) -> None:
    result = answer(await call(client, world.issue(scopes=WRITER), {"text": TEXT}))

    assert (result["outcome"], set(result)) == ("no_change", KEYS)


@with_llm(FakeLlm())
async def test_no_change_leaves_every_other_key_empty(client: AsyncClient, world: World) -> None:
    result = answer(await call(client, world.issue(scopes=WRITER), {"text": TEXT}))

    assert {k: v for k, v in result.items() if k not in {"outcome", "record_id"}} == {
        "reason": None,
        "reasons": [],
        "change_set_id": None,
        "release_id": None,
        "diff_hash": None,
        "effective_confidence": None,
        "threshold_used": None,
        "candidates": [],
    }


async def test_a_candidate_has_its_nine_keys(client: AsyncClient, world: World) -> None:
    result = answer(await call(client, world.issue(scopes=WRITER), {"text": TEXT}))

    assert set(json_object(json_list(result["candidates"])[0])) == {
        "claim_id",
        "claim_text",
        "quote_text",
        "conditions",
        "verdict",
        "confidence",
        "inconsistency",
        "target_revision_id",
        "target_quote_text",
    }


@with_llm(FakeLlm(fail_with="llm_rate_limited"))
async def test_an_llm_failure_answers_queued_for_judging(client: AsyncClient, world: World) -> None:
    result = answer(await call(client, world.issue(scopes=WRITER), {"text": TEXT}))

    assert (result["outcome"], result["reason"]) == ("queued_for_judging", "llm_rate_limited")


@with_llm(FakeLlm(fail_with="llm_error"))
async def test_the_same_text_again_returns_the_first_record(client: AsyncClient, world: World) -> None:
    first = answer(await call(client, world.issue(scopes=WRITER), {"text": TEXT}))

    again = answer(await call(client, world.issue(scopes=WRITER), {"text": TEXT}))

    assert again["record_id"] == first["record_id"]


async def test_a_reviewer_writing_to_org_is_refused(client: AsyncClient, world: World) -> None:
    # The verifier drops memory:write:org from a reviewer's token, so the scope check refuses it before the role
    # check; test_ingest_record covers the role check for a caller that carries the scope.
    with_org = WRITER | WRITE_ORG

    result = await call(client, world.issue(scopes=with_org), {"text": TEXT, "scope": "org"})

    assert error_code(result) == "INSUFFICIENT_SCOPE"


async def test_a_refused_org_write_is_audited(client: AsyncClient, world: World, audit: MemoryAudit) -> None:
    with_org = WRITER | WRITE_ORG

    _ = await call(client, world.issue(scopes=with_org), {"text": TEXT, "scope": "org"})

    assert [(r.tool, r.result) for r in audit.rows] == [("memory_record", "rejected_scope")]


async def test_a_team_write_without_the_team_write_scope_gets_insufficient_scope(client: AsyncClient, world: World) -> None:
    personal_only: frozenset[Scope] = frozenset({"memory:read", "memory:write:personal"})

    result = await call(client, world.issue(scopes=personal_only), {"text": TEXT, "scope": "team"})

    assert error_code(result) == "INSUFFICIENT_SCOPE"


async def test_a_read_only_token_is_refused_at_the_entry(client: AsyncClient, world: World, llm: FakeLlm) -> None:
    result = await call(client, world.issue(), {"text": TEXT})

    assert (error_code(result), llm.calls) == ("INSUFFICIENT_SCOPE", [])


async def test_an_unknown_scope_is_an_invalid_argument(client: AsyncClient, world: World) -> None:
    result = await call(client, world.issue(scopes=WRITER), {"text": TEXT, "scope": "everyone"})

    assert error_code(result) == "INVALID_ARGUMENT"


async def test_an_empty_text_is_an_invalid_argument(client: AsyncClient, world: World) -> None:
    result = await call(client, world.issue(scopes=WRITER), {"text": ""})

    assert error_code(result) == "INVALID_ARGUMENT"


async def test_a_deleted_text_gets_suppressed_content(client: AsyncClient, world: World, fresh_db: DbUnderTest) -> None:
    with psycopg.connect(fresh_db.migrator_url) as conn:
        _ = conn.execute(
            "INSERT INTO raw_records (org_id, scope_type, owner_id, source_kind, content_hmac, hmac_key_id,"
            " ingest_status) VALUES ('org-1', 'team', 'team-a', 'mcp_record', %s, %s, 'tombstoned')",
            [content_hmac(KEY.secret, TEXT), KEY.key_id],
        )

    result = await call(client, world.issue(scopes=WRITER), {"text": TEXT})

    assert error_code(result) == "SUPPRESSED_CONTENT"


async def test_a_request_that_hits_the_time_limit_while_judging_ends_the_records_lease(
    world: World, audit: MemoryAudit, pg_store: PgStore, fresh_db: DbUnderTest
) -> None:
    async def stuck(_: CallerPrincipal, admitted: Admitted) -> RecordOutcome:
        await anyio.sleep_forever()
        raise AssertionError("unreachable")

    mcp = DureMCPServer(audit)
    add_record_tool(mcp, IngestService(pg_store, FakeLlm(claims=[CLAIM]), audit, KEY), stuck)
    app = create_app(world.verifier, mcp, ServerSettings(request_time_limit_s=0.5))
    call = rpc("tools/call", {"name": "memory_record", "arguments": {"text": TEXT}}, 3)
    async with serving(app) as c:
        response = await apost(c, call, world.issue(scopes=WRITER))

        with anyio.fail_after(5):
            while (state := record_state(fresh_db)) == [("collected", False)]:
                await anyio.sleep(0.05)

    assert response.status_code == 504
    assert state == [("collected", True)]


def record_state(db: DbUnderTest) -> list[tuple[object, ...]]:
    """(status, whether the lease has ended) of each record."""
    with psycopg.connect(db.migrator_url) as conn:
        return conn.execute("SELECT ingest_status, next_retry_at <= now() FROM raw_records").fetchall()
