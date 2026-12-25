"""The memory_record tool over MCP Streamable HTTP: its schema, its answer and its refusals, on the database."""

import logging
import unicodedata
from collections.abc import AsyncIterator, Sequence
from functools import partial
from typing import override

import anyio
import psycopg
import pytest
from httpx2 import AsyncClient

from dure_mem.adapters.mcp.entry import DureMCPServer
from dure_mem.adapters.mcp.record_tool import add_record_tool
from dure_mem.adapters.mcp.server import create_app
from dure_mem.app import proposal_service
from dure_mem.app.ingest_service import IngestService, Judged, RecordOutcome
from dure_mem.config import ServerSettings
from dure_mem.domain.models import CallerPrincipal, HmacKey, ScopeRef
from dure_mem.domain.text_norm import content_hmac
from dure_mem.domain.tokens import Scope
from dure_mem.infra.hash_embedder import HashEmbedder
from dure_mem.infra.postgres.uow import PgStore
from dure_mem.infra.upstage.fake import FakeLlm
from dure_mem.ports.embedder import EmbeddedPassages
from dure_mem.ports.llm import ExtractedClaimDraft, LlmComparisonResult
from tests.auth_world import MemoryAudit, World
from tests.db import DbUnderTest
from tests.knowledge_db import add_knowledge
from tests.mcp_http_client import answer, apost, call_tool, rpc, serving, tool_error
from tests.record_world import KEY, TEXT, Proposing
from tests.store_db import add_org, open_store
from tests.untyped import JsonObject, json_list, json_object

pytestmark = pytest.mark.anyio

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


CLAIM = ExtractedClaimDraft("No deploys on Thursday", TEXT, ())
TEAM_A = ScopeRef("org-1", "team", "team-a")  # where alice's records go


@pytest.fixture
def llm(request: pytest.FixtureRequest) -> FakeLlm:
    """One claim quoting TEXT, unless a test passes its own FakeLlm with indirect parametrization."""
    given: object = getattr(request, "param", None)
    return given if isinstance(given, FakeLlm) else FakeLlm(claims=[CLAIM])


def with_llm(fake: FakeLlm) -> pytest.MarkDecorator:
    return pytest.mark.parametrize("llm", [fake], indirect=True, ids=[""])


@pytest.fixture
def embedder(request: pytest.FixtureRequest) -> HashEmbedder:
    """The hash embedder, unless a test passes its own with indirect parametrization."""
    given: object = getattr(request, "param", None)
    return given if isinstance(given, HashEmbedder) else HashEmbedder()


def with_embedder(fake: HashEmbedder) -> pytest.MarkDecorator:
    return pytest.mark.parametrize("embedder", [fake], indirect=True, ids=[""])


@pytest.fixture
def propose() -> Proposing:
    return Proposing()


@pytest.fixture
def audit() -> MemoryAudit:
    return MemoryAudit()


@pytest.fixture
async def pg_store(fresh_db: DbUnderTest) -> AsyncIterator[PgStore]:
    """A store on a database that holds the world's org: judging pins the org's release."""
    with psycopg.connect(fresh_db.migrator_url) as conn:
        _ = add_org(conn, "org-1")
    async with open_store(fresh_db.app_url) as (store, _):
        yield store


@pytest.fixture
def ingest(pg_store: PgStore, llm: FakeLlm, embedder: HashEmbedder, audit: MemoryAudit) -> IngestService:
    return IngestService(pg_store, llm, embedder, audit, KEY)


@pytest.fixture
async def client(
    world: World, audit: MemoryAudit, ingest: IngestService, propose: Proposing
) -> AsyncIterator[AsyncClient]:
    mcp = DureMCPServer(audit)
    add_record_tool(mcp, ingest, propose)
    async with serving(create_app(world.verifier, mcp)) as c:
        yield c


call = partial(call_tool, "memory_record")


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


async def test_the_description_states_the_text_limit_and_the_form_it_is_counted_in(
    client: AsyncClient, world: World
) -> None:
    response = await apost(client, rpc("tools/list", {}, 2), world.issue(scopes=WRITER))
    tool = next(t for t in json_list(response.json()["result"]["tools"]) if json_object(t)["name"] == "memory_record")

    assert "may be at most 65536 characters in that form" in str(json_object(tool)["description"])


async def test_the_scope_argument_lists_the_three_scope_types(client: AsyncClient, world: World) -> None:
    response = await apost(client, rpc("tools/list", {}, 2), world.issue(scopes=WRITER))
    tool = next(t for t in json_list(response.json()["result"]["tools"]) if json_object(t)["name"] == "memory_record")
    scope = json_object(json_object(json_object(json_object(tool)["inputSchema"])["properties"])["scope"])

    assert (scope["enum"], scope["default"]) == (["personal", "team", "org"], "team")


async def test_a_judged_record_is_answered_by_the_proposing_step(
    client: AsyncClient, world: World, propose: Proposing
) -> None:
    result = answer(await call(client, world.issue(scopes=WRITER), {"text": TEXT}))

    assert (result["outcome"], result["reason"]) == ("needs_decision", "below_threshold")
    assert [(c.principal_id, judged.record_id, judged.scope) for c, judged in propose.seen] == [
        ("alice", result["record_id"], TEAM_A)
    ]


async def test_the_proposing_step_gets_the_candidates_as_they_were_judged(
    client: AsyncClient, world: World, propose: Proposing
) -> None:
    _ = await call(client, world.issue(scopes=WRITER), {"text": TEXT})

    [(_, judged)] = propose.seen
    # The world's org holds no knowledge, so the claim is new.
    assert [(c.candidate.draft, c.comparison.verdict) for c in judged.candidates] == [(CLAIM, "new")]


@pytest.fixture
async def proposing_client(
    world: World, audit: MemoryAudit, ingest: IngestService, pg_store: PgStore
) -> AsyncIterator[AsyncClient]:
    """The tool with the step that stores the proposal, not its stand-in."""
    mcp = DureMCPServer(audit)
    add_record_tool(mcp, ingest, partial(proposal_service.propose, pg_store, HmacKey("test-diff-key-1", b"d" * 32)))
    async with serving(create_app(world.verifier, mcp)) as c:
        yield c


async def test_a_recorded_text_is_answered_with_the_proposal_stored_for_it(
    proposing_client: AsyncClient, world: World, fresh_db: DbUnderTest
) -> None:
    result = answer(await call(proposing_client, world.issue(scopes=WRITER), {"text": TEXT}))

    [(change_set_id, record_id, digest)] = fresh_db.query(
        "SELECT change_set_id, record_id, encode(diff_hmac, 'hex') FROM change_sets WHERE status = 'pending'"
    )
    [(claim_id,)] = fresh_db.query("SELECT claim_id FROM candidate_claims")
    # The world's org holds no knowledge, so the claim is new and the judge was not asked.
    assert result == {
        "outcome": "needs_decision",
        "reason": "auto_mode_off",
        "reasons": ["auto_mode_off"],
        "record_id": record_id,
        "change_set_id": change_set_id,
        "release_id": None,
        "diff_hash": f"hmac-sha256:{digest}",
        "effective_confidence": 1.0,
        "threshold_used": None,
        "candidates": [
            {
                "claim_id": claim_id,
                "claim_text": CLAIM.claim_text,
                "quote_text": TEXT,
                "conditions": [],
                "verdict": "new",
                "confidence": 1.0,
                "inconsistency": None,
                "target_revision_id": None,
                "target_quote_text": None,
            }
        ],
    }


async def test_the_same_text_sent_again_gets_the_same_proposal(
    proposing_client: AsyncClient, world: World, fresh_db: DbUnderTest
) -> None:
    token = world.issue(scopes=WRITER)
    first = answer(await call(proposing_client, token, {"text": TEXT}))

    second = answer(await call(proposing_client, token, {"text": TEXT}))

    assert (first["outcome"], second) == ("needs_decision", first)
    assert fresh_db.query("SELECT count(*) FROM change_sets") == [(1,)]


async def test_a_record_that_only_repeats_a_revision_is_answered_without_a_proposal(
    world: World, audit: MemoryAudit, pg_store: PgStore, fresh_db: DbUnderTest, propose: Proposing
) -> None:
    revision = add_knowledge(fresh_db, TEAM_A, CLAIM.claim_text, quote=TEXT)
    same = LlmComparisonResult("same", revision, 0.9, None, True, "exact_match")
    mcp = DureMCPServer(audit)
    repeating = IngestService(pg_store, FakeLlm(claims=[CLAIM], comparison=same), HashEmbedder(), audit, KEY)
    add_record_tool(mcp, repeating, propose)
    async with serving(create_app(world.verifier, mcp)) as c:
        result = answer(await call(c, world.issue(scopes=WRITER), {"text": TEXT}))

    sources = fresh_db.query("SELECT source_record_ids FROM knowledge_revisions")
    assert {k: v for k, v in result.items() if k != "record_id"} == {
        "outcome": "dedup_attached",
        "reason": None,
        "reasons": [],
        "change_set_id": None,
        "release_id": None,
        "diff_hash": None,
        "effective_confidence": None,
        "threshold_used": None,
        "candidates": [],
    }
    assert (sources, propose.seen) == ([([result["record_id"]],)], [])


@with_embedder(HashEmbedder(fail_with="llm_rate_limited"))
async def test_an_embedding_failure_answers_queued_for_judging(
    client: AsyncClient, world: World, propose: Proposing
) -> None:
    result = answer(await call(client, world.issue(scopes=WRITER), {"text": TEXT}))

    assert (result["outcome"], result["reason"], propose.seen) == ("queued_for_judging", "llm_rate_limited", [])


async def test_a_proposing_step_that_fails_is_logged_with_the_record_id_and_not_the_text(
    world: World, audit: MemoryAudit, pg_store: PgStore, fresh_db: DbUnderTest, caplog: pytest.LogCaptureFixture
) -> None:
    async def fail(_: CallerPrincipal, judged: Judged) -> RecordOutcome:
        raise RuntimeError(f"cannot propose {judged.candidates[0].candidate.draft.quote_text}")

    mcp = DureMCPServer(audit)
    add_record_tool(mcp, IngestService(pg_store, FakeLlm(claims=[CLAIM]), HashEmbedder(), audit, KEY), fail)
    async with serving(create_app(world.verifier, mcp)) as c:
        result = await call(c, world.issue(scopes=WRITER), {"text": TEXT})

    stored = fresh_db.query("SELECT record_id FROM raw_records")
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


async def test_an_argument_that_names_an_owner_is_refused_and_stores_nothing(
    client: AsyncClient, world: World, fresh_db: DbUnderTest
) -> None:
    # The owner of a record's scope comes from the token. No argument names one, so a forged one is not read.
    result = await call(client, world.issue(scopes=WRITER), {"text": TEXT, "owner_id": "team-b"})

    stored = fresh_db.query("SELECT record_id FROM raw_records")
    assert (error_code(result), stored) == ("INVALID_ARGUMENT", [])


async def test_an_unknown_scope_is_an_invalid_argument(client: AsyncClient, world: World) -> None:
    result = await call(client, world.issue(scopes=WRITER), {"text": TEXT, "scope": "everyone"})

    assert error_code(result) == "INVALID_ARGUMENT"


async def test_an_empty_text_is_an_invalid_argument(client: AsyncClient, world: World) -> None:
    result = await call(client, world.issue(scopes=WRITER), {"text": ""})

    assert error_code(result) == "INVALID_ARGUMENT"


@with_llm(FakeLlm())
async def test_a_text_within_the_limit_in_nfc_is_taken_when_sent_decomposed(
    client: AsyncClient, world: World, fresh_db: DbUnderTest
) -> None:
    """The limit counts the NFC form, the text that is stored: 40000 syllables sent as 80000 jamo are within it."""
    text = unicodedata.normalize("NFD", "배포" * 20000)

    result = answer(await call(client, world.issue(scopes=WRITER), {"text": text}))

    stored = fresh_db.query("SELECT record_id FROM raw_records")
    assert len(text) == 80000
    assert (result["outcome"], stored) == ("no_change", [(result["record_id"],)])


@with_llm(FakeLlm())
async def test_the_longest_text_in_nfc_is_taken_when_sent_decomposed_into_three_jamo_a_syllable(
    client: AsyncClient, world: World
) -> None:
    text = unicodedata.normalize("NFD", "각" * 65536)

    result = answer(await call(client, world.issue(scopes=WRITER), {"text": text}))

    assert len(text) == 196608
    assert result["outcome"] == "no_change"


@with_llm(FakeLlm())
async def test_the_longest_text_in_nfc_is_taken_when_sent_with_four_times_as_many_characters(
    client: AsyncClient, world: World
) -> None:
    """U+1F82 has the longest canonical decomposition there is, four code points, so this text is sent at the
    schema's bound and is at the limit in NFC."""
    text = unicodedata.normalize("NFD", "\u1f82" * 65536)

    result = answer(await call(client, world.issue(scopes=WRITER), {"text": text}))

    assert len(text) == 262144
    assert result["outcome"] == "no_change"


@pytest.mark.parametrize(
    "text",
    ["a" * 65537, unicodedata.normalize("NFD", "각" * 65537)],
    ids=["as sent", "sent decomposed"],
)
async def test_a_text_over_the_limit_in_nfc_is_refused_with_the_field_and_stores_nothing(
    client: AsyncClient, world: World, fresh_db: DbUnderTest, text: str
) -> None:
    refused = tool_error(await call(client, world.issue(scopes=WRITER), {"text": text}))

    stored = fresh_db.query("SELECT record_id FROM raw_records")
    assert (refused["error_code"], refused["message"], json_object(refused["details"])["field"], stored) == (
        "INVALID_ARGUMENT",
        "the text is longer than 65536 characters in NFC",
        "text",
        [],
    )


async def test_a_text_sent_longer_than_four_times_the_limit_is_refused_by_the_schema(
    client: AsyncClient, world: World
) -> None:
    """The bound on what is sent keeps the normalization of an oversized text from running at all."""
    refused = tool_error(await call(client, world.issue(scopes=WRITER), {"text": "x" * 262145}))

    assert (refused["error_code"], refused["message"]) == ("INVALID_ARGUMENT", "the arguments do not match the tool schema")
    assert json_object(refused["details"])["field"] == "text"


async def test_a_deleted_text_gets_suppressed_content(client: AsyncClient, world: World, fresh_db: DbUnderTest) -> None:
    fresh_db.execute(
        "INSERT INTO raw_records (org_id, scope_type, owner_id, source_kind, content_hmac, hmac_key_id,"
        " ingest_status) VALUES ('org-1', 'team', 'team-a', 'mcp_record', %s, %s, 'tombstoned')",
        content_hmac(KEY.secret, TEXT),
        KEY.key_id,
    )

    result = await call(client, world.issue(scopes=WRITER), {"text": TEXT})

    assert error_code(result) == "SUPPRESSED_CONTENT"


class StuckEmbedder(HashEmbedder):
    """An embedder whose passage call does not come back."""

    @override
    async def embed_passages(
        self, texts: Sequence[str], *, scope: ScopeRef, record_id: int | None = None
    ) -> EmbeddedPassages:
        await anyio.sleep_forever()
        raise AssertionError("unreachable")


async def timed_out_state(world: World, mcp: DureMCPServer, db: DbUnderTest) -> tuple[int, list[tuple[object, ...]]]:
    """Send TEXT to a server whose requests end after half a second, and return the response's status with the
    record's state once the request has let go of it."""
    app = create_app(world.verifier, mcp, ServerSettings(request_time_limit_s=0.5))
    call = rpc("tools/call", {"name": "memory_record", "arguments": {"text": TEXT}}, 3)
    async with serving(app) as c:
        response = await apost(c, call, world.issue(scopes=WRITER))

        with anyio.fail_after(5):
            while (state := record_state(db)) == [("collected", False)]:
                await anyio.sleep(0.05)
    return response.status_code, state


async def test_a_request_that_hits_the_time_limit_while_judging_ends_the_records_lease(
    world: World, audit: MemoryAudit, pg_store: PgStore, fresh_db: DbUnderTest, propose: Proposing
) -> None:
    mcp = DureMCPServer(audit)
    add_record_tool(mcp, IngestService(pg_store, FakeLlm(claims=[CLAIM]), StuckEmbedder(), audit, KEY), propose)

    assert await timed_out_state(world, mcp, fresh_db) == (504, [("collected", True)])


async def test_a_request_that_hits_the_time_limit_while_proposing_ends_the_lease_judging_renewed(
    world: World, audit: MemoryAudit, pg_store: PgStore, fresh_db: DbUnderTest
) -> None:
    async def stuck(_: CallerPrincipal, judged: Judged) -> RecordOutcome:
        await anyio.sleep_forever()
        raise AssertionError("unreachable")

    mcp = DureMCPServer(audit)
    add_record_tool(mcp, IngestService(pg_store, FakeLlm(claims=[CLAIM]), HashEmbedder(), audit, KEY), stuck)

    assert await timed_out_state(world, mcp, fresh_db) == (504, [("collected", True)])


def record_state(db: DbUnderTest) -> list[tuple[object, ...]]:
    """(status, whether the lease has ended) of each record."""
    return db.query("SELECT ingest_status, next_retry_at <= now() FROM raw_records")
