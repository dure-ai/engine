"""Judging a stored record's candidates against the knowledge of its scope: what the judge is shown, what becomes of
a record that only repeats a revision, and what a failed model call leaves behind. On the database."""

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import replace
from datetime import UTC, datetime
from typing import Literal, override

import anyio
import psycopg
import pytest

from dure_mem.app.ingest_service import Admitted, IngestService
from dure_mem.app.judging import Judged, JudgedCandidate
from dure_mem.app.record_outcome import RecordOutcome
from dure_mem.domain.access import may_write, own_scope
from dure_mem.domain.models import CallerPrincipal, Condition, HmacKey, InternalCapability, ScopeRef, ScopeType
from dure_mem.domain.proposals import Verdict
from dure_mem.domain.text_norm import embed_text_hmac
from dure_mem.domain.tokens import Scope
from dure_mem.errors import DureError, LlmFailureReason, LlmUnavailableError, NoTimeForCallError
from dure_mem.infra.hash_embedder import HASH_MODEL, HashEmbedder
from dure_mem.infra.postgres.repos import PgEmbedCache, PgRecords
from dure_mem.infra.postgres.uow import PgStore, PgUnitOfWork
from dure_mem.infra.upstage.fake import FakeLlm
from dure_mem.ports.embedder import EmbeddedPassages, EmbeddedQuery
from dure_mem.ports.ledger import TokenUsage
from dure_mem.ports.llm import (
    Comparison,
    ExistingKnowledgeBrief,
    ExtractedClaimDraft,
    Inconsistency,
    LlmCallMeta,
    LlmComparisonResult,
)
from dure_mem.ports.store import Lease
from tests.auth_world import MemoryAudit
from tests.knowledge_db import add_knowledge, index_seeded, passage_of
from tests.store_db import (
    TEST_SETTINGS,
    Seeded,
    app_backends_waiting_on_a_lock,
    caller,
    callers,
    current_release,
    open_store,
    slow_commits_of,
    wait_for,
)

pytestmark = pytest.mark.anyio

KEY = HmacKey("test-key-1", b"k" * 32)
ALL_WRITES: frozenset[Scope] = frozenset(
    {"memory:read", "memory:write:personal", "memory:write:team", "memory:write:org"}
)

TEAM_A = ScopeRef("acme-org", "team", "team-a")  # where bob's records go
TEAM_B = ScopeRef("acme-org", "team", "team-b")
BOB = ScopeRef("acme-org", "personal", "bob")
ORG = ScopeRef("acme-org", "org", "*")
GLOBEX_TEAM_A = ScopeRef("globex-org", "team", "team-a")

FREEZE = "Deploys freeze on Fridays."
LUNCH = "Lunch is served at noon."
HOTFIX = "Hotfixes are the exception."
TEXT = f"{FREEZE} {LUNCH} {HOTFIX}"
FREEZE_CLAIM = "Deploys freeze on Fridays"
LUNCH_CLAIM = "Lunch is served at noon"

QUEUED: dict[LlmFailureReason, str] = {
    "budget_exceeded": "budget_exceeded",
    "llm_rate_limited": "llm_rate_limited",
    "llm_error": "llm_unavailable",
    "invalid_response": "llm_unavailable",
}
FAILURES = list(QUEUED)

# How a double's call fails: as the provider failing, or refused as a call the request has too little time left for.
type Failure = LlmFailureReason | Literal["no_time"]


def failure(how: Failure, purpose: str) -> Exception:
    return NoTimeForCallError(purpose, "fake") if how == "no_time" else LlmUnavailableError(how, "fake")


type Answer = Callable[[ExtractedClaimDraft, Sequence[ExistingKnowledgeBrief]], LlmComparisonResult]


def says(
    verdict: Verdict,
    *,
    target: Literal["nearest"] | int | None = "nearest",
    confidence: float = 0.9,
    inconsistency: Inconsistency | None = None,
    conditions_preserved: bool = True,
) -> Answer:
    """A judge's answer: the verdict, about the nearest revision it was shown unless target says otherwise."""

    def answer(_: ExtractedClaimDraft, existing: Sequence[ExistingKnowledgeBrief]) -> LlmComparisonResult:
        named = existing[0].revision_id if target == "nearest" else target
        return LlmComparisonResult(verdict, named, confidence, inconsistency, conditions_preserved, "exact_match")

    return answer


NEW = says("new", target=None)


def by_claim(answers: Mapping[str, Answer]) -> Answer:
    """One answer for each candidate, by its claim text."""
    return lambda candidate, existing: answers[candidate.claim_text](candidate, existing)


class Judge(FakeLlm):
    """Extracts the claims it was built with and answers each comparison with answer. shown keeps what each
    comparison was given; before_answer runs inside a comparison, after the neighbours were read."""

    def __init__(
        self,
        claims: Sequence[ExtractedClaimDraft],
        answer: Answer = NEW,
        *,
        unclaimed: Sequence[str] = (),
        failing: Failure | None = None,
        before_answer: Callable[[], None] = lambda: None,
    ) -> None:
        super().__init__(claims=claims, unclaimed=unclaimed)
        self._answer: Answer = answer
        self._failing: Failure | None = failing
        self._before_answer: Callable[[], None] = before_answer
        self.shown: list[tuple[ExtractedClaimDraft, tuple[ExistingKnowledgeBrief, ...], ScopeRef, int | None]] = []

    @override
    async def compare_claim(
        self,
        candidate: ExtractedClaimDraft,
        existing: Sequence[ExistingKnowledgeBrief],
        *,
        scope: ScopeRef,
        record_id: int | None = None,
    ) -> Comparison:
        self.shown.append((candidate, tuple(existing), scope, record_id))
        self._before_answer()
        if self._failing is not None:
            raise failure(self._failing, "judge")
        return Comparison(self._answer(candidate, existing), LlmCallMeta("fake", TokenUsage(0, 0), 0.0))

    def shown_ids(self) -> list[list[int]]:
        return [[brief.revision_id for brief in existing] for _, existing, _, _ in self.shown]


class Embedder(HashEmbedder):
    """The hash embedder, keeping the texts it was given. failing makes one of its two calls fail like the real
    port."""

    def __init__(self, *, failing: tuple[Literal["passages", "query"], Failure] | None = None) -> None:
        super().__init__()
        self._failing: tuple[str, Failure] | None = failing
        self.passages: list[list[str]] = []
        self.queries: list[str] = []

    def _fail(self, method: str) -> None:
        if self._failing is not None and self._failing[0] == method:
            raise failure(self._failing[1], "embed")

    @override
    async def embed_passages(
        self, texts: Sequence[str], *, scope: ScopeRef, record_id: int | None = None
    ) -> EmbeddedPassages:
        self.passages.append(list(texts))
        self._fail("passages")
        return await super().embed_passages(texts, scope=scope, record_id=record_id)

    @override
    async def embed_query(self, text: str, *, scope: ScopeRef) -> EmbeddedQuery:
        self.queries.append(text)
        self._fail("query")
        return await super().embed_query(text, scope=scope)


def writer(principal: str = "bob") -> CallerPrincipal:
    return replace(caller(principal=principal), scopes=ALL_WRITES)


def claim(quote: str = FREEZE, text: str = FREEZE_CLAIM, conditions: Sequence[Condition] = ()) -> ExtractedClaimDraft:
    return ExtractedClaimDraft(text, quote, tuple(conditions))


def ingest(store: PgStore, llm: FakeLlm, embedder: HashEmbedder | None = None) -> IngestService:
    return IngestService(store, llm, embedder or HashEmbedder(), MemoryAudit(), KEY)


async def admit(service: IngestService, by: CallerPrincipal | None = None, scope_type: str = "team") -> Admitted:
    result = await service.record(by or writer(), TEXT, scope_type=scope_type)
    assert isinstance(result, Admitted)
    return result


async def judge(service: IngestService, by: CallerPrincipal | None = None) -> RecordOutcome | Judged:
    return await judge_admitted(service, await admit(service, by), by)


async def judge_admitted(
    service: IngestService, admitted: Admitted, by: CallerPrincipal | None = None
) -> RecordOutcome | Judged:
    """Judge as the tool does: while holding the record's lease."""
    by = by or writer()
    async with service.holding(by, admitted.lease) as hold:
        return await service.judge(by, admitted, hold)


def proposal(result: RecordOutcome | Judged) -> Judged:
    assert isinstance(result, Judged), result
    return result


def answer_of(result: RecordOutcome | Judged) -> RecordOutcome:
    assert isinstance(result, RecordOutcome), result
    return result


def only(result: RecordOutcome | Judged) -> JudgedCandidate:
    [candidate] = proposal(result).candidates
    return candidate


def sources(seeded: Seeded, revision_id: int) -> object:
    [(found,)] = seeded.db.query(
        "SELECT source_record_ids FROM knowledge_revisions WHERE revision_id = %s", revision_id
    )
    return found


def record_states(seeded: Seeded) -> list[tuple[object, ...]]:
    return seeded.db.query("SELECT ingest_status, last_error_code, provenance FROM raw_records ORDER BY record_id")


def cached(seeded: Seeded) -> list[tuple[object, ...]]:
    found = seeded.db.query(
        "SELECT org_id, scope_type, owner_id, model, text_hmac FROM embed_cache ORDER BY created_at"
    )
    return [(*scope_and_model, bytes(digest)) for *scope_and_model, digest in found]  # pyright: ignore[reportArgumentType]


def nothing_written(seeded: Seeded, *revisions: int) -> bool:
    """No cache row, no lineage edge, and no record among the sources of the given revisions."""
    edges = seeded.db.query("SELECT 1 FROM lineage_edges")
    return (cached(seeded), edges, [sources(seeded, revision) for revision in revisions]) == (
        [],
        [],
        [[] for _ in revisions],
    )


# What the judge is shown


async def test_the_judge_is_shown_the_revisions_of_the_records_scope_nearest_first(
    store: PgStore, seeded: Seeded
) -> None:
    lunch = add_knowledge(seeded.db, TEAM_A, LUNCH_CLAIM)
    freeze = add_knowledge(seeded.db, TEAM_A, FREEZE_CLAIM)
    llm = Judge([claim()])

    _ = await judge(ingest(store, llm))

    assert llm.shown_ids() == [[freeze, lunch]]


async def test_the_judge_is_not_shown_the_callers_other_scopes(store: PgStore, seeded: Seeded) -> None:
    own = add_knowledge(seeded.db, TEAM_A, LUNCH_CLAIM)
    _ = add_knowledge(seeded.db, BOB, FREEZE_CLAIM)
    _ = add_knowledge(seeded.db, ORG, FREEZE_CLAIM)
    llm = Judge([claim()])

    _ = await judge(ingest(store, llm))

    # The nearer revisions say the same thing in scopes bob may read; only the record's own scope is compared.
    assert llm.shown_ids() == [[own]]


async def test_the_judge_is_shown_at_most_five(store: PgStore, seeded: Seeded) -> None:
    for number in range(6):
        _ = add_knowledge(seeded.db, TEAM_A, f"{FREEZE_CLAIM} in week {number}")
    llm = Judge([claim()])

    _ = await judge(ingest(store, llm))

    assert [len(shown) for shown in llm.shown_ids()] == [5]


async def test_a_shown_revision_carries_its_claim_quote_and_conditions(store: PgStore, seeded: Seeded) -> None:
    conditions = (Condition("except", "hotfix", "Hotfixes are exempt."),)
    revision = add_knowledge(seeded.db, TEAM_A, FREEZE_CLAIM, quote="No deploys on a Friday.", conditions=conditions)
    llm = Judge([claim()])

    _ = await judge(ingest(store, llm))

    [(_, existing, _, _)] = llm.shown
    assert existing == (ExistingKnowledgeBrief(revision, FREEZE_CLAIM, "No deploys on a Friday.", conditions),)


async def test_each_candidate_is_judged_against_its_own_neighbours(store: PgStore, seeded: Seeded) -> None:
    freeze = add_knowledge(seeded.db, TEAM_A, FREEZE_CLAIM)
    lunch = add_knowledge(seeded.db, TEAM_A, LUNCH_CLAIM)
    llm = Judge([claim(), claim(LUNCH, LUNCH_CLAIM)])

    _ = await judge(ingest(store, llm))

    assert [(candidate.claim_text, [b.revision_id for b in existing]) for candidate, existing, _, _ in llm.shown] == [
        (FREEZE_CLAIM, [freeze, lunch]),
        (LUNCH_CLAIM, [lunch, freeze]),
    ]


async def test_the_judge_is_told_the_scope_and_the_record(store: PgStore, seeded: Seeded) -> None:
    _ = add_knowledge(seeded.db, TEAM_A, FREEZE_CLAIM)
    llm = Judge([claim()])
    service = ingest(store, llm)
    admitted = await admit(service)

    _ = await judge_admitted(service, admitted)

    assert [(scope, record_id) for _, _, scope, record_id in llm.shown] == [(TEAM_A, admitted.record_id)]


async def test_a_candidate_is_searched_for_by_its_claim_and_conditions(store: PgStore, seeded: Seeded) -> None:
    conditions = (Condition("except", "hotfix", HOTFIX),)
    embedder = Embedder()
    _ = add_knowledge(seeded.db, TEAM_A, FREEZE_CLAIM)

    _ = await judge(ingest(store, Judge([claim(conditions=conditions), claim(LUNCH, LUNCH_CLAIM)]), embedder))

    passages = [passage_of(FREEZE_CLAIM, conditions), passage_of(LUNCH_CLAIM)]
    assert (embedder.queries, embedder.passages) == (passages, [passages])


async def test_a_scope_with_no_knowledge_makes_every_candidate_new_without_asking_the_judge(
    store: PgStore, seeded: Seeded
) -> None:
    # The seed's revision of the scope has no vector: nothing there can be the same, updated or contradicted.
    llm = Judge([claim()], says("contradict"))

    result = only(await judge(ingest(store, llm)))

    assert (llm.shown, result.comparison, result.read_revision_ids, result.target) == (
        [],
        LlmComparisonResult("new", None, 1.0, None, True, "unrelated"),
        (),
        None,
    )


# What a judged record hands on


async def test_a_judged_candidate_names_the_revisions_the_judge_read_and_the_one_it_chose(
    store: PgStore, seeded: Seeded
) -> None:
    freeze = add_knowledge(seeded.db, TEAM_A, FREEZE_CLAIM)
    lunch = add_knowledge(seeded.db, TEAM_A, LUNCH_CLAIM)
    update = LlmComparisonResult("update", freeze, 0.9, None, True, "exact_match")

    result = only(await judge(ingest(store, Judge([claim()], says("update")))))

    assert (result.comparison, result.read_revision_ids, result.target) == (
        update,
        (freeze, lunch),
        ExistingKnowledgeBrief(freeze, FREEZE_CLAIM, FREEZE_CLAIM, ()),
    )


async def test_a_judged_candidate_keeps_what_the_gate_found(store: PgStore, seeded: Seeded) -> None:
    service = ingest(store, Judge([claim(conditions=[Condition("except", "hotfix", "Not in the text.")])]))
    admitted = await admit(service)

    result = only(await judge_admitted(service, admitted))

    assert (result.candidate, result.candidate.conditions_quoted) == (admitted.candidates[0], False)


async def test_a_judged_record_pins_the_release_it_was_judged_at(store: PgStore, seeded: Seeded) -> None:
    result = proposal(await judge(ingest(store, Judge([claim()]))))

    with psycopg.connect(seeded.db.migrator_url) as conn:
        assert result.base_release_id == current_release(conn, "acme-org")


async def test_a_judged_record_carries_its_scope_the_judge_version_and_the_unclaimed_sentences(
    store: PgStore,
) -> None:
    result = proposal(await judge(ingest(store, Judge([claim()], unclaimed=[LUNCH]))))

    assert (result.scope, result.judge_version, result.unclaimed_sentences) == (TEAM_A, "fake", (LUNCH,))


async def test_a_judged_record_is_handed_on_with_a_fresh_lease(store: PgStore, seeded: Seeded) -> None:
    service = ingest(store, Judge([claim()]))
    admitted = await admit(service)

    result = proposal(await judge_admitted(service, admitted))

    held = seeded.db.query("SELECT record_id, next_retry_at, ingest_status FROM raw_records")
    assert result.lease != admitted.lease
    assert held == [(admitted.record_id, result.lease.until, "collected")]


async def test_the_passage_of_a_proposed_candidate_is_cached_for_the_confirm(store: PgStore, seeded: Seeded) -> None:
    conditions = (Condition("except", "hotfix", HOTFIX),)
    service = ingest(store, Judge([claim(conditions=conditions)]))
    admitted = await admit(service)

    _ = await judge_admitted(service, admitted)

    digest = embed_text_hmac(KEY.secret, passage_of(FREEZE_CLAIM, conditions))
    edges = seeded.db.query("SELECT artifact_type, input_type, input_id FROM lineage_edges")
    assert cached(seeded) == [("acme-org", "team", "team-a", HASH_MODEL, digest)]
    assert edges == [("embed_cache", "record", str(admitted.record_id))]


async def test_neighbours_and_cached_vectors_are_those_of_the_passage_model(store: PgStore, seeded: Seeded) -> None:
    """A query is embedded by its own model, into the space of the passage model's vectors. The stored vectors and
    the cache are keyed by the passage model, so that is the one to search and to cache under."""
    embedder = Embedder()
    embedder.query_model = "hash-1024-query"
    revision = add_knowledge(seeded.db, TEAM_A, LUNCH_CLAIM)
    llm = Judge([claim()], says("update"))

    _ = await judge(ingest(store, llm, embedder))

    assert (llm.shown_ids(), [model for _, _, _, model, _ in cached(seeded)]) == ([[revision]], [HASH_MODEL])


class CapabilitySpy:
    """The store, noting the internal capability each write transaction was opened with."""

    def __init__(self, store: PgStore) -> None:
        self._store: PgStore = store
        self.capabilities: list[InternalCapability | None] = []
        self.read = store.read

    def write_tx(
        self,
        caller: CallerPrincipal,
        *,
        admin_review: bool = False,
        internal_capability: InternalCapability | None = None,
    ) -> AbstractAsyncContextManager[PgUnitOfWork]:
        self.capabilities.append(internal_capability)
        return self._store.write_tx(caller, admin_review=admin_review, internal_capability=internal_capability)


async def judged_with_spy(store: PgStore, answer: Answer) -> list[InternalCapability | None]:
    spy = CapabilitySpy(store)
    service = IngestService(spy, Judge([claim()], answer), HashEmbedder(), MemoryAudit(), KEY)
    admitted = await admit(service)
    spy.capabilities.clear()
    _ = await judge_admitted(service, admitted)
    return spy.capabilities


async def test_a_judging_that_attaches_asks_for_the_capability_in_the_callers_org(
    store: PgStore, seeded: Seeded
) -> None:
    _ = revision_saying(seeded, FREEZE_CLAIM, FREEZE)

    assert await judged_with_spy(store, says("same")) == [InternalCapability("dedup_attach", "acme-org", "same_quote")]


async def test_a_judging_that_attaches_nothing_asks_for_no_capability(store: PgStore, seeded: Seeded) -> None:
    _ = revision_saying(seeded, FREEZE_CLAIM, FREEZE)

    assert await judged_with_spy(store, says("update")) == [None]


# The value-preservation gate


def revision_saying(seeded: Seeded, claim_text: str, quote: str, conditions: Sequence[Condition] = ()) -> int:
    return add_knowledge(seeded.db, TEAM_A, claim_text, quote=quote, conditions=conditions)


@pytest.mark.parametrize("verdict", ["update", "contradict", "same"])
async def test_a_candidate_that_changes_a_value_of_its_target_is_marked(
    store: PgStore, seeded: Seeded, verdict: Verdict
) -> None:
    _ = revision_saying(seeded, "Deploys freeze on Thursdays", "Deploys freeze on Thursdays.")

    result = only(await judge(ingest(store, Judge([claim()], says(verdict)))))

    assert result.value_changed is True


@pytest.mark.parametrize("verdict", ["update", "contradict", "same"])
async def test_a_candidate_that_keeps_the_values_of_its_target_is_not_marked(
    store: PgStore, seeded: Seeded, verdict: Verdict
) -> None:
    _ = revision_saying(seeded, "On Fridays every deploy is frozen", "Every deploy is frozen on Fridays.")

    result = only(await judge(ingest(store, Judge([claim()], says(verdict)))))

    assert result.value_changed is False


@pytest.mark.parametrize(
    ("candidate_conditions", "target_conditions"),
    [
        ([Condition("except", "hotfix", HOTFIX)], []),
        ([], [Condition("except", "hotfix", HOTFIX)]),
    ],
    ids=["added", "dropped"],
)
async def test_the_condition_quotes_of_both_sides_count_as_values(
    store: PgStore, seeded: Seeded, candidate_conditions: list[Condition], target_conditions: list[Condition]
) -> None:
    _ = revision_saying(seeded, FREEZE_CLAIM, FREEZE, target_conditions)

    result = only(await judge(ingest(store, Judge([claim(conditions=candidate_conditions)], says("update")))))

    # HOTFIX holds the word "exception", an exception marker only one side has.
    assert result.value_changed is True


@pytest.mark.parametrize(
    ("claim_text", "quote"),
    [("Deploys freeze on Thursdays", FREEZE), (FREEZE_CLAIM, "Deploys freeze on Thursdays.")],
    ids=["in-the-claim", "in-the-quote"],
)
async def test_a_value_that_one_text_of_the_target_states_otherwise_is_a_change(
    store: PgStore, seeded: Seeded, claim_text: str, quote: str
) -> None:
    _ = revision_saying(seeded, claim_text, quote)

    result = only(await judge(ingest(store, Judge([claim()], says("update")))))

    assert result.value_changed is True


async def test_a_mark_that_goes_from_a_condition_and_comes_in_the_claim_is_a_change(
    store: PgStore, seeded: Seeded
) -> None:
    _ = revision_saying(seeded, FREEZE_CLAIM, FREEZE, [Condition("except", "hotfix", HOTFIX)])
    absorbed = claim(text=f"{FREEZE_CLAIM}, hotfixes are the exception")

    result = only(await judge(ingest(store, Judge([absorbed], says("update")))))

    # Counted over all its texts, each side states "exception" once: the claim is compared with the claim, the quote
    # with the quote and the condition quotes with the condition quotes.
    assert result.value_changed is True


async def test_a_deleted_candidate_is_not_checked_for_values(store: PgStore, seeded: Seeded) -> None:
    _ = revision_saying(seeded, "Deploys freeze on Thursdays", "Deploys freeze on Thursdays.")

    result = only(await judge(ingest(store, Judge([claim()], says("deleted")))))

    assert (result.target is not None, result.value_changed) == (True, False)


# A target the judge was not shown


@pytest.mark.parametrize("scope", [ORG, TEAM_B, GLOBEX_TEAM_A], ids=["own-org", "another-team", "another-org"])
@pytest.mark.parametrize("flagged", [True, False], ids=["flagged", "not-flagged"])
async def test_a_target_the_judge_was_not_shown_is_never_read_or_attached(
    store: PgStore, seeded: Seeded, scope: ScopeRef, flagged: bool
) -> None:
    """The judge names a revision of another scope that quotes the same words. Whether or not the port flags the
    answer, the candidate gets nothing of that revision and goes to a person."""
    _ = add_knowledge(seeded.db, TEAM_A, LUNCH_CLAIM)
    elsewhere = add_knowledge(seeded.db, scope, FREEZE_CLAIM, quote=FREEZE)
    answer = says("same", target=elsewhere, inconsistency="unread_target" if flagged else None)

    result = only(await judge(ingest(store, Judge([claim()], answer))))

    assert (result.target, result.value_changed, sources(seeded, elsewhere)) == (None, False, [])


# A record that only repeats a revision


async def test_a_same_candidate_with_the_same_quote_joins_the_sources_of_the_revision(
    store: PgStore, seeded: Seeded
) -> None:
    revision = revision_saying(seeded, "No deploys at the end of the week", FREEZE)
    service = ingest(store, Judge([claim()], says("same")))
    admitted = await admit(service)

    result = await judge_admitted(service, admitted)

    assert result == RecordOutcome("dedup_attached", admitted.record_id)
    assert sources(seeded, revision) == [admitted.record_id]


async def test_an_attached_record_is_judged_and_caches_nothing(store: PgStore, seeded: Seeded) -> None:
    _ = revision_saying(seeded, FREEZE_CLAIM, FREEZE)

    _ = await judge(ingest(store, Judge([claim()], says("same"))))

    assert record_states(seeded) == [("judged", None, {"dedup_attached": True})]
    assert (cached(seeded), seeded.db.query("SELECT 1 FROM lineage_edges")) == ([], [])


async def test_quotes_that_differ_only_in_white_space_are_the_same_quote(store: PgStore, seeded: Seeded) -> None:
    revision = revision_saying(seeded, FREEZE_CLAIM, "  Deploys freeze\n on   Fridays. ")

    result = await judge(ingest(store, Judge([claim()], says("same"))))

    assert (answer_of(result).outcome, len(sources(seeded, revision))) == ("dedup_attached", 1)  # pyright: ignore[reportArgumentType]


async def test_the_same_text_sent_again_is_answered_as_attached_without_another_model_call(
    store: PgStore, seeded: Seeded
) -> None:
    revision = revision_saying(seeded, FREEZE_CLAIM, FREEZE)
    llm = Judge([claim()], says("same"))
    service = ingest(store, llm)
    first = answer_of(await judge(service))
    calls = list(llm.calls)

    again = await service.record(writer(), TEXT)

    assert (again, llm.calls, sources(seeded, revision)) == (first, calls, [first.record_id])


@pytest.mark.parametrize(
    "quote", ["Deploys freeze on Fridays", "deploys freeze on Fridays.", "Deploys freeze on Friday."]
)
async def test_a_same_candidate_with_another_quote_is_left_for_a_person(
    store: PgStore, seeded: Seeded, quote: str
) -> None:
    revision = revision_saying(seeded, FREEZE_CLAIM, quote)

    result = only(await judge(ingest(store, Judge([claim()], says("same")))))

    assert (result.comparison.verdict, sources(seeded, revision)) == ("same", [])
    assert [state for state, _, _ in record_states(seeded)] == ["collected"]


EXCEPT_HOTFIXES = (Condition("except", "hotfix", HOTFIX),)


async def test_a_same_candidate_that_states_the_revisions_conditions_in_the_same_words_joins_its_sources(
    store: PgStore, seeded: Seeded
) -> None:
    # Another key and value for the condition: they are the extraction's words, and only the quote is the text's.
    revision = revision_saying(seeded, FREEZE_CLAIM, FREEZE, [Condition("unless", "a hotfix", f" {HOTFIX}\n")])

    result = await judge(ingest(store, Judge([claim(conditions=EXCEPT_HOTFIXES)], says("same"))))

    assert (answer_of(result).outcome, len(sources(seeded, revision))) == ("dedup_attached", 1)  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize(
    ("stated", "stored"),
    [((), EXCEPT_HOTFIXES), (EXCEPT_HOTFIXES, ()), (EXCEPT_HOTFIXES, (Condition("except", "hotfix", LUNCH),))],
    ids=["drops-one", "adds-one", "states-another"],
)
async def test_a_same_candidate_with_other_conditions_than_the_revision_is_left_for_a_person(
    store: PgStore, seeded: Seeded, stated: tuple[Condition, ...], stored: tuple[Condition, ...]
) -> None:
    revision = revision_saying(seeded, FREEZE_CLAIM, FREEZE, stored)

    # The judge calls the conditions preserved; what each side quotes decides.
    result = only(await judge(ingest(store, Judge([claim(conditions=stated)], says("same")))))

    assert (result.comparison.verdict, sources(seeded, revision)) == ("same", [])
    assert [state for state, _, _ in record_states(seeded)] == ["collected"]


async def test_a_same_candidate_whose_conditions_the_judge_calls_changed_is_left_for_a_person(
    store: PgStore, seeded: Seeded
) -> None:
    revision = revision_saying(seeded, FREEZE_CLAIM, FREEZE, EXCEPT_HOTFIXES)
    judge_says = says("same", conditions_preserved=False)

    result = only(await judge(ingest(store, Judge([claim(conditions=EXCEPT_HOTFIXES)], judge_says))))

    assert (result.comparison.conditions_preserved, sources(seeded, revision)) == (False, [])
    assert [state for state, _, _ in record_states(seeded)] == ["collected"]


@pytest.mark.parametrize("verdict", ["update", "contradict", "deleted", "new"])
async def test_only_a_same_verdict_attaches(store: PgStore, seeded: Seeded, verdict: Verdict) -> None:
    revision = revision_saying(seeded, FREEZE_CLAIM, FREEZE)

    result = only(await judge(ingest(store, Judge([claim()], says(verdict)))))

    assert (result.comparison.verdict, sources(seeded, revision)) == (verdict, [])


async def test_an_inconsistent_same_answer_does_not_attach(store: PgStore, seeded: Seeded) -> None:
    revision = revision_saying(seeded, FREEZE_CLAIM, FREEZE)
    answer = says("same", inconsistency="duplicate_target")

    result = only(await judge(ingest(store, Judge([claim()], answer))))

    assert (result.comparison.inconsistency, sources(seeded, revision)) == ("duplicate_target", [])


async def test_a_candidate_that_failed_the_gate_does_not_attach(store: PgStore, seeded: Seeded) -> None:
    # The revision states the condition in the same words, so nothing but the gate keeps the candidate from it.
    unstated = [Condition("except", "hotfix", "Not in the text.")]
    revision = revision_saying(seeded, FREEZE_CLAIM, FREEZE, unstated)

    result = only(await judge(ingest(store, Judge([claim(conditions=unstated)], says("same")))))

    # A person has to see a candidate whose condition the text does not state, whatever the judge says of it.
    assert (result.candidate.conditions_quoted, sources(seeded, revision)) == (False, [])


async def test_a_record_with_one_candidate_left_keeps_only_that_one_for_the_proposal(
    store: PgStore, seeded: Seeded
) -> None:
    revision = revision_saying(seeded, FREEZE_CLAIM, FREEZE)
    answers = by_claim({FREEZE_CLAIM: says("same"), LUNCH_CLAIM: NEW})
    service = ingest(store, Judge([claim(), claim(LUNCH, LUNCH_CLAIM)], answers))
    admitted = await admit(service)

    result = only(await judge_admitted(service, admitted))

    assert (result.candidate.draft.claim_text, sources(seeded, revision)) == (LUNCH_CLAIM, [admitted.record_id])
    assert [state for state, _, _ in record_states(seeded)] == ["collected"]
    # The attached candidate needs no vector at a confirm, so only the proposed one is cached.
    assert [digest for *_, digest in cached(seeded)] == [embed_text_hmac(KEY.secret, passage_of(LUNCH_CLAIM))]


async def test_two_candidates_that_repeat_two_revisions_attach_to_both(store: PgStore, seeded: Seeded) -> None:
    freeze = revision_saying(seeded, FREEZE_CLAIM, FREEZE)
    lunch = revision_saying(seeded, LUNCH_CLAIM, LUNCH)
    service = ingest(store, Judge([claim(), claim(LUNCH, LUNCH_CLAIM)], says("same")))
    admitted = await admit(service)

    result = await judge_admitted(service, admitted)

    assert answer_of(result).outcome == "dedup_attached"
    assert (sources(seeded, freeze), sources(seeded, lunch)) == ([admitted.record_id], [admitted.record_id])


async def test_a_revision_that_is_replaced_while_the_judge_answers_is_left_for_a_person(
    store: PgStore, seeded: Seeded
) -> None:
    revision = revision_saying(seeded, FREEZE_CLAIM, FREEZE)

    def retract() -> None:
        seeded.db.execute("UPDATE knowledge_revisions SET status = 'retracted' WHERE revision_id = %s", revision)

    result = only(await judge(ingest(store, Judge([claim()], says("same"), before_answer=retract))))

    # The answer was about a revision that is no longer current: the proposal keeps it, for a confirm to find stale.
    assert (result.comparison.target_revision_id, sources(seeded, revision)) == (revision, [])
    assert [state for state, _, _ in record_states(seeded)] == ["collected"]


# Candidates that name one revision


def inconsistencies(result: RecordOutcome | Judged) -> list[Inconsistency | None]:
    return [candidate.comparison.inconsistency for candidate in proposal(result).candidates]


@pytest.mark.parametrize(
    ("first", "second"), [("same", "update"), ("update", "same"), ("update", "contradict"), ("deleted", "update")]
)
async def test_candidates_that_name_one_revision_are_marked_and_none_is_attached(
    store: PgStore, seeded: Seeded, first: Verdict, second: Verdict
) -> None:
    revision = revision_saying(seeded, FREEZE_CLAIM, FREEZE)
    answers = by_claim({FREEZE_CLAIM: says(first), LUNCH_CLAIM: says(second)})

    result = await judge(ingest(store, Judge([claim(), claim(LUNCH, LUNCH_CLAIM)], answers)))

    # A proposal that held both would apply one and drop the other without a word. Attaching the one that repeats
    # the revision first would leave the other looking like the only candidate that names it.
    assert inconsistencies(result) == ["duplicate_target", "duplicate_target"]
    assert sources(seeded, revision) == []


FREEZE_AGAIN = "No deploys at the end of the week"  # another claim drawn from the FREEZE quote
TWICE = [claim(), claim(text=FREEZE_AGAIN)]


async def test_candidates_that_all_repeat_one_revision_attach_the_record_to_it_once(
    store: PgStore, seeded: Seeded
) -> None:
    revision = revision_saying(seeded, FREEZE_CLAIM, FREEZE)
    service = ingest(store, Judge(TWICE, says("same")))
    admitted = await admit(service)

    result = await judge_admitted(service, admitted)

    # Attaching drops neither candidate, so a proposal would leave a person nothing to decide.
    assert (answer_of(result).outcome, sources(seeded, revision)) == ("dedup_attached", [admitted.record_id])


async def test_candidates_that_repeat_one_revision_that_was_replaced_meanwhile_are_marked(
    store: PgStore, seeded: Seeded
) -> None:
    revision = revision_saying(seeded, FREEZE_CLAIM, FREEZE)

    def retract() -> None:
        seeded.db.execute("UPDATE knowledge_revisions SET status = 'retracted' WHERE revision_id = %s", revision)

    result = await judge(ingest(store, Judge(TWICE, says("same"), before_answer=retract)))

    # Neither was attached, so the proposal holds two candidates for one revision after all.
    assert (inconsistencies(result), sources(seeded, revision)) == (["duplicate_target", "duplicate_target"], [])


async def test_a_candidate_that_changes_a_revision_keeps_those_that_repeat_it_from_attaching(
    store: PgStore, seeded: Seeded
) -> None:
    revision = revision_saying(seeded, FREEZE_CLAIM, FREEZE)
    answers = by_claim({FREEZE_CLAIM: says("same"), FREEZE_AGAIN: says("same"), LUNCH_CLAIM: says("update")})

    result = await judge(ingest(store, Judge([*TWICE, claim(LUNCH, LUNCH_CLAIM)], answers)))

    assert (inconsistencies(result), sources(seeded, revision)) == (["duplicate_target"] * 3, [])


async def test_a_candidate_whose_inconsistent_answer_names_a_revision_keeps_one_that_repeats_it_from_attaching(
    store: PgStore, seeded: Seeded
) -> None:
    revision = revision_saying(seeded, FREEZE_CLAIM, FREEZE)
    answers = by_claim({FREEZE_CLAIM: says("same"), LUNCH_CLAIM: says("new", inconsistency="new_with_target")})

    result = await judge(ingest(store, Judge([claim(), claim(LUNCH, LUNCH_CLAIM)], answers)))

    assert (inconsistencies(result), sources(seeded, revision)) == (["duplicate_target", "new_with_target"], [])


@pytest.mark.parametrize(
    ("flag", "marks"),
    [("unread_target", ["duplicate_target", "unread_target"]), (None, ["duplicate_target", "duplicate_target"])],
    ids=["flagged", "not-flagged"],
)
async def test_a_candidate_that_names_a_revision_it_was_not_shown_keeps_one_that_repeats_it_from_attaching(
    store: PgStore, seeded: Seeded, flag: Inconsistency | None, marks: list[Inconsistency]
) -> None:
    """The Upstage adapter flags such an answer unread_target, and it keeps that mark. Whether or not the port flags
    it, the id an answer gives is what names a revision: the two candidates go to a person together."""
    revision = revision_saying(seeded, FREEZE_CLAIM, FREEZE)
    for week in range(5):
        _ = add_knowledge(seeded.db, TEAM_A, f"{LUNCH_CLAIM} in week {week}")  # nearer to the lunch claim
    unread = says("update", target=revision, inconsistency=flag)
    llm = Judge([claim(), claim(LUNCH, LUNCH_CLAIM)], by_claim({FREEZE_CLAIM: says("same"), LUNCH_CLAIM: unread}))

    result = await judge(ingest(store, llm))

    [_, shown_for_lunch] = llm.shown_ids()
    assert revision not in shown_for_lunch
    assert (inconsistencies(result), sources(seeded, revision)) == (marks, [])


async def test_an_answer_that_was_inconsistent_already_keeps_its_own_mark(store: PgStore, seeded: Seeded) -> None:
    _ = revision_saying(seeded, FREEZE_CLAIM, FREEZE)
    answers = by_claim({FREEZE_CLAIM: says("new", inconsistency="new_with_target"), LUNCH_CLAIM: says("update")})

    result = await judge(ingest(store, Judge([claim(), claim(LUNCH, LUNCH_CLAIM)], answers)))

    assert inconsistencies(result) == ["new_with_target", "duplicate_target"]


async def test_candidates_that_name_different_revisions_are_not_marked(store: PgStore, seeded: Seeded) -> None:
    _ = revision_saying(seeded, FREEZE_CLAIM, FREEZE)
    _ = revision_saying(seeded, LUNCH_CLAIM, LUNCH)

    result = await judge(ingest(store, Judge([claim(), claim(LUNCH, LUNCH_CLAIM)], says("update"))))

    assert inconsistencies(result) == [None, None]


async def test_candidates_that_name_no_revision_are_not_marked(store: PgStore, seeded: Seeded) -> None:
    _ = revision_saying(seeded, FREEZE_CLAIM, FREEZE)

    result = await judge(ingest(store, Judge([claim(), claim(LUNCH, LUNCH_CLAIM)], NEW)))

    assert inconsistencies(result) == [None, None]


# A request that lost its record while judging


def take_over(seeded: Seeded) -> Callable[[], None]:
    """Another request takes the record over: the lease the judging request holds no longer matches."""

    def change_the_lease() -> None:
        seeded.db.execute("UPDATE raw_records SET next_retry_at = now() + interval '7 minutes'")

    return change_the_lease


@pytest.mark.parametrize("answer", [says("same"), says("update")], ids=["would-attach", "would-propose"])
async def test_a_request_whose_record_was_taken_over_writes_nothing(
    store: PgStore, seeded: Seeded, answer: Answer
) -> None:
    revision = revision_saying(seeded, FREEZE_CLAIM, FREEZE)
    service = ingest(store, Judge([claim()], answer, before_answer=take_over(seeded)))
    admitted = await admit(service)

    result = await judge_admitted(service, admitted)

    assert result == RecordOutcome("queued_for_judging", admitted.record_id)
    assert nothing_written(seeded, revision)
    assert record_states(seeded) == [("collected", None, {})]


# Two records judged at once


async def test_two_records_that_cache_the_same_passages_in_opposite_orders_both_end(
    seeded: Seeded, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Were the passages cached in the order of the candidates, each request would hold the row the other waits
    for. After its first row, each request here waits until the other has written its first or waits for a lock."""
    real = PgEmbedCache.put
    wrote_first: set[object] = set()

    async def put_and_meet(self: PgEmbedCache, *args: object, **kwargs: object) -> bool:
        stored = await real(self, *args, **kwargs)  # pyright: ignore[reportArgumentType]
        task = anyio.get_current_task().id
        if task not in wrote_first:
            wrote_first.add(task)
            await wait_for(lambda: len(wrote_first) == 2 or app_backends_waiting_on_a_lock(seeded.db) > 0)
        return stored

    monkeypatch.setattr(PgEmbedCache, "put", put_and_meet)
    freeze, lunch = claim(), claim(LUNCH, LUNCH_CLAIM)
    judged: dict[str, RecordOutcome | Judged] = {}

    async def send(name: str, store: PgStore, text: str, claims: Sequence[ExtractedClaimDraft]) -> None:
        service = ingest(store, Judge(claims))
        admitted = await service.record(writer(), text)
        assert isinstance(admitted, Admitted)
        judged[name] = await judge_admitted(service, admitted)

    # A lock wait long enough for the request that waits for the other's row to get it.
    async with open_store(seeded.db.app_url, replace(TEST_SETTINGS, lock_timeout_s=5.0)) as (store, _):
        with anyio.fail_after(20):
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(send, "one", store, TEXT, [freeze, lunch])
                tasks.start_soon(send, "other", store, f"{LUNCH} {FREEZE}", [lunch, freeze])

    # Each request hands its candidates on in the order it judged them; only the cache is written in key order.
    assert {
        name: [c.candidate.draft.claim_text for c in proposal(result).candidates] for name, result in judged.items()
    } == {
        "one": [FREEZE_CLAIM, LUNCH_CLAIM],
        "other": [LUNCH_CLAIM, FREEZE_CLAIM],
    }
    assert len(cached(seeded)) == 2


# A request cancelled while judging


async def cancel_during_the_renewal(
    service: IngestService, admitted: Admitted, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Judge admitted and cancel the request 0.2 s after its lease was renewed, while the COMMIT of that transaction
    waits on the slow trigger."""
    real = PgRecords.renew
    committing = anyio.Event()

    async def then_commit(self: PgRecords, lease: Lease) -> Lease | None:
        renewed = await real(self, lease)
        committing.set()
        return renewed

    monkeypatch.setattr(PgRecords, "renew", then_commit)
    with anyio.fail_after(10):
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(judge_admitted, service, admitted)
            await committing.wait()
            await anyio.sleep(0.2)
            tasks.cancel_scope.cancel()
    monkeypatch.setattr(PgRecords, "renew", real)


LEASE_STATE = "SELECT ingest_status, next_retry_at <= now() FROM raw_records"  # (status, whether the lease has ended)


async def test_a_cancel_during_the_commit_that_renews_the_lease_still_ends_it(
    store: PgStore, seeded: Seeded, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = ingest(store, Judge([claim()]))
    admitted = await admit(service)
    slow_commits_of(seeded, "UPDATE")

    await cancel_during_the_renewal(service, admitted, monkeypatch)

    assert seeded.db.query(LEASE_STATE) == [("collected", True)]


async def test_a_cancel_during_a_renewal_commit_that_fails_ends_the_lease_held_before(
    store: PgStore, seeded: Seeded, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = ingest(store, Judge([claim()]))
    admitted = await admit(service)
    slow_commits_of(seeded, "UPDATE", then_fail=True)

    await cancel_during_the_renewal(service, admitted, monkeypatch)

    assert seeded.db.query(LEASE_STATE) == [("collected", True)]
    assert nothing_written(seeded)


# A model call that fails


@pytest.mark.parametrize("reason", FAILURES)
@pytest.mark.parametrize("call", ["passages", "query"])
async def test_a_failed_embedding_leaves_the_record_waiting_for_judging(
    store: PgStore, seeded: Seeded, call: Literal["passages", "query"], reason: LlmFailureReason
) -> None:
    revision = revision_saying(seeded, FREEZE_CLAIM, FREEZE)
    llm = Judge([claim()], says("same"))
    service = ingest(store, llm, Embedder(failing=(call, reason)))
    admitted = await admit(service)

    result = await judge_admitted(service, admitted)

    assert result == RecordOutcome("queued_for_judging", admitted.record_id, reason=QUEUED[reason])  # pyright: ignore[reportArgumentType]
    assert (record_states(seeded), llm.shown) == ([("judging_pending", reason, {})], [])
    assert nothing_written(seeded, revision)


@pytest.mark.parametrize("reason", FAILURES)
async def test_a_failed_judgement_leaves_the_record_waiting_for_judging(
    store: PgStore, seeded: Seeded, reason: LlmFailureReason
) -> None:
    revision = revision_saying(seeded, FREEZE_CLAIM, FREEZE)
    service = ingest(store, Judge([claim()], says("same"), failing=reason))
    admitted = await admit(service)

    result = await judge_admitted(service, admitted)

    assert result == RecordOutcome("queued_for_judging", admitted.record_id, reason=QUEUED[reason])  # pyright: ignore[reportArgumentType]
    assert record_states(seeded) == [("judging_pending", reason, {})]
    assert nothing_written(seeded, revision)


async def test_a_judgement_that_fails_after_another_succeeded_writes_nothing_of_either(
    store: PgStore, seeded: Seeded
) -> None:
    revision = revision_saying(seeded, FREEZE_CLAIM, FREEZE)

    def fail_on_the_second(
        candidate: ExtractedClaimDraft, existing: Sequence[ExistingKnowledgeBrief]
    ) -> LlmComparisonResult:
        if candidate.claim_text == LUNCH_CLAIM:
            raise LlmUnavailableError("llm_error", "fake")
        return says("same")(candidate, existing)

    result = await judge(ingest(store, Judge([claim(), claim(LUNCH, LUNCH_CLAIM)], fail_on_the_second)))

    # The first candidate would have been attached. Nothing is kept of a record whose judging did not end.
    assert answer_of(result).reason == "llm_unavailable"
    assert nothing_written(seeded, revision)


async def test_a_failure_in_a_request_whose_record_was_taken_over_changes_nothing(
    store: PgStore, seeded: Seeded
) -> None:
    _ = revision_saying(seeded, FREEZE_CLAIM, FREEZE)
    service = ingest(store, Judge([claim()], failing="llm_error", before_answer=take_over(seeded)))
    admitted = await admit(service)

    result = await judge_admitted(service, admitted)

    assert result == RecordOutcome("queued_for_judging", admitted.record_id)
    assert record_states(seeded) == [("collected", None, {})]


# A model call the request has too little time left for


@pytest.mark.parametrize("refused", ["passages", "query", "judge"])
async def test_a_call_refused_for_too_little_time_ends_the_lease_and_queues_nothing(
    store: PgStore, seeded: Seeded, refused: Literal["passages", "query", "judge"]
) -> None:
    revision = revision_saying(seeded, FREEZE_CLAIM, FREEZE)
    llm = Judge([claim()], says("same"), failing="no_time" if refused == "judge" else None)
    service = ingest(store, llm, Embedder(failing=None if refused == "judge" else (refused, "no_time")))
    admitted = await admit(service)

    with pytest.raises(DureError) as e:
        _ = await judge_admitted(service, admitted)

    # Not queued: the provider did not fail, so the same text sent again takes the record over at once.
    assert e.value.error_code == "NOT_ENOUGH_TIME"
    assert seeded.db.query(LEASE_STATE) == [("collected", True)]
    assert (record_states(seeded), nothing_written(seeded, revision)) == ([("collected", None, {})], True)


# Every bucket


WRITES: list[tuple[CallerPrincipal, ScopeType]] = [
    (replace(c, scopes=ALL_WRITES), kind)
    for c in callers()
    for kind in ("personal", "team", "org")
    if may_write(c, kind)
]


@pytest.mark.parametrize(
    ("by", "kind"), WRITES, ids=[f"{c.org_id}-{c.principal_id}-{c.role}-{kind}" for c, kind in WRITES]
)
async def test_the_judge_is_shown_only_the_bucket_the_record_goes_to(
    store: PgStore, seeded: Seeded, by: CallerPrincipal, kind: ScopeType
) -> None:
    """Every bucket of the seed holds one indexed revision, so a search that left the record's scope would show the
    judge a neighbour from another bucket: of the caller's other scopes, of another team or of the other org."""
    index_seeded(seeded.db)
    bucket = own_scope(by, kind)
    llm = Judge([claim()], says("update"))
    service = ingest(store, llm)
    admitted = await service.record(by, TEXT, scope_type=kind)
    assert isinstance(admitted, Admitted)

    result = only(await judge_admitted(service, admitted, by))

    said = f"{bucket.org_id}/{bucket.scope_type}/{bucket.owner_id}"
    own = ExistingKnowledgeBrief(seeded.revisions[bucket], said, said, ())
    assert [(existing, scope) for _, existing, scope, _ in llm.shown] == [((own,), bucket)]
    assert (result.read_revision_ids, result.target) == ((own.revision_id,), own)


# What judging hands on


def test_a_judged_record_with_no_candidate_left_is_not_handed_on() -> None:
    """A record whose candidates all joined a revision ends there. Handed on, it would be stored as a proposal of
    nothing."""
    lease = Lease(7, datetime(2026, 1, 1, tzinfo=UTC))

    with pytest.raises(ValueError, match="a judged record has no candidate left for a proposal"):
        _ = Judged(lease, TEAM_A, 1, "fake@x1+j1", (), (), "fake@x1", "test-key-1")
