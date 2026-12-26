"""Making the proposal of a judged record: the candidates and the change set it stores, the answer it gives, and the
answer the same text gets when it is sent again. On the database."""

import json
import logging
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime

import anyio
import pytest

from dure_mem.app.candidates import CandidateView
from dure_mem.app.ingest_service import (
    Admitted,
    GatedCandidate,
    IngestService,
    Judged,
    JudgedCandidate,
    RecordOutcome,
    decision_answer,
)
from dure_mem.app.proposal_service import propose
from dure_mem.domain.models import CallerPrincipal, Condition, HmacKey, ScopeRef
from dure_mem.domain.proposals import Verdict
from dure_mem.domain.text_norm import (
    DiffCondition,
    DiffItem,
    DiffSubject,
    JsonValue,
    diff_hash_text,
    diff_hmac,
    diff_payload,
    quote_norm_hmac,
)
from dure_mem.domain.tokens import Scope
from dure_mem.errors import LockTimeoutError
from dure_mem.infra.hash_embedder import HashEmbedder
from dure_mem.infra.postgres.repos import PgProposals
from dure_mem.infra.postgres.uow import PgStore
from dure_mem.infra.upstage.fake import FakeLlm
from dure_mem.ports.llm import (
    ExistingKnowledgeBrief,
    ExtractedClaimDraft,
    Inconsistency,
    LlmComparisonResult,
)
from dure_mem.ports.store import Lease, NewProposal, Proposal, Waiting
from tests.auth_world import MemoryAudit
from tests.knowledge_db import add_knowledge, index_seeded
from tests.proposal_db import DIFF_HMAC, KEY, TEAM_A, TEXT, base, change_sets, leased, seed_change_set
from tests.store_db import (
    MEMBERS,
    Seeded,
    app_backends_waiting_on_a_lock,
    buckets,
    caller,
    table_locked,
    wait_for,
)

pytestmark = pytest.mark.anyio

DIFF_KEY = HmacKey("test-diff-key-1", b"d" * 32)
ALL_WRITES: frozenset[Scope] = frozenset(
    {"memory:read", "memory:write:personal", "memory:write:team", "memory:write:org"}
)

FREEZE = "Deploys freeze on Fridays."
LUNCH = "Lunch is at noon."
HOTFIX = "Hotfixes are the exception."
FREEZE_CLAIM = "Deploys freeze on Fridays"
LUNCH_CLAIM = "Lunch is at noon"
EXCEPT = Condition("except", "hotfix", HOTFIX)

THURSDAYS = "Deploys freeze on Thursdays."  # what a revision of the scope says


def brief(revision_id: int, quote: str = THURSDAYS) -> ExistingKnowledgeBrief:
    return ExistingKnowledgeBrief(revision_id, quote.rstrip("."), quote, ())


def candidate(  # noqa: PLR0913 - one argument for each thing a test varies
    quote: str = FREEZE,
    claim: str = FREEZE_CLAIM,
    *,
    verdict: Verdict = "new",
    target: ExistingKnowledgeBrief | None = None,
    confidence: float = 0.9,
    inconsistency: Inconsistency | None = None,
    conditions: tuple[Condition, ...] = (),
    conditions_quoted: bool = True,
    value_changed: bool = False,
) -> JudgedCandidate:
    """A candidate of TEXT as judging hands it on, with the judge's answer about it."""
    start = TEXT.index(quote)
    draft = ExtractedClaimDraft(claim, quote, conditions)
    gated = GatedCandidate(draft, start, start + len(quote), quote_norm_hmac(KEY.secret, quote), conditions_quoted)
    named = None if target is None else target.revision_id
    comparison = LlmComparisonResult(verdict, named, confidence, inconsistency, True, "unrelated")
    return JudgedCandidate(gated, comparison, () if named is None else (named,), target, value_changed)


async def judged(
    store: PgStore, seeded: Seeded, candidates: Sequence[JudgedCandidate], *, unclaimed: tuple[str, ...] = ()
) -> Judged:
    """A stored record of TEXT whose candidates were judged at the current release, leased to bob's request."""
    lease = await leased(store)
    return Judged(lease, TEAM_A, base(seeded), "fake@x1+j1", tuple(candidates), unclaimed, "fake@x1", KEY.key_id)


async def proposed(store: PgStore, record: Judged, by: CallerPrincipal | None = None) -> RecordOutcome:
    return await propose(store, DIFF_KEY, by or caller(), record)


def claim_ids(seeded: Seeded) -> list[int]:
    found = [claim_id for (claim_id,) in seeded.db.query("SELECT claim_id FROM candidate_claims ORDER BY 1")]
    assert all(isinstance(claim_id, int) for claim_id in found)
    return found  # pyright: ignore[reportReturnType]


def only_change_set(seeded: Seeded) -> tuple[int, bytes]:
    [(change_set_id, digest)] = change_sets(seeded, "change_set_id, diff_hmac")
    assert isinstance(change_set_id, int)
    assert isinstance(digest, bytes)
    return change_set_id, digest


def record_states(seeded: Seeded) -> list[tuple[object, ...]]:
    return seeded.db.query("SELECT ingest_status, next_retry_at FROM raw_records")


def retract(seeded: Seeded, revision_id: int) -> None:
    seeded.db.execute("UPDATE knowledge_revisions SET status = 'retracted' WHERE revision_id = %s", revision_id)


# The answer


async def test_a_judged_record_is_answered_with_the_proposal_made_of_it(store: PgStore, seeded: Seeded) -> None:
    record = await judged(store, seeded, [candidate(confidence=0.8)])

    answer = await proposed(store, record)

    change_set_id, digest = only_change_set(seeded)
    [claim_id] = claim_ids(seeded)
    assert answer == RecordOutcome(
        "needs_decision",
        record.record_id,
        reason="auto_mode_off",
        reasons=("auto_mode_off",),
        change_set_id=change_set_id,
        diff_hash=diff_hash_text(digest),
        effective_confidence=0.8,
        threshold_used=None,
        candidates=(CandidateView(claim_id, FREEZE_CLAIM, FREEZE, (), "new", 0.8, None, None, None),),
    )


async def test_each_candidate_is_shown_with_the_judges_answer_and_its_targets_quote(
    store: PgStore, seeded: Seeded
) -> None:
    target = add_knowledge(seeded.db, TEAM_A, "Deploys freeze on Thursdays", quote=THURSDAYS)
    update = candidate(verdict="update", target=brief(target), confidence=0.7, conditions=(EXCEPT,))
    record = await judged(store, seeded, [update, candidate(LUNCH, LUNCH_CLAIM)])

    answer = await proposed(store, record)

    first, second = claim_ids(seeded)
    assert answer.candidates == (
        CandidateView(first, FREEZE_CLAIM, FREEZE, (EXCEPT,), "update", 0.7, None, target, THURSDAYS),
        CandidateView(second, LUNCH_CLAIM, LUNCH, (), "new", 0.9, None, None, None),
    )


async def test_the_confidence_of_the_answer_is_that_of_its_least_certain_candidate(
    store: PgStore, seeded: Seeded
) -> None:
    record = await judged(store, seeded, [candidate(confidence=0.9), candidate(LUNCH, LUNCH_CLAIM, confidence=0.35)])

    answer = await proposed(store, record)

    assert answer.effective_confidence == 0.35


async def test_the_answer_names_no_threshold(store: PgStore, seeded: Seeded) -> None:
    answer = await proposed(store, await judged(store, seeded, [candidate()]))

    assert answer.threshold_used is None


# Why a person decides


async def test_a_proposal_waits_because_nothing_is_confirmed_without_a_person(store: PgStore, seeded: Seeded) -> None:
    answer = await proposed(store, await judged(store, seeded, [candidate()]))

    assert (answer.reason, answer.reasons) == ("auto_mode_off", ("auto_mode_off",))
    assert change_sets(seeded, "pending_reason, status") == [("auto_mode_off", "pending")]


async def test_a_candidate_with_a_condition_the_text_does_not_state_fails_the_gate(
    store: PgStore, seeded: Seeded
) -> None:
    unquoted = candidate(LUNCH, LUNCH_CLAIM, conditions=(EXCEPT,), conditions_quoted=False)
    record = await judged(store, seeded, [candidate(), unquoted])

    answer = await proposed(store, record)

    assert (answer.reason, answer.reasons) == ("gate_failed", ("gate_failed", "auto_mode_off"))
    assert change_sets(seeded, "pending_reason") == [("gate_failed",)]


async def test_a_candidate_the_judge_answered_inconsistently_is_given_as_the_reason(
    store: PgStore, seeded: Seeded
) -> None:
    record = await judged(store, seeded, [candidate(verdict="update", inconsistency="missing_target")])

    answer = await proposed(store, record)

    assert (answer.reason, answer.reasons) == ("judge_inconsistent", ("judge_inconsistent", "auto_mode_off"))
    assert [view.inconsistency for view in answer.candidates] == ["missing_target"]


async def test_two_candidates_that_name_one_revision_leave_the_proposal_to_a_person(
    store: PgStore, seeded: Seeded
) -> None:
    target = add_knowledge(seeded.db, TEAM_A, "Deploys freeze on Thursdays", quote=THURSDAYS)
    one = candidate(verdict="update", target=brief(target), inconsistency="duplicate_target")
    other = candidate(LUNCH, LUNCH_CLAIM, verdict="contradict", target=brief(target), inconsistency="duplicate_target")

    answer = await proposed(store, await judged(store, seeded, [one, other]))

    assert (answer.reason, [view.inconsistency for view in answer.candidates]) == (
        "judge_inconsistent",
        ["duplicate_target", "duplicate_target"],
    )


async def test_a_failed_gate_is_given_before_an_inconsistent_answer(store: PgStore, seeded: Seeded) -> None:
    inconsistent = candidate(verdict="update", inconsistency="missing_target")
    unquoted = candidate(LUNCH, LUNCH_CLAIM, conditions=(EXCEPT,), conditions_quoted=False)
    record = await judged(store, seeded, [inconsistent, unquoted])

    answer = await proposed(store, record)

    assert (answer.reason, answer.reasons) == ("gate_failed", ("gate_failed", "judge_inconsistent", "auto_mode_off"))


# What is stored


async def test_the_candidates_are_stored_as_claims_of_the_record(store: PgStore, seeded: Seeded) -> None:
    record = await judged(store, seeded, [candidate(conditions=(EXCEPT,)), candidate(LUNCH, LUNCH_CLAIM)])

    _ = await proposed(store, record)

    assert seeded.db.query(
        "SELECT record_id, claim_text, quote_text, quote_norm_hmac, hmac_key_id, quote_start, quote_end, conditions,"
        " extractor_version FROM candidate_claims ORDER BY claim_id",
    ) == [
        (
            record.record_id,
            FREEZE_CLAIM,
            FREEZE,
            quote_norm_hmac(KEY.secret, FREEZE),
            "test-key-1",
            0,
            26,
            [{"key": "except", "value": "hotfix", "quote_text": HOTFIX}],
            "fake@x1",
        ),
        (record.record_id, LUNCH_CLAIM, LUNCH, quote_norm_hmac(KEY.secret, LUNCH), "test-key-1", 27, 44, [], "fake@x1"),
    ]


async def test_the_change_set_keeps_what_was_judged_and_at_which_release(store: PgStore, seeded: Seeded) -> None:
    target = add_knowledge(seeded.db, TEAM_A, "Deploys freeze on Thursdays", quote=THURSDAYS)
    other = add_knowledge(seeded.db, TEAM_A, "Lunch is at one", quote="Lunch is at one.")
    update = candidate(verdict="update", target=brief(target))
    lunch = replace(candidate(LUNCH, LUNCH_CLAIM), read_revision_ids=(other, target))
    record = await judged(store, seeded, [update, lunch], unclaimed=(HOTFIX,))

    _ = await proposed(store, record)

    assert change_sets(
        seeded,
        "record_id, base_release_id, read_revision_ids, touched_revision_ids, unclaimed_sentences, primary_verdict,"
        " judge_version, previous_change_set_id",
    ) == [(record.record_id, base(seeded), [target, other], [target], [HOTFIX], "update", "fake@x1+j1", None)]


async def test_the_change_set_keeps_what_the_gates_found_for_each_candidate(store: PgStore, seeded: Seeded) -> None:
    target = add_knowledge(seeded.db, TEAM_A, "Deploys freeze on Thursdays", quote=THURSDAYS)
    # The two results differ within each candidate, so one kept under the other's name is seen.
    unquoted_and_changing = candidate(
        conditions=(EXCEPT,), conditions_quoted=False, verdict="update", target=brief(target), value_changed=True
    )
    neither = candidate(LUNCH, LUNCH_CLAIM)

    _ = await proposed(store, await judged(store, seeded, [unquoted_and_changing, neither]))

    assert change_sets(
        seeded,
        "jsonb_path_query_array(items, '$[*].conditions_quoted'), jsonb_path_query_array(items, '$[*].value_changed')",
    ) == [([False, True], [True, False])]


async def test_the_change_set_keeps_every_reason_and_the_record_ends_judged(store: PgStore, seeded: Seeded) -> None:
    unquoted = candidate(conditions=(EXCEPT,), conditions_quoted=False)

    _ = await proposed(store, await judged(store, seeded, [unquoted]))

    assert change_sets(seeded, "reasons") == [(["gate_failed", "auto_mode_off"],)]
    assert record_states(seeded) == [("judged", None)]


async def test_a_confidence_is_answered_and_kept_no_higher_than_the_judge_stated_it(
    store: PgStore, seeded: Seeded
) -> None:
    record = await judged(store, seeded, [candidate(confidence=0.95), candidate(LUNCH, LUNCH_CLAIM, confidence=0.8996)])

    answer = await proposed(store, record)

    assert answer.effective_confidence == 0.899
    assert [view.confidence for view in answer.candidates] == [0.95, 0.899]


async def test_a_proposal_that_cannot_be_stored_keeps_none_of_its_claims(store: PgStore, seeded: Seeded) -> None:
    """The claims and the change set are one transaction: a request that fails between the two leaves the record as
    it was, for the next request to take over."""
    record = await judged(store, seeded, [candidate()])

    with table_locked(seeded.db, "change_sets"), pytest.raises(LockTimeoutError):
        _ = await proposed(store, record)

    assert (claim_ids(seeded), change_sets(seeded, "change_set_id")) == ([], [])
    assert record_states(seeded) == [("collected", record.lease.until)]


# The hash


async def test_the_diff_hash_is_taken_over_the_proposal_a_person_reads(store: PgStore, seeded: Seeded) -> None:
    target = add_knowledge(seeded.db, TEAM_A, "Deploys freeze on Thursdays", quote=THURSDAYS)
    update = candidate(verdict="update", target=brief(target), conditions=(EXCEPT,))
    record = await judged(store, seeded, [update, candidate(LUNCH, LUNCH_CLAIM)])

    answer = await proposed(store, record)

    first, second = claim_ids(seeded)
    payload: JsonValue = {
        "record_id": record.record_id,
        "base_release_id": base(seeded),
        "scope_type": "team",
        "owner_id": "team-a",
        "previous_change_set_id": None,
        "items": [
            {
                "claim_id": first,
                "verdict": "update",
                "claim_text": FREEZE_CLAIM,
                "quote_text": FREEZE,
                "conditions": [{"key": "except", "value": "hotfix", "quote_text": HOTFIX}],
                "target_revision_id": target,
                "target_quote_text": THURSDAYS,
            },
            {
                "claim_id": second,
                "verdict": "new",
                "claim_text": LUNCH_CLAIM,
                "quote_text": LUNCH,
                "conditions": [],
                "target_revision_id": None,
                "target_quote_text": None,
            },
        ],
    }
    assert answer.diff_hash == diff_hash_text(diff_hmac(DIFF_KEY.secret, payload))


async def test_the_hash_of_a_stored_proposal_can_be_taken_again_from_what_the_store_holds(
    store: PgStore, seeded: Seeded
) -> None:
    target = add_knowledge(seeded.db, TEAM_A, "Deploys freeze on Thursdays", quote=THURSDAYS)
    record = await judged(store, seeded, [candidate(verdict="update", target=brief(target), conditions=(EXCEPT,))])
    answer = await proposed(store, record)

    waiting = await store.read(caller(), lambda uow: uow.proposals.waiting_of(record.record_id))

    assert waiting is not None
    stored, quotes = waiting.proposal, waiting.target_quotes
    subject = DiffSubject(
        stored.record_id,
        stored.base_release_id,
        stored.scope.scope_type,
        stored.scope.owner_id,
        stored.previous_change_set_id,
        tuple(
            DiffItem(
                one.claim_id,
                one.verdict,
                one.claim_text,
                one.quote_text,
                tuple(DiffCondition(c.key, c.value, c.quote_text) for c in one.conditions),
                one.target_revision_id,
                None if one.target_revision_id is None else quotes.get(one.target_revision_id),
            )
            for one in stored.items
        ),
    )
    again = diff_hmac(DIFF_KEY.secret, diff_payload(subject))
    assert (stored.diff_hmac, answer.diff_hash) == (again, diff_hash_text(again))


async def test_a_target_retracted_since_judging_is_shown_and_hashed_without_its_quote(
    store: PgStore, seeded: Seeded
) -> None:
    target = add_knowledge(seeded.db, TEAM_A, "Deploys freeze on Thursdays", quote=THURSDAYS)
    record = await judged(store, seeded, [candidate(verdict="update", target=brief(target))])
    retract(seeded, target)

    answer = await proposed(store, record)

    [claim_id] = claim_ids(seeded)
    payload: JsonValue = {
        "record_id": record.record_id,
        "base_release_id": base(seeded),
        "scope_type": "team",
        "owner_id": "team-a",
        "previous_change_set_id": None,
        "items": [
            {
                "claim_id": claim_id,
                "verdict": "update",
                "claim_text": FREEZE_CLAIM,
                "quote_text": FREEZE,
                "conditions": [],
                "target_revision_id": target,
                "target_quote_text": None,
            }
        ],
    }
    assert [view.target_quote_text for view in answer.candidates] == [None]
    assert answer.diff_hash == diff_hash_text(diff_hmac(DIFF_KEY.secret, payload))


async def test_a_proposal_follows_the_change_set_that_closed_before_it(store: PgStore, seeded: Seeded) -> None:
    record = await judged(store, seeded, [candidate()])
    closed = seed_change_set(seeded, record.record_id, status="rejected")

    answer = await proposed(store, record)

    [claim_id] = claim_ids(seeded)
    payload: JsonValue = {
        "record_id": record.record_id,
        "base_release_id": base(seeded),
        "scope_type": "team",
        "owner_id": "team-a",
        "previous_change_set_id": closed,
        "items": [
            {
                "claim_id": claim_id,
                "verdict": "new",
                "claim_text": FREEZE_CLAIM,
                "quote_text": FREEZE,
                "conditions": [],
                "target_revision_id": None,
                "target_quote_text": None,
            }
        ],
    }
    assert change_sets(seeded, "previous_change_set_id") == [(None,), (closed,)]
    assert answer.diff_hash == diff_hash_text(diff_hmac(DIFF_KEY.secret, payload))


# A request that no longer holds the record


async def test_a_request_whose_lease_ended_proposes_nothing(store: PgStore, seeded: Seeded) -> None:
    record = await judged(store, seeded, [candidate()])
    async with store.write_tx(caller()) as uow:
        assert await uow.records.release(record.lease)
        _ = await uow.records.take_over(record.record_id)

    answer = await proposed(store, record)

    assert answer == RecordOutcome("queued_for_judging", record.record_id)
    assert (claim_ids(seeded), change_sets(seeded, "change_set_id")) == ([], [])


async def test_a_request_another_took_the_record_over_from_answers_with_the_others_proposal(
    store: PgStore, seeded: Seeded
) -> None:
    slow = await judged(store, seeded, [candidate()])
    async with store.write_tx(caller()) as uow:
        assert await uow.records.release(slow.lease)
        taken = await uow.records.take_over(slow.record_id)
    first = await proposed(store, replace(slow, lease=taken))

    answer = await proposed(store, slow)

    assert (first.outcome, answer) == ("needs_decision", first)
    assert (len(claim_ids(seeded)), change_sets(seeded, "change_set_id")) == (1, [(first.change_set_id,)])


def seed_waiting(seeded: Seeded, record_id: int) -> int:
    """A change set of the record that waits for a decision, made of a candidate about lunch, next to whatever state
    the record is in."""
    lunch: JsonValue = {
        "claim_id": 41,
        "claim_text": LUNCH_CLAIM,
        "quote_text": LUNCH,
        "conditions": [],
        "verdict": "new",
        "confidence": 0.5,
        "inconsistency": None,
        "target_revision_id": None,
        "conditions_quoted": True,
        "value_changed": False,
    }
    return seed_change_set(seeded, record_id, status="pending", items=json.dumps([lunch]))


async def test_a_record_that_already_has_a_proposal_waiting_gets_no_second_one(store: PgStore, seeded: Seeded) -> None:
    record = await judged(store, seeded, [candidate()])
    waiting = seed_waiting(seeded, record.record_id)

    answer = await proposed(store, record)

    assert answer == RecordOutcome(
        "needs_decision",
        record.record_id,
        reason="auto_mode_off",
        reasons=("auto_mode_off",),
        change_set_id=waiting,
        diff_hash=diff_hash_text(DIFF_HMAC),
        effective_confidence=0.5,
        candidates=(CandidateView(41, LUNCH_CLAIM, LUNCH, (), "new", 0.5, None, None, None),),
    )
    assert (claim_ids(seeded), change_sets(seeded, "change_set_id")) == ([], [(waiting,)])


async def test_a_record_that_already_has_a_proposal_waiting_ends_judged(store: PgStore, seeded: Seeded) -> None:
    """The request still holds the record. Left collected, the record would be taken over, extracted and judged
    again each time its lease ran out, and lose to the same proposal each time."""
    record = await judged(store, seeded, [candidate()])
    _ = seed_waiting(seeded, record.record_id)

    _ = await proposed(store, record)

    assert record_states(seeded) == [("judged", None)]


async def test_the_same_text_again_gets_the_proposal_that_already_waited(store: PgStore, seeded: Seeded) -> None:
    record = await judged(store, seeded, [candidate()])
    waiting = seed_waiting(seeded, record.record_id)
    first = await proposed(store, record)

    second = await again(ingest(store, []))

    assert (second.outcome, second.change_set_id) == ("needs_decision", waiting)
    assert second == first


def warning_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


async def test_a_record_ended_with_a_proposal_that_already_waited_is_logged(
    store: PgStore, seeded: Seeded, caplog: pytest.LogCaptureFixture
) -> None:
    """A leased record has no proposal waiting unless something stored one without ending the record."""
    record = await judged(store, seeded, [candidate()])
    waiting = seed_waiting(seeded, record.record_id)

    _ = await proposed(store, record)

    assert warning_lines(caplog) == [
        f"memory_record ended leased record {record.record_id} with change set {waiting}, which already waited"
    ]


async def test_a_proposal_stored_after_the_request_looked_for_one_is_still_the_only_one(
    store: PgStore, seeded: Seeded, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A change set written past the record's row lock is met by the table's own rule: the request keeps nothing of
    its own and answers with the one that waits."""
    real = PgProposals.end_with_waiting
    stored: list[int] = []

    async def look_then_store(self: PgProposals, lease: Lease) -> Waiting | None:
        found = await real(self, lease)
        stored.append(seed_waiting(seeded, lease.record_id))
        return found

    monkeypatch.setattr(PgProposals, "end_with_waiting", look_then_store)
    record = await judged(store, seeded, [candidate()])

    answer = await proposed(store, record)

    assert (answer.outcome, [answer.change_set_id]) == ("needs_decision", stored)
    assert (claim_ids(seeded), change_sets(seeded, "change_set_id")) == ([], [(stored[0],)])


# The same text again


def writer(principal: str = "bob") -> CallerPrincipal:
    return replace(caller(principal=principal), scopes=ALL_WRITES)


def ingest(store: PgStore, claims: Sequence[ExtractedClaimDraft]) -> IngestService:
    return IngestService(store, FakeLlm(claims=claims), HashEmbedder(), MemoryAudit(), KEY)


async def recorded(store: PgStore, service: IngestService, by: CallerPrincipal | None = None) -> RecordOutcome:
    """TEXT recorded the way the tool does it: stored, judged and proposed while the request holds its lease."""
    by = by or writer()
    admitted = await service.record(by, TEXT)
    assert isinstance(admitted, Admitted), admitted
    async with service.holding(by, admitted.lease) as hold:
        result = await service.judge(by, admitted, hold)
        assert isinstance(result, Judged), result
        return await proposed(store, result, by)


async def again(service: IngestService, by: CallerPrincipal | None = None) -> RecordOutcome:
    answer = await service.record(by or writer(), TEXT)
    assert isinstance(answer, RecordOutcome), answer
    return answer


async def test_the_same_text_again_gets_the_answer_of_the_proposal_that_waits(store: PgStore, seeded: Seeded) -> None:
    claims = [ExtractedClaimDraft(FREEZE_CLAIM, FREEZE, (EXCEPT,)), ExtractedClaimDraft(LUNCH_CLAIM, LUNCH, ())]
    service = ingest(store, claims)
    first = await recorded(store, service)

    second = await again(service)

    assert (first.outcome, second) == ("needs_decision", first)
    assert len(change_sets(seeded, "change_set_id")) == 1


async def test_the_same_text_sent_while_its_proposal_is_being_stored_gets_the_answer_of_that_proposal(
    store: PgStore, seeded: Seeded, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The second request waits for the record's row until the proposal is committed. What was committed while it
    waited is part of its answer, as it is for a request sent afterwards."""
    real = PgProposals.add
    written = anyio.Event()

    async def add_and_hold(self: PgProposals, lease: Lease, proposal: NewProposal) -> Proposal | None:
        stored = await real(self, lease, proposal)
        written.set()
        await wait_for(lambda: app_backends_waiting_on_a_lock(seeded.db) == 1)
        return stored

    monkeypatch.setattr(PgProposals, "add", add_and_hold)
    record = await judged(store, seeded, [candidate()])
    answers: dict[str, RecordOutcome] = {}

    async def first() -> None:
        answers["first"] = await proposed(store, record)

    async def meanwhile() -> None:
        await written.wait()
        answers["meanwhile"] = await again(ingest(store, []))

    async with anyio.create_task_group() as requests:
        requests.start_soon(first)
        requests.start_soon(meanwhile)

    assert answers["first"].outcome == "needs_decision"
    assert answers["meanwhile"] == answers["first"]


async def test_the_claims_of_a_recorded_text_name_what_extracted_them_and_the_key_of_their_hmacs(
    store: PgStore, seeded: Seeded
) -> None:
    _ = await recorded(store, ingest(store, [ExtractedClaimDraft(FREEZE_CLAIM, FREEZE, ())]))

    assert seeded.db.query("SELECT extractor_version, hmac_key_id, quote_norm_hmac FROM candidate_claims") == [
        ("fake", "test-key-1", quote_norm_hmac(KEY.secret, FREEZE))
    ]


async def test_a_teammate_who_sends_the_same_text_gets_the_same_answer(store: PgStore) -> None:
    service = ingest(store, [ExtractedClaimDraft(FREEZE_CLAIM, FREEZE, ())])
    first = await recorded(store, service)

    assert await again(service, writer("alice")) == first


async def test_the_same_text_again_lists_every_reason_the_first_answer_did(store: PgStore) -> None:
    # A condition quoted from nowhere in the text fails the gate.
    unquoted = ExtractedClaimDraft(FREEZE_CLAIM, FREEZE, (Condition("except", "hotfix", "Never on a holiday."),))
    service = ingest(store, [unquoted])
    first = await recorded(store, service)

    second = await again(service)

    assert (second.reason, second.reasons) == ("gate_failed", ("gate_failed", "auto_mode_off"))
    assert second == first


async def test_the_same_text_again_shows_a_targets_quote_as_the_store_holds_it_now(
    store: PgStore, seeded: Seeded
) -> None:
    target = add_knowledge(seeded.db, TEAM_A, "Deploys freeze on Thursdays", quote=THURSDAYS)
    record = await judged(store, seeded, [candidate(verdict="update", target=brief(target))])
    first = await proposed(store, record)
    retract(seeded, target)

    second = await again(ingest(store, []))

    assert [view.target_quote_text for view in first.candidates] == [THURSDAYS]
    assert second == replace(first, candidates=(replace(first.candidates[0], target_quote_text=None),))


async def test_the_same_text_again_gets_the_confidence_the_first_answer_gave(store: PgStore, seeded: Seeded) -> None:
    first = await proposed(store, await judged(store, seeded, [candidate(confidence=0.8996)]))

    second = await again(ingest(store, []))

    assert (first.effective_confidence, [view.confidence for view in first.candidates]) == (0.899, [0.899])
    assert second == first


def test_a_reconfirm_proposal_is_not_answered_as_the_proposal_of_a_recorded_text() -> None:
    reconfirm = Proposal(
        change_set_id=1,
        record_id=2,
        scope=TEAM_A,
        base_release_id=3,
        previous_change_set_id=None,
        items=(),
        primary_verdict="deleted",
        effective_confidence=1.0,
        reason="reconfirm_superseded",
        reasons=("reconfirm_superseded",),
        diff_hmac=DIFF_HMAC,
        created_at=datetime(2026, 12, 21, 9, 0, tzinfo=UTC),
    )

    with pytest.raises(ValueError, match="'reconfirm_superseded' is not a reason a recorded text's proposal waits for"):
        _ = decision_answer(reconfirm, {})


@pytest.mark.parametrize("status", ["stale", "conflict", "rejected", "edit_requested", "approved"])
async def test_the_same_text_again_waits_to_be_judged_once_its_proposal_is_closed(
    store: PgStore, seeded: Seeded, status: str
) -> None:
    """Whatever closes a proposal has to put its record back to be judged, or answer for it another way: until then
    the text is answered as one that waits."""
    service = ingest(store, [ExtractedClaimDraft(FREEZE_CLAIM, FREEZE, ())])
    first = await recorded(store, service)
    seeded.db.execute("UPDATE change_sets SET status = %s WHERE change_set_id = %s", status, first.change_set_id)

    assert await again(service) == RecordOutcome("queued_for_judging", first.record_id)


# Nothing of another scope


def bucket_name(bucket: ScopeRef) -> str:
    """What the seeded revision of bucket says and quotes."""
    return f"{bucket.org_id}/{bucket.scope_type}/{bucket.owner_id}"


def author_in(bucket: ScopeRef) -> CallerPrincipal:
    """A caller whose own scope of bucket's type is bucket: its owner, a member of its team, or the org's admin."""
    match bucket.scope_type:
        case "personal":
            principal = bucket.owner_id
        case "team":
            principal = next(name for team, name, _ in MEMBERS if team == bucket.owner_id)
        case "org":
            principal = next(name for _, name, role in MEMBERS if role == "admin")
    return replace(caller(bucket.org_id, principal), scopes=ALL_WRITES)


@pytest.mark.parametrize("bucket", buckets(), ids=bucket_name)
async def test_a_text_recorded_in_a_bucket_is_answered_with_nothing_of_another_bucket(
    store: PgStore, seeded: Seeded, bucket: ScopeRef
) -> None:
    """Each of the 14 buckets holds one indexed revision, and the judge names each of them in turn as the one the
    text updates. Only the revision of the record's own bucket was shown to it, so only that one is named, quoted or
    stored."""
    index_seeded(seeded.db)
    by, own = author_in(bucket), seeded.revisions[bucket]
    wrong: list[str] = []

    for n, named in enumerate(buckets()):
        text = f"{FREEZE} Note {n}."
        answer_of_the_judge = LlmComparisonResult("update", seeded.revisions[named], 0.9, None, True, "unrelated")
        llm = FakeLlm(claims=[ExtractedClaimDraft(FREEZE_CLAIM, FREEZE, ())], comparison=answer_of_the_judge)
        service = IngestService(store, llm, HashEmbedder(), MemoryAudit(), KEY)
        admitted = await service.record(by, text, scope_type=bucket.scope_type)
        assert isinstance(admitted, Admitted), admitted
        async with service.holding(by, admitted.lease) as hold:
            judged_record = await service.judge(by, admitted, hold)
            assert isinstance(judged_record, Judged), judged_record
            answer = await proposed(store, judged_record, by)
        again = await service.record(by, text, scope_type=bucket.scope_type)

        shown = [(view.target_revision_id, view.target_quote_text) for view in answer.candidates]
        expected = [(own, bucket_name(bucket))] if named == bucket else [(None, None)]
        written = json.dumps(answer.to_json())
        leaked = [bucket_name(other) for other in buckets() if other != bucket and bucket_name(other) in written]
        if (shown, leaked, again) != (expected, [], answer):
            wrong.append(f"the judge named {bucket_name(named)}: shown {shown}, leaked {leaked}, again {again}")

    stored = seeded.db.query("SELECT read_revision_ids, touched_revision_ids FROM change_sets ORDER BY 1, 2")
    assert wrong == []
    assert stored == [*(([own], []) for _ in range(len(buckets()) - 1)), ([own], [own])]
