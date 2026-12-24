"""Making the proposal of a judged record: the candidates and the change set it stores, the answer it gives, and the
answer the same text gets when it is sent again. On the database."""

import json
from collections.abc import Sequence
from dataclasses import replace
from typing import get_args

import pytest

from dure_mem.app.ingest_service import (
    Admitted,
    CandidateView,
    DecisionReason,
    GatedCandidate,
    IngestService,
    Judged,
    JudgedCandidate,
    RecordOutcome,
)
from dure_mem.app.proposal_service import ProposalService, diff_subject
from dure_mem.domain.models import CallerPrincipal, Condition, ScopeRef
from dure_mem.domain.proposals import PendingReason, Verdict
from dure_mem.domain.text_norm import JsonValue, diff_hash_text, diff_hmac, diff_payload, quote_norm_hmac
from dure_mem.domain.tokens import Scope
from dure_mem.infra.hash_embedder import HashEmbedder
from dure_mem.infra.postgres.uow import PgStore
from dure_mem.infra.upstage.fake import FakeLlm
from dure_mem.ports.llm import (
    ExistingKnowledgeBrief,
    ExtractedClaimDraft,
    Inconsistency,
    LlmComparisonResult,
)
from tests.auth_world import MemoryAudit
from tests.knowledge_db import add_knowledge, index_seeded
from tests.proposal_db import DIFF_HMAC, KEY, TEAM_A, TEXT, base, change_sets, leased, seed_change_set
from tests.store_db import MEMBERS, Seeded, buckets, caller, migrator_rows

pytestmark = pytest.mark.anyio

DIFF_KEY = b"test-diff-key"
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
) -> JudgedCandidate:
    """A candidate of TEXT as judging hands it on, with the judge's answer about it."""
    start = TEXT.index(quote)
    draft = ExtractedClaimDraft(claim, quote, conditions)
    gated = GatedCandidate(draft, start, start + len(quote), quote_norm_hmac(KEY.secret, quote), conditions_quoted)
    named = None if target is None else target.revision_id
    comparison = LlmComparisonResult(verdict, named, confidence, inconsistency, True, "unrelated")
    return JudgedCandidate(gated, comparison, () if named is None else (named,), target, value_changed=False)


async def judged(
    store: PgStore, seeded: Seeded, candidates: Sequence[JudgedCandidate], *, unclaimed: tuple[str, ...] = ()
) -> Judged:
    """A stored record of TEXT whose candidates were judged at the current release, leased to bob's request."""
    lease = await leased(store)
    return Judged(lease, TEAM_A, base(seeded), "fake@x1+j1", tuple(candidates), unclaimed, "fake@x1", KEY.key_id)


def proposals(store: PgStore) -> ProposalService:
    return ProposalService(store, DIFF_KEY)


def claim_ids(seeded: Seeded) -> list[int]:
    found = [claim_id for (claim_id,) in migrator_rows(seeded.db, "SELECT claim_id FROM candidate_claims ORDER BY 1")]
    assert all(isinstance(claim_id, int) for claim_id in found)
    return found  # pyright: ignore[reportReturnType]


def only_change_set(seeded: Seeded) -> tuple[int, bytes]:
    [(change_set_id, digest)] = change_sets(seeded, "change_set_id, diff_hmac")
    assert isinstance(change_set_id, int)
    assert isinstance(digest, bytes)
    return change_set_id, digest


def record_states(seeded: Seeded) -> list[tuple[object, ...]]:
    return migrator_rows(
        seeded.db, "SELECT ingest_status, next_retry_at, provenance -> 'decision_reasons' FROM raw_records"
    )


def retract(seeded: Seeded, revision_id: int) -> None:
    _ = migrator_rows(
        seeded.db,
        "UPDATE knowledge_revisions SET status = 'retracted' WHERE revision_id = %s RETURNING revision_id",
        revision_id,
    )


# The answer


async def test_a_judged_record_is_answered_with_the_proposal_made_of_it(store: PgStore, seeded: Seeded) -> None:
    record = await judged(store, seeded, [candidate(confidence=0.8)])

    answer = await proposals(store).propose(caller(), record)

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

    answer = await proposals(store).propose(caller(), record)

    first, second = claim_ids(seeded)
    assert answer.candidates == (
        CandidateView(first, FREEZE_CLAIM, FREEZE, (EXCEPT,), "update", 0.7, None, target, THURSDAYS),
        CandidateView(second, LUNCH_CLAIM, LUNCH, (), "new", 0.9, None, None, None),
    )


async def test_the_confidence_of_the_answer_is_that_of_its_least_certain_candidate(
    store: PgStore, seeded: Seeded
) -> None:
    record = await judged(store, seeded, [candidate(confidence=0.9), candidate(LUNCH, LUNCH_CLAIM, confidence=0.35)])

    answer = await proposals(store).propose(caller(), record)

    assert answer.effective_confidence == 0.35


async def test_the_answer_names_no_threshold_while_no_policy_is_read(store: PgStore, seeded: Seeded) -> None:
    answer = await proposals(store).propose(caller(), await judged(store, seeded, [candidate()]))

    assert answer.threshold_used is None


# Why a person decides


async def test_a_proposal_waits_because_nothing_is_confirmed_without_a_person(store: PgStore, seeded: Seeded) -> None:
    answer = await proposals(store).propose(caller(), await judged(store, seeded, [candidate()]))

    assert (answer.reason, answer.reasons) == ("auto_mode_off", ("auto_mode_off",))
    assert change_sets(seeded, "pending_reason, status") == [("auto_mode_off", "pending")]


async def test_a_candidate_with_a_condition_the_text_does_not_state_fails_the_gate(
    store: PgStore, seeded: Seeded
) -> None:
    unquoted = candidate(LUNCH, LUNCH_CLAIM, conditions=(EXCEPT,), conditions_quoted=False)
    record = await judged(store, seeded, [candidate(), unquoted])

    answer = await proposals(store).propose(caller(), record)

    assert (answer.reason, answer.reasons) == ("gate_failed", ("gate_failed", "auto_mode_off"))
    assert change_sets(seeded, "pending_reason") == [("gate_failed",)]


async def test_a_candidate_the_judge_answered_inconsistently_is_given_as_the_reason(
    store: PgStore, seeded: Seeded
) -> None:
    record = await judged(store, seeded, [candidate(verdict="update", inconsistency="missing_target")])

    answer = await proposals(store).propose(caller(), record)

    assert (answer.reason, answer.reasons) == ("judge_inconsistent", ("judge_inconsistent", "auto_mode_off"))
    assert [view.inconsistency for view in answer.candidates] == ["missing_target"]


async def test_two_candidates_that_name_one_revision_leave_the_proposal_to_a_person(
    store: PgStore, seeded: Seeded
) -> None:
    target = add_knowledge(seeded.db, TEAM_A, "Deploys freeze on Thursdays", quote=THURSDAYS)
    one = candidate(verdict="update", target=brief(target), inconsistency="duplicate_target")
    other = candidate(LUNCH, LUNCH_CLAIM, verdict="contradict", target=brief(target), inconsistency="duplicate_target")

    answer = await proposals(store).propose(caller(), await judged(store, seeded, [one, other]))

    assert (answer.reason, [view.inconsistency for view in answer.candidates]) == (
        "judge_inconsistent",
        ["duplicate_target", "duplicate_target"],
    )


async def test_a_failed_gate_is_given_before_an_inconsistent_answer(store: PgStore, seeded: Seeded) -> None:
    inconsistent = candidate(verdict="update", inconsistency="missing_target")
    unquoted = candidate(LUNCH, LUNCH_CLAIM, conditions=(EXCEPT,), conditions_quoted=False)
    record = await judged(store, seeded, [inconsistent, unquoted])

    answer = await proposals(store).propose(caller(), record)

    assert (answer.reason, answer.reasons) == ("gate_failed", ("gate_failed", "judge_inconsistent", "auto_mode_off"))


def test_every_reason_of_a_recorded_texts_proposal_is_one_a_change_set_may_wait_for() -> None:
    assert set(get_args(DecisionReason)) == set(get_args(PendingReason)) - {"reconfirm_superseded"}


# What is stored


async def test_the_candidates_are_stored_as_claims_of_the_record(store: PgStore, seeded: Seeded) -> None:
    record = await judged(store, seeded, [candidate(conditions=(EXCEPT,)), candidate(LUNCH, LUNCH_CLAIM)])

    _ = await proposals(store).propose(caller(), record)

    assert migrator_rows(
        seeded.db,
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

    _ = await proposals(store).propose(caller(), record)

    assert change_sets(
        seeded,
        "record_id, base_release_id, read_revision_ids, touched_revision_ids, unclaimed_sentences, primary_verdict,"
        " judge_version, previous_change_set_id",
    ) == [(record.record_id, base(seeded), [target, other], [target], [HOTFIX], "update", "fake@x1+j1", None)]


async def test_the_record_ends_judged_and_remembers_every_reason(store: PgStore, seeded: Seeded) -> None:
    unquoted = candidate(conditions=(EXCEPT,), conditions_quoted=False)

    _ = await proposals(store).propose(caller(), await judged(store, seeded, [unquoted]))

    assert record_states(seeded) == [("judged", None, ["gate_failed", "auto_mode_off"])]


# The hash


async def test_the_diff_hash_is_taken_over_the_proposal_a_person_reads(store: PgStore, seeded: Seeded) -> None:
    target = add_knowledge(seeded.db, TEAM_A, "Deploys freeze on Thursdays", quote=THURSDAYS)
    update = candidate(verdict="update", target=brief(target), conditions=(EXCEPT,))
    record = await judged(store, seeded, [update, candidate(LUNCH, LUNCH_CLAIM)])

    answer = await proposals(store).propose(caller(), record)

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
    assert answer.diff_hash == diff_hash_text(diff_hmac(DIFF_KEY, payload))


async def test_the_hash_of_a_stored_proposal_can_be_taken_again_from_what_the_store_holds(
    store: PgStore, seeded: Seeded
) -> None:
    target = add_knowledge(seeded.db, TEAM_A, "Deploys freeze on Thursdays", quote=THURSDAYS)
    record = await judged(store, seeded, [candidate(verdict="update", target=brief(target), conditions=(EXCEPT,))])
    answer = await proposals(store).propose(caller(), record)

    waiting = await store.read(caller(), lambda uow: uow.proposals.waiting_of(record.record_id))

    assert waiting is not None
    again = diff_hmac(DIFF_KEY, diff_payload(diff_subject(waiting.proposal, waiting.target_quotes)))
    assert (waiting.proposal.diff_hmac, answer.diff_hash) == (again, diff_hash_text(again))


async def test_a_target_retracted_since_judging_is_shown_and_hashed_without_its_quote(
    store: PgStore, seeded: Seeded
) -> None:
    target = add_knowledge(seeded.db, TEAM_A, "Deploys freeze on Thursdays", quote=THURSDAYS)
    record = await judged(store, seeded, [candidate(verdict="update", target=brief(target))])
    retract(seeded, target)

    answer = await proposals(store).propose(caller(), record)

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
    assert answer.diff_hash == diff_hash_text(diff_hmac(DIFF_KEY, payload))


async def test_a_proposal_follows_the_change_set_that_closed_before_it(store: PgStore, seeded: Seeded) -> None:
    record = await judged(store, seeded, [candidate()])
    closed = seed_change_set(seeded, record.record_id, status="rejected")

    answer = await proposals(store).propose(caller(), record)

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
    assert answer.diff_hash == diff_hash_text(diff_hmac(DIFF_KEY, payload))


# A request that no longer holds the record


async def test_a_request_whose_lease_ended_proposes_nothing(store: PgStore, seeded: Seeded) -> None:
    record = await judged(store, seeded, [candidate()])
    async with store.write_tx(caller()) as uow:
        assert await uow.records.release(record.lease)
        _ = await uow.records.take_over(record.record_id)

    answer = await proposals(store).propose(caller(), record)

    assert answer == RecordOutcome("queued_for_judging", record.record_id)
    assert (claim_ids(seeded), change_sets(seeded, "change_set_id")) == ([], [])


async def test_a_request_another_took_the_record_over_from_answers_with_the_others_proposal(
    store: PgStore, seeded: Seeded
) -> None:
    slow = await judged(store, seeded, [candidate()])
    async with store.write_tx(caller()) as uow:
        assert await uow.records.release(slow.lease)
        taken = await uow.records.take_over(slow.record_id)
    first = await proposals(store).propose(caller(), replace(slow, lease=taken))

    answer = await proposals(store).propose(caller(), slow)

    assert (first.outcome, answer) == ("needs_decision", first)
    assert (len(claim_ids(seeded)), change_sets(seeded, "change_set_id")) == (1, [(first.change_set_id,)])


async def test_a_record_that_already_has_a_proposal_waiting_gets_no_second_one(store: PgStore, seeded: Seeded) -> None:
    record = await judged(store, seeded, [candidate()])
    lunch: JsonValue = {
        "claim_id": 41,
        "claim_text": LUNCH_CLAIM,
        "quote_text": LUNCH,
        "conditions": [],
        "verdict": "new",
        "confidence": 0.5,
        "inconsistency": None,
        "target_revision_id": None,
    }
    waiting = seed_change_set(seeded, record.record_id, status="pending", items=json.dumps([lunch]))

    answer = await proposals(store).propose(caller(), record)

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
        return await proposals(store).propose(by, result)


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


async def test_the_claims_of_a_recorded_text_name_what_extracted_them_and_the_key_of_their_hmacs(
    store: PgStore, seeded: Seeded
) -> None:
    _ = await recorded(store, ingest(store, [ExtractedClaimDraft(FREEZE_CLAIM, FREEZE, ())]))

    assert migrator_rows(seeded.db, "SELECT extractor_version, hmac_key_id, quote_norm_hmac FROM candidate_claims") == [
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
    first = await proposals(store).propose(caller(), record)
    retract(seeded, target)

    second = await again(ingest(store, []))

    assert [view.target_quote_text for view in first.candidates] == [THURSDAYS]
    assert second == replace(first, candidates=(replace(first.candidates[0], target_quote_text=None),))


@pytest.mark.parametrize("status", ["stale", "conflict"])
async def test_the_same_text_again_waits_while_its_proposal_is_closed_without_a_decision(
    store: PgStore, seeded: Seeded, status: str
) -> None:
    service = ingest(store, [ExtractedClaimDraft(FREEZE_CLAIM, FREEZE, ())])
    first = await recorded(store, service)
    _ = migrator_rows(
        seeded.db,
        "UPDATE change_sets SET status = %s WHERE change_set_id = %s RETURNING 1",
        status,
        first.change_set_id,
    )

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
            answer = await proposals(store).propose(by, judged_record)
        again = await service.record(by, text, scope_type=bucket.scope_type)

        shown = [(view.target_revision_id, view.target_quote_text) for view in answer.candidates]
        expected = [(own, bucket_name(bucket))] if named == bucket else [(None, None)]
        written = json.dumps(answer.to_json())
        leaked = [bucket_name(other) for other in buckets() if other != bucket and bucket_name(other) in written]
        if (shown, leaked, again) != (expected, [], answer):
            wrong.append(f"the judge named {bucket_name(named)}: shown {shown}, leaked {leaked}, again {again}")

    stored = migrator_rows(seeded.db, "SELECT read_revision_ids, touched_revision_ids FROM change_sets ORDER BY 1, 2")
    assert wrong == []
    assert stored == [*(([own], []) for _ in range(len(buckets()) - 1)), ([own], [own])]
