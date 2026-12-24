"""The candidates and the change set a judged record's proposal is stored as, and what a record remembers of it, on
the database."""

from collections.abc import Sequence
from decimal import Decimal

import psycopg
import pytest

from dure_mem.domain.models import CallerPrincipal, Condition, ScopeRef
from dure_mem.domain.proposals import PendingReason, Verdict
from dure_mem.domain.text_norm import content_hmac
from dure_mem.errors import StoreAccessError, StoreError
from dure_mem.infra.postgres.uow import PgStore
from dure_mem.ports.llm import Inconsistency
from dure_mem.ports.store import Lease, NewClaim, NewProposal, Proposal, ProposalItem, Waiting
from tests.proposal_db import DIFF_HMAC, KEY, TEAM_A, TEAM_B, TEXT, base, change_sets, leased, seed_change_set
from tests.store_db import Seeded, add_release, add_revision, caller, current_release, migrator_rows

pytestmark = pytest.mark.anyio

QUOTE_HMAC = bytes(range(32))
EXCEPT = Condition("except", "hotfix", "Hotfixes are the exception.")
FREEZE = NewClaim(
    "Deploys freeze on Fridays", "Deploys freeze on Fridays.", QUOTE_HMAC, "test-key-1", 0, 26, (EXCEPT,), "fake@x1"
)
LUNCH = NewClaim("Lunch is at noon", "Lunch is at noon.", bytes(32), "test-key-1", 27, 44, (), "fake@x1")


async def add_claims(
    store: PgStore, lease: Lease, claims: Sequence[NewClaim], by: CallerPrincipal | None = None
) -> tuple[int, ...] | None:
    async with store.write_tx(by or caller()) as uow:
        return await uow.proposals.add_claims(lease, claims)


def item(  # noqa: PLR0913 - one argument for each thing a test varies
    claim_id: int,
    verdict: Verdict = "new",
    *,
    target: int | None = None,
    confidence: float = 0.9,
    inconsistency: Inconsistency | None = None,
    conditions: tuple[Condition, ...] = (),
) -> ProposalItem:
    texts = (f"claim {claim_id}", f"quote {claim_id}")
    return ProposalItem(claim_id, *texts, conditions, verdict, confidence, inconsistency, target)


def proposal(  # noqa: PLR0913 - one argument for each thing a test varies
    seeded: Seeded,
    items: Sequence[ProposalItem],
    *,
    read: tuple[int, ...] = (),
    unclaimed: tuple[str, ...] = (),
    reasons: tuple[PendingReason, ...] = ("auto_mode_off",),
    previous: int | None = None,
) -> NewProposal:
    return NewProposal(base(seeded), read, tuple(items), unclaimed, "fake@x1+j1", DIFF_HMAC, reasons, previous)


async def add(store: PgStore, lease: Lease, new: NewProposal, by: CallerPrincipal | None = None) -> Proposal | None:
    async with store.write_tx(by or caller()) as uow:
        return await uow.proposals.add(lease, new)


async def proposed(store: PgStore, seeded: Seeded) -> tuple[Lease, Proposal]:
    """A leased record with one stored claim and the pending change set made of it."""
    lease = await leased(store)
    ids = await add_claims(store, lease, [LUNCH])
    assert ids is not None
    stored = await add(store, lease, proposal(seeded, [item(ids[0])]))
    assert stored is not None
    return lease, stored


async def end_judging(store: PgStore, lease: Lease) -> None:
    async with store.write_tx(caller()) as uow:
        assert await uow.records.mark_judged(lease)


# Candidates


async def test_a_claim_is_stored_as_a_candidate_of_the_record_in_its_scope(store: PgStore, seeded: Seeded) -> None:
    lease = await leased(store)

    ids = await add_claims(store, lease, [FREEZE])

    assert ids is not None
    assert migrator_rows(
        seeded.db,
        "SELECT claim_id, record_id, org_id, scope_type, owner_id, claim_text, quote_text, quote_norm_hmac,"
        " hmac_key_id, quote_start, quote_end, conditions, is_core, extractor_version FROM candidate_claims",
    ) == [
        (
            ids[0],
            lease.record_id,
            "acme-org",
            "team",
            "team-a",
            "Deploys freeze on Fridays",
            "Deploys freeze on Fridays.",
            QUOTE_HMAC,
            "test-key-1",
            0,
            26,
            [{"key": "except", "value": "hotfix", "quote_text": "Hotfixes are the exception."}],
            False,
            "fake@x1",
        )
    ]


async def test_claim_ids_come_back_in_the_order_the_claims_were_given(store: PgStore, seeded: Seeded) -> None:
    lease = await leased(store)

    ids = await add_claims(store, lease, [LUNCH, FREEZE])

    stored = migrator_rows(seeded.db, "SELECT claim_id, claim_text FROM candidate_claims ORDER BY claim_id")
    assert ids is not None
    assert stored == [(ids[0], "Lunch is at noon"), (ids[1], "Deploys freeze on Fridays")]


async def test_claims_of_a_lease_that_is_no_longer_held_are_not_stored(store: PgStore, seeded: Seeded) -> None:
    lease = await leased(store)
    await end_judging(store, lease)

    ids = await add_claims(store, lease, [FREEZE])

    assert (ids, migrator_rows(seeded.db, "SELECT count(*) FROM candidate_claims")) == (None, [(0,)])


async def test_a_caller_of_another_team_stores_no_claims_for_the_record(store: PgStore, seeded: Seeded) -> None:
    lease = await leased(store)

    ids = await add_claims(store, lease, [FREEZE], by=caller(principal="carol"))

    assert (ids, migrator_rows(seeded.db, "SELECT count(*) FROM candidate_claims")) == (None, [(0,)])


# The change set


async def test_a_proposal_is_stored_as_the_pending_change_set_of_the_record(store: PgStore, seeded: Seeded) -> None:
    lease = await leased(store)
    target = seeded.revisions[TEAM_A]
    new = proposal(seeded, [item(7, "update", target=target, confidence=0.8)], read=(target,), unclaimed=("Lunch.",))

    stored = await add(store, lease, new)

    assert stored is not None
    assert change_sets(
        seeded,
        "change_set_id, record_id, org_id, scope_type, owner_id, base_release_id, read_revision_ids,"
        " touched_revision_ids, unclaimed_sentences, primary_verdict, verbalized_confidence, effective_confidence,"
        " confidence_formula_version, judge_version, diff_hmac, pending_reason, status, previous_change_set_id",
    ) == [
        (
            stored.change_set_id,
            lease.record_id,
            "acme-org",
            "team",
            "team-a",
            base(seeded),
            [target],
            [target],
            ["Lunch."],
            "update",
            Decimal("0.800"),
            Decimal("0.800"),
            "conf-v0",
            "fake@x1+j1",
            DIFF_HMAC,
            "auto_mode_off",
            "pending",
            None,
        )
    ]


async def test_an_item_keeps_the_candidate_and_no_text_of_its_target(store: PgStore, seeded: Seeded) -> None:
    lease = await leased(store)
    target = seeded.revisions[TEAM_A]
    one = item(7, "new", target=target, confidence=0.8, inconsistency="new_with_target", conditions=(EXCEPT,))

    _ = await add(store, lease, proposal(seeded, [one]))

    assert change_sets(seeded, "items") == [
        (
            [
                {
                    "claim_id": 7,
                    "claim_text": "claim 7",
                    "quote_text": "quote 7",
                    "conditions": [{"key": "except", "value": "hotfix", "quote_text": "Hotfixes are the exception."}],
                    "verdict": "new",
                    "confidence": 0.8,
                    "inconsistency": "new_with_target",
                    "target_revision_id": target,
                }
            ],
        )
    ]


async def test_the_stored_proposal_comes_back(store: PgStore, seeded: Seeded) -> None:
    lease = await leased(store)
    one = item(7, "update", target=seeded.revisions[TEAM_A], confidence=0.8, conditions=(EXCEPT,))

    stored = await add(store, lease, proposal(seeded, [one]))

    assert stored is not None
    assert stored == Proposal(
        change_set_id=stored.change_set_id,
        record_id=lease.record_id,
        scope=TEAM_A,
        base_release_id=base(seeded),
        previous_change_set_id=None,
        items=(one,),
        primary_verdict="update",
        effective_confidence=0.8,
        reason="auto_mode_off",
        reasons=("auto_mode_off",),
        diff_hmac=DIFF_HMAC,
    )


async def test_items_are_kept_in_the_order_of_their_claim_ids(store: PgStore, seeded: Seeded) -> None:
    stored = await add(store, await leased(store), proposal(seeded, [item(10), item(9)]))

    assert stored is not None
    assert [one.claim_id for one in stored.items] == [9, 10]
    assert change_sets(seeded, "jsonb_path_query_array(items, '$[*].claim_id')") == [([9, 10],)]


async def test_a_proposal_is_listed_under_the_verdict_a_reviewer_reads_first(store: PgStore, seeded: Seeded) -> None:
    target = seeded.revisions[TEAM_A]
    items = [item(1, "new"), item(2, "contradict", target=target), item(3, "update", target=target)]

    _ = await add(store, await leased(store), proposal(seeded, items))

    assert change_sets(seeded, "primary_verdict") == [("contradict",)]


async def test_the_confidence_of_a_proposal_is_that_of_its_least_certain_item(store: PgStore, seeded: Seeded) -> None:
    items = [item(1, confidence=0.95), item(2, confidence=0.4), item(3, confidence=0.8)]

    stored = await add(store, await leased(store), proposal(seeded, items))

    assert stored is not None
    assert stored.effective_confidence == 0.4
    assert change_sets(seeded, "verbalized_confidence, effective_confidence") == [(Decimal("0.400"), Decimal("0.400"))]


async def test_the_confidence_comes_back_as_the_row_keeps_it(store: PgStore, seeded: Seeded) -> None:
    stored = await add(store, await leased(store), proposal(seeded, [item(1, confidence=0.87654)]))

    assert stored is not None
    assert stored.effective_confidence == 0.877


async def test_a_proposal_lists_each_revision_it_read_and_each_it_names_once(store: PgStore, seeded: Seeded) -> None:
    with psycopg.connect(seeded.db.migrator_url) as conn:
        other = add_revision(conn, TEAM_A, from_release=current_release(conn, "acme-org"))
    target = seeded.revisions[TEAM_A]
    named = [item(1, "update", target=other), item(3, "update", target=target), item(4, "same", target=other)]
    items = [*named, item(2, "new")]

    _ = await add(store, await leased(store), proposal(seeded, items, read=(other, target, other)))

    assert change_sets(seeded, "read_revision_ids, touched_revision_ids") == [([target, other], [target, other])]


async def test_a_record_has_one_change_set_waiting_at_a_time(store: PgStore, seeded: Seeded) -> None:
    lease = await leased(store)
    waiting = seed_change_set(seeded, lease.record_id, status="pending")

    second = await add(store, lease, proposal(seeded, [item(99)]))

    assert (second, change_sets(seeded, "change_set_id")) == (None, [(waiting,)])


async def test_a_proposal_of_a_lease_that_is_no_longer_held_is_not_stored(store: PgStore, seeded: Seeded) -> None:
    lease = await leased(store)
    await end_judging(store, lease)

    stored = await add(store, lease, proposal(seeded, [item(1)]))

    assert (stored, change_sets(seeded, "change_set_id")) == (None, [])


async def test_a_caller_of_another_team_stores_no_proposal_for_the_record(store: PgStore, seeded: Seeded) -> None:
    lease = await leased(store)

    stored = await add(store, lease, proposal(seeded, [item(1)]), by=caller(principal="carol"))

    assert (stored, change_sets(seeded, "change_set_id")) == (None, [])


async def test_a_reconfirm_proposal_of_the_record_does_not_stand_in_the_way(store: PgStore, seeded: Seeded) -> None:
    lease = await leased(store)
    reconfirm = seed_change_set(seeded, lease.record_id, status="pending", judge_version="reconfirm-v0")

    stored = await add(store, lease, proposal(seeded, [item(1)]))

    assert stored is not None
    assert change_sets(seeded, "change_set_id") == [(reconfirm,), (stored.change_set_id,)]


async def test_a_proposal_names_the_closed_change_set_it_follows(store: PgStore, seeded: Seeded) -> None:
    lease = await leased(store)
    closed = seed_change_set(seeded, lease.record_id, status="rejected")

    stored = await add(store, lease, proposal(seeded, [item(1)], previous=closed))

    assert stored is not None
    assert stored.previous_change_set_id == closed
    assert change_sets(seeded, "previous_change_set_id") == [(None,), (closed,)]


# Reading it back


async def test_the_waiting_change_set_of_a_record_is_the_one_stored(store: PgStore, seeded: Seeded) -> None:
    lease, stored = await proposed(store, seeded)

    found = await store.read(caller(), lambda uow: uow.proposals.waiting_of(lease.record_id))

    assert found == Waiting(stored, {})


async def test_a_waiting_change_set_is_read_with_the_quotes_of_its_targets(store: PgStore, seeded: Seeded) -> None:
    lease = await leased(store)
    target = seeded.revisions[TEAM_A]
    with psycopg.connect(seeded.db.migrator_url) as conn:
        retracted = add_revision(conn, TEAM_A, from_release=current_release(conn, "acme-org"), status="retracted")
    items = [item(1, "update", target=target), item(2, "update", target=retracted), item(3)]
    _ = await add(store, lease, proposal(seeded, items))

    found = await store.read(caller(), lambda uow: uow.proposals.waiting_of(lease.record_id))

    assert found is not None
    assert found.target_quotes == {target: "acme-org/team/team-a"}


async def test_a_record_with_no_change_set_has_none_waiting(store: PgStore) -> None:
    lease = await leased(store)

    assert await store.read(caller(), lambda uow: uow.proposals.waiting_of(lease.record_id)) is None


@pytest.mark.parametrize("status", ["approved", "rejected", "edit_requested", "stale", "conflict"])
async def test_a_closed_change_set_is_not_waiting(store: PgStore, seeded: Seeded, status: str) -> None:
    lease = await leased(store)
    _ = seed_change_set(seeded, lease.record_id, status=status)

    assert await store.read(caller(), lambda uow: uow.proposals.waiting_of(lease.record_id)) is None


async def test_a_reconfirm_proposal_is_not_the_records_own(store: PgStore, seeded: Seeded) -> None:
    lease = await leased(store)
    _ = seed_change_set(seeded, lease.record_id, status="pending", judge_version="reconfirm-v0")

    assert await store.read(caller(), lambda uow: uow.proposals.waiting_of(lease.record_id)) is None


async def test_a_teammate_finds_the_waiting_change_set_of_a_team_record(store: PgStore, seeded: Seeded) -> None:
    lease, stored = await proposed(store, seeded)

    found = await store.read(caller(principal="alice"), lambda uow: uow.proposals.waiting_of(lease.record_id))

    assert found == Waiting(stored, {})


@pytest.mark.parametrize("admin_review", [False, True], ids=["plain", "admin-review"])
async def test_a_caller_outside_the_scope_finds_no_change_set_of_the_record(
    store: PgStore, seeded: Seeded, admin_review: bool
) -> None:
    lease = await leased(store, by=caller(principal="carol"), scope=TEAM_B)
    ids = await add_claims(store, lease, [LUNCH], by=caller(principal="carol"))
    assert ids is not None
    assert await add(store, lease, proposal(seeded, [item(ids[0])]), by=caller(principal="carol")) is not None

    # alice is the org's admin, in team-a: a record's own answer is not something admin review opens.
    found = await store.read(
        caller(principal="alice"), lambda uow: uow.proposals.waiting_of(lease.record_id), admin_review=admin_review
    )

    assert found is None


async def test_the_newest_closed_change_set_of_a_record_is_the_one_a_new_one_follows(
    store: PgStore, seeded: Seeded
) -> None:
    lease = await leased(store)
    _ = seed_change_set(seeded, lease.record_id, status="stale")
    newest = seed_change_set(seeded, lease.record_id, status="rejected")

    assert await store.read(caller(), lambda uow: uow.proposals.last_closed(lease.record_id)) == newest


async def test_a_record_that_was_never_decided_follows_no_change_set(store: PgStore, seeded: Seeded) -> None:
    lease, _ = await proposed(store, seeded)
    _ = seed_change_set(seeded, lease.record_id, status="rejected", judge_version="reconfirm-v0")

    assert await store.read(caller(), lambda uow: uow.proposals.last_closed(lease.record_id)) is None


async def test_a_caller_outside_the_scope_finds_no_closed_change_set_of_the_record(
    store: PgStore, seeded: Seeded
) -> None:
    lease = await leased(store)
    _ = seed_change_set(seeded, lease.record_id, status="rejected")

    found = await store.read(caller(principal="carol"), lambda uow: uow.proposals.last_closed(lease.record_id))

    assert found is None


async def test_a_change_set_whose_items_are_damaged_is_not_read_as_a_proposal(store: PgStore, seeded: Seeded) -> None:
    lease, stored = await proposed(store, seeded)
    _ = migrator_rows(
        seeded.db,
        """UPDATE change_sets SET items = '[{"claim_id": 1}]' WHERE change_set_id = %s RETURNING change_set_id""",
        stored.change_set_id,
    )

    with pytest.raises(StoreError, match="stored items are not the candidates of a proposal"):
        _ = await store.read(caller(), lambda uow: uow.proposals.waiting_of(lease.record_id))


# The quote of a target


async def quotes(
    store: PgStore, revision_ids: Sequence[int], scope: ScopeRef = TEAM_A, by: CallerPrincipal | None = None
) -> dict[int, str]:
    return dict(await store.read(by or caller(), lambda uow: uow.proposals.target_quotes(scope, revision_ids)))


async def test_the_quote_of_a_target_is_read_from_its_revision(store: PgStore, seeded: Seeded) -> None:
    target = seeded.revisions[TEAM_A]

    assert await quotes(store, [target]) == {target: "acme-org/team/team-a"}


async def test_a_target_that_a_newer_revision_replaced_still_shows_its_quote(store: PgStore, seeded: Seeded) -> None:
    with psycopg.connect(seeded.db.migrator_url) as conn:
        first = current_release(conn, "acme-org")
        replaced = add_revision(conn, TEAM_A, from_release=first, to_release=add_release(conn, "acme-org"))

    assert await quotes(store, [replaced]) == {replaced: "acme-org/team/team-a"}


async def test_a_retracted_target_shows_no_quote(store: PgStore, seeded: Seeded) -> None:
    with psycopg.connect(seeded.db.migrator_url) as conn:
        retracted = add_revision(conn, TEAM_A, from_release=current_release(conn, "acme-org"), status="retracted")

    assert await quotes(store, [retracted]) == {}


async def test_a_deleted_target_shows_no_quote(store: PgStore, seeded: Seeded) -> None:
    target = seeded.revisions[TEAM_A]
    _ = migrator_rows(
        seeded.db,
        "UPDATE knowledge_revisions SET status = 'deleted', claim_text = NULL, quote_text = NULL"
        " WHERE revision_id = %s RETURNING revision_id",
        target,
    )

    assert await quotes(store, [target]) == {}


async def test_a_revision_of_another_scope_is_no_target_of_this_one(store: PgStore, seeded: Seeded) -> None:
    assert await quotes(store, [seeded.revisions[TEAM_B], seeded.revisions[ScopeRef("acme-org", "org", "*")]]) == {}


async def test_no_targets_show_no_quotes(store: PgStore) -> None:
    assert await quotes(store, []) == {}


async def test_the_quotes_of_a_scope_the_caller_may_not_see_are_refused(store: PgStore, seeded: Seeded) -> None:
    with pytest.raises(StoreAccessError):
        _ = await quotes(store, [seeded.revisions[TEAM_B]], scope=TEAM_B)


# What the record remembers


def record_states(seeded: Seeded) -> list[tuple[object, ...]]:
    return migrator_rows(
        seeded.db, "SELECT ingest_status, next_retry_at IS NULL, provenance -> 'decision_reasons' FROM raw_records"
    )


async def test_storing_a_proposal_ends_the_records_judging_and_keeps_every_reason(
    store: PgStore, seeded: Seeded
) -> None:
    lease = await leased(store)

    _ = await add(store, lease, proposal(seeded, [item(1)], reasons=("gate_failed", "auto_mode_off")))

    assert record_states(seeded) == [("judged", True, ["gate_failed", "auto_mode_off"])]


async def test_a_proposal_is_listed_under_the_first_of_its_reasons(store: PgStore, seeded: Seeded) -> None:
    new = proposal(seeded, [item(1)], reasons=("gate_failed", "auto_mode_off"))

    stored = await add(store, await leased(store), new)

    assert stored is not None
    assert (stored.reason, stored.reasons) == ("gate_failed", ("gate_failed", "auto_mode_off"))
    assert change_sets(seeded, "pending_reason") == [("gate_failed",)]


async def test_the_reasons_of_a_waiting_proposal_are_read_with_it(store: PgStore, seeded: Seeded) -> None:
    lease = await leased(store)
    _ = await add(store, lease, proposal(seeded, [item(1)], reasons=("gate_failed", "auto_mode_off")))

    found = await store.read(caller(), lambda uow: uow.proposals.waiting_of(lease.record_id))

    assert found is not None
    assert found.proposal.reasons == ("gate_failed", "auto_mode_off")


async def test_a_proposal_whose_record_kept_no_reasons_still_lists_its_own(store: PgStore, seeded: Seeded) -> None:
    lease = await leased(store)
    _ = seed_change_set(seeded, lease.record_id, status="pending")

    found = await store.read(caller(), lambda uow: uow.proposals.waiting_of(lease.record_id))

    assert found is not None
    assert (found.proposal.reason, found.proposal.reasons) == ("auto_mode_off", ("auto_mode_off",))


async def test_a_record_that_ended_with_a_proposal_is_read_as_proposed(store: PgStore, seeded: Seeded) -> None:
    _ = await proposed(store, seeded)

    found = await store.read(caller(), lambda uow: uow.records.find_live(TEAM_A, content_hmac(KEY.secret, TEXT)))

    assert found is not None
    assert (found.status, found.proposed) == ("judged", True)


async def test_a_record_that_ended_without_a_proposal_is_not_read_as_proposed(store: PgStore) -> None:
    await end_judging(store, await leased(store))

    found = await store.read(caller(), lambda uow: uow.records.find_live(TEAM_A, content_hmac(KEY.secret, TEXT)))

    assert found is not None
    assert (found.status, found.proposed) == ("judged", False)


async def test_a_proposal_that_is_not_stored_leaves_its_record_to_be_judged(store: PgStore, seeded: Seeded) -> None:
    lease = await leased(store)
    _ = seed_change_set(seeded, lease.record_id, status="pending")

    _ = await add(store, lease, proposal(seeded, [item(1)]))

    assert record_states(seeded) == [("collected", False, None)]


def test_a_proposal_of_no_candidate_is_refused(seeded: Seeded) -> None:
    with pytest.raises(ValueError, match="at least one candidate and one reason"):
        _ = proposal(seeded, [])


def test_a_proposal_that_waits_for_no_reason_is_refused(seeded: Seeded) -> None:
    with pytest.raises(ValueError, match="at least one candidate and one reason"):
        _ = proposal(seeded, [item(1)], reasons=())
