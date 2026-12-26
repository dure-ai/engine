"""The candidates and the change set a judged record's proposal is stored as, and what a record remembers of it, on
the database."""

import json
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime
from decimal import Decimal
from typing import get_args

import anyio
import psycopg
import pytest

from dure_mem.domain.models import CallerPrincipal, Condition, ScopeRef
from dure_mem.domain.proposals import PendingReason, Verdict
from dure_mem.domain.text_norm import content_hmac
from dure_mem.errors import StoreAccessError, StoreError
from dure_mem.infra.postgres.uow import PgStore
from dure_mem.ports.llm import Inconsistency
from dure_mem.ports.store import Lease, LiveRecord, NewClaim, NewProposal, Proposal, ProposalItem, Waiting
from tests.proposal_db import DIFF_HMAC, KEY, TEAM_A, TEAM_B, TEXT, base, change_sets, leased, seed_change_set
from tests.store_db import (
    TEST_SETTINGS,
    Seeded,
    add_release,
    add_revision,
    app_backends_waiting_on_a_lock,
    caller,
    current_release,
    open_store,
    wait_for,
    with_role,
)

pytestmark = pytest.mark.anyio

QUOTE_HMAC = bytes(range(32))
EXCEPT = Condition("except", "hotfix", "Hotfixes are the exception.")
FREEZE = NewClaim(
    claim_text="Deploys freeze on Fridays",
    quote_text="Deploys freeze on Fridays.",
    quote_norm_hmac=QUOTE_HMAC,
    hmac_key_id="test-key-1",
    quote_start=0,
    quote_end=26,
    conditions=(EXCEPT,),
    extractor_version="fake@x1",
)
LUNCH = NewClaim(
    claim_text="Lunch is at noon",
    quote_text="Lunch is at noon.",
    quote_norm_hmac=bytes(32),
    hmac_key_id="test-key-1",
    quote_start=27,
    quote_end=44,
    conditions=(),
    extractor_version="fake@x1",
)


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
    conditions_quoted: bool = True,
    value_changed: bool = False,
) -> ProposalItem:
    return ProposalItem(
        claim_id=claim_id,
        claim_text=f"claim {claim_id}",
        quote_text=f"quote {claim_id}",
        conditions=conditions,
        verdict=verdict,
        confidence=confidence,
        inconsistency=inconsistency,
        target_revision_id=target,
        conditions_quoted=conditions_quoted,
        value_changed=value_changed,
    )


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
    assert seeded.db.query(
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

    stored = seeded.db.query("SELECT claim_id, claim_text FROM candidate_claims ORDER BY claim_id")
    assert ids is not None
    assert stored == [(ids[0], "Lunch is at noon"), (ids[1], "Deploys freeze on Fridays")]


async def test_claims_of_a_lease_that_is_no_longer_held_are_not_stored(store: PgStore, seeded: Seeded) -> None:
    lease = await leased(store)
    await end_judging(store, lease)

    ids = await add_claims(store, lease, [FREEZE])

    assert (ids, seeded.db.query("SELECT count(*) FROM candidate_claims")) == (None, [(0,)])


async def test_a_caller_of_another_team_stores_no_claims_for_the_record(store: PgStore, seeded: Seeded) -> None:
    lease = await leased(store)

    ids = await add_claims(store, lease, [FREEZE], by=caller(principal="carol"))

    assert (ids, seeded.db.query("SELECT count(*) FROM candidate_claims")) == (None, [(0,)])


# The record's lock


def is_locked(seeded: Seeded, record_id: int) -> bool:
    """Whether a transaction holds the record's row against a change of its state. The probe asks for the lock a
    take-over needs. A lock for a change of the key would also wait for the key share an insert into candidate_claims
    takes through its foreign key, and so tell nothing."""
    with psycopg.connect(seeded.db.migrator_url) as other:
        try:
            _ = other.execute("SELECT 1 FROM raw_records WHERE record_id = %s FOR NO KEY UPDATE NOWAIT", (record_id,))
        except psycopg.errors.LockNotAvailable:
            return True
        return False


async def test_the_record_stays_locked_while_its_claims_wait_for_the_proposal(store: PgStore, seeded: Seeded) -> None:
    """A take-over of the record, and a delete of it, wait until the proposal made of the claims is stored too."""
    lease = await leased(store)
    assert not is_locked(seeded, lease.record_id)

    async with store.write_tx(caller()) as uow:
        _ = await uow.proposals.add_claims(lease, [FREEZE])

        assert is_locked(seeded, lease.record_id)


async def test_the_record_is_locked_before_its_change_sets_are_looked_at(store: PgStore, seeded: Seeded) -> None:
    """A proposal that is not stored, because one already waits, changes nothing of the record and still held it."""
    lease = await leased(store)
    _ = seed_change_set(seeded, lease.record_id, status="pending")

    async with store.write_tx(caller()) as uow:
        assert await uow.proposals.add(lease, proposal(seeded, [item(1)])) is None

        assert is_locked(seeded, lease.record_id)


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
        " confidence_formula_version, judge_version, diff_hmac, pending_reason, reasons, status,"
        " previous_change_set_id",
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
            ["auto_mode_off"],
            "pending",
            None,
        )
    ]


async def test_an_item_keeps_the_candidate_and_no_text_of_its_target(store: PgStore, seeded: Seeded) -> None:
    lease = await leased(store)
    target = seeded.revisions[TEAM_A]
    one = item(
        7,
        "new",
        target=target,
        confidence=0.8,
        inconsistency="new_with_target",
        conditions=(EXCEPT,),
        conditions_quoted=False,
        value_changed=True,
    )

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
                    "conditions_quoted": False,
                    "value_changed": True,
                }
            ],
        )
    ]


async def test_the_stored_proposal_comes_back(store: PgStore, seeded: Seeded) -> None:
    lease = await leased(store)
    one = item(7, "update", target=seeded.revisions[TEAM_A], confidence=0.8, conditions=(EXCEPT,))

    stored = await add(store, lease, proposal(seeded, [one]))

    assert stored is not None
    [(created_at,)] = change_sets(seeded, "created_at")
    assert isinstance(created_at, datetime)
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
        created_at=created_at,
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


async def test_the_confidence_of_a_proposal_is_never_kept_above_that_of_its_least_certain_item(
    store: PgStore, seeded: Seeded
) -> None:
    items = [item(1, confidence=0.95), item(2, confidence=0.8996)]

    stored = await add(store, await leased(store), proposal(seeded, items))

    assert stored is not None
    assert stored.effective_confidence == 0.899
    assert change_sets(seeded, "verbalized_confidence, effective_confidence") == [(Decimal("0.899"), Decimal("0.899"))]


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


@pytest.mark.parametrize("status", ["rejected", "edit_requested", "stale", "conflict"])
async def test_a_new_proposal_follows_a_change_set_closed_without_being_confirmed(
    store: PgStore, seeded: Seeded, status: str
) -> None:
    lease = await leased(store)
    closed = seed_change_set(seeded, lease.record_id, status=status)

    assert await store.read(caller(), lambda uow: uow.proposals.last_closed(lease.record_id)) == closed


async def test_a_new_proposal_does_not_follow_an_approved_change_set(store: PgStore, seeded: Seeded) -> None:
    lease = await leased(store)
    _ = seed_change_set(seeded, lease.record_id, status="approved")

    assert await store.read(caller(), lambda uow: uow.proposals.last_closed(lease.record_id)) is None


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


async def test_admin_review_finds_no_closed_change_set_of_a_record_of_another_team(
    store: PgStore, seeded: Seeded
) -> None:
    lease = await leased(store)
    _ = seed_change_set(seeded, lease.record_id, status="rejected")
    dave = with_role(caller(principal="dave"), "admin")  # in team-b

    found = await store.read(dave, lambda uow: uow.proposals.last_closed(lease.record_id), admin_review=True)

    assert found is None


async def test_a_change_set_whose_items_are_damaged_is_not_read_as_a_proposal(store: PgStore, seeded: Seeded) -> None:
    lease, stored = await proposed(store, seeded)
    seeded.db.execute(
        """UPDATE change_sets SET items = '[{"claim_id": 1}]' WHERE change_set_id = %s""", stored.change_set_id
    )

    with pytest.raises(StoreError, match="stored items are not the candidates of a proposal"):
        _ = await store.read(caller(), lambda uow: uow.proposals.waiting_of(lease.record_id))


STORED_ITEM: dict[str, object] = {
    "claim_id": 1,
    "claim_text": "claim 1",
    "quote_text": "quote 1",
    "conditions": [],
    "verdict": "new",
    "confidence": 0.9,
    "inconsistency": None,
    "target_revision_id": None,
    "conditions_quoted": True,
    "value_changed": False,
}


def store_items(seeded: Seeded, change_set_id: int, items: object) -> None:
    seeded.db.execute(
        "UPDATE change_sets SET items = %s::jsonb WHERE change_set_id = %s", json.dumps(items), change_set_id
    )


async def test_an_item_written_as_the_store_writes_it_is_read_as_a_candidate(store: PgStore, seeded: Seeded) -> None:
    lease, stored = await proposed(store, seeded)
    store_items(seeded, stored.change_set_id, [STORED_ITEM])

    found = await store.read(caller(), lambda uow: uow.proposals.waiting_of(lease.record_id))

    assert found is not None
    assert found.proposal.items == (item(1),)


@pytest.mark.parametrize(
    "damage",
    [
        {"claim_id": True},
        {"claim_id": 0},
        {"target_revision_id": False},
        {"target_revision_id": 0},
        {"confidence": True},
        {"confidence": 7.5},
        {"confidence": -1},
        {"verdict": "maybe"},
        {"inconsistency": "odd"},
        {"conditions_quoted": 1},
        {"value_changed": "no"},
    ],
    ids=json.dumps,
)
async def test_a_change_set_with_one_damaged_value_in_an_item_is_not_read_as_a_proposal(
    store: PgStore, seeded: Seeded, damage: dict[str, object]
) -> None:
    lease, stored = await proposed(store, seeded)
    store_items(seeded, stored.change_set_id, [{**STORED_ITEM, **damage}])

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
    seeded.db.execute(
        "UPDATE knowledge_revisions SET status = 'deleted', claim_text = NULL, quote_text = NULL"
        " WHERE revision_id = %s",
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


async def test_admin_review_does_not_open_the_quotes_of_another_teams_targets(store: PgStore, seeded: Seeded) -> None:
    alice = caller(principal="alice")  # the org's admin, in team-a

    with pytest.raises(StoreAccessError):
        _ = await store.read(
            alice, lambda uow: uow.proposals.target_quotes(TEAM_B, [seeded.revisions[TEAM_B]]), admin_review=True
        )


# The reasons a change set waits for, and what the record remembers


def record_states(seeded: Seeded) -> list[tuple[object, ...]]:
    return seeded.db.query("SELECT ingest_status, next_retry_at IS NULL FROM raw_records")


async def test_storing_a_proposal_ends_the_records_judging(store: PgStore, seeded: Seeded) -> None:
    lease = await leased(store)

    _ = await add(store, lease, proposal(seeded, [item(1)]))

    assert record_states(seeded) == [("judged", True)]


async def test_a_change_set_keeps_every_reason_it_waits_for_under_the_first(store: PgStore, seeded: Seeded) -> None:
    new = proposal(seeded, [item(1)], reasons=("gate_failed", "auto_mode_off"))

    stored = await add(store, await leased(store), new)

    assert stored is not None
    assert (stored.reason, stored.reasons) == ("gate_failed", ("gate_failed", "auto_mode_off"))
    assert change_sets(seeded, "pending_reason, reasons") == [("gate_failed", ["gate_failed", "auto_mode_off"])]


async def test_the_reasons_of_a_waiting_proposal_are_read_with_it(store: PgStore, seeded: Seeded) -> None:
    lease = await leased(store)
    _ = await add(store, lease, proposal(seeded, [item(1)], reasons=("gate_failed", "auto_mode_off")))

    found = await store.read(caller(), lambda uow: uow.proposals.waiting_of(lease.record_id))

    assert found is not None
    assert found.proposal.reasons == ("gate_failed", "auto_mode_off")


async def test_a_closed_change_set_keeps_its_reasons_when_its_record_gets_another(
    store: PgStore, seeded: Seeded
) -> None:
    lease = await leased(store)
    _ = seed_change_set(seeded, lease.record_id, status="rejected", reasons=("gate_failed", "auto_mode_off"))

    _ = await add(store, lease, proposal(seeded, [item(1)], reasons=("auto_mode_off",)))

    assert change_sets(seeded, "reasons") == [(["gate_failed", "auto_mode_off"],), (["auto_mode_off"],)]


async def test_a_change_set_may_wait_for_each_reason_a_proposal_waits_for(store: PgStore, seeded: Seeded) -> None:
    lease = await leased(store)

    for reason in get_args(PendingReason):
        _ = seed_change_set(seeded, lease.record_id, reasons=(reason,))

    assert change_sets(seeded, "pending_reason, reasons") == [(r, [r]) for r in get_args(PendingReason)]


@pytest.mark.parametrize(
    "reasons",
    [["auto_mode_off", "sometimes"], ["gate_failed", "auto_mode_off"], []],
    ids=["a-word-that-is-no-reason", "another-first-than-the-one-listed", "none"],
)
async def test_the_table_refuses_reasons_that_are_not_those_of_the_one_listed(
    store: PgStore, seeded: Seeded, reasons: list[str]
) -> None:
    lease = await leased(store)
    listed_under_auto_mode_off = seed_change_set(seeded, lease.record_id)

    with pytest.raises(psycopg.errors.CheckViolation):
        seeded.db.execute(
            "UPDATE change_sets SET reasons = %s::text[] WHERE change_set_id = %s", reasons, listed_under_auto_mode_off
        )


@pytest.mark.parametrize(
    "reasons",
    [["auto_mode_off", "sometimes"], ["gate_failed", "auto_mode_off"], []],
    ids=["a-word-that-is-no-reason", "another-first-than-the-one-listed", "none"],
)
async def test_a_change_set_whose_reasons_are_damaged_is_not_read_as_a_proposal(
    store: PgStore, seeded: Seeded, reasons: list[str]
) -> None:
    lease, stored = await proposed(store, seeded)
    with psycopg.connect(seeded.db.migrator_url) as conn:
        # The table refuses such reasons, so the row is damaged with its check taken away.
        _ = conn.execute("ALTER TABLE change_sets DROP CONSTRAINT change_sets_reasons_chk")
        _ = conn.execute(
            "UPDATE change_sets SET reasons = %s::text[] WHERE change_set_id = %s", (reasons, stored.change_set_id)
        )

    with pytest.raises(StoreError, match="stored reasons are not those of the one it is listed under"):
        _ = await store.read(caller(), lambda uow: uow.proposals.waiting_of(lease.record_id))


async def live_record(store: PgStore) -> LiveRecord:
    found = await store.read(caller(), lambda uow: uow.records.find_live(TEAM_A, content_hmac(KEY.secret, TEXT)))
    assert found is not None
    return found


async def test_a_record_that_ended_with_a_proposal_is_read_as_proposed(store: PgStore, seeded: Seeded) -> None:
    _ = await proposed(store, seeded)

    found = await live_record(store)

    assert (found.status, found.proposed) == ("judged", True)


async def test_a_record_that_ended_without_a_proposal_is_not_read_as_proposed(store: PgStore) -> None:
    await end_judging(store, await leased(store))

    found = await live_record(store)

    assert (found.status, found.proposed) == ("judged", False)


@pytest.mark.parametrize("status", ["pending", "approved", "rejected", "edit_requested", "stale", "conflict"])
async def test_a_record_is_read_as_proposed_from_the_change_sets_made_by_judging_it(
    store: PgStore, seeded: Seeded, status: str
) -> None:
    """Whether a proposal was made of a record is read where the proposal is, so the two cannot disagree."""
    lease = await leased(store)
    await end_judging(store, lease)
    _ = seed_change_set(seeded, lease.record_id, status=status)

    assert (await live_record(store)).proposed


async def test_a_reconfirm_proposal_does_not_make_its_record_one_that_was_proposed(
    store: PgStore, seeded: Seeded
) -> None:
    lease = await leased(store)
    await end_judging(store, lease)
    _ = seed_change_set(seeded, lease.record_id, status="pending", judge_version="reconfirm-v0")

    assert not (await live_record(store)).proposed


async def test_a_proposal_that_is_not_stored_leaves_its_record_to_be_judged(store: PgStore, seeded: Seeded) -> None:
    lease = await leased(store)
    _ = seed_change_set(seeded, lease.record_id, status="pending")

    _ = await add(store, lease, proposal(seeded, [item(1)]))

    assert record_states(seeded) == [("collected", False)]


# A leased record that already has a change set waiting


async def end_with_waiting(store: PgStore, lease: Lease, by: CallerPrincipal | None = None) -> Waiting | None:
    async with store.write_tx(by or caller()) as uow:
        return await uow.proposals.end_with_waiting(lease)


async def test_a_leased_record_that_has_a_change_set_waiting_ends_judged_with_it(
    store: PgStore, seeded: Seeded
) -> None:
    lease = await leased(store)
    waiting = seed_change_set(seeded, lease.record_id, status="pending")

    found = await end_with_waiting(store, lease)

    assert found is not None
    assert found.proposal.change_set_id == waiting
    assert record_states(seeded) == [("judged", True)]


async def test_the_change_set_a_record_ends_with_comes_with_the_quotes_of_its_targets(
    store: PgStore, seeded: Seeded
) -> None:
    lease = await leased(store)
    target = seeded.revisions[TEAM_A]
    update = {**STORED_ITEM, "verdict": "update", "target_revision_id": target}
    _ = seed_change_set(seeded, lease.record_id, status="pending", items=json.dumps([update]))

    found = await end_with_waiting(store, lease)

    assert found is not None
    assert found.proposal.items == (item(1, "update", target=target),)
    assert found.target_quotes == {target: "acme-org/team/team-a"}


async def test_a_leased_record_with_no_change_set_waiting_stays_to_be_judged(store: PgStore, seeded: Seeded) -> None:
    lease = await leased(store)

    found = await end_with_waiting(store, lease)

    assert found is None
    assert record_states(seeded) == [("collected", False)]


@pytest.mark.parametrize("status", ["approved", "rejected", "edit_requested", "stale", "conflict"])
async def test_a_closed_change_set_does_not_end_the_record(store: PgStore, seeded: Seeded, status: str) -> None:
    lease = await leased(store)
    _ = seed_change_set(seeded, lease.record_id, status=status)

    found = await end_with_waiting(store, lease)

    assert found is None
    assert record_states(seeded) == [("collected", False)]


async def test_a_reconfirm_proposal_that_waits_does_not_end_the_record(store: PgStore, seeded: Seeded) -> None:
    lease = await leased(store)
    _ = seed_change_set(seeded, lease.record_id, status="pending", judge_version="reconfirm-v0")

    found = await end_with_waiting(store, lease)

    assert found is None
    assert record_states(seeded) == [("collected", False)]


async def test_a_lease_that_is_no_longer_held_does_not_end_the_record(store: PgStore, seeded: Seeded) -> None:
    """The request that took the record over is judging it: its lease stays, and it finds the change set itself."""
    lease = await leased(store)
    async with store.write_tx(caller()) as uow:
        assert await uow.records.release(lease)
        taken = await uow.records.take_over(lease.record_id)
    _ = seed_change_set(seeded, lease.record_id, status="pending")

    found = await end_with_waiting(store, lease)

    assert found is None
    assert seeded.db.query("SELECT ingest_status, next_retry_at FROM raw_records") == [("collected", taken.until)]


async def test_a_caller_of_another_team_does_not_end_the_record(store: PgStore, seeded: Seeded) -> None:
    lease = await leased(store)
    _ = seed_change_set(seeded, lease.record_id, status="pending")

    found = await end_with_waiting(store, lease, by=caller(principal="carol"))

    assert found is None
    assert record_states(seeded) == [("collected", False)]


# A lock wait that outlasts the 5 s wait_for allows: the request below waits for its row while the test finds it
# waiting and stores a change set, and it must not give up on the lock first.
PATIENT = replace(TEST_SETTINGS, lock_timeout_s=10.0)


async def test_a_change_set_stored_while_the_request_waited_for_the_record_is_found(seeded: Seeded) -> None:
    """The look comes once the record's row is locked, so it sees what a transaction that held the row before it
    left: a look made first would miss a change set stored while the request waited, and leave the record collected
    next to it."""
    stored: list[int] = []
    found: list[Waiting | None] = []

    async with open_store(seeded.db.app_url, PATIENT) as (patient, _):
        lease = await leased(patient)

        async def request() -> None:
            found.append(await end_with_waiting(patient, lease))

        with psycopg.connect(seeded.db.migrator_url) as holder:
            _ = holder.execute("SELECT 1 FROM raw_records WHERE record_id = %s FOR NO KEY UPDATE", (lease.record_id,))
            async with anyio.create_task_group() as requests:
                requests.start_soon(request)
                await wait_for(lambda: app_backends_waiting_on_a_lock(seeded.db) == 1)
                stored.append(seed_change_set(seeded, lease.record_id, status="pending"))
                holder.rollback()

    assert len(stored) == 1
    assert [None if one is None else one.proposal.change_set_id for one in found] == stored
    assert record_states(seeded) == [("judged", True)]


async def test_the_record_stays_locked_after_the_look_for_its_waiting_change_set(
    store: PgStore, seeded: Seeded
) -> None:
    """Nothing takes the record over, and no request stores a proposal of it, between the look and what the
    transaction writes next."""
    lease = await leased(store)

    async with store.write_tx(caller()) as uow:
        assert await uow.proposals.end_with_waiting(lease) is None

        assert is_locked(seeded, lease.record_id)


# What a proposal to store must be


def test_a_proposal_of_no_candidate_is_refused(seeded: Seeded) -> None:
    with pytest.raises(ValueError, match="at least one candidate and one reason"):
        _ = proposal(seeded, [])


def test_a_proposal_that_waits_for_no_reason_is_refused(seeded: Seeded) -> None:
    with pytest.raises(ValueError, match="at least one candidate and one reason"):
        _ = proposal(seeded, [item(1)], reasons=())


def test_a_proposal_whose_reasons_are_out_of_their_order_is_refused(seeded: Seeded) -> None:
    with pytest.raises(ValueError, match="reasons are each given once, in the order they are listed in"):
        _ = proposal(seeded, [item(1)], reasons=("auto_mode_off", "gate_failed"))


def test_a_proposal_that_gives_a_reason_twice_is_refused(seeded: Seeded) -> None:
    with pytest.raises(ValueError, match="reasons are each given once, in the order they are listed in"):
        _ = proposal(seeded, [item(1)], reasons=("auto_mode_off", "auto_mode_off"))


def test_a_proposal_made_by_judging_a_record_does_not_wait_as_a_reconfirm_does(seeded: Seeded) -> None:
    with pytest.raises(ValueError, match="reconfirm_superseded is the reason of a reconfirm proposal"):
        _ = proposal(seeded, [item(1)], reasons=("reconfirm_superseded", "auto_mode_off"))


@pytest.mark.parametrize("digest", [b"", bytes(31), bytes(33)], ids=["empty", "short", "long"])
def test_a_proposal_whose_hash_is_not_one_digest_long_is_refused(seeded: Seeded, digest: bytes) -> None:
    with pytest.raises(ValueError, match="a SHA-256 digest is 32 bytes"):
        _ = replace(proposal(seeded, [item(1)]), diff_hmac=digest)


def test_what_a_proposal_says_as_a_whole_follows_from_its_items(seeded: Seeded) -> None:
    new = proposal(
        seeded,
        [
            item(3, "update", target=7, confidence=0.95),
            item(1, "new", confidence=0.8996),
            item(2, "contradict", target=5, confidence=0.9),
            item(4, "update", target=7, confidence=0.9),
        ],
    )

    assert (new.primary_verdict, new.effective_confidence, new.touched_revision_ids) == ("contradict", 0.899, (5, 7))
