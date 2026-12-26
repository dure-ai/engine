"""memory_pending's use case: who may read the review queue, which scopes each role reads, what an entry shows and the
rows admin review leaves. On the database."""

from collections.abc import Awaitable, Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import replace
from datetime import UTC, datetime
from typing import cast

import pytest

from dure_mem.app.candidates import CandidateView
from dure_mem.app.decision_service import DecisionService, HeldView, PendingQueue, PendingView
from dure_mem.domain.access import can_see_scope
from dure_mem.domain.models import CallerPrincipal, InternalCapability, ScopeRef
from dure_mem.errors import DureError, StoreError
from dure_mem.infra.postgres.uow import PgStore, PgUnitOfWork
from dure_mem.ports.store import HeldRevision, Proposal, ReviewQueue, StorePort, UnitOfWork, Waiting
from tests.auth_world import MemoryAudit
from tests.proposal_db import TEAM_A, TEAM_B, everywhere, hold, requote, waiting
from tests.store_db import Seeded, buckets, caller, callers
from tests.untyped import json_list, json_object

pytestmark = pytest.mark.anyio

ORG = ScopeRef("acme-org", "org", "*")
PERSONAL = {name: ScopeRef("acme-org", "personal", name) for name in ("alice", "bob", "carol", "dave")}

GLOBEX_TEAM_A = ScopeRef("globex-org", "team", "team-a")

# The diff_hash of proposal_db.DIFF_HMAC, written out.
DIFF_HASH = "hmac-sha256:202122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f"

MONDAY = datetime(2026, 12, 21, 9, 0, tzinfo=UTC)

ALICE = caller(principal="alice")  # admin, team-a
BOB = caller(principal="bob")  # member, team-a
CAROL = caller(principal="carol")  # reviewer, team-b


async def pending(
    store: StorePort, by: CallerPrincipal, *, scope: str | None = None, limit: int = 20, audit: MemoryAudit | None = None
) -> PendingQueue:
    return await DecisionService(store, audit or MemoryAudit()).pending(by, scope_type=scope, limit=limit)


def ids(queue: PendingQueue) -> list[int]:
    return [one.change_set_id for one in queue.pending_change_sets]


def review_rows(seeded: Seeded) -> list[tuple[object, ...]]:
    return seeded.db.query("SELECT actor_principal_id, actor_role, tool, target_kind, target_id, result, error_code"
        " FROM decision_audit_log ORDER BY target_kind, target_id::bigint",
    )


def knowledge_id_of(seeded: Seeded, revision_id: int) -> int:
    [(knowledge_id,)] = seeded.db.query("SELECT knowledge_id FROM knowledge_revisions WHERE revision_id = %s", revision_id
    )
    assert isinstance(knowledge_id, int)
    return knowledge_id


# Who may read the queue


async def test_a_member_may_not_read_the_queue(store: PgStore, seeded: Seeded) -> None:
    _ = waiting(seeded, TEAM_A)

    with pytest.raises(DureError) as refused:
        _ = await pending(store, BOB)

    assert refused.value.error_code == "PERMISSION_DENIED"


async def test_a_members_refusal_is_audited_as_one_of_the_role(store: PgStore) -> None:
    audit = MemoryAudit()

    with pytest.raises(DureError):
        _ = await pending(store, BOB, audit=audit)

    assert [(row.actor_principal_id, row.tool, row.result, row.error_code) for row in audit.rows] == [
        ("bob", "memory_pending", "rejected_role", "PERMISSION_DENIED")
    ]


async def test_the_use_case_refuses_a_member_before_it_checks_the_arguments(store: PgStore) -> None:
    with pytest.raises(DureError) as refused:
        _ = await pending(store, BOB, scope="everything", limit=0)

    assert refused.value.error_code == "PERMISSION_DENIED"


async def test_a_reviewer_reads_what_waits_in_their_team(store: PgStore, seeded: Seeded) -> None:
    own = waiting(seeded, TEAM_B)
    _ = waiting(seeded, TEAM_A)

    assert ids(await pending(store, CAROL)) == [own]


async def test_a_reviewers_queue_holds_no_personal_and_no_org_proposal(store: PgStore, seeded: Seeded) -> None:
    _ = waiting(seeded, PERSONAL["carol"])
    _ = waiting(seeded, ORG)
    hold(seeded, seeded.revisions[ORG])

    queue = await pending(store, CAROL)

    assert (queue.held_revisions, queue.pending_change_sets) == ((), ())


async def test_a_reviewer_may_name_the_team_scope(store: PgStore, seeded: Seeded) -> None:
    own = waiting(seeded, TEAM_B)

    assert ids(await pending(store, CAROL, scope="team")) == [own]


@pytest.mark.parametrize("scope", ["personal", "org"])
async def test_a_reviewer_may_not_ask_for_another_kind_of_scope(store: PgStore, scope: str) -> None:
    audit = MemoryAudit()

    with pytest.raises(DureError) as refused:
        _ = await pending(store, CAROL, scope=scope, audit=audit)

    assert refused.value.error_code == "PERMISSION_DENIED"
    assert [(row.actor_principal_id, row.result) for row in audit.rows] == [("carol", "rejected_role")]


@pytest.mark.parametrize(("limit", "field"), [(0, "limit"), (101, "limit")])
async def test_a_reviewers_arguments_are_checked_before_the_kind_of_scope_they_ask_for(
    store: PgStore, limit: int, field: str
) -> None:
    audit = MemoryAudit()

    with pytest.raises(DureError) as refused:
        _ = await pending(store, CAROL, scope="org", limit=limit, audit=audit)

    assert (refused.value.error_code, refused.value.field, audit.rows) == ("INVALID_ARGUMENT", field, [])


async def test_a_role_with_no_row_in_the_table_of_roles_reads_no_queue(store: PgStore, seeded: Seeded) -> None:
    _ = waiting(seeded, TEAM_B)
    auditor = cast(CallerPrincipal, cast(object, _Auditor()))

    with pytest.raises(DureError) as refused:
        _ = await pending(store, auditor)

    assert (refused.value.error_code, refused.value.message) == (
        "PERMISSION_DENIED",
        "the auditor role reads no review queue",
    )


async def test_an_admin_reads_what_waits_anywhere_in_the_org(store: PgStore, seeded: Seeded) -> None:
    placed = everywhere(seeded)
    in_org = [bucket for bucket in buckets() if bucket.org_id == "acme-org"]

    queue = await pending(store, ALICE, limit=100)

    assert sorted(ids(queue)) == sorted(placed[bucket][0] for bucket in in_org)
    assert sorted(held.revision_id for held in queue.held_revisions) == sorted(placed[bucket][1] for bucket in in_org)


@pytest.mark.parametrize(
    ("scope", "expected"),
    [("personal", list(PERSONAL.values())), ("team", [TEAM_A, TEAM_B]), ("org", [ORG])],
    ids=["personal", "team", "org"],
)
async def test_an_admin_may_read_one_kind_of_scope(
    store: PgStore, seeded: Seeded, scope: str, expected: list[ScopeRef]
) -> None:
    placed = everywhere(seeded)

    queue = await pending(store, ALICE, scope=scope, limit=100)

    assert sorted(ids(queue)) == sorted(placed[bucket][0] for bucket in expected)


@pytest.mark.parametrize("by", callers(), ids=lambda c: f"{c.org_id}-{c.principal_id}-{c.role}")
async def test_no_caller_is_shown_anything_outside_what_their_role_reviews(
    store: PgStore, seeded: Seeded, by: CallerPrincipal
) -> None:
    placed = everywhere(seeded)
    reviewed = {
        "member": [],
        "reviewer": [ScopeRef(by.org_id, "team", by.team_id)],
        "admin": [bucket for bucket in buckets() if bucket.org_id == by.org_id],
    }[by.role]

    try:
        queue = await pending(store, by, limit=100)
    except DureError as refused:
        shown = (refused.error_code, refused.message)
    else:
        shown = (sorted(ids(queue)), sorted(held.revision_id for held in queue.held_revisions))

    if by.role == "member":
        assert shown == ("PERMISSION_DENIED", "the member role reads no review queue")
    else:
        assert shown == (sorted(placed[b][0] for b in reviewed), sorted(placed[b][1] for b in reviewed))


# The arguments


async def test_a_scope_that_is_no_kind_of_scope_is_refused(store: PgStore) -> None:
    with pytest.raises(DureError) as refused:
        _ = await pending(store, ALICE, scope="everything")

    assert (refused.value.error_code, refused.value.field) == ("INVALID_ARGUMENT", "scope")


@pytest.mark.parametrize("limit", [0, 101, -5, True])
async def test_a_limit_that_is_no_count_from_one_to_a_hundred_is_refused(store: PgStore, limit: int) -> None:
    with pytest.raises(DureError) as refused:
        _ = await pending(store, ALICE, limit=limit)

    assert (refused.value.error_code, refused.value.field) == ("INVALID_ARGUMENT", "limit")


async def test_the_queue_holds_at_most_the_limit(store: PgStore, seeded: Seeded) -> None:
    first = waiting(seeded, TEAM_A, "contradict")
    _ = waiting(seeded, TEAM_A, "new")

    assert ids(await pending(store, ALICE, limit=1)) == [first]


# What an entry shows


async def test_a_waiting_proposal_is_shown_with_what_a_decision_needs(store: PgStore, seeded: Seeded) -> None:
    target = seeded.revisions[TEAM_B]
    change_set_id = waiting(seeded, TEAM_B, "update", reason="gate_failed", target=target)

    [one] = (await pending(store, CAROL)).pending_change_sets

    # The days are counted from fixed times further down: a row made just now is read on the next day at midnight.
    assert (replace(one, pending_business_days=0),) == (
        PendingView(
            change_set_id=change_set_id,
            scope_type="team",
            owner_id="team-b",
            reason="gate_failed",
            primary_verdict="update",
            effective_confidence=0.5,
            pending_business_days=0,
            diff_hash=DIFF_HASH,
            candidates=(
                CandidateView(
                    claim_id=1,
                    claim_text="claim of team-b",
                    quote_text="quote of team-b",
                    conditions=(),
                    verdict="update",
                    confidence=0.5,
                    inconsistency=None,
                    target_revision_id=target,
                    target_quote_text="acme-org/team/team-b",
                ),
            ),
        ),
    )


async def test_a_proposal_that_waits_for_two_reasons_is_shown_under_the_one_it_is_listed_under(
    store: PgStore, seeded: Seeded
) -> None:
    _ = waiting(seeded, TEAM_B, reason="gate_failed", more_reasons=["auto_mode_off"])

    [one] = (await pending(store, CAROL)).pending_change_sets

    assert one.reason == "gate_failed"


async def test_a_held_revision_is_shown_with_its_reason_and_text(store: PgStore, seeded: Seeded) -> None:
    revision = seeded.revisions[TEAM_B]
    requote(seeded, revision, "the quote that was lost")
    hold(seeded, revision, "quote_lost")

    queue = await pending(store, CAROL)

    assert queue.held_revisions == (
        HeldView(
            revision_id=revision,
            knowledge_id=knowledge_id_of(seeded, revision),
            scope_type="team",
            owner_id="team-b",
            hold_reason="quote_lost",
            claim_text="acme-org/team/team-b",
            quote_text="the quote that was lost",
        ),
    )


# The answer of a store that returns a queue of a test's own making


def proposal_in(scope: ScopeRef, change_set_id: int = 41, *, made: datetime = MONDAY) -> Waiting:
    return Waiting(
        Proposal(
            change_set_id=change_set_id,
            record_id=7,
            scope=scope,
            base_release_id=3,
            previous_change_set_id=None,
            items=(),
            primary_verdict="contradict",
            effective_confidence=0.5,
            reason="contradict",
            reasons=("contradict", "auto_mode_off"),
            diff_hmac=bytes(range(32, 64)),
            created_at=made,
        ),
        {},
    )


def held_in(scope: ScopeRef, revision_id: int = 9) -> HeldRevision:
    return HeldRevision(
        revision_id=revision_id,
        knowledge_id=5,
        scope=scope,
        hold_reason="quote_lost",
        claim_text="a claim no caller outside its scope may read",
        quote_text="its quote",
    )


class _Auditor:
    """A caller with a role the table of roles has no row for, which CallerPrincipal itself refuses to hold."""

    org_id: str = "acme-org"
    team_id: str = "team-b"
    principal_id: str = "erin"
    role: str = "auditor"
    is_admin: bool = False


class _Review:
    def __init__(self, queue: ReviewQueue) -> None:
        self._queue: ReviewQueue = queue

    async def queue(self, scope_types: object, limit: int) -> ReviewQueue:
        return self._queue


class _Uow:
    def __init__(self, queue: ReviewQueue) -> None:
        self.review: _Review = _Review(queue)


class Returning:
    """The store, with a review queue that holds whatever a test gives it: what a scope filter that went wrong
    would let through, noting whether each read asked for admin review. Writes go to the real store, unless they
    are made to fail."""

    def __init__(self, store: PgStore, queue: ReviewQueue, *, writes_fail: bool = False) -> None:
        self._store: PgStore = store
        self._queue: ReviewQueue = queue
        self._writes_fail: bool = writes_fail
        self.read_under_admin_review: list[bool] = []

    async def read[T](
        self, caller: CallerPrincipal, block: Callable[[UnitOfWork], Awaitable[T]], *, admin_review: bool = False
    ) -> T:
        self.read_under_admin_review.append(admin_review)
        return await block(cast(UnitOfWork, cast(object, _Uow(self._queue))))

    def write_tx(
        self,
        caller: CallerPrincipal,
        *,
        admin_review: bool = False,
        internal_capability: InternalCapability | None = None,
    ) -> AbstractAsyncContextManager[PgUnitOfWork]:
        if self._writes_fail:
            raise StoreError("the audit row could not be written")
        return self._store.write_tx(caller, admin_review=admin_review, internal_capability=internal_capability)


def of(*, held: tuple[HeldRevision, ...] = (), proposals: tuple[Waiting, ...] = ()) -> ReviewQueue:
    return ReviewQueue(held, proposals, read_at=MONDAY)


@pytest.mark.parametrize(
    ("by", "scope", "queue"),
    [
        (ALICE, None, of(proposals=(proposal_in(GLOBEX_TEAM_A),))),
        (ALICE, None, of(held=(held_in(GLOBEX_TEAM_A),))),
        (CAROL, None, of(proposals=(proposal_in(ORG),))),
        (CAROL, None, of(held=(held_in(PERSONAL["carol"]),))),
        (CAROL, None, of(proposals=(proposal_in(TEAM_A),))),
        (ALICE, "team", of(proposals=(proposal_in(PERSONAL["bob"]),))),
        (ALICE, "team", of(held=(held_in(ORG),))),
        (ALICE, None, of(proposals=(proposal_in(TEAM_B), proposal_in(GLOBEX_TEAM_A, 42)))),
    ],
    ids=[
        "an-admin-a-proposal-of-another-org",
        "an-admin-a-held-revision-of-another-org",
        "a-reviewer-an-org-proposal",
        "a-reviewer-their-own-personal-held-revision",
        "a-reviewer-a-proposal-of-another-team",
        "an-admin-who-named-team-a-personal-proposal",
        "an-admin-who-named-team-an-org-held-revision",
        "an-admin-one-entry-of-their-org-and-one-of-another",
    ],
)
async def test_an_entry_the_store_returns_outside_what_the_caller_reviews_fails_the_call_and_leaves_no_row(
    store: PgStore, seeded: Seeded, by: CallerPrincipal, scope: str | None, queue: ReviewQueue
) -> None:
    with pytest.raises(StoreError, match="outside what the caller reviews"):
        _ = await pending(Returning(store, queue), by, scope=scope)

    assert review_rows(seeded) == []


async def test_no_answer_goes_out_when_its_rows_cannot_be_written(store: PgStore) -> None:
    queue = of(proposals=(proposal_in(TEAM_B),))

    with pytest.raises(StoreError, match="the audit row could not be written"):
        _ = await pending(Returning(store, queue, writes_fail=True), ALICE)


async def test_an_admin_shown_only_their_own_scopes_is_answered_without_a_write(store: PgStore) -> None:
    queue = of(proposals=(proposal_in(TEAM_A),))

    answer = await pending(Returning(store, queue, writes_fail=True), ALICE)

    assert ids(answer) == [41]


@pytest.mark.parametrize(("by", "expected"), [(ALICE, [True]), (CAROL, [False])], ids=["an-admin", "a-reviewer"])
async def test_only_an_admins_read_asks_for_admin_review(
    store: PgStore, by: CallerPrincipal, expected: list[bool]
) -> None:
    returning = Returning(store, of())

    _ = await pending(returning, by)

    assert returning.read_under_admin_review == expected


@pytest.mark.parametrize(
    ("made", "expected"),
    [
        (MONDAY, 0),
        (datetime(2026, 12, 20, 23, 0, tzinfo=UTC), 1),
        (datetime(2026, 12, 18, 9, 0, tzinfo=UTC), 1),
        (datetime(2026, 12, 14, 9, 0, tzinfo=UTC), 5),
    ],
    ids=["the-same-day", "late-on-sunday-utc", "the-friday-before", "a-week-before"],
)
async def test_a_proposal_shows_the_business_days_between_the_day_it_was_made_and_the_read(
    store: PgStore, made: datetime, expected: int
) -> None:
    queue = of(proposals=(proposal_in(TEAM_B, made=made),))

    [one] = (await pending(Returning(store, queue), CAROL)).pending_change_sets

    assert one.pending_business_days == expected


async def test_the_answer_has_the_keys_of_the_tools_schema(store: PgStore) -> None:
    queue = of(held=(held_in(TEAM_B),), proposals=(proposal_in(TEAM_B, made=datetime(2026, 12, 18, 9, 0, tzinfo=UTC)),))

    answer = (await pending(Returning(store, queue), CAROL)).to_json()

    assert answer == {
        "held_revisions": [
            {
                "revision_id": 9,
                "knowledge_id": 5,
                "scope_type": "team",
                "owner_id": "team-b",
                "hold_reason": "quote_lost",
                "claim_text": "a claim no caller outside its scope may read",
                "quote_text": "its quote",
                "linked_change_set_id": None,
            }
        ],
        "pending_change_sets": [
            {
                "change_set_id": 41,
                "scope_type": "team",
                "owner_id": "team-b",
                "reason": "contradict",
                "primary_verdict": "contradict",
                "effective_confidence": 0.5,
                "canon_ahead": False,
                "quote_lost_count": 0,
                "pending_business_days": 1,
                "diff_hash": DIFF_HASH,
                "candidates": [],
            }
        ],
    }


async def test_a_candidate_is_answered_with_the_keys_of_the_tools_schema(store: PgStore, seeded: Seeded) -> None:
    target = seeded.revisions[TEAM_B]
    _ = waiting(seeded, TEAM_B, "update", target=target)

    [one] = json_list((await pending(store, CAROL)).to_json()["pending_change_sets"])

    assert json_object(one)["candidates"] == [
        {
            "claim_id": 1,
            "claim_text": "claim of team-b",
            "quote_text": "quote of team-b",
            "conditions": [],
            "verdict": "update",
            "confidence": 0.5,
            "inconsistency": None,
            "target_revision_id": target,
            "target_quote_text": "acme-org/team/team-b",
        }
    ]


# The rows admin review leaves


async def test_each_proposal_and_held_revision_shown_outside_the_admins_own_scopes_leaves_a_row(
    store: PgStore, seeded: Seeded
) -> None:
    placed = everywhere(seeded)
    outside = [b for b in buckets() if b.org_id == "acme-org" and not can_see_scope(ALICE, b)]

    _ = await pending(store, ALICE, limit=100)

    assert set(outside) == {TEAM_B, PERSONAL["bob"], PERSONAL["carol"], PERSONAL["dave"]}
    assert review_rows(seeded) == [
        *(
            ("alice", "admin", "memory_pending", "change_set", str(change_set), "admin_review_used", "NONE")
            for change_set in sorted(placed[b][0] for b in outside)
        ),
        *(
            ("alice", "admin", "memory_pending", "revision", str(revision), "admin_review_used", "NONE")
            for revision in sorted(placed[b][1] for b in outside)
        ),
    ]


async def test_an_admin_who_is_shown_only_their_own_scopes_leaves_no_row(store: PgStore, seeded: Seeded) -> None:
    _ = waiting(seeded, TEAM_A)
    _ = waiting(seeded, ORG)
    _ = waiting(seeded, PERSONAL["alice"])

    queue = await pending(store, ALICE)

    assert (len(queue.pending_change_sets), review_rows(seeded)) == (3, [])


async def test_what_the_limit_left_out_leaves_no_row(store: PgStore, seeded: Seeded) -> None:
    shown = waiting(seeded, TEAM_B, "contradict")
    _ = waiting(seeded, TEAM_B, "new")

    _ = await pending(store, ALICE, limit=1)

    assert [row[4] for row in review_rows(seeded)] == [str(shown)]


async def test_a_reviewer_leaves_no_row(store: PgStore, seeded: Seeded) -> None:
    _ = waiting(seeded, TEAM_B)

    _ = await pending(store, CAROL)

    assert review_rows(seeded) == []
