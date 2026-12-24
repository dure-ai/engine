"""memory_pending's use case: who may read the review queue, which scopes each role reads, what an entry shows and the
rows admin review leaves. On the database."""

import pytest

from dure_mem.app.candidates import CandidateView
from dure_mem.app.decision_service import DecisionService, HeldView, PendingQueue, PendingView
from dure_mem.domain.access import can_see_scope
from dure_mem.domain.models import CallerPrincipal, ScopeRef
from dure_mem.domain.text_norm import diff_hash_text
from dure_mem.errors import DureError
from dure_mem.infra.postgres.uow import PgStore
from tests.auth_world import MemoryAudit
from tests.proposal_db import DIFF_HMAC, TEAM_A, TEAM_B, hold, waiting
from tests.store_db import Seeded, buckets, caller, callers, migrator_rows

pytestmark = pytest.mark.anyio

ORG = ScopeRef("acme-org", "org", "*")
PERSONAL = {name: ScopeRef("acme-org", "personal", name) for name in ("alice", "bob", "carol", "dave")}

ALICE = caller(principal="alice")  # admin, team-a
BOB = caller(principal="bob")  # member, team-a
CAROL = caller(principal="carol")  # reviewer, team-b


async def pending(
    store: PgStore, by: CallerPrincipal, *, scope: str | None = None, limit: int = 20, audit: MemoryAudit | None = None
) -> PendingQueue:
    return await DecisionService(store, audit or MemoryAudit()).pending(by, scope_type=scope, limit=limit)


def ids(queue: PendingQueue) -> list[int]:
    return [one.change_set_id for one in queue.pending_change_sets]


def review_rows(seeded: Seeded) -> list[tuple[object, ...]]:
    return migrator_rows(
        seeded.db,
        "SELECT actor_principal_id, actor_role, tool, target_kind, target_id, result, error_code"
        " FROM decision_audit_log ORDER BY target_kind, target_id::bigint",
    )


def everywhere(seeded: Seeded) -> dict[ScopeRef, tuple[int, int]]:
    """One waiting change set and one held revision in each of the 14 buckets: (change set, revision) by bucket."""
    placed: dict[ScopeRef, tuple[int, int]] = {}
    for bucket in buckets():
        hold(seeded, seeded.revisions[bucket])
        placed[bucket] = (waiting(seeded, bucket), seeded.revisions[bucket])
    return placed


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


async def test_a_member_is_refused_whatever_else_is_wrong_with_the_call(store: PgStore) -> None:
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


@pytest.mark.parametrize("limit", [0, 101, -5])
async def test_a_limit_outside_one_to_a_hundred_is_refused(store: PgStore, limit: int) -> None:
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
    change_set_id = waiting(seeded, TEAM_B, "update", reason="gate_failed", target=target, age="7 days")

    queue = await pending(store, CAROL)

    assert queue.pending_change_sets == (
        PendingView(
            change_set_id=change_set_id,
            scope_type="team",
            owner_id="team-b",
            reason="gate_failed",
            primary_verdict="update",
            effective_confidence=0.5,
            canon_ahead=False,
            quote_lost_count=0,
            pending_business_days=5,
            diff_hash=diff_hash_text(DIFF_HMAC),
            candidates=(
                CandidateView(
                    1, "claim of team-b", "quote of team-b", (), "update", 0.5, None, target, "acme-org/team/team-b"
                ),
            ),
        ),
    )


async def test_a_proposal_made_today_has_waited_no_business_day(store: PgStore, seeded: Seeded) -> None:
    _ = waiting(seeded, TEAM_B)

    [one] = (await pending(store, CAROL)).pending_change_sets

    assert one.pending_business_days == 0


async def test_a_held_revision_is_shown_with_its_reason_and_text(store: PgStore, seeded: Seeded) -> None:
    revision = seeded.revisions[TEAM_B]
    hold(seeded, revision, "quote_lost")
    [(knowledge_id,)] = migrator_rows(
        seeded.db, "SELECT knowledge_id FROM knowledge_revisions WHERE revision_id = %s", revision
    )
    assert isinstance(knowledge_id, int)

    queue = await pending(store, CAROL)

    assert queue.held_revisions == (
        HeldView(
            revision, knowledge_id, "team", "team-b", "quote_lost", "acme-org/team/team-b", "acme-org/team/team-b", None
        ),
    )


async def test_the_answer_has_the_keys_of_the_tools_schema(store: PgStore, seeded: Seeded) -> None:
    hold(seeded, seeded.revisions[TEAM_B], "source_deleted")
    change_set_id = waiting(seeded, TEAM_B)

    answer = (await pending(store, CAROL)).to_json()

    assert answer == {
        "held_revisions": [
            {
                "revision_id": seeded.revisions[TEAM_B],
                "knowledge_id": answer["held_revisions"][0]["knowledge_id"],  # pyright: ignore[reportIndexIssue]
                "scope_type": "team",
                "owner_id": "team-b",
                "hold_reason": "source_deleted",
                "claim_text": None,
                "quote_text": None,
                "linked_change_set_id": None,
            }
        ],
        "pending_change_sets": [
            {
                "change_set_id": change_set_id,
                "scope_type": "team",
                "owner_id": "team-b",
                "reason": "auto_mode_off",
                "primary_verdict": "new",
                "effective_confidence": 0.5,
                "canon_ahead": False,
                "quote_lost_count": 0,
                "pending_business_days": 0,
                "diff_hash": diff_hash_text(DIFF_HMAC),
                "candidates": [
                    {
                        "claim_id": 1,
                        "claim_text": "claim of team-b",
                        "quote_text": "quote of team-b",
                        "conditions": [],
                        "verdict": "new",
                        "confidence": 0.5,
                        "inconsistency": None,
                        "target_revision_id": None,
                        "target_quote_text": None,
                    }
                ],
            }
        ],
    }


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
