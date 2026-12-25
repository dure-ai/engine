"""The review queue as the store reads it: what waits for a person, in which scopes and in which order, and the rows
admin review leaves behind. On the database."""

from datetime import UTC, datetime, timedelta

import psycopg
import pytest

from dure_mem.domain.access import can_see_scope
from dure_mem.domain.models import CallerPrincipal, ScopeRef, ScopeType
from dure_mem.errors import StoreAccessError
from dure_mem.infra.postgres.uow import PgStore
from dure_mem.ports.store import HeldRevision, Opened, ReviewQueue
from tests.proposal_db import DIFF_HMAC, TEAM_A, TEAM_B, hold, requote, waiting
from tests.store_db import Seeded, add_revision, buckets, caller, callers, current_release, migrator_rows

pytestmark = pytest.mark.anyio

ALL: tuple[ScopeType, ...] = ("personal", "team", "org")
ORG = ScopeRef("acme-org", "org", "*")
BOB = ScopeRef("acme-org", "personal", "bob")
CAROL = ScopeRef("acme-org", "personal", "carol")
ALICE = caller(principal="alice")  # the admin of acme-org, in team-a


async def queue(
    store: PgStore,
    by: CallerPrincipal | None = None,
    scope_types: tuple[ScopeType, ...] = ALL,
    *,
    limit: int = 100,
    admin_review: bool = False,
) -> ReviewQueue:
    return await store.read(by or caller(), lambda uow: uow.review.queue(scope_types, limit), admin_review=admin_review)


def ids(found: ReviewQueue) -> list[int]:
    return [one.proposal.change_set_id for one in found.proposals]


def new_revision(seeded: Seeded, scope: ScopeRef, status: str = "active", *, closed: bool = False) -> int:
    with psycopg.connect(seeded.db.migrator_url) as conn:
        release = current_release(conn, scope.org_id)
        return add_revision(conn, scope, from_release=release, to_release=release if closed else None, status=status)


# What waits


async def test_a_waiting_change_set_of_the_callers_scope_is_in_the_queue(store: PgStore, seeded: Seeded) -> None:
    change_set_id = waiting(seeded, TEAM_A, "update", reason="gate_failed")

    [one] = (await queue(store)).proposals

    proposal = one.proposal
    assert (proposal.change_set_id, proposal.scope, proposal.primary_verdict, proposal.reason, proposal.diff_hmac) == (
        change_set_id,
        TEAM_A,
        "update",
        "gate_failed",
        DIFF_HMAC,
    )
    assert [(item.claim_text, item.verdict) for item in proposal.items] == [("claim of team-a", "update")]


@pytest.mark.parametrize("status", ["approved", "rejected", "edit_requested", "stale", "conflict"])
async def test_a_closed_change_set_is_not_in_the_queue(store: PgStore, seeded: Seeded, status: str) -> None:
    _ = waiting(seeded, TEAM_A, status=status)

    assert (await queue(store)).proposals == ()


async def test_a_proposal_comes_with_the_quote_of_its_target(store: PgStore, seeded: Seeded) -> None:
    target = seeded.revisions[TEAM_A]
    _ = waiting(seeded, TEAM_A, "update", target=target)

    [one] = (await queue(store)).proposals

    assert one.target_quotes == {target: "acme-org/team/team-a"}


async def test_a_retracted_target_shows_no_quote_in_the_queue(store: PgStore, seeded: Seeded) -> None:
    _ = waiting(seeded, TEAM_A, "update", target=new_revision(seeded, TEAM_A, "retracted"))

    [one] = (await queue(store)).proposals

    assert one.target_quotes == {}


async def test_a_target_in_another_scope_than_its_proposal_shows_no_quote(store: PgStore, seeded: Seeded) -> None:
    _ = waiting(seeded, TEAM_A, "update", target=seeded.revisions[ORG])

    [one] = (await queue(store)).proposals

    assert one.target_quotes == {}


async def test_a_proposal_says_when_it_was_made_and_the_queue_when_it_was_read(store: PgStore, seeded: Seeded) -> None:
    _ = waiting(seeded, TEAM_A, age="3 days")

    found = await queue(store)

    [one] = found.proposals
    waited = found.read_at - one.proposal.created_at
    assert found.read_at.tzinfo is not None
    assert abs(datetime.now(UTC) - found.read_at) < timedelta(minutes=1)
    assert timedelta(days=3) <= waited < timedelta(days=3, minutes=1)


# Held revisions


async def test_a_held_revision_is_in_the_queue_with_its_text(store: PgStore, seeded: Seeded) -> None:
    revision = seeded.revisions[TEAM_A]
    requote(seeded, revision, "the quote that was lost")
    hold(seeded, revision, "quote_lost")
    [(knowledge_id,)] = migrator_rows(
        seeded.db, "SELECT knowledge_id FROM knowledge_revisions WHERE revision_id = %s", revision
    )
    assert isinstance(knowledge_id, int)

    found = await queue(store)

    assert found.held == (
        HeldRevision(
            revision_id=revision,
            knowledge_id=knowledge_id,
            scope=TEAM_A,
            hold_reason="quote_lost",
            claim_text="acme-org/team/team-a",
            quote_text="the quote that was lost",
        ),
    )


async def test_a_revision_held_for_a_deleted_source_has_no_text(store: PgStore, seeded: Seeded) -> None:
    hold(seeded, seeded.revisions[TEAM_A], "source_deleted")

    [held] = (await queue(store)).held

    assert (held.hold_reason, held.claim_text, held.quote_text) == ("source_deleted", None, None)


async def test_held_revisions_come_in_the_order_they_were_made(store: PgStore, seeded: Seeded) -> None:
    # The revision with the lower id is made the later one, and held first: neither its id nor its hold orders it.
    lower_id, higher_id = seeded.revisions[TEAM_A], new_revision(seeded, TEAM_A)
    _ = migrator_rows(
        seeded.db,
        "UPDATE knowledge_revisions SET created_at = now() + interval '1 hour' WHERE revision_id = %s"
        " RETURNING revision_id",
        lower_id,
    )
    hold(seeded, lower_id)
    hold(seeded, higher_id)

    assert [held.revision_id for held in (await queue(store)).held] == [higher_id, lower_id]


async def test_a_held_revision_that_a_release_closed_is_not_in_the_queue(store: PgStore, seeded: Seeded) -> None:
    hold(seeded, new_revision(seeded, TEAM_A, closed=True))

    assert (await queue(store)).held == ()


async def test_a_revision_that_is_not_held_is_not_in_the_queue(store: PgStore) -> None:
    assert (await queue(store)).held == ()


# The order


async def test_proposals_come_in_the_order_a_reviewer_takes_them(store: PgStore, seeded: Seeded) -> None:
    new = waiting(seeded, TEAM_A, "new")
    same = waiting(seeded, TEAM_A, "same")
    update = waiting(seeded, TEAM_A, "update")
    deleted = waiting(seeded, TEAM_A, "deleted")
    contradict = waiting(seeded, TEAM_A, "contradict")
    reconfirm = waiting(seeded, TEAM_A, "new", reason="reconfirm_superseded", judge_version="reconfirm-v0")

    assert ids(await queue(store)) == [reconfirm, contradict, deleted, update, same, new]


async def test_the_oldest_proposal_of_a_kind_comes_first(store: PgStore, seeded: Seeded) -> None:
    yesterday = waiting(seeded, TEAM_A, "update", age="1 day")
    last_week = waiting(seeded, TEAM_A, "update", age="7 days")
    today = waiting(seeded, TEAM_A, "update")

    assert ids(await queue(store)) == [last_week, yesterday, today]


async def test_an_old_new_proposal_still_comes_after_a_fresh_contradiction(store: PgStore, seeded: Seeded) -> None:
    old = waiting(seeded, TEAM_A, "new", age="30 days")
    fresh = waiting(seeded, TEAM_A, "contradict")

    assert ids(await queue(store)) == [fresh, old]


# The limit


async def test_the_queue_holds_at_most_the_limit_counted_from_the_top(store: PgStore, seeded: Seeded) -> None:
    hold(seeded, seeded.revisions[TEAM_A])
    contradict = waiting(seeded, TEAM_A, "contradict")
    _ = waiting(seeded, TEAM_A, "update")

    found = await queue(store, limit=2)

    assert ([held.revision_id for held in found.held], ids(found)) == ([seeded.revisions[TEAM_A]], [contradict])


async def test_held_revisions_alone_can_fill_the_limit(store: PgStore, seeded: Seeded) -> None:
    hold(seeded, seeded.revisions[TEAM_A])
    hold(seeded, new_revision(seeded, TEAM_A))
    _ = waiting(seeded, TEAM_A, "contradict")

    found = await queue(store, limit=2)

    assert (len(found.held), found.proposals) == (2, ())


@pytest.mark.parametrize("limit", [0, -1])
async def test_a_limit_below_one_is_refused(store: PgStore, limit: int) -> None:
    with pytest.raises(ValueError, match="limit must be at least 1"):
        _ = await queue(store, limit=limit)


# The scopes


async def test_the_queue_can_be_read_for_one_kind_of_scope(store: PgStore, seeded: Seeded) -> None:
    team = waiting(seeded, TEAM_A)
    _ = waiting(seeded, BOB)
    _ = waiting(seeded, ORG)
    hold(seeded, seeded.revisions[BOB])

    found = await queue(store, scope_types=("team",))

    assert (found.held, ids(found)) == ((), [team])


async def test_no_kind_of_scope_gives_an_empty_queue(store: PgStore, seeded: Seeded) -> None:
    _ = waiting(seeded, TEAM_A)

    found = await queue(store, scope_types=())

    assert (found.held, found.proposals) == ((), ())


def everywhere(seeded: Seeded) -> dict[ScopeRef, tuple[int, int]]:
    """One waiting change set and one held revision in each of the 14 buckets: (change set, revision) by bucket."""
    seeded_everywhere: dict[ScopeRef, tuple[int, int]] = {}
    for bucket in buckets():
        hold(seeded, seeded.revisions[bucket])
        seeded_everywhere[bucket] = (waiting(seeded, bucket), seeded.revisions[bucket])
    return seeded_everywhere


@pytest.mark.parametrize("by", callers(), ids=lambda c: f"{c.org_id}-{c.principal_id}")
async def test_a_caller_reads_only_what_waits_in_their_own_scopes(
    store: PgStore, seeded: Seeded, by: CallerPrincipal
) -> None:
    placed = everywhere(seeded)
    own = [bucket for bucket in buckets() if can_see_scope(by, bucket)]

    found = await queue(store, by)

    assert (sorted(ids(found)), sorted(held.revision_id for held in found.held)) == (
        sorted(placed[bucket][0] for bucket in own),
        sorted(placed[bucket][1] for bucket in own),
    )


@pytest.mark.parametrize("org", ["acme-org", "globex-org"])
async def test_admin_review_opens_every_scope_of_the_admins_org_and_no_other(
    store: PgStore, seeded: Seeded, org: str
) -> None:
    placed = everywhere(seeded)
    in_org = [bucket for bucket in buckets() if bucket.org_id == org]

    found = await queue(store, caller(org, "alice"), admin_review=True)

    assert (sorted(ids(found)), sorted(held.revision_id for held in found.held)) == (
        sorted(placed[bucket][0] for bucket in in_org),
        sorted(placed[bucket][1] for bucket in in_org),
    )


async def test_admin_review_reads_the_quote_of_a_target_in_another_teams_scope(store: PgStore, seeded: Seeded) -> None:
    target = seeded.revisions[TEAM_B]
    _ = waiting(seeded, TEAM_B, "update", target=target)

    [one] = (await queue(store, ALICE, scope_types=("team",), admin_review=True)).proposals

    assert one.target_quotes == {target: "acme-org/team/team-b"}


# The rows admin review leaves


def audit_rows(seeded: Seeded) -> list[tuple[object, ...]]:
    return migrator_rows(
        seeded.db,
        "SELECT org_id, actor_principal_id, actor_role, tool, target_kind, target_id, result, error_code"
        " FROM decision_audit_log ORDER BY audit_id",
    )


async def test_each_thing_admin_review_opened_leaves_a_row(store: PgStore, seeded: Seeded) -> None:
    async with store.write_tx(ALICE, admin_review=True) as uow:
        await uow.audit.add_admin_review("memory_pending", [Opened("change_set", 41), Opened("revision", 7)])

    assert audit_rows(seeded) == [
        ("acme-org", "alice", "admin", "memory_pending", "change_set", "41", "admin_review_used", "NONE"),
        ("acme-org", "alice", "admin", "memory_pending", "revision", "7", "admin_review_used", "NONE"),
    ]


async def test_nothing_opened_leaves_no_row(store: PgStore, seeded: Seeded) -> None:
    async with store.write_tx(ALICE, admin_review=True) as uow:
        await uow.audit.add_admin_review("memory_pending", [])

    assert audit_rows(seeded) == []


async def test_a_transaction_without_admin_review_records_none(store: PgStore, seeded: Seeded) -> None:
    with pytest.raises(StoreAccessError, match="admin review"):
        async with store.write_tx(ALICE) as uow:
            await uow.audit.add_admin_review("memory_pending", [Opened("change_set", 41)])

    assert audit_rows(seeded) == []
