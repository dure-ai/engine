"""Adding a record to the sources of a revision that already says the same, and the record state that remembers it,
on the database."""

from collections.abc import Callable, Collection
from typing import LiteralString

import psycopg
import pytest

from dure_mem.domain.models import CallerPrincipal, HmacKey, InternalCapability, ScopeRef
from dure_mem.domain.text_norm import content_hmac
from dure_mem.errors import StoreAccessError
from dure_mem.infra.postgres.uow import PgStore
from dure_mem.ports.store import Lease, NewRecord
from tests.store_db import Seeded, add_release, add_revision, caller, current_release

pytestmark = pytest.mark.anyio

KEY = HmacKey("test-key-1", b"k" * 32)
TEXT = "Deploys stop on Thursdays."

TEAM_A = ScopeRef("acme-org", "team", "team-a")
TEAM_B = ScopeRef("acme-org", "team", "team-b")
BOB = ScopeRef("acme-org", "personal", "bob")
ORG = ScopeRef("acme-org", "org", "*")
GLOBEX_TEAM_A = ScopeRef("globex-org", "team", "team-a")

ATTACH = InternalCapability("dedup_attach", "acme-org", "identical_quote")


async def leased(store: PgStore, by: CallerPrincipal | None = None, scope: ScopeRef = TEAM_A) -> Lease:
    """A collected record of TEXT in scope, leased to the request that stored it."""
    author = by or caller()
    record = NewRecord(scope, author.principal_id, content_hmac(KEY.secret, TEXT), KEY.key_id, TEXT, None)
    async with store.write_tx(author) as uow:
        return await uow.records.add(record)


async def attach(  # noqa: PLR0913 - the transaction's arguments and the call's
    store: PgStore,
    lease: Lease,
    revision_ids: Collection[int],
    *,
    by: CallerPrincipal | None = None,
    capability: InternalCapability | None = ATTACH,
    admin_review: bool = False,
) -> frozenset[int]:
    async with store.write_tx(by or caller(), admin_review=admin_review, internal_capability=capability) as uow:
        return await uow.revision_sources.attach(lease, revision_ids)


def sources(seeded: Seeded, revision_id: int) -> list[int]:
    with psycopg.connect(seeded.db.migrator_url) as conn:
        row = conn.execute(
            "SELECT source_record_ids FROM knowledge_revisions WHERE revision_id = %s", (revision_id,)
        ).fetchone()
    assert row is not None
    found: list[int] = row[0]
    return found


def change(seeded: Seeded, statement: LiteralString, *params: object) -> None:
    with psycopg.connect(seeded.db.migrator_url) as conn:
        _ = conn.execute(statement, params)


# Attaching


async def test_the_record_is_added_to_the_sources_of_the_revision(store: PgStore, seeded: Seeded) -> None:
    revision = seeded.revisions[TEAM_A]
    lease = await leased(store)

    attached = await attach(store, lease, [revision])

    assert (attached, sources(seeded, revision)) == ({revision}, [lease.record_id])


async def test_the_sources_a_revision_already_has_are_kept(store: PgStore, seeded: Seeded) -> None:
    revision = seeded.revisions[TEAM_A]
    change(seeded, "UPDATE knowledge_revisions SET source_record_ids = '{901,902}' WHERE revision_id = %s", revision)
    lease = await leased(store)

    _ = await attach(store, lease, [revision])

    assert sources(seeded, revision) == [901, 902, lease.record_id]


async def test_attaching_again_adds_nothing_and_still_names_the_revision(store: PgStore, seeded: Seeded) -> None:
    revision = seeded.revisions[TEAM_A]
    lease = await leased(store)

    attached = [await attach(store, lease, [revision]), await attach(store, lease, [revision])]

    assert (attached, sources(seeded, revision)) == ([{revision}, {revision}], [lease.record_id])


async def test_no_revisions_attach_nothing(store: PgStore) -> None:
    assert await attach(store, await leased(store), []) == frozenset()


@pytest.mark.parametrize(
    "capability",
    [None, InternalCapability("auto_confirm", "acme-org", "test")],
    ids=["no-capability", "another-capability"],
)
async def test_attaching_needs_the_dedup_attach_capability(
    store: PgStore, seeded: Seeded, capability: InternalCapability | None
) -> None:
    revision = seeded.revisions[TEAM_A]
    lease = await leased(store)

    with pytest.raises(StoreAccessError, match="dedup_attach"):
        _ = await attach(store, lease, [revision], capability=capability)

    assert sources(seeded, revision) == []


def close_at_a_new_release(seeded: Seeded, revision: int) -> None:
    with psycopg.connect(seeded.db.migrator_url) as conn:
        later = add_release(conn, "acme-org")
        _ = conn.execute("UPDATE knowledge_revisions SET to_release_id = %s WHERE revision_id = %s", (later, revision))


def hold(seeded: Seeded, revision: int) -> None:
    change(
        seeded,
        "UPDATE knowledge_revisions SET status = 'held', hold_reason = 'quote_lost' WHERE revision_id = %s",
        revision,
    )


def retract(seeded: Seeded, revision: int) -> None:
    change(seeded, "UPDATE knowledge_revisions SET status = 'retracted' WHERE revision_id = %s", revision)


@pytest.mark.parametrize("no_longer_current", [close_at_a_new_release, hold, retract])
async def test_a_revision_that_is_no_longer_current_is_not_attached(
    store: PgStore, seeded: Seeded, no_longer_current: Callable[[Seeded, int], None]
) -> None:
    revision = seeded.revisions[TEAM_A]
    lease = await leased(store)
    no_longer_current(seeded, revision)

    attached = await attach(store, lease, [revision])

    assert (attached, sources(seeded, revision)) == (frozenset(), [])


@pytest.mark.parametrize(
    "scope", [BOB, ORG, TEAM_B, GLOBEX_TEAM_A], ids=["own-personal", "own-org", "another-team", "another-org"]
)
async def test_a_revision_outside_the_scope_of_the_record_is_not_attached(
    store: PgStore, seeded: Seeded, scope: ScopeRef
) -> None:
    revision = seeded.revisions[scope]
    lease = await leased(store)

    attached = await attach(store, lease, [revision])

    assert (attached, sources(seeded, revision)) == (frozenset(), [])


async def test_only_the_revisions_that_were_attached_are_named(store: PgStore, seeded: Seeded) -> None:
    current = seeded.revisions[TEAM_A]
    with psycopg.connect(seeded.db.migrator_url) as conn:
        retracted = add_revision(conn, TEAM_A, from_release=current_release(conn, "acme-org"))
    retract(seeded, retracted)
    lease = await leased(store)

    attached = await attach(store, lease, [retracted, current, seeded.revisions[ORG]])

    assert attached == {current}


async def test_a_lease_that_is_no_longer_held_attaches_nothing(store: PgStore, seeded: Seeded) -> None:
    revision = seeded.revisions[TEAM_A]
    lease = await leased(store)
    async with store.write_tx(caller()) as uow:
        renewed = await uow.records.renew(lease)
    assert renewed is not None

    attached = await attach(store, lease, [revision])

    assert (attached, sources(seeded, revision)) == (frozenset(), [])
    assert await attach(store, renewed, [revision]) == {revision}


@pytest.mark.parametrize("status", ["judging_pending", "judged", "discarded", "tombstoned"])
async def test_a_record_that_is_no_longer_collected_attaches_nothing(
    store: PgStore, seeded: Seeded, status: str
) -> None:
    revision = seeded.revisions[TEAM_A]
    lease = await leased(store)
    # Only the status changes, so the lease would still match a check that read nothing else.
    change(seeded, "UPDATE raw_records SET ingest_status = %s WHERE record_id = %s", status, lease.record_id)

    attached = await attach(store, lease, [revision])

    assert (attached, sources(seeded, revision)) == (frozenset(), [])


async def test_admin_review_does_not_attach_another_teams_record(store: PgStore, seeded: Seeded) -> None:
    revision = seeded.revisions[TEAM_B]
    lease = await leased(store, caller(principal="dave"), TEAM_B)

    attached = await attach(store, lease, [revision], by=caller(principal="alice"), admin_review=True)

    assert (attached, sources(seeded, revision)) == (frozenset(), [])


async def test_the_record_stays_locked_until_the_transaction_ends(store: PgStore, seeded: Seeded) -> None:
    """A delete locks the record before it looks for the revisions that rest on it, so it either waits for this
    transaction and then finds the revision, or runs first and leaves no lease to attach with."""
    lease = await leased(store)

    async with store.write_tx(caller(), internal_capability=ATTACH) as uow:
        _ = await uow.revision_sources.attach(lease, [seeded.revisions[TEAM_A]])

        with psycopg.connect(seeded.db.migrator_url) as other, pytest.raises(psycopg.errors.LockNotAvailable):
            _ = other.execute("SELECT 1 FROM raw_records WHERE record_id = %s FOR UPDATE NOWAIT", (lease.record_id,))


# The record state


def record_state(seeded: Seeded, record_id: int) -> tuple[object, ...]:
    with psycopg.connect(seeded.db.migrator_url) as conn:
        row = conn.execute(
            "SELECT ingest_status, next_retry_at, provenance FROM raw_records WHERE record_id = %s", (record_id,)
        ).fetchone()
    assert row is not None
    return tuple(row)


async def test_an_attached_record_is_judged_and_remembered_as_attached(store: PgStore, seeded: Seeded) -> None:
    lease = await leased(store)

    async with store.write_tx(caller()) as uow:
        held = await uow.records.mark_attached(lease)

    assert (held, record_state(seeded, lease.record_id)) == (True, ("judged", None, {"dedup_attached": True}))


async def test_marking_keeps_what_the_record_already_remembers(store: PgStore, seeded: Seeded) -> None:
    lease = await leased(store)
    change(seeded, """UPDATE raw_records SET provenance = '{"source": "cli"}' WHERE record_id = %s""", lease.record_id)

    async with store.write_tx(caller()) as uow:
        _ = await uow.records.mark_attached(lease)

    assert record_state(seeded, lease.record_id)[2] == {"source": "cli", "dedup_attached": True}


async def test_a_lease_that_is_no_longer_held_marks_nothing(store: PgStore, seeded: Seeded) -> None:
    lease = await leased(store)
    async with store.write_tx(caller()) as uow:
        renewed = await uow.records.renew(lease)
    assert renewed is not None

    async with store.write_tx(caller()) as uow:
        held = await uow.records.mark_attached(lease)

    assert (held, record_state(seeded, lease.record_id)) == (False, ("collected", renewed.until, {}))


async def live(store: PgStore) -> bool | None:
    async with store.read_tx(caller()) as uow:
        found = await uow.records.find_live(TEAM_A, content_hmac(KEY.secret, TEXT))
    return None if found is None else found.dedup_attached


async def test_a_live_record_says_whether_it_was_attached(store: PgStore) -> None:
    lease = await leased(store)
    before = await live(store)
    async with store.write_tx(caller()) as uow:
        _ = await uow.records.mark_attached(lease)

    assert (before, await live(store)) == (False, True)


async def test_a_record_judged_with_nothing_left_was_not_attached(store: PgStore) -> None:
    lease = await leased(store)
    async with store.write_tx(caller()) as uow:
        _ = await uow.records.mark_judged(lease, no_change_reasons=["quote_not_found"])

    assert await live(store) is False
