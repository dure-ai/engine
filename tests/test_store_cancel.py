"""A cancel inside a store transaction (the request time limit, a client that went away): the transaction rolls back,
the connection goes back to the pool clean or is dropped, a commit already under way finishes first, and no lock
outlives the transaction."""

import asyncio
import time
from dataclasses import replace

import anyio
import psycopg
import pytest

from dure_mem.domain.models import ScopeRef
from dure_mem.domain.text_norm import content_hmac
from dure_mem.infra.postgres import session
from dure_mem.infra.postgres.pool import CLIENT_CHECK_S
from dure_mem.infra.postgres.uow import PgStore
from dure_mem.ports.store import NewRecord, UnitOfWork
from tests.store_db import (
    ONE_CONNECTION,
    Seeded,
    app_backends_waiting_on_a_lock,
    caller,
    migrator_rows,
    open_store,
    pointer_locked,
    wait_for,
)

pytestmark = pytest.mark.anyio

SCOPE = ScopeRef("acme-org", "team", "team-a")
TEXT = "Deploys stop on Thursdays."
DIGEST = content_hmac(b"k" * 32, TEXT)
RECORD = NewRecord(SCOPE, "bob", DIGEST, "test-key-1", TEXT, None)
# Long enough that a test's own cancel, not lock_timeout, ends a lock wait.
PATIENT = replace(ONE_CONNECTION, lock_timeout_s=10.0)


# Between statements


async def test_a_cancel_between_statements_rolls_back_the_write(seeded: Seeded) -> None:
    async with open_store(seeded.db.app_url, ONE_CONNECTION) as (store, _):
        with anyio.move_on_after(0.3) as limit:
            async with store.write_tx(caller()) as uow:
                _ = await uow.records.add(RECORD)
                await anyio.sleep_forever()

    assert limit.cancelled_caught is True
    assert migrator_rows(seeded.db, "SELECT record_id FROM raw_records") == []


async def test_a_cancel_between_statements_returns_the_connection_to_the_pool(seeded: Seeded) -> None:
    # One connection, so the next checkout gets the cancelled transaction's connection or waits for it.
    async with open_store(seeded.db.app_url, ONE_CONNECTION) as (store, pool):
        with anyio.move_on_after(0.3):
            async with store.write_tx(caller()) as uow:
                _ = await uow.records.add(RECORD)
                await anyio.sleep_forever()

        assert pool.get_stats()["pool_available"] == 1
        async with store.read_tx(caller()) as uow:
            release = await uow.releases.current_id()

    assert release > 0


async def test_the_store_rolls_back_a_cancelled_transaction_before_the_pool_sees_it(
    seeded: Seeded, caplog: pytest.LogCaptureFixture
) -> None:
    async with open_store(seeded.db.app_url, ONE_CONNECTION) as (store, _):
        with anyio.move_on_after(0.3):
            async with store.write_tx(caller()) as uow:
                _ = await uow.records.add(RECORD)
                await anyio.sleep_forever()

    assert "rolling back returned connection" not in caplog.text


async def test_a_cancelled_read_is_not_run_again(seeded: Seeded) -> None:
    ran: list[int] = []

    async def block(uow: UnitOfWork) -> int:
        ran.append(1)
        release = await uow.releases.current_id()
        await anyio.sleep_forever()
        return release

    # asyncio.wait_for cancels once, so a read that took the cancel for a lost connection would run block again.
    async with open_store(seeded.db.app_url) as (store, _):
        with anyio.move_on_after(3), pytest.raises(TimeoutError):
            _ = await asyncio.wait_for(store.read(caller(), block), 0.3)

    assert ran == [1]


# During a statement


async def _cancel_while_waiting_for_the_pointer(seeded: Seeded, store: PgStore) -> None:
    """Start a write that waits for the release pointer's lock, which the caller holds, and cancel it while it waits."""

    async def write() -> None:
        async with store.write_tx(caller()) as uow:
            _ = await uow.commit_release_lock()

    async with anyio.create_task_group() as tasks:
        tasks.start_soon(write)
        await wait_for(lambda: app_backends_waiting_on_a_lock(seeded.db) == 1)
        tasks.cancel_scope.cancel()


async def test_a_cancel_during_a_statement_ends_it_on_the_server_while_the_lock_is_still_held(seeded: Seeded) -> None:
    # The cancel closes the connection without cancelling the statement; the server notices within
    # client_connection_check_interval. Without that, the statement would wait on until lock_timeout (10 s here).
    async with open_store(seeded.db.app_url, PATIENT) as (store, _):
        with pointer_locked(seeded.db.migrator_url, "acme-org"):
            await _cancel_while_waiting_for_the_pointer(seeded, store)

            await wait_for(lambda: app_backends_waiting_on_a_lock(seeded.db) == 0, within_s=3 * CLIENT_CHECK_S)


async def test_the_pool_serves_the_next_transaction_after_a_cancel_during_a_statement(seeded: Seeded) -> None:
    async with open_store(seeded.db.app_url, PATIENT) as (store, _):
        with pointer_locked(seeded.db.migrator_url, "acme-org"):
            await _cancel_while_waiting_for_the_pointer(seeded, store)

            with anyio.fail_after(5):
                async with store.read_tx(caller()) as uow:
                    release = await uow.releases.current_id()

    assert release > 0


# During COMMIT


@pytest.fixture
def slow_commit(seeded: Seeded) -> Seeded:
    """Make the COMMIT of a transaction that inserted into raw_records take half a second, through a deferred
    trigger that runs at COMMIT."""
    with psycopg.connect(seeded.db.migrator_url) as conn:
        _ = conn.execute(
            "CREATE FUNCTION slow_commit() RETURNS trigger LANGUAGE plpgsql SECURITY DEFINER AS"
            " $$ BEGIN PERFORM pg_sleep(0.5); RETURN NULL; END $$"
        )
        _ = conn.execute(
            "CREATE CONSTRAINT TRIGGER slow_commit AFTER INSERT ON raw_records"
            " DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION slow_commit()"
        )
    return seeded


async def test_a_cancel_during_commit_waits_for_the_commit_to_finish(slow_commit: Seeded) -> None:
    # The limit runs out while COMMIT waits on the trigger. The commit goes on, so it finishes, and the write is
    # reported as committed before the cancel goes on, rather than left in an unknown state.
    reported: list[None] = []
    async with open_store(slow_commit.db.app_url, write_committed=lambda: reported.append(None)) as (store, _):
        started = time.monotonic()
        with anyio.move_on_after(0.2) as limit:
            async with store.write_tx(caller()) as uow:
                _ = await uow.records.add(RECORD)
        waited = time.monotonic() - started

    assert waited >= 0.5
    assert len(migrator_rows(slow_commit.db, "SELECT record_id FROM raw_records")) == 1
    assert reported == [None]
    assert limit.cancelled_caught is True


async def test_a_cancelled_commit_that_runs_past_its_bound_closes_the_connection_with_an_unknown_outcome(
    slow_commit: Seeded, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # The trigger holds COMMIT 0.5 s; the cancel comes at 0.1 s and gives it 0.2 s more.
    monkeypatch.setattr(session, "SETTLE_S", 0.2)
    reported: list[None] = []
    async with open_store(slow_commit.db.app_url, write_committed=lambda: reported.append(None)) as (store, pool):
        started = time.monotonic()
        with anyio.move_on_after(0.1) as limit:
            async with store.write_tx(caller()) as uow:
                _ = await uow.records.add(RECORD)
        waited = time.monotonic() - started
        stats = pool.get_stats()

    assert limit.cancelled_caught is True
    assert waited < 0.5
    assert reported == []
    assert stats.get("returns_bad", 0) == 1
    assert "the commit did not finish within 0.2 s of a cancel" in caplog.text


async def test_a_commit_nobody_cancels_is_not_cut_short_by_the_bound(
    slow_commit: Seeded, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The bound applies only once a cancel has arrived; this COMMIT takes 0.5 s against a bound of 0.2 s.
    monkeypatch.setattr(session, "SETTLE_S", 0.2)
    reported: list[None] = []
    async with (
        open_store(slow_commit.db.app_url, write_committed=lambda: reported.append(None)) as (store, _),
        store.write_tx(caller()) as uow,
    ):
        _ = await uow.records.add(RECORD)

    assert reported == [None]
    assert len(migrator_rows(slow_commit.db, "SELECT record_id FROM raw_records")) == 1


# A rollback that does not finish


async def test_a_rollback_that_does_not_finish_in_time_closes_the_connection(
    seeded: Seeded, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def stalled_rollback(_conn: object) -> None:
        await anyio.sleep_forever()

    async with open_store(seeded.db.app_url, ONE_CONNECTION) as (store, pool):
        with monkeypatch.context() as patch:
            patch.setattr(session, "SETTLE_S", 0.2)
            patch.setattr(psycopg.AsyncConnection, "rollback", stalled_rollback)
            with anyio.move_on_after(0.3):
                async with store.write_tx(caller()) as uow:
                    _ = await uow.records.add(RECORD)
                    await anyio.sleep_forever()

        # The closed connection was dropped; the pool opens another for the next transaction.
        with anyio.fail_after(5):
            async with store.read_tx(caller()) as uow:
                release = await uow.releases.current_id()
        stats = pool.get_stats()

    assert release > 0
    assert stats.get("returns_bad", 0) == 1
    assert migrator_rows(seeded.db, "SELECT record_id FROM raw_records") == []


# Cleanup that fails or stalls


async def test_a_cancelled_return_that_waits_for_the_pools_lock_keeps_the_pools_connection(
    seeded: Seeded, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Once the connection is idle, the real putconn waits only for the pool's own lock. Hold that lock past SETTLE_S
    # while a cancelled transaction gives its connection back: a bounded return cut short there would lose the slot.
    monkeypatch.setattr(session, "SETTLE_S", 0.2)
    async with open_store(seeded.db.app_url, ONE_CONNECTION) as (store, pool):
        lock_held = anyio.Event()

        async def hold_the_pools_lock() -> None:
            async with pool._lock:  # pyright: ignore[reportPrivateUsage]
                lock_held.set()
                await anyio.sleep(0.6)

        async with anyio.create_task_group() as tasks:
            with anyio.move_on_after(0.3):
                async with store.read_tx(caller()) as uow:
                    _ = await uow.releases.current_id()
                    tasks.start_soon(hold_the_pools_lock)
                    await lock_held.wait()
                    await anyio.sleep_forever()

        # One connection: a return that left it counted as checked out would end this in PoolTimeout.
        async with store.read_tx(caller()) as uow:
            release = await uow.releases.current_id()

    assert release > 0


async def test_a_rollback_that_raises_does_not_replace_the_error_of_the_block(
    seeded: Seeded, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def broken_rollback(_conn: object) -> None:
        raise RuntimeError("the rollback broke")

    async with open_store(seeded.db.app_url, ONE_CONNECTION) as (store, _):
        with monkeypatch.context() as patch:
            patch.setattr(psycopg.AsyncConnection, "rollback", broken_rollback)
            with pytest.raises(ValueError, match="the block failed"):
                async with store.write_tx(caller()) as uow:
                    _ = await uow.records.add(RECORD)
                    raise ValueError("the block failed")

        async with store.read_tx(caller()) as uow:
            release = await uow.releases.current_id()

    assert release > 0
    assert migrator_rows(seeded.db, "SELECT record_id FROM raw_records") == []


# Locks


async def test_a_cancelled_transaction_releases_its_content_lock(seeded: Seeded) -> None:
    async with open_store(seeded.db.app_url) as (store, _):
        with anyio.move_on_after(0.3):
            async with store.write_tx(caller()) as uow:
                await uow.records.lock_content(SCOPE, DIGEST)
                await anyio.sleep_forever()

        # TEST_SETTINGS waits 0.2 s for a lock, so a lock left behind would end this in LockTimeoutError.
        async with store.write_tx(caller()) as uow:
            await uow.records.lock_content(SCOPE, DIGEST)


async def test_no_advisory_lock_is_held_once_a_transaction_ends(seeded: Seeded) -> None:
    async with open_store(seeded.db.app_url, ONE_CONNECTION) as (store, _):
        async with store.write_tx(caller()) as uow:
            await uow.records.lock_content(SCOPE, DIGEST)

        held = migrator_rows(
            seeded.db,
            "SELECT count(*) FROM pg_locks WHERE locktype = 'advisory'"
            " AND database = (SELECT oid FROM pg_database WHERE datname = current_database())",
        )

    assert held == [(0,)]
