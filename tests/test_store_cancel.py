"""A cancel inside a store transaction (the request time limit, a client that went away): the transaction rolls back,
the connection goes back to the pool clean or is dropped, a commit already under way finishes first, and no lock
outlives the transaction."""

import time
from collections.abc import Callable, Coroutine
from dataclasses import replace

import anyio
import psycopg
import pytest
from psycopg import sql

from dure_mem.domain.models import ScopeRef
from dure_mem.domain.text_norm import content_hmac
from dure_mem.infra.postgres import session
from dure_mem.ports.store import NewRecord, UnitOfWork
from tests.db import DbUnderTest
from tests.store_db import ONE_CONNECTION, Seeded, caller, open_store, pointer_locked

pytestmark = pytest.mark.anyio

SCOPE = ScopeRef("acme-org", "team", "team-a")
TEXT = "Deploys stop on Thursdays."
DIGEST = content_hmac(b"k" * 32, TEXT)
RECORD = NewRecord(SCOPE, "bob", DIGEST, "test-key-1", TEXT, None)
# Long enough that a test's own cancel, not lock_timeout, ends a lock wait.
PATIENT = replace(ONE_CONNECTION, lock_timeout_s=10.0)


def migrator_rows(db: DbUnderTest, query: sql.SQL | str, *params: object) -> list[tuple[object, ...]]:
    with psycopg.connect(db.migrator_url, autocommit=True) as conn:
        return conn.execute(query, params).fetchall()  # pyright: ignore[reportArgumentType]


def app_backends(db: DbUnderTest, state: str) -> int:
    [(count,)] = migrator_rows(
        db,
        "SELECT count(*) FROM pg_stat_activity WHERE usename = 'dure_app' AND datname = current_database()"
        " AND state = %s",
        state,
    )
    assert isinstance(count, int)
    return count


async def wait_for_app_backend(db: DbUnderTest, state: str) -> None:
    with anyio.fail_after(5):
        while app_backends(db, state) == 0:
            await anyio.sleep(0.02)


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

    async with open_store(seeded.db.app_url) as (store, _):
        with anyio.move_on_after(0.3):
            _ = await store.read(caller(), block)

    assert ran == [1]


# During a statement


async def _cancel_while_waiting_for_the_pointer(
    seeded: Seeded, store_write: Callable[[], Coroutine[None, None, None]]
) -> None:
    """Run store_write, which waits for the release pointer's lock, and cancel it while it waits."""
    with pointer_locked(seeded.db.migrator_url, "acme-org"):
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(store_write)
            await wait_for_app_backend(seeded.db, "active")
            tasks.cancel_scope.cancel()


async def test_a_cancel_during_a_statement_leaves_no_backend_running_it(seeded: Seeded) -> None:
    async with open_store(seeded.db.app_url, PATIENT) as (store, _):

        async def write() -> None:
            async with store.write_tx(caller()) as uow:
                _ = await uow.commit_release_lock()

        await _cancel_while_waiting_for_the_pointer(seeded, write)

        assert app_backends(seeded.db, "active") == 0


async def test_the_pool_serves_the_next_transaction_after_a_cancel_during_a_statement(seeded: Seeded) -> None:
    async with open_store(seeded.db.app_url, PATIENT) as (store, _):

        async def write() -> None:
            async with store.write_tx(caller()) as uow:
                _ = await uow.commit_release_lock()

        await _cancel_while_waiting_for_the_pointer(seeded, write)

        with anyio.fail_after(5):
            async with store.write_tx(caller()) as uow:
                release = await uow.commit_release_lock()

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
    # The limit runs out while COMMIT waits on the trigger. The commit is shielded, so it finishes, and the write is
    # reported as committed rather than left in an unknown state.
    reported: list[None] = []
    async with open_store(slow_commit.db.app_url, write_committed=lambda: reported.append(None)) as (store, _):
        started = time.monotonic()
        with anyio.move_on_after(0.2):
            async with store.write_tx(caller()) as uow:
                _ = await uow.records.add(RECORD)
        waited = time.monotonic() - started

    assert waited >= 0.5
    assert len(migrator_rows(slow_commit.db, "SELECT record_id FROM raw_records")) == 1
    assert reported == [None]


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
