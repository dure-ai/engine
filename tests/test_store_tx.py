"""Transaction safety: lost connections, caught failures, rollback errors and per-request settings."""

import contextlib
import logging
import math
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, NoReturn

import anyio
import psycopg
import pytest
from psycopg import sql
from psycopg_pool import AsyncConnectionPool

from dure_mem.adapters.mcp.call_writes import note_write_committed
from dure_mem.config import PoolSettings
from dure_mem.errors import (
    CommitRefusedError,
    LockTimeoutError,
    StoreError,
    StoreUnavailableError,
)
from dure_mem.infra.postgres.connection_type import AsyncConnection
from dure_mem.infra.postgres.pool import AsyncPool
from dure_mem.infra.postgres.session import Session
from dure_mem.infra.postgres.uow import PgStore
from tests.store_db import (
    ONE_CONNECTION,
    Seeded,
    caller,
    open_store,
    pointer_locked,
    terminate_app_connections,
)

pytestmark = pytest.mark.anyio


async def test_connection_dropped_before_commit_of_a_write_tx_is_not_retryable(seeded: Seeded) -> None:
    # The block ends normally, so the loss surfaces at COMMIT.
    async with open_store(seeded.db.app_url) as (store, _):
        with pytest.raises(StoreUnavailableError) as caught:
            async with store.write_tx(caller()) as uow:
                await uow.commit_release_lock()
                terminate_app_connections(seeded.db.migrator_url, seeded.db.name)

    assert caught.value.retryable is False


async def test_connection_dropped_inside_a_write_tx_block_is_not_retryable(seeded: Seeded) -> None:
    # The next repository call inside the block meets the loss, through the guarded path.
    async with open_store(seeded.db.app_url) as (store, _):
        with pytest.raises(StoreUnavailableError) as caught:
            async with store.write_tx(caller()) as uow:
                await uow.commit_release_lock()
                terminate_app_connections(seeded.db.migrator_url, seeded.db.name)
                _ = await uow.releases.current_id()

    assert caught.value.retryable is False


async def test_dropped_connection_inside_read_tx_is_retryable(seeded: Seeded) -> None:
    async with open_store(seeded.db.app_url) as (store, _):
        with pytest.raises(StoreUnavailableError) as caught:
            async with store.read_tx(caller()) as uow:
                release = await uow.releases.current_id()
                terminate_app_connections(seeded.db.migrator_url, seeded.db.name)
                _ = await uow.knowledge.list_visible(release, limit=10)

    assert caught.value.retryable is True


@pytest.mark.parametrize("kind", ["read", "write"])
async def test_dropped_idle_connection_is_replaced_before_the_next_transaction(seeded: Seeded, kind: str) -> None:
    async with open_store(seeded.db.app_url) as (store, _):
        async with store.read_tx(caller()) as uow:
            _ = await uow.releases.current_id()
        terminate_app_connections(seeded.db.migrator_url, seeded.db.name)

        tx = store.read_tx if kind == "read" else store.write_tx
        async with tx(caller()) as uow:
            release = await uow.releases.current_id()

    assert release > 0


async def test_connection_lost_before_the_transaction_starts_gets_one_more_attempt(seeded: Seeded) -> None:
    # No check on checkout, so the dead connection reaches the store and only its own retry can recover.
    pool: AsyncPool = AsyncConnectionPool(seeded.db.app_url, min_size=1, max_size=1, timeout=5.0, open=False)
    async with pool:
        store = PgStore(pool, transaction_timeout_s=60.0, write_committed=note_write_committed)
        async with store.read_tx(caller()) as uow:
            _ = await uow.releases.current_id()
        terminate_app_connections(seeded.db.migrator_url, seeded.db.name)

        async with store.read_tx(caller()) as uow:
            release = await uow.releases.current_id()

    assert release > 0


async def test_commit_is_refused_after_a_caught_database_failure(seeded: Seeded) -> None:
    async with open_store(seeded.db.app_url) as (store, _):
        with pointer_locked(seeded.db.migrator_url, "acme-org"), pytest.raises(CommitRefusedError) as caught:
            async with store.write_tx(caller()) as uow:
                with contextlib.suppress(LockTimeoutError):
                    await uow.commit_release_lock()

    assert isinstance(caught.value.__cause__, LockTimeoutError)


SHORT_TRANSACTION = PoolSettings(
    min_size=1, max_size=1, checkout_timeout_s=2.0, lock_timeout_s=0.2, transaction_timeout_s=0.3
)


async def test_a_statement_after_the_transaction_timeout_is_refused(seeded: Seeded) -> None:
    # Each statement is short, so only a limit on the whole transaction stops it holding the release lock.
    settings = SHORT_TRANSACTION
    async with open_store(seeded.db.app_url, settings) as (store, _):
        with pytest.raises(StoreError, match=r"^the transaction ran past transaction_timeout") as caught:
            async with store.write_tx(caller()) as uow:
                _ = await uow.commit_release_lock()
                await anyio.sleep(0.4)
                _ = await uow.releases.current_id()

    assert caught.value.retryable is False


async def test_a_caught_transaction_timeout_still_refuses_the_commit(seeded: Seeded) -> None:
    settings = SHORT_TRANSACTION
    async with open_store(seeded.db.app_url, settings) as (store, _):
        with pytest.raises(CommitRefusedError):
            async with store.write_tx(caller()) as uow:
                _ = await uow.commit_release_lock()
                await anyio.sleep(0.4)
                with contextlib.suppress(StoreError):
                    _ = await uow.releases.current_id()


async def test_commit_is_refused_after_a_caught_failure_outside_the_database(seeded: Seeded) -> None:
    async with open_store(seeded.db.app_url) as (store, _):
        with pytest.raises(CommitRefusedError) as caught:
            async with store.write_tx(caller()) as uow:
                release = await uow.releases.current_id()
                with contextlib.suppress(ValueError):
                    _ = await uow.knowledge.list_visible(release, limit=0)

    assert isinstance(caught.value.__cause__, ValueError)


async def test_rollback_error_does_not_hide_the_original_error(
    seeded: Seeded, caplog: pytest.LogCaptureFixture
) -> None:
    async with open_store(seeded.db.app_url) as (store, _):
        with (
            pointer_locked(seeded.db.migrator_url, "acme-org"),
            caplog.at_level(logging.WARNING),
            pytest.raises(LockTimeoutError),
        ):
            async with store.write_tx(caller()) as uow:
                try:
                    await uow.commit_release_lock()
                finally:
                    terminate_app_connections(seeded.db.migrator_url, seeded.db.name)

    assert "rollback failed" in caplog.text


async def test_set_local_applies_inside_the_transaction(seeded: Seeded) -> None:
    async with open_store(seeded.db.app_url) as (store, _), store.read_tx(caller()) as uow:
        applied = await uow.set_local("hnsw.iterative_scan", "relaxed_order")

    assert applied == "relaxed_order"


async def test_set_local_value_is_gone_on_the_next_checkout(seeded: Seeded) -> None:
    async with open_store(seeded.db.app_url, ONE_CONNECTION) as (store, pool):
        # Using the vector type loads pgvector in this session, so the setting has its real default, "off".
        async with pool.connection() as conn:
            _ = await conn.execute("SELECT NULL::vector")
        async with store.read_tx(caller()) as uow:
            _ = await uow.set_local("hnsw.iterative_scan", "relaxed_order")

        async with pool.connection() as conn:
            row = await (await conn.execute("SELECT current_setting('hnsw.iterative_scan')")).fetchone()

    assert row == ("off",)


POOL_ROLLBACK_WARNING = "rolling back returned connection"


async def test_a_unit_of_work_cannot_be_used_after_its_block(seeded: Seeded) -> None:
    async with open_store(seeded.db.app_url, ONE_CONNECTION) as (store, _):
        async with store.read_tx(caller()) as stale:
            pass

        async with store.write_tx(caller("globex-org", "alice")):
            with pytest.raises(StoreError, match="ended"):
                _ = await stale.commit_release_lock()


async def test_repositories_cannot_be_used_after_the_block(seeded: Seeded) -> None:
    async with open_store(seeded.db.app_url) as (store, _):
        async with store.read_tx(caller()) as stale:
            releases = stale.releases

        with pytest.raises(StoreError, match="ended"):
            _ = await releases.current_id()


async def test_an_interrupt_while_starting_returns_the_connection(
    seeded: Seeded, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = PoolSettings(min_size=1, max_size=1, checkout_timeout_s=0.5, lock_timeout_s=0.2)
    real_execute = psycopg.AsyncConnection.execute

    # Stands in for AsyncConnection.execute: SET TRANSACTION is interrupted, any other call is passed through as is.
    async def interrupted(
        self: AsyncConnection, query: Any, *args: Any, **kwargs: Any  # pyright: ignore[reportExplicitAny]
    ) -> Any:  # pyright: ignore[reportExplicitAny]
        if "SET TRANSACTION" in str(query):
            raise KeyboardInterrupt
        return await real_execute(self, query, *args, **kwargs)

    async with open_store(seeded.db.app_url, settings) as (store, _):
        with monkeypatch.context() as patch:
            patch.setattr(psycopg.AsyncConnection, "execute", interrupted)
            with pytest.raises(KeyboardInterrupt):
                async with store.read_tx(caller()):
                    pass

        async with store.read_tx(caller()) as uow:
            release = await uow.releases.current_id()

    assert release > 0


async def test_a_failure_at_commit_leaves_as_a_store_error(store: PgStore, monkeypatch: pytest.MonkeyPatch) -> None:
    async def deferred_check_fails(self: AsyncConnection) -> None:
        raise psycopg.errors.CheckViolation("confirm release has no decision record")

    with pytest.raises(StoreError) as caught:
        async with store.write_tx(caller()) as uow:
            await uow.commit_release_lock()
            monkeypatch.setattr(psycopg.AsyncConnection, "commit", deferred_check_fails)

    assert (type(caught.value), caught.value.sqlstate) == (StoreError, "23514")


async def test_a_closed_pool_gives_a_store_error_that_is_not_retryable(seeded: Seeded) -> None:
    async with open_store(seeded.db.app_url) as (store, pool):
        await pool.close()

        with pytest.raises(StoreUnavailableError) as caught:
            async with store.read_tx(caller()):
                pass

    assert caught.value.retryable is False


async def test_commit_is_refused_after_a_caught_interrupt(store: PgStore, monkeypatch: pytest.MonkeyPatch) -> None:
    async def interrupted(self: Session, query: object, params: object, row_type: object) -> NoReturn:
        raise KeyboardInterrupt

    with pytest.raises(CommitRefusedError):
        async with store.write_tx(caller()) as uow:
            monkeypatch.setattr(Session, "rows", interrupted)
            with contextlib.suppress(KeyboardInterrupt):
                _ = await uow.releases.current_id()
            monkeypatch.undo()


@pytest.mark.parametrize("failure", [ValueError, KeyboardInterrupt], ids=["exception", "interrupt"])
async def test_the_store_rolls_back_before_returning_the_connection(
    seeded: Seeded, caplog: pytest.LogCaptureFixture, failure: type[BaseException]
) -> None:
    async with open_store(seeded.db.app_url) as (store, _):
        with caplog.at_level(logging.WARNING, logger="psycopg.pool"), pytest.raises(failure):
            async with store.write_tx(caller()) as uow:
                await uow.commit_release_lock()
                raise failure

    assert POOL_ROLLBACK_WARNING not in caplog.text


async def test_a_refused_commit_rolls_back_before_returning_the_connection(
    seeded: Seeded, caplog: pytest.LogCaptureFixture
) -> None:
    async with open_store(seeded.db.app_url) as (store, _):
        with caplog.at_level(logging.WARNING, logger="psycopg.pool"), pytest.raises(CommitRefusedError):
            async with store.write_tx(caller()) as uow:
                await uow.commit_release_lock()
                with contextlib.suppress(ValueError):
                    _ = await uow.knowledge.list_visible(await uow.releases.current_id(), limit=0)

    assert POOL_ROLLBACK_WARNING not in caplog.text


async def test_the_pool_check_replaces_a_dead_idle_connection_at_checkout(seeded: Seeded) -> None:
    async with open_store(seeded.db.app_url, ONE_CONNECTION) as (store, pool):
        async with store.read_tx(caller()) as uow:
            _ = await uow.releases.current_id()
        terminate_app_connections(seeded.db.migrator_url, seeded.db.name)
        _ = pool.pop_stats()

        async with store.read_tx(caller()) as uow:
            _ = await uow.releases.current_id()

        # One checkout: the store's own retry was not needed.
        assert pool.pop_stats().get("requests_num") == 1


async def _commit(store: PgStore) -> None:
    async with store.write_tx(caller()) as uow:
        await uow.commit_release_lock()


async def _roll_back(store: PgStore) -> None:
    with contextlib.suppress(RuntimeError):
        async with store.write_tx(caller()) as uow:
            await uow.commit_release_lock()
            raise RuntimeError("the block failed")


async def _refuse_the_commit(store: PgStore) -> None:
    with contextlib.suppress(CommitRefusedError):
        async with store.write_tx(caller()) as uow:
            await uow.commit_release_lock()
            with contextlib.suppress(ValueError):
                _ = await uow.knowledge.list_visible(await uow.releases.current_id(), limit=0)


async def _read(store: PgStore) -> None:
    _ = await store.read(caller(), lambda uow: uow.releases.current_id())


@pytest.mark.parametrize(
    ("transaction", "reports"),
    [(_commit, 1), (_roll_back, 0), (_refuse_the_commit, 0), (_read, 0)],
    ids=["committed-write", "rolled-back-write", "refused-commit", "read"],
)
async def test_the_store_reports_a_write_only_once_it_has_committed(
    seeded: Seeded, transaction: Callable[[PgStore], Awaitable[None]], reports: int
) -> None:
    reported: list[None] = []
    async with open_store(seeded.db.app_url, write_committed=lambda: reported.append(None)) as (store, _):
        await transaction(store)

    assert len(reported) == reports


@dataclass(frozen=True)
class _RevisionIdRow:
    revision_id: int


async def test_a_row_type_refuses_a_column_it_does_not_take(seeded: Seeded) -> None:
    async with await psycopg.AsyncConnection.connect(seeded.db.app_url) as conn:
        session = Session(conn, mode="read", deadline=math.inf, clock=time.monotonic)

        with pytest.raises(TypeError, match="knowledge_id"):
            _ = await session.rows(sql.SQL("SELECT 1 AS revision_id, 2 AS knowledge_id"), {}, _RevisionIdRow)


async def test_a_row_type_that_refused_a_column_refuses_the_commit(seeded: Seeded) -> None:
    async with await psycopg.AsyncConnection.connect(seeded.db.app_url) as conn:
        session = Session(conn, mode="read", deadline=math.inf, clock=time.monotonic)
        with contextlib.suppress(TypeError):
            _ = await session.rows(sql.SQL("SELECT 1 AS revision_id, 2 AS knowledge_id"), {}, _RevisionIdRow)

        with pytest.raises(CommitRefusedError):
            await session.commit(lambda: None)


async def test_a_row_type_reads_the_columns_it_names(seeded: Seeded) -> None:
    async with await psycopg.AsyncConnection.connect(seeded.db.app_url) as conn:
        session = Session(conn, mode="read", deadline=math.inf, clock=time.monotonic)

        assert await session.rows(sql.SQL("SELECT 7 AS revision_id"), {}, _RevisionIdRow) == [_RevisionIdRow(7)]
