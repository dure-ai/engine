"""pooled, the one step that checks a connection out, translates driver errors and gives the connection back, used
directly as the token lookup and the ledger sink will use it (#122): outside a Session, with nothing else rolling back.
"""

from collections.abc import AsyncIterator

import anyio
import psycopg
import pytest

from dure_mem.errors import ConnectionLostError, StoreError, StoreUnavailableError
from dure_mem.infra.postgres.connection_type import AsyncConnection
from dure_mem.infra.postgres.pool import AsyncPool, close_pool
from dure_mem.infra.postgres.session import TxMode, begin, pooled
from tests.store_db import ONE_CONNECTION, Seeded, open_test_pool, terminate_backend

pytestmark = pytest.mark.anyio

# One row in a table the app role may write, for a transaction left open.
_INSERT = (
    "INSERT INTO decision_audit_log (org_id, actor_principal_id, actor_role, tool, target_kind, target_id, result,"
    " error_code) VALUES ('acme-org', 'bob', 'member', 'memory_policy', 'query', '-', 'rejected_scope',"
    " 'INSUFFICIENT_SCOPE')"
)


@pytest.fixture
async def pool(seeded: Seeded) -> AsyncIterator[AsyncPool]:
    """One connection, so the next checkout gets the connection the last block used, or waits for it."""
    opened = await open_test_pool(seeded.db.app_url, ONE_CONNECTION)
    try:
        yield opened
    finally:
        await close_pool(opened)


async def _next_connection_is_idle(pool: AsyncPool) -> bool:
    async with pooled(pool, "read") as conn:
        return conn.info.transaction_status == psycopg.pq.TransactionStatus.IDLE


async def _inserted_rows(pool: AsyncPool) -> list[tuple[object, ...]]:
    async with pooled(pool, "read") as conn:
        return await (await conn.execute("SELECT 1 FROM decision_audit_log WHERE tool = 'memory_policy'")).fetchall()


async def test_a_checkout_that_times_out_is_a_retryable_store_error(pool: AsyncPool) -> None:
    async with pooled(pool, "read"):
        with pytest.raises(StoreUnavailableError) as caught:
            async with pooled(pool, "read"):
                pass

    assert caught.value.retryable is True


async def test_a_checkout_from_a_closed_pool_is_a_store_error_that_is_not_retryable(pool: AsyncPool) -> None:
    await pool.close()

    with pytest.raises(StoreUnavailableError) as caught:
        async with pooled(pool, "read"):
            pass

    assert caught.value.retryable is False


async def test_a_driver_error_on_a_live_connection_is_a_store_error(pool: AsyncPool) -> None:
    with pytest.raises(StoreError) as caught:
        async with pooled(pool, "read") as conn:
            _ = await conn.execute("SELECT 1 / 0")

    assert (type(caught.value), caught.value.sqlstate) == (StoreError, "22012")


async def test_the_connection_goes_back_after_a_driver_error(pool: AsyncPool) -> None:
    with pytest.raises(StoreError):
        async with pooled(pool, "read") as conn:
            _ = await conn.execute("SELECT 1 / 0")

    assert await _next_connection_is_idle(pool) is True


@pytest.mark.parametrize(("mode", "retryable"), [("read", True), ("write", False)])
async def test_a_lost_connection_is_retryable_only_in_a_read(
    seeded: Seeded, pool: AsyncPool, mode: TxMode, retryable: bool
) -> None:
    with pytest.raises(ConnectionLostError) as caught:
        async with pooled(pool, mode) as conn:
            terminate_backend(seeded.db.migrator_url, conn.info.backend_pid)
            _ = await conn.execute("SELECT 1")

    assert caught.value.retryable is retryable


async def test_a_cancel_inside_a_transaction_rolls_back_and_gives_the_connection_back(
    pool: AsyncPool, caplog: pytest.LogCaptureFixture
) -> None:
    with anyio.move_on_after(0.3):
        async with pooled(pool, "write") as conn:
            _ = await conn.execute(_INSERT)
            await anyio.sleep_forever()

    assert await _inserted_rows(pool) == []
    assert await _next_connection_is_idle(pool) is True
    # pooled rolled back itself; the pool did not have to.
    assert "rolling back returned connection" not in caplog.text


async def test_an_error_that_is_not_the_drivers_leaves_unchanged_and_the_transaction_rolls_back(pool: AsyncPool) -> None:
    with pytest.raises(RuntimeError, match="the block failed"):
        async with pooled(pool, "write") as conn:
            _ = await conn.execute(_INSERT)
            raise RuntimeError("the block failed")

    assert await _inserted_rows(pool) == []


async def test_a_cancel_during_begin_gives_the_connection_back(
    pool: AsyncPool, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_execute = psycopg.AsyncConnection.execute

    async def stalled_begin(self: AsyncConnection, query: object, *args: object, **kwargs: object) -> object:
        if "SET TRANSACTION" in str(query):
            await anyio.sleep_forever()
        return await real_execute(self, query, *args, **kwargs)  # pyright: ignore[reportArgumentType, reportCallIssue, reportUnknownVariableType]

    with monkeypatch.context() as patch:
        patch.setattr(psycopg.AsyncConnection, "execute", stalled_begin)
        with anyio.move_on_after(0.3) as limit:
            async with pooled(pool, "write") as conn:
                await begin(conn, "write")

    assert limit.cancelled_caught is True
    assert await _next_connection_is_idle(pool) is True
