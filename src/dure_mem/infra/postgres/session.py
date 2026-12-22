"""What one unit of work runs on: a pooled connection, its transaction, and the translation of database failures
into store errors.

Every psycopg and psycopg_pool error raised inside the store's transactions leaves through store_error.

Cancellation. The store runs on the event loop, where an anyio cancel (the request time limit, a client that went
away) arrives at any await, and inside a cancelled scope it arrives again at every later await. So each step that
must finish once the transaction's block is over (the rollback, the commit, the return to the pool) runs shielded with
its own bound, SETTLE_S, so a stalled server cannot hold a cancelled request without limit. A connection whose
rollback or commit does not finish within it is closed, and the pool drops it. After a cancel, a transaction gives its
connection back within about 2 x SETTLE_S (the rollback, then the return).

A cancel during a statement closes the connection without cancelling the statement on the server: psycopg's own
server-side cancel is an await, and the same cancel interrupts it. The server notices the closed connection within
client_connection_check_interval (pool.server_settings) and ends the statement, releasing its locks.

These steps never raise over the error or cancel that ended the block: a failure in one is logged, and the connection
is closed instead.
"""

import logging
from collections.abc import AsyncGenerator, Callable, Generator, Mapping
from contextlib import asynccontextmanager, contextmanager
from types import MappingProxyType
from typing import Literal

import anyio
import psycopg
from psycopg import sql
from psycopg.pq import TransactionStatus
from psycopg.rows import class_row
from psycopg_pool import PoolClosed, PoolTimeout

from dure_mem.errors import (
    CommitRefusedError,
    ConnectionLostError,
    LockTimeoutError,
    StoreError,
    StoreUnavailableError,
)
from dure_mem.infra.postgres.connection_type import AsyncConnection
from dure_mem.infra.postgres.pool import AsyncPool

logger = logging.getLogger(__name__)

Query = sql.SQL | sql.Composed

# The bound on each shielded step: the rollback, the commit and the return to the pool. It bounds every COMMIT, not only
# a cancelled one, so a commit that runs past it ends as a ConnectionLostError whose outcome is unknown.
SETTLE_S = 5.0

# A read transaction runs READ ONLY; a write transaction may write, and a write lost at COMMIT may have committed.
type TxMode = Literal["read", "write"]

# A write runs in READ COMMITTED whatever the server's default. Under REPEATABLE READ the snapshot is taken by the
# first statement, before any lock wait, so a write that waited for a lock (the content lock of memory_record, a
# record's row lock, the release pointer) would not see what the lock's previous holder committed.
_BEGIN: Mapping[TxMode, sql.SQL] = MappingProxyType(
    {
        "read": sql.SQL("SET TRANSACTION READ ONLY"),
        "write": sql.SQL("SET TRANSACTION ISOLATION LEVEL READ COMMITTED, READ WRITE"),
    }
)

_ENDED = "this unit of work has ended; open a new transaction"


def store_error(exc: psycopg.Error, *, broken: bool, writing: bool) -> StoreError:
    """The store error for a database or pool failure. broken says whether the connection was lost, and
    writing whether a write may already have run on it. The driver's message is not copied."""
    match exc:
        case psycopg.errors.LockNotAvailable():
            return LockTimeoutError(
                "a lock wait passed lock_timeout; the transaction cannot commit", sqlstate=exc.sqlstate
            )
        case PoolTimeout():
            return StoreUnavailableError("no database connection became free in time", retryable=True)
        case PoolClosed():
            return StoreUnavailableError("the connection pool is closed", retryable=False)
        case psycopg.errors.IdleInTransactionSessionTimeout():
            # The server ended the session because its block sat idle in the transaction. The block, not the link,
            # is at fault, so running it again would stall the same way: neither a read nor a write is retryable.
            # This case sits above `broken`: the ended session is broken too, and would otherwise count as a lost
            # link that a read may run again.
            return ConnectionLostError(
                "the transaction sat idle past idle_in_transaction_timeout_s; the server ended the session",
                retryable=False,
                sqlstate=exc.sqlstate,
            )
        case _ if broken:
            # A loss during COMMIT may leave the write committed, and running it again could apply it twice. A loss
            # is not told apart by when it happened, so every loss in a write transaction is not retryable.
            return ConnectionLostError("the database connection was lost", retryable=not writing, sqlstate=exc.sqlstate)
        case _:
            return StoreError(f"the database refused the request ({type(exc).__name__})", sqlstate=exc.sqlstate)


def _translated(exc: psycopg.Error, conn: AsyncConnection, mode: TxMode) -> StoreError:
    return store_error(exc, broken=conn.broken, writing=mode == "write")


async def _close(conn: AsyncConnection) -> None:
    """Close conn. Closing only drops the socket and never waits on the server, so it needs no shield or bound."""
    try:
        await conn.close()
    except Exception as e:  # noqa: BLE001 - cleanup must not replace the error being handled
        logger.warning("closing a connection failed (%s); the pool drops it as broken", type(e).__name__)


async def _rollback(conn: AsyncConnection) -> None:
    """Bring conn back to idle, or close it: one that is closed or idle is left as it is, one still running a statement
    is closed, and one whose rollback fails or does not finish within SETTLE_S is closed. Never raises, so the error
    that caused the rollback stays the one raised."""
    status = conn.info.transaction_status
    if conn.closed or status == TransactionStatus.IDLE:
        return
    if status not in (TransactionStatus.INTRANS, TransactionStatus.INERROR):  # a statement running, or unknown
        await _close(conn)
        return
    with anyio.move_on_after(SETTLE_S, shield=True) as bound:
        try:
            await conn.rollback()
        except Exception as e:  # noqa: BLE001 - cleanup must not replace the error being handled
            logger.warning(
                "rollback failed (%s, sqlstate %s); the connection is closed and the original error is raised instead",
                type(e).__name__,
                getattr(e, "sqlstate", None),
            )
            await _close(conn)
            return
    if bound.cancelled_caught:
        logger.warning("rollback did not finish within %s s; the connection is closed", SETTLE_S)
        await _close(conn)


async def _give_back(pool: AsyncPool, conn: AsyncConnection) -> None:
    """Return conn to pool. A return that fails or runs past SETTLE_S would leave the connection counted as checked
    out for good, so conn is then closed and returned again: the pool drops a closed connection and opens another."""
    if await _returned(pool, conn):
        return
    await _close(conn)
    if not await _returned(pool, conn):
        logger.error("the pool did not take back a closed connection; it may count one connection too many")


async def _returned(pool: AsyncPool, conn: AsyncConnection) -> bool:
    with anyio.move_on_after(SETTLE_S, shield=True) as bound:
        try:
            await pool.putconn(conn)
        except Exception as e:  # noqa: BLE001 - cleanup must not replace the error being handled
            logger.warning("returning a connection to the pool failed (%s)", type(e).__name__)
            return False
    if bound.cancelled_caught:
        logger.warning("returning a connection to the pool did not finish within %s s", SETTLE_S)
        return False
    return True


@asynccontextmanager
async def pooled(pool: AsyncPool, mode: TxMode) -> AsyncGenerator[AsyncConnection]:
    """A connection from pool, for one block. A psycopg error from the checkout or from the block leaves as a
    StoreError, with whether the connection was lost read from the connection here. However the block ends, cancelled
    included, the connection is rolled back, or closed, and given back to the pool, which keeps an idle connection and
    drops a closed one. This is the one place that brings a connection back to idle."""
    try:
        conn = await pool.getconn()
    except psycopg.Error as e:
        raise store_error(e, broken=False, writing=False) from e
    try:
        yield conn
    except psycopg.Error as e:
        raise _translated(e, conn, mode) from e
    finally:
        await _rollback(conn)
        await _give_back(pool, conn)


async def begin(conn: AsyncConnection, mode: TxMode) -> None:
    """Start conn's transaction in mode. Nothing has run in it yet, so a lost connection here is retryable even
    for a write."""
    try:
        _ = await conn.execute(_BEGIN[mode])
    except psycopg.Error as e:
        raise store_error(e, broken=conn.broken, writing=False) from e


class Session:
    """One transaction's connection, its mode, its deadline and the first failure seen in it. It decides whether a
    statement may still start and whether the transaction may commit, and after commit or rollback it refuses any
    further use. What the transaction may see is not its concern: the unit of work holds that."""

    def __init__(self, conn: AsyncConnection, *, mode: TxMode, deadline: float, clock: Callable[[], float]) -> None:
        self._conn: AsyncConnection | None = conn
        self._mode: TxMode = mode
        self._deadline: float = deadline
        self._clock: Callable[[], float] = clock
        self._failure: BaseException | None = None

    def _open_conn(self) -> AsyncConnection:
        if self._conn is None:
            raise StoreError(_ENDED)
        return self._conn

    @contextmanager
    def guarded(self) -> Generator[None]:
        """Wrap one repository call. The first failure, of any kind, a cancel included, is remembered so the
        transaction cannot commit after the caller catches it, and a driver error leaves as a StoreError. Nesting is
        harmless: an inner guard has already translated the error, and only the first failure is kept."""
        conn = self._open_conn()
        try:
            yield
        except psycopg.Error as e:
            translated = _translated(e, conn, self._mode)
            self._remember(translated)
            raise translated from e
        except BaseException as e:
            self._remember(e)
            raise

    def _remember(self, failure: BaseException) -> None:
        if self._failure is None:
            self._failure = failure

    async def rows[R](self, query: Query, params: Mapping[str, object], row_type: type[R]) -> list[R]:
        """Run one statement that returns rows, and return them as row_type values, built by column name: a column
        row_type does not take fails here, guarded like a repository call. A statement that returns no rows fails too;
        use run for those. No statement starts after the deadline, so a block of short statements cannot hold its locks
        without limit."""
        with self.guarded():
            async with self._statement().cursor(row_factory=class_row(row_type)) as cur:
                _ = await cur.execute(query, params)
                return await cur.fetchall()

    async def run(self, query: Query, params: Mapping[str, object]) -> int:
        """Run one statement whose rows, if any, are not read, and return how many rows it touched; guarded and bounded
        like rows."""
        with self.guarded():
            return (await self._statement().execute(query, params)).rowcount

    def _statement(self) -> AsyncConnection:
        """The connection for the next statement, once the deadline allows one more."""
        conn = self._open_conn()
        if self._clock() > self._deadline:
            raise StoreError("the transaction ran past transaction_timeout; it is rolled back when its block ends")
        return conn

    async def commit(self) -> None:
        """Commit and end the session. When a failure was seen, raise CommitRefusedError instead, so a partial write is
        never committed; pooled rolls the connection back when the block ends.

        The commit runs shielded: an anyio cancel that arrives during COMMIT is delivered once its outcome is known, so
        a write that committed is reported as committed. Every commit is bounded by SETTLE_S: one that does not finish
        within it closes the connection and raises a ConnectionLostError that is not retryable, since it may have
        committed."""
        conn = self._end()
        if self._failure is not None:
            raise CommitRefusedError(
                "a failure inside the transaction was caught, so it was rolled back instead of committed"
            ) from self._failure
        with anyio.move_on_after(SETTLE_S, shield=True) as bound:
            try:
                await conn.commit()
            except psycopg.Error as e:
                raise _translated(e, conn, self._mode) from e
        if bound.cancelled_caught:
            logger.warning("the commit did not finish within %s s; the connection is closed, outcome unknown", SETTLE_S)
            await _close(conn)
            raise ConnectionLostError(
                f"the commit did not finish within {SETTLE_S} s; it may have committed", retryable=False
            )

    def abort(self) -> None:
        """End the session without committing; pooled rolls the connection back when the block ends."""
        _ = self._end()

    def _end(self) -> AsyncConnection:
        conn = self._open_conn()
        self._conn = None
        return conn
