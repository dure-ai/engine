"""What one unit of work runs on: a pooled connection, its transaction, and the translation of database failures
into store errors.

Every psycopg and psycopg_pool error raised inside the store's transactions leaves through driver_errors_translated.

Cancellation. The store runs on the event loop, where an anyio cancel (the request time limit, a client that went
away) arrives at any await, and inside a cancelled scope it arrives again at every later await. So each step that
must finish once the transaction's block is over runs shielded. The rollback and the commit wait on the server, so each
has its own bound, SETTLE_S, and a stalled server cannot hold a cancelled request without limit; a connection whose
rollback or commit does not finish within it is closed, and the pool drops it. The return to the pool does no network
I/O and is shielded without a bound. So after a cancel, a transaction gives its connection back within about SETTLE_S
(the rollback or the commit), plus however long the pool's own lock is held.

A cancel during a statement closes the connection without cancelling the statement on the server: psycopg's own
server-side cancel is an await, and the same cancel interrupts it. The server notices the closed connection within
client_connection_check_interval (pool.ClientCheck) and ends the statement, releasing its locks.

These steps never raise over the error or cancel that ended the block: a failure in one is logged, and the connection
is closed instead.
"""

import logging
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator, Mapping
from contextlib import asynccontextmanager, contextmanager
from types import MappingProxyType
from typing import Literal

import anyio
import anyio.lowlevel
import psycopg
from psycopg import sql
from psycopg.pq import TransactionStatus
from psycopg.rows import class_row
from psycopg_pool import PoolClosed, PoolTimeout

from dure_mem.config import PoolSettings
from dure_mem.errors import (
    CommitRefusedError,
    ConnectionLostError,
    DriverDiag,
    LockTimeoutError,
    StoreError,
    StoreUnavailableError,
)
from dure_mem.infra.postgres.connection_type import AsyncConnection, Connection
from dure_mem.infra.postgres.pool import AsyncPool

logger = logging.getLogger(__name__)

Query = sql.SQL | sql.Composed

# The bound on each shielded step that waits on the server: a rollback, and a COMMIT once a cancel has arrived. A COMMIT
# nobody cancels is left to the server's statement_timeout.
SETTLE_S = 5.0

# A read transaction runs READ ONLY; a write transaction may write, and a write lost at COMMIT may have committed.
type TxMode = Literal["read", "write"]

# Both modes run in READ COMMITTED whatever the server's default. Under REPEATABLE READ the snapshot is taken by the
# first statement, before any lock wait, so a write that waited for a lock (the content lock of memory_record, a
# record's row lock, the release pointer) would not see what the lock's previous holder committed. A read relies on
# each statement taking its own snapshot too: recall's final read must leave out a revision retracted after the
# searches that came before it in the same transaction.
_BEGIN: Mapping[TxMode, sql.SQL] = MappingProxyType(
    {
        "read": sql.SQL("SET TRANSACTION ISOLATION LEVEL READ COMMITTED, READ ONLY"),
        "write": sql.SQL("SET TRANSACTION ISOLATION LEVEL READ COMMITTED, READ WRITE"),
    }
)

_ENDED = "this unit of work has ended; open a new transaction"


def _store_error(exc: psycopg.Error, *, broken: bool, writing: bool) -> StoreError:
    """The store error for a database or pool failure. broken says whether the connection was lost, and
    writing whether a write may already have run on it. The driver's message is not copied, only its DriverDiag."""
    driver = DriverDiag(
        type(exc).__name__,
        sqlstate=exc.sqlstate,
        constraint=exc.diag.constraint_name,
        table=exc.diag.table_name,
        column=exc.diag.column_name,
    )
    match exc:
        case psycopg.errors.LockNotAvailable():
            return LockTimeoutError("a lock wait passed lock_timeout; the transaction cannot commit", driver=driver)
        case PoolTimeout():
            return StoreUnavailableError("no database connection became free in time", retryable=True, driver=driver)
        case PoolClosed():
            return StoreUnavailableError("the connection pool is closed", retryable=False, driver=driver)
        case psycopg.errors.IdleInTransactionSessionTimeout():
            # The server ended the session because its block sat idle in the transaction. The block, not the link,
            # is at fault, so running it again would stall the same way: neither a read nor a write is retryable.
            # This case sits above `broken`: the ended session is broken too, and would otherwise count as a lost
            # link that a read may run again.
            return ConnectionLostError(
                "the transaction sat idle past idle_in_transaction_timeout_s; the server ended the session",
                retryable=False,
                driver=driver,
            )
        case _ if broken:
            # A loss during COMMIT may leave the write committed, and running it again could apply it twice. A loss
            # is not told apart by when it happened, so every loss in a write transaction is not retryable.
            return ConnectionLostError("the database connection was lost", retryable=not writing, driver=driver)
        case _:
            return StoreError("the database refused the request", driver=driver)


@contextmanager
def driver_errors_translated(conn: AsyncConnection | Connection | None, *, writing: bool) -> Generator[None]:
    """Turn a driver error raised in the block into the store error it stands for, the one place that does. conn is the
    connection the block runs on, None for a checkout that has none yet; writing says whether a write may already have
    run on it.

    The driver error leaves the chain altogether. `from None` would keep it as __context__, where a handler that walks
    the chain itself, such as an error reporter, still finds it, and the row its text can quote. What the log needs of
    it is on the store error (DriverDiag), and the traceback still has the engine's frames that called into the block.
    A reporter that records frame locals would still see the row: those frames hold the statement's parameters, and the
    frame of contextlib that runs this function holds the driver error itself."""
    try:
        yield
    except psycopg.Error as e:
        failure = _store_error(e, broken=conn is not None and conn.broken, writing=writing)
        try:
            raise failure
        finally:
            # The raise is what sets the context, so it can only be cleared after it.
            failure.__context__ = None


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
    """Return conn to pool, shielded and without a bound. Once _rollback has left conn idle or closed, and as the pool
    has no reset callback, putconn does no network I/O: it waits only for the pool's own lock. A bound would gain
    nothing there, and cutting putconn short after it has started would lose the connection's place in the pool for
    good. A failure is logged and never replaces the error being handled."""
    with anyio.CancelScope(shield=True):
        try:
            await pool.putconn(conn)
        except Exception as e:  # noqa: BLE001 - cleanup must not replace the error being handled
            logger.error(
                "returning a connection to the pool failed (%s); it may stay counted as in use", type(e).__name__
            )


@asynccontextmanager
async def pooled(pool: AsyncPool, mode: TxMode) -> AsyncGenerator[AsyncConnection]:
    """A connection from pool, for one block. A psycopg error from the checkout or from the block leaves as a
    StoreError, with whether the connection was lost read from the connection here. However the block ends, cancelled
    included, the connection is rolled back, or closed, and given back to the pool, which keeps an idle connection and
    drops a closed one. This is the one place that brings a connection back to idle."""
    with driver_errors_translated(None, writing=False):
        conn = await pool.getconn()
    try:
        with driver_errors_translated(conn, writing=mode == "write"):
            yield conn
    finally:
        await _rollback(conn)
        await _give_back(pool, conn)


def write_bound_s(settings: PoolSettings, *, statements: int) -> float:
    """The bound on a whole write that must finish once its attempt has happened (the ledger row of a paid call, the
    audit row of a refusal), on a pool with settings: its checkout, the statements it may run, each allowed its whole
    statement_timeout (which already includes the statement's lock waits), and SETTLE_S of room for its COMMIT. It is
    larger than every wait inside it, so a pool, lock or statement timeout inside the write ends as itself, retryable
    where it is anywhere else, and a slow but healthy write is not cut. Only a write that runs past all of them, such
    as a COMMIT that takes longer than SETTLE_S after statements that used their whole statement_timeout, ends at the
    bound, and its row is lost: the caller logs it."""
    return settings.checkout_timeout_s + statements * settings.statement_timeout_s + SETTLE_S


async def finish_shielded(write: Callable[[], Awaitable[None]], *, bound_s: float, what: str) -> None:
    """Run write to its end although the caller is cancelled meanwhile, within bound_s; a cancel is delivered at the
    caller's next await afterwards. For a row that records an attempt that already happened, which a cancel must not
    lose. A write that does not finish within bound_s is cancelled there: a COMMIT under way through Session.commit
    gets SETTLE_S more so its outcome is known, the connection is rolled back, or closed, and given back to the pool
    by pooled, and it raises a StoreUnavailableError that is not retryable, since a COMMIT already sent may have gone
    through. So a stalled database holds the caller for at most about bound_s + SETTLE_S, plus however long the
    pool's own lock is held. A cancel of the caller that is already pending then wins over that error. The caller
    logs the failure: it knows what the row was for."""
    with anyio.move_on_after(bound_s, shield=True):
        await write()
        return
    await anyio.lowlevel.checkpoint()
    raise StoreUnavailableError(f"{what} did not finish within {bound_s} s", retryable=False)


async def begin(conn: AsyncConnection, mode: TxMode) -> None:
    """Start conn's transaction in mode. Nothing has run in it yet, so a lost connection here is retryable even
    for a write."""
    with driver_errors_translated(conn, writing=False):
        _ = await conn.execute(_BEGIN[mode])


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
            with driver_errors_translated(conn, writing=self._mode == "write"):
                yield
        except BaseException as e:
            if self._failure is None:
                self._failure = e
            raise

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

    async def commit(self, committed: Callable[[], None]) -> None:
        """Commit and end the session, and call committed once the COMMIT has succeeded. When a failure was seen,
        raise CommitRefusedError instead, so a partial write is never committed; pooled rolls the connection back when
        the block ends. A driver error of the COMMIT leaves as a StoreError.

        A COMMIT nobody cancels is not bounded here; the server's statement_timeout bounds it. When a cancel arrives
        during COMMIT, the commit gets SETTLE_S more to finish, so its outcome is known: committed is still called if it
        finishes, and the cancel then goes on. One that does not finish in that time closes the connection, is logged
        with its outcome unknown, and the cancel goes on."""
        conn = self._end()
        if self._failure is not None:
            raise CommitRefusedError(
                "a failure inside the transaction was caught, so it was rolled back instead of committed"
            ) from self._failure
        finished = anyio.Event()
        failures: list[Exception] = []
        settling = anyio.CancelScope(shield=True)

        async def run_commit() -> None:
            with settling:
                try:
                    await conn.commit()
                except Exception as e:  # noqa: BLE001 - handed to the waiting task below, which raises it
                    failures.append(e)
            finished.set()

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(run_commit)
            try:
                await finished.wait()
            except anyio.get_cancelled_exc_class():
                settling.deadline = anyio.current_time() + SETTLE_S
                with anyio.CancelScope(shield=True):
                    await finished.wait()
                await self._after_a_cancel(conn, settling.cancelled_caught, failures, committed)
                raise
        if failures:
            with driver_errors_translated(conn, writing=self._mode == "write"):
                raise failures[0]
        committed()

    @staticmethod
    async def _after_a_cancel(
        conn: AsyncConnection, overran: bool, failures: list[Exception], committed: Callable[[], None]
    ) -> None:
        """Settle a COMMIT that a cancel arrived during, before the cancel goes on: report it if it succeeded, log it
        if it failed, and close the connection if it did not finish within SETTLE_S, its outcome unknown."""
        if overran:
            logger.warning(
                "the commit did not finish within %s s of a cancel; the connection is closed, outcome unknown", SETTLE_S
            )
            await _close(conn)
        elif failures:
            logger.warning("the commit of a cancelled transaction failed (%s)", type(failures[0]).__name__)
        else:
            committed()

    def abort(self) -> None:
        """End the session without committing; pooled rolls the connection back when the block ends."""
        _ = self._end()

    def _end(self) -> AsyncConnection:
        conn = self._open_conn()
        self._conn = None
        return conn
