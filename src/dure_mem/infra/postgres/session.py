"""What one unit of work runs on, and the translation of database failures into store errors.

Every psycopg and psycopg_pool error raised inside the store's transactions leaves through store_error.
"""

import logging
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager

import psycopg
from psycopg import sql
from psycopg.rows import class_row
from psycopg_pool import PoolClosed, PoolTimeout

from dure_mem.errors import (
    CommitRefusedError,
    ConnectionLostError,
    LockTimeoutError,
    StoreError,
    StoreUnavailableError,
)
from dure_mem.infra.postgres.connection_type import Connection

logger = logging.getLogger(__name__)

Query = sql.SQL | sql.Composed

_ENDED = "this unit of work has ended; open a new transaction"


def store_error(exc: psycopg.Error, *, broken: bool, writing: bool) -> StoreError:
    """The store error for a database or pool failure. broken says whether the connection was lost, and
    writing whether a write may already have run on it. The driver's message is not copied."""
    match exc:
        case psycopg.errors.LockNotAvailable():
            return LockTimeoutError("a lock wait passed lock_timeout; the transaction cannot commit", sqlstate=exc.sqlstate)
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


def _rollback(conn: Connection) -> None:
    """Roll back without replacing the error that caused it: a driver error from the rollback is logged."""
    try:
        conn.rollback()
    except psycopg.Error as e:
        logger.warning("rollback failed (%s, sqlstate %s); the original error is raised instead", type(e).__name__, e.sqlstate)


class Session:
    """One transaction's connection, its deadline and the first failure seen in it. It decides whether a statement
    may still start and whether the transaction may commit, and after commit or rollback it refuses any further
    use. What the transaction may see is not its concern: the unit of work holds that."""

    def __init__(self, conn: Connection, *, writing: bool, deadline: float, clock: Callable[[], float]) -> None:
        self._conn: Connection | None = conn
        self._writing: bool = writing
        self._deadline: float = deadline
        self._clock: Callable[[], float] = clock
        self._failure: BaseException | None = None

    def _open_conn(self) -> Connection:
        if self._conn is None:
            raise StoreError(_ENDED)
        return self._conn

    @contextmanager
    def guarded(self) -> Generator[None]:
        """Wrap one repository call. The first failure, of any kind, is remembered so the transaction cannot
        commit after the caller catches it, and a driver error leaves as a StoreError. Nesting is harmless:
        an inner guard has already translated the error, and only the first failure is kept."""
        conn = self._open_conn()
        try:
            yield
        except psycopg.Error as e:
            translated = store_error(e, broken=conn.broken, writing=self._writing)
            self._remember(translated)
            raise translated from e
        except BaseException as e:
            self._remember(e)
            raise

    def _remember(self, failure: BaseException) -> None:
        if self._failure is None:
            self._failure = failure

    def rows[R](self, query: Query, params: Mapping[str, object], row_type: type[R]) -> list[R]:
        """Run one statement that returns rows, and return them as row_type values, built by column name: a column
        row_type does not take fails here, guarded like a repository call. A statement that returns no rows fails too;
        use run for those. No statement starts after the deadline, so a block of short statements cannot hold its locks
        without limit."""
        with self.guarded(), self._statement().cursor(row_factory=class_row(row_type)) as cur:
            _ = cur.execute(query, params)
            return cur.fetchall()

    def run(self, query: Query, params: Mapping[str, object]) -> int:
        """Run one statement whose rows, if any, are not read, and return how many rows it touched; guarded and bounded
        like rows."""
        with self.guarded():
            return self._statement().execute(query, params).rowcount

    def _statement(self) -> Connection:
        """The connection for the next statement, once the deadline allows one more."""
        conn = self._open_conn()
        if self._clock() > self._deadline:
            raise StoreError("the transaction ran past transaction_timeout; it is rolled back when its block ends")
        return conn

    def commit(self) -> None:
        """Commit and end the session. When a failure was seen, roll back instead and raise
        CommitRefusedError, so a partial write is never committed."""
        conn = self._end()
        if self._failure is not None:
            _rollback(conn)
            raise CommitRefusedError(
                "a failure inside the transaction was caught, so it was rolled back instead of committed"
            ) from self._failure
        try:
            conn.commit()
        except psycopg.Error as e:
            raise store_error(e, broken=conn.broken, writing=self._writing) from e

    def abort(self) -> None:
        """Roll back and end the session; the error that caused it stays the one raised."""
        _rollback(self._end())

    def _end(self) -> Connection:
        conn = self._open_conn()
        self._conn = None
        return conn
