"""The Postgres store: admission, one pooled connection per transaction, and its repositories."""

import logging
import time
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Literal, get_args

from psycopg import sql

from dure_mem.domain.access import Admission
from dure_mem.domain.models import CallerPrincipal, InternalCapability
from dure_mem.errors import ConnectionLostError, StoreAccessError, StoreError
from dure_mem.infra.postgres.connection_type import AsyncConnection
from dure_mem.infra.postgres.pool import AsyncPool
from dure_mem.infra.postgres.read_retry import runs_again
from dure_mem.infra.postgres.repos import (
    PgAuditLog,
    PgEmbedCache,
    PgKnowledge,
    PgProposals,
    PgRecords,
    PgReleases,
    PgReview,
    PgRevisionIndex,
    PgRevisionSources,
    PgSuppressions,
    PgWaitingRecords,
)
from dure_mem.infra.postgres.search_repo import PgRevisionSearch
from dure_mem.infra.postgres.session import Session, TxMode, begin, pooled
from dure_mem.ports.store import WriteCommitted

logger = logging.getLogger(__name__)

# The settings a repository may change for one transaction. The caller's org, team and principal reach SQL
# as bind parameters; set_local takes only these names, and its callers must not pass identity as a value.
LocalSetting = Literal["hnsw.iterative_scan"]

# A connection lost while its transaction is starting is replaced once: nothing has run in it yet.
_START_ATTEMPTS = 2


@dataclass(frozen=True)
class _Setting:
    value: str


class PgUnitOfWork:
    """What a caller may do inside one transaction. Ending the transaction is not one of them: the store
    commits or rolls back when the block ends."""

    def __init__(self, session: Session, admission: Admission) -> None:
        self._session: Session = session
        self._admission: Admission = admission
        self._releases: PgReleases = PgReleases(session, admission)
        self._knowledge: PgKnowledge = PgKnowledge(session, admission)
        self._audit: PgAuditLog = PgAuditLog(session, admission)
        self._records: PgRecords = PgRecords(session, admission)
        self._suppressions: PgSuppressions = PgSuppressions(session, admission)
        self._waiting_records: PgWaitingRecords = PgWaitingRecords(session, admission)
        self._embed_cache: PgEmbedCache = PgEmbedCache(session, admission)
        self._revision_index: PgRevisionIndex = PgRevisionIndex(session, admission)
        self._revision_search: PgRevisionSearch = PgRevisionSearch(session, admission)
        self._revision_sources: PgRevisionSources = PgRevisionSources(session, admission)
        self._proposals: PgProposals = PgProposals(session, admission)
        self._review: PgReview = PgReview(session, admission)

    @property
    def admission(self) -> Admission:
        return self._admission

    @property
    def releases(self) -> PgReleases:
        return self._releases

    @property
    def knowledge(self) -> PgKnowledge:
        return self._knowledge

    @property
    def audit(self) -> PgAuditLog:
        return self._audit

    @property
    def records(self) -> PgRecords:
        return self._records

    @property
    def suppressions(self) -> PgSuppressions:
        return self._suppressions

    @property
    def waiting_records(self) -> PgWaitingRecords:
        return self._waiting_records

    @property
    def embed_cache(self) -> PgEmbedCache:
        return self._embed_cache

    @property
    def revision_index(self) -> PgRevisionIndex:
        return self._revision_index

    @property
    def revision_search(self) -> PgRevisionSearch:
        return self._revision_search

    @property
    def revision_sources(self) -> PgRevisionSources:
        return self._revision_sources

    @property
    def proposals(self) -> PgProposals:
        return self._proposals

    @property
    def review(self) -> PgReview:
        return self._review

    async def commit_release_lock(self) -> int:
        return await self._releases.lock_current()

    async def set_local(self, name: LocalSetting, value: str) -> str:
        """Set name for this transaction only (SET LOCAL) and return the value now in effect."""
        with self._session.guarded():
            if name not in get_args(LocalSetting):
                raise ValueError(f"{name!r} is not a setting the store sets per request")
            [setting] = await self._session.rows(
                sql.SQL("SELECT set_config(%(name)s, %(value)s, true) AS value"),
                {"name": name, "value": value},
                _Setting,
            )
            return setting.value


def _admit(
    caller: CallerPrincipal, admin_review: bool, internal_capability: InternalCapability | None = None
) -> Admission:
    try:
        return Admission(caller, admin_review, internal_capability)
    except ValueError as e:
        raise StoreAccessError(str(e)) from e


def _nothing_to_report() -> None:
    """A read commits nothing a caller could send twice."""


class PgStore:
    """The StorePort on a connection pool. Admission runs before a connection is taken."""

    def __init__(
        self,
        pool: AsyncPool,
        *,
        transaction_timeout_s: float,
        write_committed: WriteCommitted,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._pool: AsyncPool = pool
        self._transaction_timeout_s: float = transaction_timeout_s
        self._write_committed: WriteCommitted = write_committed
        self._clock: Callable[[], float] = clock

    @asynccontextmanager
    async def write_tx(
        self,
        caller: CallerPrincipal,
        *,
        admin_review: bool = False,
        internal_capability: InternalCapability | None = None,
    ) -> AsyncGenerator[PgUnitOfWork]:
        admission = _admit(caller, admin_review, internal_capability)
        async with self._transaction(admission, "write") as uow:
            yield uow

    @asynccontextmanager
    async def read_tx(self, caller: CallerPrincipal, *, admin_review: bool = False) -> AsyncGenerator[PgUnitOfWork]:
        """One read-only transaction, run once. A connection lost inside it raises a ConnectionLostError, retryable
        unless the server ended the session for sitting idle in the transaction; read is the one that runs the block
        again."""
        admission = _admit(caller, admin_review)
        async with self._transaction(admission, "read") as uow:
            yield uow

    async def read[T](
        self, caller: CallerPrincipal, block: Callable[[PgUnitOfWork], Awaitable[T]], *, admin_review: bool = False
    ) -> T:
        """Run block in a read-only transaction and return what it returns. When the connection is lost, block runs
        again on a new connection as read_retry.runs_again allows; the last failure is raised. A cancel is not a
        store failure, so a cancelled block is never run again.

        A loss while the transaction starts counts too, although _connection has already tried the start twice:
        read then checks out at most four connections, each wait bounded by the pool's checkout timeout. With the
        pool's check at checkout, a start loss needs a connection to die between the check and the first
        statement, so telling it apart in the rule would buy little.

        Each run gets its own transaction deadline, so a read waits at most about 2 x transaction_timeout_s +
        4 x checkout_timeout_s, plus statement_timeout_s for a statement that started just before a deadline."""
        runs = 1
        while True:
            try:
                async with self.read_tx(caller, admin_review=admin_review) as uow:
                    return await block(uow)
            except StoreError as e:
                if not runs_again(e, runs):
                    raise
                logger.warning("a read lost its connection (run %d); running it again on a new connection", runs)
                runs += 1

    @asynccontextmanager
    async def _transaction(self, admission: Admission, mode: TxMode) -> AsyncGenerator[PgUnitOfWork]:
        """The block's unit of work. It commits when the block ends and rolls back when the block raises or is
        cancelled; either way the connection goes back to the pool before this returns."""
        async with self._connection(mode) as conn:
            session = Session(conn, mode=mode, deadline=self._clock() + self._transaction_timeout_s, clock=self._clock)
            try:
                yield PgUnitOfWork(session, admission)
            except BaseException:
                session.abort()
                raise
            # A write is reported as soon as its COMMIT succeeds, before a cancel that arrived meanwhile goes on.
            await session.commit(self._write_committed if mode == "write" else _nothing_to_report)

    @asynccontextmanager
    async def _connection(self, mode: TxMode) -> AsyncGenerator[AsyncConnection]:
        """A pooled connection with its transaction started. A connection lost while the transaction starts is
        replaced once, since nothing has run in it."""
        for attempt in range(1, _START_ATTEMPTS + 1):
            async with pooled(self._pool, mode) as conn:
                try:
                    await begin(conn, mode)
                except ConnectionLostError as e:
                    if e.retryable and attempt < _START_ATTEMPTS:
                        logger.warning("a transaction start lost its connection (attempt %d); retrying", attempt)
                        continue
                    raise
                yield conn
                return
