"""The RetryQueue on Postgres: the judging retry job's reads and writes on raw_records, across the scopes of one org.

It is not a unit of work bound to a caller. The job acts for no request, so there is no caller whose scopes could
filter these rows; each method takes the job's judging_retry capability instead and touches only that org's
memory_record rows. The record's own work (extraction, gating, judging) does not run here: it runs through the store
as the record's author, rebuilt here from the principals registry, so it sees exactly what the author's own request
would see. Each method is one short transaction of its own on a connection from the pool.
"""

import json
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime

from psycopg import sql
from psycopg.rows import class_row

from dure_mem.domain.access import WRITE_SCOPE, may_write, own_scope
from dure_mem.domain.models import CallerPrincipal, InternalCapability, ScopeRef, ScopeType
from dure_mem.domain.tokens import KIND_CAPS, ROLE_CAPS, Role, Scope
from dure_mem.errors import StoreAccessError
from dure_mem.infra.postgres.connection_type import AsyncConnection
from dure_mem.infra.postgres.pool import AsyncPool
from dure_mem.infra.postgres.repos import LEASE_END, LEASE_RAN_OUT, NEXT_RETRY
from dure_mem.infra.postgres.session import Query, TxMode, begin, pooled
from dure_mem.ports.retry import AdminNotice, DueRecord, RetryCode
from dure_mem.ports.store import Lease

# The records this job retries: those memory_record stores. Other sources come with their own jobs and identities.
_OWN_ROWS = sql.SQL("org_id = %(org)s AND source_kind = 'mcp_record'")

_ORGS = sql.SQL("SELECT DISTINCT org_id FROM principals ORDER BY org_id")

# A record this job has claimed keeps the code it waited with, and one only a request has worked on has none. So a code
# says that a retry left the record behind, and it takes its next wait instead of being due at once: without that, a
# retry that always ends this way would run again every time its lease ran out, and never reach an admin.
_SWEEP = sql.SQL(
    "UPDATE raw_records SET ingest_status = 'judging_pending',"
    " last_error_code = CASE WHEN last_error_code IS NULL THEN 'abandoned' ELSE 'retry_error' END,"
    " next_retry_at = CASE WHEN last_error_code IS NULL THEN now() ELSE {next} END"
    " WHERE {own} AND {ran_out}"
).format(next=NEXT_RETRY, own=_OWN_ROWS, ran_out=LEASE_RAN_OUT)

# Held until the claim's transaction ends, so two claims for one org do not run at once; a second one finds it taken
# and claims nothing. Records are also leased one by one, with SKIP LOCKED, so even two claims that did overlap could
# not lease one record twice.
_CLAIM_LOCK = sql.SQL("SELECT pg_try_advisory_xact_lock(hashtextextended(%(key)s, 0)) AS taken")

# An abandoned record's retry is not counted: its last attempt told nothing about the provider.
_CLAIM = sql.SQL(
    "UPDATE raw_records r SET ingest_status = 'collected', next_retry_at = {lease},"
    " retry_count = r.retry_count + CASE WHEN r.last_error_code = 'abandoned' THEN 0 ELSE 1 END"
    " FROM (SELECT record_id FROM raw_records WHERE {own} AND ingest_status = 'judging_pending'"
    " AND next_retry_at <= now() ORDER BY next_retry_at, record_id LIMIT %(limit)s FOR UPDATE SKIP LOCKED) due"
    " WHERE r.record_id = due.record_id"
    " RETURNING r.record_id, r.next_retry_at AS until, r.scope_type, r.owner_id, r.author_principal_id,"
    " r.retry_count"
).format(lease=LEASE_END, own=_OWN_ROWS)

_AUTHORS = sql.SQL(
    "SELECT r.record_id, b.raw_text, p.team_id, p.role FROM raw_records r"
    " JOIN record_blobs b ON b.record_id = r.record_id"
    " LEFT JOIN principals p ON p.org_id = r.org_id AND p.principal_id = r.author_principal_id"
    " WHERE r.record_id = ANY(%(ids)s)"
)

# Waits for an admin. It is reported by take_notices, like a record whose timed retries are spent.
_UNREACHABLE = sql.SQL(
    "UPDATE raw_records SET ingest_status = 'judging_pending', last_error_code = 'author_unreachable',"
    " next_retry_at = NULL WHERE record_id = %(record_id)s AND {own} AND ingest_status = 'collected'"
    " AND next_retry_at = %(until)s"
).format(own=_OWN_ROWS)

# A lease the retry held, or one it ended on its way out (holding releases a stopped request's lease to now()) that
# no request has taken over since: a request that did take it over holds a lease that has not run out.
_REQUEUE = sql.SQL(
    "UPDATE raw_records SET ingest_status = 'judging_pending', last_error_code = %(code)s, next_retry_at = {next}"
    " WHERE record_id = %(record_id)s AND {own} AND ingest_status = 'collected'"
    " AND (next_retry_at = ANY(%(untils)s::timestamptz[]) OR next_retry_at <= now())"
).format(next=NEXT_RETRY, own=_OWN_ROWS)

_NOTICES = sql.SQL(
    "UPDATE raw_records SET provenance = provenance || jsonb_build_object('admin_notified_at', now())"
    " WHERE {own} AND ingest_status = 'judging_pending' AND next_retry_at IS NULL"
    " AND NOT provenance ? 'admin_notified_at'"
    " RETURNING record_id, last_error_code AS code, retry_count"
).format(own=_OWN_ROWS)


@dataclass(frozen=True)
class _Org:
    org_id: str


@dataclass(frozen=True)
class _Taken:
    taken: bool


@dataclass(frozen=True)
class _Claimed:
    record_id: int
    until: datetime
    scope_type: ScopeType
    owner_id: str
    author_principal_id: str | None
    retry_count: int


@dataclass(frozen=True)
class _Author:
    record_id: int
    raw_text: str
    team_id: str | None
    role: Role | None


@dataclass(frozen=True)
class _Notice:
    record_id: int
    code: str | None
    retry_count: int


async def _rows[R](
    conn: AsyncConnection, query: Query, params: Mapping[str, object], row_type: type[R]
) -> list[R]:
    async with conn.cursor(row_factory=class_row(row_type)) as cur:
        _ = await cur.execute(query, params)
        return await cur.fetchall()


def _org_of(capability: InternalCapability) -> str:
    """The org the job may touch, or StoreAccessError for anything but the judging retry job's own capability."""
    if not isinstance(capability, InternalCapability) or capability.kind != "judging_retry":  # pyright: ignore[reportUnnecessaryIsInstance]
        raise StoreAccessError("the retry queue needs the judging_retry capability")
    return capability.org_id


def author_caller(org_id: str, principal_id: str, team_id: str, role: Role, scope: ScopeRef) -> CallerPrincipal | None:
    """The record's author as the principals registry has them now, with only the write scope the record's scope
    needs, or None when they no longer write to that scope: they moved to another team, or lost the role it needs.
    No token is read: the job acts for no request, so the scope is the one an agent token of their role could hold."""
    caller = CallerPrincipal(
        org_id=org_id,
        principal_id=principal_id,
        team_id=team_id,
        role=role,
        token_kind="agent",  # noqa: S106 - a kind of token, not a token
        scopes=frozenset[Scope]({WRITE_SCOPE[scope.scope_type]}) & KIND_CAPS["agent"] & ROLE_CAPS[role],
    )
    if not caller.scopes or own_scope(caller, scope.scope_type) != scope or not may_write(caller, scope.scope_type):
        return None
    return caller


class PgRetryQueue:
    def __init__(self, pool: AsyncPool) -> None:
        self._pool: AsyncPool = pool

    @asynccontextmanager
    async def _transaction(self, mode: TxMode) -> AsyncGenerator[AsyncConnection]:
        """One transaction, at the isolation level every store transaction runs at: a statement that waited for a row
        another transaction held sees what that transaction committed."""
        async with pooled(self._pool, mode) as conn, conn.transaction():
            await begin(conn, mode)
            yield conn

    async def orgs(self) -> list[str]:
        async with self._transaction("read") as conn:
            return [row.org_id for row in await _rows(conn, _ORGS, {}, _Org)]

    async def sweep(self, capability: InternalCapability) -> int:
        params = {"org": _org_of(capability)}
        async with self._transaction("write") as conn:
            return (await conn.execute(_SWEEP, params)).rowcount

    async def claim_due(self, capability: InternalCapability, *, limit: int) -> list[DueRecord]:
        org = _org_of(capability)
        if limit < 1:
            return []
        async with self._transaction("write") as conn:
            [lock] = await _rows(conn, _CLAIM_LOCK, {"key": json.dumps(["judging_retry.claim", org])}, _Taken)
            if not lock.taken:
                return []
            claimed = await _rows(conn, _CLAIM, {"org": org, "limit": limit}, _Claimed)
            if not claimed:
                return []
            ids = [row.record_id for row in claimed]
            authors = {row.record_id: row for row in await _rows(conn, _AUTHORS, {"ids": ids}, _Author)}
            due: list[DueRecord] = []
            for row in claimed:
                record = self._due(org, row, authors.get(row.record_id))
                if record is None:
                    _ = await conn.execute(_UNREACHABLE, {"org": org, "record_id": row.record_id, "until": row.until})
                else:
                    due.append(record)
            return due

    @staticmethod
    def _due(org: str, row: _Claimed, author: _Author | None) -> DueRecord | None:
        if author is None or row.author_principal_id is None or author.team_id is None or author.role is None:
            return None
        scope = ScopeRef(org, row.scope_type, row.owner_id)
        caller = author_caller(org, row.author_principal_id, author.team_id, author.role, scope)
        if caller is None:
            return None
        lease = Lease(row.record_id, row.until)
        return DueRecord(caller, lease, scope, author.raw_text, row.retry_count)

    async def requeue(self, capability: InternalCapability, leases: Sequence[Lease], code: RetryCode) -> bool:
        org = _org_of(capability)
        # One record: the leases of two would let one record's lease match the other's row.
        [record_id] = {lease.record_id for lease in leases}
        params: Mapping[str, object] = {
            "org": org,
            "record_id": record_id,
            "untils": [lease.until for lease in leases],
            "code": code,
        }
        async with self._transaction("write") as conn:
            return (await conn.execute(_REQUEUE, params)).rowcount == 1

    async def take_notices(self, capability: InternalCapability) -> list[AdminNotice]:
        org = _org_of(capability)
        async with self._transaction("write") as conn:
            rows = await _rows(conn, _NOTICES, {"org": org}, _Notice)
        return [AdminNotice(org, row.record_id, row.code, row.retry_count) for row in rows]
