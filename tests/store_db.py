"""Helpers for the store tests: the 14-bucket seed, an app-role store and ways to disturb its connections.

The seed is written with the migration role. It is built here, not with the operator's seed-org command,
because the buckets need one knowledge revision per scope and seed-org creates no scoped rows.

Every org reuses the same team and principal ids, so a missing org condition shows up as a leak.
"""

import time
from collections.abc import AsyncGenerator, Callable, Generator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, replace
from typing import Literal

import anyio
import psycopg
from psycopg import sql

from dure_mem.adapters.mcp.call_writes import note_write_committed
from dure_mem.config import PoolSettings
from dure_mem.domain.models import CallerPrincipal, ScopeRef
from dure_mem.domain.tokens import Role, Scope
from dure_mem.infra.postgres.connection_type import Connection
from dure_mem.infra.postgres.pool import AsyncPool, close_pool, open_pool
from dure_mem.infra.postgres.uow import PgStore
from dure_mem.ports.store import WriteCommitted
from tests.db import DbUnderTest

ORGS = ("acme-org", "globex-org")
# (team, principal, role); the same rows in every org.
MEMBERS: tuple[tuple[str, str, Role], ...] = (
    ("team-a", "alice", "admin"),
    ("team-a", "bob", "member"),
    ("team-b", "carol", "reviewer"),
    ("team-b", "dave", "member"),
)
TEAMS = ("team-a", "team-b")

# Short timeouts keep the lock and checkout tests fast; test_pool.py checks the real defaults.
TEST_SETTINGS = PoolSettings(min_size=1, max_size=2, checkout_timeout_s=2.0, lock_timeout_s=0.2)
# One connection, so the next checkout is certainly the connection the previous transaction used.
ONE_CONNECTION = PoolSettings(min_size=1, max_size=1, checkout_timeout_s=2.0, lock_timeout_s=0.2)

# The caller the entry audit tests refuse, and how the log line for his refused memory_policy call starts, whatever
# lost the row.
BOB = CallerPrincipal("acme", "bob", "core", "member", "human", frozenset({"memory:read"}))
BOB_ROW_LOST = "entry audit row lost: tool=memory_policy org=acme principal=bob result=rejected_scope"


@dataclass(frozen=True)
class Seeded:
    db: DbUnderTest
    revisions: dict[ScopeRef, int]  # the revision id of each bucket


def buckets() -> list[ScopeRef]:
    """Per org: personal 4 + team 2 + org 1."""
    return [
        scope
        for org in ORGS
        for scope in (
            *(ScopeRef(org, "personal", principal) for _, principal, _ in MEMBERS),
            *(ScopeRef(org, "team", team) for team in TEAMS),
            ScopeRef(org, "org", "*"),
        )
    ]


def callers() -> list[CallerPrincipal]:
    return [
        CallerPrincipal(
            org_id=org,
            principal_id=principal,
            team_id=team,
            role=role,
            token_kind="human",
            scopes=frozenset({"memory:read"}),
        )
        for org in ORGS
        for team, principal, role in MEMBERS
    ]


def caller_id(who: CallerPrincipal) -> str:
    """A test id for a caller case."""
    return f"{who.org_id}-{who.principal_id}-{who.role}"


def caller(org: str = "acme-org", principal: str = "bob") -> CallerPrincipal:
    return next(c for c in callers() if c.org_id == org and c.principal_id == principal)


def with_role(base: CallerPrincipal, role: Role) -> CallerPrincipal:
    return replace(base, role=role)


ALL_WRITES: frozenset[Scope] = frozenset(
    {"memory:read", "memory:write:personal", "memory:write:team", "memory:write:org"}
)


def writer(principal: str = "bob", scopes: frozenset[Scope] = ALL_WRITES) -> CallerPrincipal:
    """A caller of acme-org whose token may write, to every scope type unless scopes says otherwise."""
    return replace(caller(principal=principal), scopes=scopes)


def bucket_name(bucket: ScopeRef) -> str:
    """What the seeded revision of bucket says and quotes."""
    return f"{bucket.org_id}/{bucket.scope_type}/{bucket.owner_id}"


def seed(migrator_url: str) -> dict[ScopeRef, int]:
    """Principals, the releases and pointer of each org, and one live revision per bucket.
    Returns the revision id of each bucket.

    Release ids are global. Each org's pointer ends on a release made after every org's revisions, so a pinned
    release is above the rows of both orgs and only the org condition keeps the other org's rows out."""
    with psycopg.connect(migrator_url) as conn:
        for org in ORGS:
            _ = conn.cursor().executemany(
                "INSERT INTO principals (org_id, principal_id, team_id, role) VALUES (%s, %s, %s, %s)",
                [(org, principal, team, role) for team, principal, role in MEMBERS],
            )
            _ = add_org(conn, org)
        revisions = {
            scope: add_revision(conn, scope, from_release=current_release(conn, scope.org_id)) for scope in buckets()
        }
        for org in ORGS:
            top = add_release(conn, org)
            _ = conn.execute("UPDATE release_pointers SET current_release_id = %s WHERE org_id = %s", (top, org))
        return revisions


def _int(value: object) -> int:
    assert isinstance(value, int)
    return value


def first_int(row: tuple[object, ...] | None) -> int:
    assert row is not None
    return _int(row[0])


def current_release(conn: Connection, org: str) -> int:
    return first_int(
        conn.execute("SELECT current_release_id FROM release_pointers WHERE org_id = %s", (org,)).fetchone()
    )


def add_release(conn: Connection, org: str, action: str | None = None) -> int:
    """The org's next release: action on top of its last one, by default init when it has none and otherwise a hold.
    A confirm release gets change_set_id 0 and no decision record; recall_db.confirm adds one. The pointer is not
    moved."""
    last = conn.execute(
        "SELECT release_id, release_seq FROM releases WHERE org_id = %s ORDER BY release_seq DESC LIMIT 1", (org,)
    ).fetchone()
    parent, seq = (None, 0) if last is None else (_int(last[0]), _int(last[1]) + 1)
    chosen = action if action is not None else "init" if last is None else "hold"
    row = conn.execute(
        "INSERT INTO releases (org_id, release_seq, parent_release_id, change_set_id, release_action, decided_by)"
        " VALUES (%s, %s, %s, %s, %s, 'engine') RETURNING release_id",
        (org, seq, parent, 0 if chosen == "confirm" else None, chosen),
    ).fetchone()
    return first_int(row)


def add_org(conn: Connection, org: str) -> int:
    """The org's first release and the pointer that names it, which is what a request of the org pins. Returns the
    release."""
    init = add_release(conn, org)
    _ = conn.execute("INSERT INTO release_pointers (org_id, current_release_id) VALUES (%s, %s)", (org, init))
    return init


def add_revision(
    conn: Connection,
    scope: ScopeRef,
    *,
    from_release: int,
    to_release: int | None = None,
    status: str = "active",
) -> int:
    text = bucket_name(scope)
    row = conn.execute(
        "INSERT INTO knowledge_revisions (knowledge_id, rev_no, org_id, scope_type, owner_id, claim_text,"
        " quote_text, quote_norm_hmac, status, from_release_id, to_release_id)"
        " VALUES (nextval('knowledge_id_seq'), 1, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING revision_id",
        (scope.org_id, scope.scope_type, scope.owner_id, text, text, text.encode(), status, from_release, to_release),
    ).fetchone()
    return first_int(row)


async def open_test_pool(app_url: str, settings: PoolSettings) -> AsyncPool:
    """Open the pool with settings, but wait for the first connection at least the default checkout timeout.

    On a busy machine connecting can take longer than the short checkout timeout a test sets for the checkouts
    it makes. Those checkouts still wait settings.checkout_timeout_s.
    """
    open_wait_s = max(settings.checkout_timeout_s, PoolSettings().checkout_timeout_s)
    return await open_pool(app_url, settings, open_wait_s=open_wait_s)


@asynccontextmanager
async def open_store(
    app_url: str, settings: PoolSettings = TEST_SETTINGS, write_committed: WriteCommitted = note_write_committed
) -> AsyncGenerator[tuple[PgStore, AsyncPool]]:
    """An app-role store wired as the server wires it: committed writes are reported to the MCP entry."""
    pool = await open_test_pool(app_url, settings)
    try:
        yield PgStore(pool, transaction_timeout_s=settings.transaction_timeout_s, write_committed=write_committed), pool
    finally:
        await close_pool(pool)


def default_to_repeatable_read(db: DbUnderTest) -> None:
    """Make REPEATABLE READ the default isolation of db's new sessions, as a server may be configured."""
    db.execute(
        sql.SQL("ALTER DATABASE {} SET default_transaction_isolation TO 'repeatable read'").format(
            sql.Identifier(db.name)
        )
    )


def terminate_backend(migrator_url: str, pid: int) -> None:
    """End one backend's session from another session, and wait until it has exited."""
    with psycopg.connect(migrator_url, autocommit=True) as conn:
        _ = conn.execute("SELECT pg_terminate_backend(%s, 5000)", (pid,))


def slow_commits_of(seeded: Seeded, event: Literal["INSERT", "UPDATE"], *, then_fail: bool = False) -> None:
    """Make the COMMIT of a transaction that ran event on raw_records and set a lease take half a second, through a
    deferred trigger that runs at COMMIT; with then_fail, the COMMIT then fails, so the transaction does not go
    through. A write that ends a lease (next_retry_at = now()) is left alone, so the release itself is not slowed."""
    end = "RAISE EXCEPTION 'refused at commit'" if then_fail else "RETURN NULL"
    with psycopg.connect(seeded.db.migrator_url) as conn:
        _ = conn.execute(
            "CREATE FUNCTION slow_lease_commit() RETURNS trigger LANGUAGE plpgsql SECURITY DEFINER AS"
            f" $$ BEGIN PERFORM pg_sleep(0.5); {end}; END $$"
        )
        _ = conn.execute(
            f"CREATE CONSTRAINT TRIGGER slow_lease_commit AFTER {event} ON raw_records"
            " DEFERRABLE INITIALLY DEFERRED FOR EACH ROW"
            " WHEN (NEW.next_retry_at > now() + interval '1 minute') EXECUTE FUNCTION slow_lease_commit()"
        )


def end_session_at_commit(migrator_url: str, table: sql.Identifier) -> None:
    """Make COMMIT of any transaction that inserted into table end its own session. A deferred constraint trigger
    runs at COMMIT, so the session ends while it commits."""
    with psycopg.connect(migrator_url) as conn:
        _ = conn.execute(
            "CREATE FUNCTION end_my_session() RETURNS trigger LANGUAGE plpgsql SECURITY DEFINER AS"
            " $$ BEGIN PERFORM pg_terminate_backend(pg_backend_pid()); RETURN NULL; END $$"
        )
        _ = conn.execute(
            sql.SQL(
                "CREATE CONSTRAINT TRIGGER lose_at_commit AFTER INSERT ON {}"
                " DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION end_my_session()"
            ).format(table)
        )


def terminate_app_connections(migrator_url: str, dbname: str) -> None:
    """Kill every dure_app backend on dbname and wait until they are gone."""
    with psycopg.connect(migrator_url, autocommit=True) as conn:
        query = "FROM pg_stat_activity WHERE usename = 'dure_app' AND datname = %s"
        _ = conn.execute(f"SELECT pg_terminate_backend(pid) {query}", (dbname,))
        for _ in range(100):
            row = conn.execute(f"SELECT count(*) {query}", (dbname,)).fetchone()
            if row is not None and row[0] == 0:
                return
            time.sleep(0.02)
        raise AssertionError("dure_app backends did not exit")


@contextmanager
def pointer_locked(migrator_url: str, org: str) -> Generator[None]:
    """Hold the org's release pointer row lock from another session."""
    with psycopg.connect(migrator_url) as conn:
        _ = conn.execute("SELECT 1 FROM release_pointers WHERE org_id = %s FOR UPDATE", (org,))
        yield
        conn.rollback()


def app_backends_waiting_on_a_lock(db: DbUnderTest) -> int:
    """How many dure_app sessions on db are waiting for a lock right now."""
    [(count,)] = db.query(
        "SELECT count(*) FROM pg_stat_activity WHERE usename = 'dure_app' AND datname = current_database()"
        " AND wait_event_type = 'Lock'",
    )
    assert isinstance(count, int)
    return count


async def wait_for(condition: Callable[[], bool], *, within_s: float = 5.0) -> None:
    """Poll condition until it holds; fail with TimeoutError when it does not within within_s."""
    with anyio.fail_after(within_s):
        while not condition():
            await anyio.sleep(0.02)


@contextmanager
def table_locked(db: DbUnderTest, table: str) -> Generator[Connection]:
    """Hold an ACCESS EXCLUSIVE lock on table, as the migration role, until the block ends or the yielded
    connection rolls back, so an app write to it waits."""
    with psycopg.connect(db.migrator_url) as conn:
        _ = conn.execute(sql.SQL("LOCK TABLE {} IN ACCESS EXCLUSIVE MODE").format(sql.Identifier(table)))
        yield conn
        conn.rollback()


SHORT_BOUND_S = 0.3


def short_write_bound(settings: PoolSettings, *, statements: int) -> float:
    """Stands in for session.write_bound_s where a test needs a shielded write to run out of time quickly."""
    return SHORT_BOUND_S


def slow_inserts(db: DbUnderTest, table: str, seconds: float) -> None:
    """Make every INSERT into table take seconds, through a BEFORE INSERT trigger: a healthy statement that is slow
    without waiting on any lock."""
    with psycopg.connect(db.migrator_url) as conn:
        _ = conn.execute(
            sql.SQL(
                "CREATE FUNCTION slow_insert() RETURNS trigger LANGUAGE plpgsql AS"
                " $$ BEGIN PERFORM pg_sleep({}); RETURN NEW; END $$"
            ).format(sql.Literal(seconds))
        )
        _ = conn.execute(
            sql.SQL("CREATE TRIGGER slow_insert BEFORE INSERT ON {} FOR EACH ROW EXECUTE FUNCTION slow_insert()").format(
                sql.Identifier(table)
            )
        )
