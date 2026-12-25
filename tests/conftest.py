"""Database fixtures.

Isolation: each test gets its own database, cloned from a template that already has
sql/ applied. The grants in 001 name SCHEMA public, so a per-test schema would give dure_app no privileges;
a per-test database keeps 001 unchanged. Tests get their databases from the fresh_db and empty_db fixtures,
so switching to another method changes this file alone.

DURE_TEST_DB_URL points at any database on the test server, connected as the migration role (a superuser
in compose.yaml and CI). Without it the database tests are skipped, except in CI where they fail.

The server has to be on this machine: the URL names every host by a loopback address, `localhost` or a socket
directory, and a connection made with it reached a loopback address or a socket. Otherwise the database tests
fail, because building the template sets the password of dure_app, a cluster-wide role, to APP_PASSWORD.
DURE_TEST_DB_ALLOW_REMOTE=1 turns the check off for a throwaway server reached by another address. A tunnel or a
forwarded port on a loopback address passes the check.
"""

import fcntl
import os
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from functools import partial

import psycopg
import pytest
from psycopg import sql

from dure_mem.infra.postgres.migrate import apply_migrations
from dure_mem.infra.postgres.uow import PgStore
from tests.async_barrier import Barrier
from tests.auth_world import World
from tests.db import SQL_DIR, DbUnderTest, temporary_database, with_db
from tests.db_url import admin_url_from, connected_peer
from tests.recall_db import RecallSeed, open_seed
from tests.store_db import Seeded, open_store, seed

APP_PASSWORD = "dure-app-test-password"


@pytest.fixture(scope="session")
def admin_url() -> str:
    """DURE_TEST_DB_URL, checked once per session to be on this machine. Unset or empty skips the database
    tests, or fails them in CI; a server that is not local fails them, unless DURE_TEST_DB_ALLOW_REMOTE=1."""
    return admin_url_from(os.environ, connected_peer)


def _db_under_test(admin_url: str, name: str) -> DbUnderTest:
    return DbUnderTest(
        name=name,
        migrator_url=with_db(admin_url, name),
        app_url=with_db(admin_url, name, user="dure_app", password=APP_PASSWORD),
    )


@pytest.fixture(scope="session")
def template_db(admin_url: str, tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> Iterator[str]:
    """One migrated template per xdist worker. dure_app is a cluster-wide role, so creating it and setting
    its password are serialised across workers with a file lock. Building the template sets dure_app's
    password to APP_PASSWORD on the whole server, so a development database on the same server loses the
    password it had. admin_url has checked that the server is local, or that the opt-in is set."""
    lock_path = tmp_path_factory.getbasetemp().parent / "dure_template.lock"
    with temporary_database(admin_url, f"dure_tpl_{worker_id}_{uuid.uuid4().hex[:8]}") as name:
        # Closing the file releases the lock.
        with lock_path.open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with psycopg.connect(with_db(admin_url, name)) as conn:
                apply_migrations(conn, SQL_DIR)
                _ = conn.execute(sql.SQL("ALTER ROLE dure_app PASSWORD {}").format(sql.Literal(APP_PASSWORD)))
        yield name


@pytest.fixture
def fresh_db(admin_url: str, template_db: str) -> Iterator[DbUnderTest]:
    """A migrated database for this test only, dropped afterwards."""
    with temporary_database(admin_url, f"dure_t_{uuid.uuid4().hex[:12]}", template=template_db) as name:
        yield _db_under_test(admin_url, name)


@pytest.fixture
def empty_db(admin_url: str, template_db: str) -> Iterator[DbUnderTest]:
    """An empty database (no migrations) for this test only. It waits for template_db so that dure_app
    already exists: a test applying 001 here must not race another worker creating the role."""
    with temporary_database(admin_url, f"dure_e_{uuid.uuid4().hex[:12]}") as name:
        yield _db_under_test(admin_url, name)


@pytest.fixture
def seeded(fresh_db: DbUnderTest) -> Seeded:
    """fresh_db with the 14-bucket seed of tests/store_db.py."""
    return Seeded(db=fresh_db, revisions=seed(fresh_db.migrator_url))


@pytest.fixture(scope="session")
def anyio_backend() -> str:
    """The backend for @pytest.mark.anyio tests: psycopg's async connection runs on asyncio only."""
    return "asyncio"


@pytest.fixture
async def store(seeded: Seeded) -> AsyncIterator[PgStore]:
    """An app-role store on the seeded database, with the short test timeouts."""
    async with open_store(seeded.db.app_url) as (pg_store, _):
        yield pg_store


@pytest.fixture
async def recall_seed(seeded: Seeded) -> AsyncIterator[RecallSeed]:
    """Indexed recall passages on the seeded database, written as confirm writes them."""
    async with open_seed(seeded.db) as seed_on_db:
        yield seed_on_db


@pytest.fixture
def barrier() -> Callable[[int], Barrier]:
    """Barriers for async races: barrier(n) lines up n tasks so the race happens on every run, not by chance."""
    return partial(Barrier, timeout_s=BARRIER_TIMEOUT_S)


# Long enough for a slow machine, short enough that a race missing a party fails the test instead of hanging it.
BARRIER_TIMEOUT_S = 10.0


@pytest.fixture
def world() -> World:
    return World()
