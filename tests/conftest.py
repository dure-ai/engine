"""Database fixtures.

Isolation: each test gets its own database, cloned from a template that already has
sql/ applied. The grants in 001 name SCHEMA public, so a per-test schema would give dure_app no privileges;
a per-test database keeps 001 unchanged. Tests get their databases from the fresh_db and empty_db fixtures,
so switching to another method changes this file alone.

DURE_TEST_DB_URL points at any database on the test server, connected as the migration role (a superuser
in compose.yaml and CI). Without it the database tests are skipped, except in CI where they fail.

The server has to be on this machine, because building the template sets the password of dure_app, a
cluster-wide role, to APP_PASSWORD. The URL names every host by a loopback address, `localhost` or a socket
directory and names no service. Each connection that creates or drops a database or builds the template is
checked to have reached a loopback address or a socket before anything runs on it. Otherwise the database tests
fail. A connection made with a DbUnderTest URL is not checked, whether a test opens it or a fixture built on
fresh_db does (seeded, store, recall_seed): it names a database that exists only where a checked connection
created it.

DURE_TEST_DB_ALLOW_REMOTE=1 turns the checks off for a throwaway server reached by another address; that server
then gets APP_PASSWORD, which anyone can read here, as its dure_app password. A tunnel or a forwarded port on a
loopback address passes the checks, with the same result.
"""

import fcntl
import os
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from functools import partial

import pytest

from dure_mem.infra.postgres.uow import PgStore
from tests.admin_server import AdminServer
from tests.async_barrier import Barrier
from tests.auth_world import World
from tests.db import DbUnderTest, build_template, temporary_database, with_db
from tests.recall_db import RecallSeed, open_seed
from tests.store_db import Seeded, open_store, seed

APP_PASSWORD = "dure-app-test-password"


@pytest.fixture(scope="session")
def admin_server() -> AdminServer:
    """The server DURE_TEST_DB_URL names. Unset or empty skips the database tests, or fails them in CI; a URL
    that is not local fails them, unless DURE_TEST_DB_ALLOW_REMOTE=1."""
    return AdminServer.from_environ(os.environ)


def _db_under_test(server: AdminServer, name: str) -> DbUnderTest:
    return DbUnderTest(
        name=name,
        migrator_url=with_db(server.url, name),
        app_url=with_db(server.url, name, user="dure_app", password=APP_PASSWORD),
    )


@pytest.fixture(scope="session")
def template_db(admin_server: AdminServer, tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> Iterator[str]:
    """One migrated template per xdist worker. dure_app is a cluster-wide role, so creating it and setting
    its password are serialised across workers with a file lock. Building the template sets dure_app's
    password to APP_PASSWORD on the whole server, so a development database on the same server loses the
    password it had. The connection that does it is one admin_server has checked, unless the opt-in is set."""
    lock_path = tmp_path_factory.getbasetemp().parent / "dure_template.lock"
    with temporary_database(admin_server, f"dure_tpl_{worker_id}_{uuid.uuid4().hex[:8]}") as name:
        # Closing the file releases the lock.
        with lock_path.open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            build_template(admin_server, name, APP_PASSWORD)
        yield name


@pytest.fixture
def fresh_db(admin_server: AdminServer, template_db: str) -> Iterator[DbUnderTest]:
    """A migrated database for this test only, dropped afterwards."""
    with temporary_database(admin_server, f"dure_t_{uuid.uuid4().hex[:12]}", template=template_db) as name:
        yield _db_under_test(admin_server, name)


@pytest.fixture
def empty_db(admin_server: AdminServer, template_db: str) -> Iterator[DbUnderTest]:
    """An empty database (no migrations) for this test only. It waits for template_db so that dure_app
    already exists: a test applying 001 here must not race another worker creating the role."""
    with temporary_database(admin_server, f"dure_e_{uuid.uuid4().hex[:12]}") as name:
        yield _db_under_test(admin_server, name)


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
