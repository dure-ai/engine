"""A driver error's own text can quote the row it refused, recorded text and its HMAC included. It never reaches the
server log or the chain of the store error it becomes; the codes and schema names that say what failed do."""

import contextlib
import logging
import traceback
from pathlib import Path

import psycopg
import pytest

from dure_mem.adapters.mcp.entry import DureMCPServer
from dure_mem.adapters.mcp.record_tool import add_record_tool
from dure_mem.adapters.mcp.server import create_app
from dure_mem.app.ingest_service import IngestService
from dure_mem.domain.tokens import Scope
from dure_mem.errors import CommitRefusedError, DriverDiag, LockTimeoutError, StoreError
from dure_mem.infra.hash_embedder import HashEmbedder
from dure_mem.infra.postgres.connection_type import AsyncConnection
from dure_mem.infra.postgres.embedding_check import verify_embedding_model
from dure_mem.infra.postgres.pool import AsyncPool
from dure_mem.infra.postgres.session import begin, pooled
from dure_mem.infra.postgres.uow import PgStore
from dure_mem.infra.upstage.fake import FakeLlm
from tests.auth_world import MemoryAudit, World
from tests.db import DbUnderTest
from tests.mcp_http_client import call_tool, serving
from tests.record_world import KEY, Proposing
from tests.redaction import linked, written
from tests.store_db import Seeded, add_org, caller, open_store, pointer_locked
from tests.untyped import JsonObject

pytestmark = pytest.mark.anyio

WRITER: frozenset[Scope] = frozenset({"memory:write:team"})
MARKER = "marker-7f3a"
MARKED_TEXT = f"Deploys stop on Thursdays, {MARKER}."


@pytest.fixture
def refusing_db(fresh_db: DbUnderTest) -> DbUnderTest:
    """A database that holds the world's org and whose record_blobs refuses a text with MARKER in it."""
    with psycopg.connect(fresh_db.migrator_url) as conn:
        _ = add_org(conn, "org-1")
    fresh_db.execute("ALTER TABLE record_blobs ADD CONSTRAINT no_marker CHECK (position('marker-7f3a' IN raw_text) = 0)")
    return fresh_db


async def refused_record(db: DbUnderTest, world: World) -> JsonObject:
    """memory_record of MARKED_TEXT through create_app, on the Postgres store."""
    audit = MemoryAudit()
    mcp = DureMCPServer(audit)
    async with open_store(db.app_url) as (store, _):
        add_record_tool(mcp, IngestService(store, FakeLlm(), HashEmbedder(), audit, KEY), Proposing())
        async with serving(create_app(world.verifier, mcp)) as client:
            return await call_tool("memory_record", client, world.issue(scopes=WRITER), {"text": MARKED_TEXT})


def test_the_drivers_own_text_quotes_the_refused_row(refusing_db: DbUnderTest) -> None:
    """The case the other tests rest on: without it, a log with no marker in it would prove nothing."""
    with pytest.raises(psycopg.errors.CheckViolation) as caught:
        refusing_db.execute(
            "WITH r AS (INSERT INTO raw_records (org_id, scope_type, owner_id, source_kind, content_hmac, hmac_key_id)"
            " VALUES ('org-1', 'team', 'team-a', 'mcp_record', 'h', 'k') RETURNING record_id)"
            " INSERT INTO record_blobs SELECT record_id, 'org-1', 'team', 'team-a', %s FROM r",
            MARKED_TEXT,
        )

    assert MARKER in str(caught.value)


async def test_a_refused_row_does_not_reach_the_server_log(
    refusing_db: DbUnderTest, world: World, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)

    _ = await refused_record(refusing_db, world)

    assert [line for line in written(caplog.records) if MARKER in line] == []


async def test_a_refused_row_does_not_reach_the_caller(refusing_db: DbUnderTest, world: World) -> None:
    result = await refused_record(refusing_db, world)

    assert result["content"] == [{"type": "text", "text": "Error executing tool memory_record"}]


async def test_the_log_names_the_error_and_the_constraint_that_refused_the_row(
    refusing_db: DbUnderTest, world: World, caplog: pytest.LogCaptureFixture
) -> None:
    _ = await refused_record(refusing_db, world)

    [logged] = [line for line in written(caplog.records) if "Traceback" in line]
    assert (
        "StoreError: the database refused the request"
        " (CheckViolation, sqlstate 23514, constraint no_marker, table record_blobs)\n"
    ) in logged


@pytest.mark.parametrize("frame", ["record_tool.py", "ingest_service.py", "repos.py", "session.py"])
async def test_the_log_keeps_the_engines_own_frames(
    refusing_db: DbUnderTest, world: World, caplog: pytest.LogCaptureFixture, frame: str
) -> None:
    _ = await refused_record(refusing_db, world)

    [logged] = [line for line in written(caplog.records) if "Traceback" in line]
    assert f'{frame}", line ' in logged


# Every place a driver error becomes a store error.


async def test_a_checkout_failure_has_no_driver_error_in_its_chain(pool: AsyncPool) -> None:
    await pool.close()

    with pytest.raises(StoreError) as caught:
        async with pooled(pool, "read"):
            pass

    assert (caught.value.driver, list(linked(caught.value))) == (DriverDiag("PoolClosed"), [])


async def test_a_failure_in_a_pooled_block_has_no_driver_error_in_its_chain(pool: AsyncPool) -> None:
    with pytest.raises(StoreError) as caught:
        async with pooled(pool, "read") as conn:
            _ = await conn.execute("SELECT 1 / 0")

    assert (caught.value.driver, list(linked(caught.value))) == (DriverDiag("DivisionByZero", "22012"), [])


async def test_a_failure_to_start_a_transaction_has_no_driver_error_in_its_chain(pool: AsyncPool) -> None:
    async with pooled(pool, "read") as conn:
        with contextlib.suppress(psycopg.errors.DivisionByZero):
            _ = await conn.execute("SELECT 1 / 0")

        with pytest.raises(StoreError) as caught:
            await begin(conn, "read")

    assert (caught.value.driver, list(linked(caught.value))) == (DriverDiag("InFailedSqlTransaction", "25P02"), [])


async def caught_in_a_write(store: PgStore, seeded: Seeded) -> tuple[LockTimeoutError, CommitRefusedError]:
    """The failure of a repository call caught inside the transaction, where pooled has not seen it, and the error of
    the commit it then refuses."""
    caught: list[LockTimeoutError] = []
    with pointer_locked(seeded.db.migrator_url, "acme-org"), pytest.raises(CommitRefusedError) as refused:
        async with store.write_tx(caller()) as uow:
            with pytest.raises(LockTimeoutError) as timed_out:
                await uow.commit_release_lock()
            caught.append(timed_out.value)
    [failure] = caught
    return failure, refused.value


async def test_a_failure_in_a_repository_call_has_no_driver_error_in_its_chain(
    store: PgStore, seeded: Seeded
) -> None:
    failure, _ = await caught_in_a_write(store, seeded)

    assert (failure.driver, list(linked(failure))) == (DriverDiag("LockNotAvailable", "55P03"), [])


async def test_a_refused_commit_has_only_the_caught_store_error_in_its_chain(store: PgStore, seeded: Seeded) -> None:
    failure, refused = await caught_in_a_write(store, seeded)

    assert list(linked(refused)) == [failure]


async def failed_commit(store: PgStore, monkeypatch: pytest.MonkeyPatch) -> StoreError:
    """The error of a write whose COMMIT the database refuses, with MARKER in the driver's own text."""

    async def deferred_check_fails(self: AsyncConnection) -> None:
        raise psycopg.errors.CheckViolation(f"Failing row contains ({MARKER})")

    with pytest.raises(StoreError) as caught:
        async with store.write_tx(caller()):
            monkeypatch.setattr(psycopg.AsyncConnection, "commit", deferred_check_fails)
    return caught.value


async def test_a_failure_at_commit_has_no_driver_error_in_its_chain(
    store: PgStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    error = await failed_commit(store, monkeypatch)

    assert (error.driver, list(linked(error))) == (DriverDiag("CheckViolation", "23514"), [])


async def test_a_failure_at_commit_does_not_copy_the_drivers_text(
    store: PgStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    error = await failed_commit(store, monkeypatch)

    assert MARKER not in str(error)


async def test_the_traceback_of_a_failure_at_commit_names_the_commit(
    store: PgStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A write lost at COMMIT may have committed, so the log must show that it was the COMMIT that failed."""
    error = await failed_commit(store, monkeypatch)

    frames = [(Path(frame.filename).name, frame.name) for frame in traceback.extract_tb(error.__traceback__)]
    assert ("session.py", "commit") in frames


def test_a_failure_of_the_model_check_has_no_driver_error_in_its_chain(seeded: Seeded) -> None:
    with psycopg.connect(seeded.db.app_url) as conn:
        with contextlib.suppress(psycopg.errors.DivisionByZero):
            _ = conn.execute("SELECT 1 / 0")

        with pytest.raises(StoreError) as caught:
            verify_embedding_model(conn, "any-model")

    assert (caught.value.driver, list(linked(caught.value))) == (DriverDiag("InFailedSqlTransaction", "25P02"), [])


async def test_a_store_error_names_the_table_and_column_the_server_names(pool: AsyncPool) -> None:
    with pytest.raises(StoreError) as caught:
        async with pooled(pool, "write") as conn:
            _ = await conn.execute("INSERT INTO decision_audit_log (org_id) VALUES (NULL)")

    assert caught.value.driver == DriverDiag(
        "NotNullViolation", "23502", constraint=None, table="decision_audit_log", column="org_id"
    )
    assert str(caught.value) == (
        "the database refused the request (NotNullViolation, sqlstate 23502, table decision_audit_log, column org_id)"
    )
