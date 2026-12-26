"""The Postgres ledger sink: one llm_usage_ledger row per call, written with the app role on the async pool, and
finished although the request is cancelled meanwhile."""

import json
import logging
import math
from collections.abc import AsyncGenerator, AsyncIterator, Generator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import fields, is_dataclass, replace
from datetime import UTC, datetime
from decimal import Decimal
from typing import get_args

import anyio
import psycopg
import pytest
from psycopg import sql
from psycopg.rows import dict_row

from dure_mem.config import LlmSettings, PoolSettings, UpstageEndpoint
from dure_mem.domain.models import ScopeRef
from dure_mem.domain.text_norm import hmac_sha256
from dure_mem.errors import LockTimeoutError, StoreError, StoreUnavailableError
from dure_mem.infra.postgres import session, usage_ledger
from dure_mem.infra.postgres.connection_type import Connection
from dure_mem.infra.postgres.pool import AsyncPool, close_pool
from dure_mem.infra.postgres.usage_ledger import COLUMNS, ledger_params, pg_ledger_sink
from dure_mem.infra.upstage.llm_client import SolarLlm
from dure_mem.infra.upstage.paid_call import PaidCalls
from dure_mem.infra.upstage.transport import HttpResponse
from dure_mem.ports.ledger import ChatPurpose, LedgerPurpose, LedgerRow, LedgerSink, TokenUsage
from dure_mem.ports.llm import ExistingKnowledgeBrief, ExtractedClaimDraft
from tests.db import DbUnderTest
from tests.migration_sql import sql_check_values
from tests.solar_doubles import Hang, Script, cancel_when_blocked
from tests.store_db import (
    ONE_CONNECTION,
    TEST_SETTINGS,
    app_backends_waiting_on_a_lock,
    end_session_at_commit,
    open_test_pool,
    short_write_bound,
    slow_inserts,
    table_locked,
    wait_for,
)

pytestmark = pytest.mark.anyio

HMAC = bytes.fromhex("8f3a" * 16)
# Postgres cuts a long value short in an error's detail, so only the start of the HMAC is sure to appear there.
HMAC_START = "8f3a8f3a8f3a8f3a"
ROW = LedgerRow(
    scope=ScopeRef("acme-org", "team", "team-a"),
    record_id=None,
    model="solar-mini-4-5-261203",
    purpose="judge",
    usage=TokenUsage(input_tokens=1000, output_tokens=200, cached_tokens=30),
    estimated_usd=0.000123,
    price_table_id="solar-mini-4-5/list",
    prompt_hmac=HMAC,
)
# Every column the sink writes; call_id and created_at are Postgres's. Written here on its own.
STORED = (
    "org_id, scope_type, owner_id, record_id, model, purpose, input_tokens, output_tokens, cached_tokens,"
    " estimated_usd, usd_is_estimate, price_table_id, prompt_hmac"
)
# A write that waits on a lock until the test releases it. A test that polls for that wait gives up within
# SEEN_WAITING_WITHIN_S, half of the lock_timeout, so the wait cannot be over before a poll has seen it.
PATIENT = replace(TEST_SETTINGS, lock_timeout_s=10.0)
SEEN_WAITING_WITHIN_S = 5.0


@pytest.fixture
async def pool(fresh_db: DbUnderTest) -> AsyncIterator[AsyncPool]:
    """An app-role pool: the sink writes as the runtime role, not as the table owner."""
    opened = await open_test_pool(fresh_db.app_url, TEST_SETTINGS)
    try:
        yield opened
    finally:
        await close_pool(opened)


def stored(db: DbUnderTest) -> list[dict[str, object]]:
    with psycopg.connect(db.migrator_url) as conn, conn.cursor(row_factory=dict_row) as cur:
        return cur.execute(f"SELECT call_id, created_at, {STORED} FROM llm_usage_ledger ORDER BY call_id").fetchall()  # noqa: S608 - column names from the STORED constant


def raw_record(db: DbUnderTest) -> int:
    [(record_id,)] = db.query(
        "INSERT INTO raw_records (org_id, scope_type, owner_id, source_kind, content_hmac, hmac_key_id)"
        " VALUES ('acme-org', 'team', 'team-a', 'mcp_record', '\\x00', 'k1') RETURNING record_id"
    )
    assert isinstance(record_id, int)
    return record_id


def delete_record(db: DbUnderTest, record_id: int) -> None:
    db.execute("DELETE FROM raw_records WHERE record_id = %s", record_id)


async def test_a_row_is_stored_as_given(pool: AsyncPool, fresh_db: DbUnderTest) -> None:
    await pg_ledger_sink(pool, TEST_SETTINGS)(ROW)

    (row,) = stored(fresh_db)
    assert {k: v for k, v in row.items() if k not in {"call_id", "created_at"}} == {
        "org_id": "acme-org",
        "scope_type": "team",
        "owner_id": "team-a",
        "record_id": None,
        "model": "solar-mini-4-5-261203",
        "purpose": "judge",
        "input_tokens": 1000,
        "output_tokens": 200,
        "cached_tokens": 30,
        "estimated_usd": Decimal("0.000123"),
        "usd_is_estimate": False,
        "price_table_id": "solar-mini-4-5/list",
        "prompt_hmac": HMAC,
    }


def test_the_sink_fills_every_ledger_column_that_postgres_does_not(fresh_db: DbUnderTest) -> None:
    rows = fresh_db.query("SELECT column_name FROM information_schema.columns WHERE table_name = 'llm_usage_ledger'")
    assert {name for (name,) in rows} - {"call_id", "created_at"} == set(COLUMNS)
    assert set(COLUMNS) == set(STORED.split(", "))


def _leaves(value: object) -> list[object]:
    """The plain values in value, through every nested dataclass."""
    if not is_dataclass(value) or isinstance(value, type):
        return [value]
    return [leaf for field in fields(value) for leaf in _leaves(getattr(value, field.name))]


def test_every_value_of_a_row_reaches_the_insert() -> None:
    """A field added to LedgerRow, ScopeRef or TokenUsage and not mapped to a column fails here. Every value of the
    row is distinct, so each must appear once."""
    row = replace(ROW, record_id=7, usage=TokenUsage(1000, 200, 30, is_estimate=True))
    params = ledger_params(row)
    assert list(params) == list(COLUMNS)
    assert sorted(map(repr, params.values())) == sorted(map(repr, _leaves(row)))


async def test_postgres_fills_the_call_id_and_the_time(pool: AsyncPool, fresh_db: DbUnderTest) -> None:
    await pg_ledger_sink(pool, TEST_SETTINGS)(ROW)

    (row,) = stored(fresh_db)
    assert isinstance(row["call_id"], int)
    assert isinstance(row["created_at"], datetime)


def test_the_chat_purposes_are_extract_and_judge() -> None:
    assert get_args(ChatPurpose) == ("extract", "judge")


def test_the_ledger_purposes_are_the_chat_purposes_and_embed() -> None:
    assert get_args(LedgerPurpose) == ("extract", "judge", "embed")


def test_the_ledger_purposes_match_the_purpose_check() -> None:
    assert set(get_args(LedgerPurpose)) == sql_check_values("llm_usage_ledger", "purpose")


@pytest.mark.parametrize("purpose", get_args(LedgerPurpose))
async def test_each_purpose_is_stored(pool: AsyncPool, fresh_db: DbUnderTest, purpose: LedgerPurpose) -> None:
    await pg_ledger_sink(pool, TEST_SETTINGS)(replace(ROW, purpose=purpose))

    (row,) = stored(fresh_db)
    assert row["purpose"] == purpose


async def test_an_estimate_is_marked_as_one(pool: AsyncPool, fresh_db: DbUnderTest) -> None:
    await pg_ledger_sink(pool, TEST_SETTINGS)(replace(ROW, usage=replace(ROW.usage, is_estimate=True)))

    (row,) = stored(fresh_db)
    assert row["usd_is_estimate"] is True


async def test_the_record_id_of_an_existing_record_is_kept(pool: AsyncPool, fresh_db: DbUnderTest) -> None:
    record_id = raw_record(fresh_db)

    await pg_ledger_sink(pool, TEST_SETTINGS)(replace(ROW, record_id=record_id))

    (row,) = stored(fresh_db)
    assert row["record_id"] == record_id


async def test_each_call_is_its_own_row(pool: AsyncPool, fresh_db: DbUnderTest) -> None:
    sink = pg_ledger_sink(pool, TEST_SETTINGS)

    await sink(ROW)
    await sink(ROW)

    assert len(stored(fresh_db)) == 2


@pytest.mark.parametrize("usd", [math.nan, math.inf, -math.inf], ids=["nan", "inf", "-inf"])
async def test_a_cost_that_is_not_finite_is_refused_and_not_written(
    pool: AsyncPool, fresh_db: DbUnderTest, usd: float
) -> None:
    with pytest.raises(ValueError, match="estimated_usd must be finite"):
        await pg_ledger_sink(pool, TEST_SETTINGS)(replace(ROW, estimated_usd=usd))

    assert stored(fresh_db) == []


async def test_a_row_whose_record_is_gone_is_kept_without_it(
    pool: AsyncPool, fresh_db: DbUnderTest, caplog: pytest.LogCaptureFixture
) -> None:
    """The record was deleted while the paid call ran: the cost row outlives it, as ON DELETE SET NULL means, and a
    warning says which call lost its record."""
    caplog.set_level(logging.WARNING, logger="dure_mem.infra.postgres.usage_ledger")
    record_id = raw_record(fresh_db)
    delete_record(fresh_db, record_id)

    await pg_ledger_sink(pool, TEST_SETTINGS)(replace(ROW, record_id=record_id))

    (row,) = stored(fresh_db)
    assert row["record_id"] is None
    assert row["input_tokens"] == 1000
    [record] = caplog.records
    assert record.getMessage() == (
        f"ledger row written without its record: record_id={record_id} model='solar-mini-4-5-261203' purpose=judge"
        " (ForeignKeyViolation, sqlstate 23503)"
    )
    assert HMAC_START not in record.getMessage()


async def test_a_model_id_with_a_newline_stays_on_one_log_line(
    pool: AsyncPool, fresh_db: DbUnderTest, caplog: pytest.LogCaptureFixture
) -> None:
    """The model id is the provider's string; written as it is, a newline in it would start a forged log line."""
    caplog.set_level(logging.WARNING, logger="dure_mem.infra.postgres.usage_ledger")
    record_id = raw_record(fresh_db)
    delete_record(fresh_db, record_id)

    await pg_ledger_sink(pool, TEST_SETTINGS)(replace(ROW, record_id=record_id, model="solar\nERROR forged line"))

    [record] = caplog.records
    assert "\n" not in record.getMessage()
    assert "model='solar\\nERROR forged line'" in record.getMessage()


async def test_a_row_with_no_record_that_waits_out_lock_timeout_is_not_inserted_again(
    pool: AsyncPool, fresh_db: DbUnderTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only a row that names a record has something to drop: one with none fails as the lock timeout it is."""
    inserts: list[str] = []
    execute = psycopg.AsyncConnection.execute

    async def counting(self: psycopg.AsyncConnection[object], query: object, *args: object, **kwargs: object) -> object:
        if "INSERT INTO" in str(query):
            inserts.append(str(query))
        return await execute(self, query, *args, **kwargs)  # pyright: ignore[reportCallIssue, reportArgumentType, reportUnknownVariableType]

    monkeypatch.setattr(psycopg.AsyncConnection, "execute", counting)
    with table_locked(fresh_db, "llm_usage_ledger"), pytest.raises(LockTimeoutError):
        await pg_ledger_sink(pool, TEST_SETTINGS)(ROW)

    assert len(inserts) == 1


@contextmanager
def record_being_deleted(db: DbUnderTest, record_id: int) -> Generator[Connection]:
    """Delete the record in a transaction of the migration role and leave it open, so the record's row lock is held
    until the yielded connection commits or rolls back; a delete still open when the block ends is rolled back."""
    with psycopg.connect(db.migrator_url) as deleter:
        _ = deleter.execute("DELETE FROM raw_records WHERE record_id = %s", (record_id,))
        yield deleter
        deleter.rollback()


@asynccontextmanager
async def written_while_waiting_on_a_lock(db: DbUnderTest, row: LedgerRow) -> AsyncGenerator[None]:
    """Start writing row through a PATIENT pool and run the block once the write waits on a lock; leaving the block
    waits for the write to return."""
    patient = await open_test_pool(db.app_url, PATIENT)

    async def write() -> None:
        await pg_ledger_sink(patient, PATIENT)(row)

    try:
        async with anyio.create_task_group() as tg:
            tg.start_soon(write)
            await wait_for(lambda: app_backends_waiting_on_a_lock(db) == 1, within_s=SEEN_WAITING_WITHIN_S)
            yield
    finally:
        await close_pool(patient)


async def write_outlasted_by_the_delete_of_its_record(db: DbUnderTest, sink: LedgerSink, record_id: int) -> None:
    """Write a row of the record while a delete of the record is open, and commit the delete once the write returned.

    Nothing is polled: the delete holds the record's lock for the whole write, so the write returns only after its
    lock wait has timed out."""
    with record_being_deleted(db, record_id) as deleter:
        await sink(replace(ROW, record_id=record_id))
        deleter.commit()


def lost_record_warning(caplog: pytest.LogCaptureFixture) -> str:
    [record] = caplog.records
    return record.getMessage()


async def test_a_row_whose_record_delete_commits_while_it_waits_is_kept_without_it(
    fresh_db: DbUnderTest, caplog: pytest.LogCaptureFixture
) -> None:
    """The insert waits on the delete, the delete commits within lock_timeout, and the record's foreign key refuses
    the insert (23503); the row is then written alone."""
    caplog.set_level(logging.WARNING, logger="dure_mem.infra.postgres.usage_ledger")
    record_id = raw_record(fresh_db)

    with record_being_deleted(fresh_db, record_id) as deleter:
        async with written_while_waiting_on_a_lock(fresh_db, replace(ROW, record_id=record_id)):
            deleter.commit()

    (row,) = stored(fresh_db)
    assert row["record_id"] is None
    assert lost_record_warning(caplog).endswith("(ForeignKeyViolation, sqlstate 23503)")


async def test_a_row_whose_record_delete_outlasts_lock_timeout_is_kept_without_it(
    pool: AsyncPool, fresh_db: DbUnderTest, caplog: pytest.LogCaptureFixture
) -> None:
    """The delete is still open when the insert's lock wait times out (55P03); the row is then written alone."""
    caplog.set_level(logging.WARNING, logger="dure_mem.infra.postgres.usage_ledger")
    record_id = raw_record(fresh_db)

    await write_outlasted_by_the_delete_of_its_record(fresh_db, pg_ledger_sink(pool, TEST_SETTINGS), record_id)

    (row,) = stored(fresh_db)
    assert row["record_id"] is None
    assert lost_record_warning(caplog).endswith("(LockNotAvailable, sqlstate 55P03)")


async def test_a_row_waits_for_a_delete_of_its_record_that_rolls_back(fresh_db: DbUnderTest) -> None:
    """The record stays, so the row keeps it."""
    record_id = raw_record(fresh_db)

    with record_being_deleted(fresh_db, record_id) as deleter:
        async with written_while_waiting_on_a_lock(fresh_db, replace(ROW, record_id=record_id)):
            deleter.rollback()

    (row,) = stored(fresh_db)
    assert row["record_id"] == record_id


async def test_a_refused_row_does_not_reach_the_error_text(pool: AsyncPool, fresh_db: DbUnderTest) -> None:
    refused = replace(ROW, estimated_usd=-1.0)  # the CHECK that a cost is not negative refuses it
    # The driver's own message for this insert repeats the failing row, the start of the HMAC included, so the case
    # is exercised.
    placeholders = ", ".join(f"%({name})s" for name in COLUMNS)
    with psycopg.connect(fresh_db.app_url) as conn, pytest.raises(psycopg.errors.CheckViolation) as driver:
        _ = conn.execute(f"INSERT INTO llm_usage_ledger ({STORED}) VALUES ({placeholders})", ledger_params(refused))  # noqa: S608 - column names from the STORED and COLUMNS constants
    assert HMAC_START in str(driver.value)

    with pytest.raises(StoreError) as caught:
        await pg_ledger_sink(pool, TEST_SETTINGS)(refused)

    assert caught.value.sqlstate == "23514"  # check_violation
    assert HMAC_START not in str(caught.value)


async def test_a_refused_row_keeps_the_driver_error_out_of_the_chain(pool: AsyncPool) -> None:
    with pytest.raises(StoreError) as caught:
        await pg_ledger_sink(pool, TEST_SETTINGS)(replace(ROW, estimated_usd=-1.0))

    # A handler that walks the chain, such as an error reporter, finds no driver error and so no row.
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None


async def test_a_connection_lost_during_the_commit_is_not_retryable(pool: AsyncPool, fresh_db: DbUnderTest) -> None:
    """The commit may have run before the loss, so the caller must not write the row again."""
    end_session_at_commit(fresh_db.migrator_url, sql.Identifier("llm_usage_ledger"))

    with pytest.raises(StoreUnavailableError) as caught:
        await pg_ledger_sink(pool, TEST_SETTINGS)(ROW)

    assert caught.value.retryable is False


async def test_no_free_connection_in_time_is_retryable(fresh_db: DbUnderTest) -> None:
    """Nothing was sent, so the caller may write the row again."""
    settings = replace(ONE_CONNECTION, checkout_timeout_s=0.3)
    one = await open_test_pool(fresh_db.app_url, settings)
    held = await one.getconn()
    try:
        with pytest.raises(StoreUnavailableError) as caught:
            await pg_ledger_sink(one, settings)(ROW)
    finally:
        await one.putconn(held)
        await close_pool(one)

    assert caught.value.retryable is True
    assert stored(fresh_db) == []


async def test_a_refused_row_leaves_the_connection_ready_for_the_next_row(fresh_db: DbUnderTest) -> None:
    """With one connection, the next write certainly reuses the one the refused write rolled back."""
    one = await open_test_pool(fresh_db.app_url, ONE_CONNECTION)
    try:
        sink = pg_ledger_sink(one, ONE_CONNECTION)
        with pytest.raises(StoreError):
            await sink(replace(ROW, estimated_usd=-1.0))

        await sink(ROW)
    finally:
        await close_pool(one)

    (row,) = stored(fresh_db)
    assert row["input_tokens"] == 1000


async def test_a_closed_pool_gives_a_store_error_that_is_not_retryable(fresh_db: DbUnderTest) -> None:
    closed = await open_test_pool(fresh_db.app_url, TEST_SETTINGS)
    await close_pool(closed)

    with pytest.raises(StoreUnavailableError) as caught:
        await pg_ledger_sink(closed, TEST_SETTINGS)(ROW)

    assert caught.value.retryable is False


# Equal checkout and lock timeouts, as in the defaults (5 s each), scaled down: the write's bound must outlast both.
EQUAL_TIMEOUTS = PoolSettings(min_size=1, max_size=1, checkout_timeout_s=0.5, lock_timeout_s=0.5)


async def test_with_equal_timeouts_a_row_whose_record_delete_outlasts_lock_timeout_is_kept_without_it(
    fresh_db: DbUnderTest, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger="dure_mem.infra.postgres.usage_ledger")
    record_id = raw_record(fresh_db)
    pool = await open_test_pool(fresh_db.app_url, EQUAL_TIMEOUTS)
    try:
        await write_outlasted_by_the_delete_of_its_record(fresh_db, pg_ledger_sink(pool, EQUAL_TIMEOUTS), record_id)
    finally:
        await close_pool(pool)

    (row,) = stored(fresh_db)
    assert row["record_id"] is None
    assert lost_record_warning(caplog).endswith("(LockNotAvailable, sqlstate 55P03)")


async def test_with_equal_timeouts_no_free_connection_is_still_retryable(fresh_db: DbUnderTest) -> None:
    pool = await open_test_pool(fresh_db.app_url, EQUAL_TIMEOUTS)
    held = await pool.getconn()
    try:
        with pytest.raises(StoreUnavailableError) as caught:
            await pg_ledger_sink(pool, EQUAL_TIMEOUTS)(ROW)
    finally:
        await pool.putconn(held)
        await close_pool(pool)

    assert (str(caught.value), caught.value.retryable) == ("no database connection became free in time", True)


# A statement may run until statement_timeout without waiting on any lock. With SETTLE_S cut to 0.1 s, a bound of
# checkout + 2 x lock_timeout + SETTLE_S would be 1.0 s here; the bound covers whole statements, 6.6 s.
SLOW_BUT_HEALTHY = PoolSettings(
    min_size=1, max_size=1, checkout_timeout_s=0.5, lock_timeout_s=0.2, statement_timeout_s=3.0
)


async def test_a_slow_but_healthy_insert_within_its_statement_timeout_is_stored(
    fresh_db: DbUnderTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(session, "SETTLE_S", 0.1)
    slow_inserts(fresh_db, "llm_usage_ledger", 1.5)
    pool = await open_test_pool(fresh_db.app_url, SLOW_BUT_HEALTHY)
    try:
        await pg_ledger_sink(pool, SLOW_BUT_HEALTHY)(ROW)
    finally:
        await close_pool(pool)

    assert len(stored(fresh_db)) == 1


# The shield: the call is paid, so the row is written although the request is cancelled meanwhile.


async def test_a_cancel_while_the_row_is_written_still_stores_it(fresh_db: DbUnderTest) -> None:
    """The request is cancelled while its row waits on a lock: the row is still written, and the cancel reaches
    the request once it is."""
    reached: list[str] = []
    patient = await open_test_pool(fresh_db.app_url, PATIENT)
    try:
        sink = pg_ledger_sink(patient, PATIENT)
        with table_locked(fresh_db, "llm_usage_ledger") as holder, anyio.CancelScope() as scope:

            async def paid_call() -> None:
                await sink(ROW)
                reached.append("written")
                await anyio.sleep(5)
                reached.append("not cancelled")

            async with anyio.create_task_group() as tg:
                tg.start_soon(paid_call)
                await wait_for(lambda: app_backends_waiting_on_a_lock(fresh_db) == 1, within_s=SEEN_WAITING_WITHIN_S)
                scope.cancel()
                with anyio.CancelScope(shield=True):
                    await anyio.sleep(0.1)  # the cancel has reached the waiting write
                    holder.rollback()
    finally:
        await close_pool(patient)

    assert scope.cancelled_caught
    assert reached == ["written"]
    assert len(stored(fresh_db)) == 1


async def test_a_row_that_runs_past_its_bound_fails_and_gives_its_connection_back(
    fresh_db: DbUnderTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(usage_ledger, "write_bound_s", short_write_bound)
    settings = replace(ONE_CONNECTION, lock_timeout_s=5.0)
    one = await open_test_pool(fresh_db.app_url, settings)
    try:
        sink = pg_ledger_sink(one, settings)
        with table_locked(fresh_db, "llm_usage_ledger"), pytest.raises(StoreUnavailableError) as caught:
            await sink(ROW)
        await sink(ROW)  # the one connection is back in the pool
    finally:
        await close_pool(one)

    assert caught.value.retryable is False
    assert str(caught.value) == "the ledger row did not finish within 0.3 s"
    assert len(stored(fresh_db)) == 1


# The sink behind the Solar adapter


def judge_answer() -> HttpResponse:
    content = {
        "verdict": "update",
        "target_revision_id": 7,
        "confidence": 0.9,
        "conditions_preserved": True,
        "rationale_code": "value_changed",
    }
    body = {
        "model": "solar-mini-4-5-261203",
        "choices": [{"message": {"content": json.dumps(content)}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 200},
    }
    return HttpResponse(200, {}, json.dumps(body).encode())


async def test_a_solar_call_writes_its_row_through_the_sink(pool: AsyncPool, fresh_db: DbUnderTest) -> None:
    """The client awaits the sink the entry point will pass it; the scope it was called for lands in the row."""
    script = Script(judge_answer())
    key = b"test-hmac-key"
    settings = LlmSettings(UpstageEndpoint("test-key"), budget_usd=1.0)
    calls = PaidCalls.from_settings(
        settings, ledger=pg_ledger_sink(pool, TEST_SETTINGS), transport=script, clock=lambda: datetime(2026, 12, 20, tzinfo=UTC)
    )
    llm = SolarLlm(settings, calls=calls, prompt_hmac=hmac_sha256(key))

    _ = await llm.compare_claim(
        ExtractedClaimDraft("Deploys freeze on Fridays", "Deploys freeze on Fridays", ()),
        [ExistingKnowledgeBrief(7, "Deploys freeze on Thursdays", "Deploys freeze on Thursdays", ())],
        scope=ScopeRef("acme-org", "team", "team-a"),
    )

    sent = [s.raw for s in script.sent]
    (row,) = stored(fresh_db)
    (body,) = sent
    assert (row["org_id"], row["scope_type"], row["owner_id"]) == ("acme-org", "team", "team-a")
    assert row["purpose"] == "judge"
    assert (row["input_tokens"], row["output_tokens"]) == (1000, 200)
    assert row["price_table_id"] == "solar-mini-4-5/list"
    assert row["prompt_hmac"] == hmac_sha256(key)(body)


async def test_a_solar_call_cut_off_with_its_request_out_keeps_its_row(pool: AsyncPool, fresh_db: DbUnderTest) -> None:
    """The request's limit cancels the call once its body is out. The call is charged its reservation, and its row is
    written through the shielded sink with the cancel already pending; the cancel goes on once the row is in."""
    settings = LlmSettings(UpstageEndpoint("test-key"), budget_usd=1.0)
    calls = PaidCalls.from_settings(
        settings,
        ledger=pg_ledger_sink(pool, TEST_SETTINGS),
        transport=Hang(written=True),
        clock=lambda: datetime(2026, 12, 20, tzinfo=UTC),
    )
    llm = SolarLlm(settings, calls=calls, prompt_hmac=hmac_sha256(b"test-hmac-key"))
    claim = ExtractedClaimDraft("Deploys freeze on Fridays", "Deploys freeze on Fridays", ())

    await cancel_when_blocked(lambda: llm.compare_claim(claim, [], scope=ScopeRef("acme-org", "team", "team-a")))

    (row,) = stored(fresh_db)
    assert (row["purpose"], row["usd_is_estimate"], row["owner_id"]) == ("judge", True, "team-a")
