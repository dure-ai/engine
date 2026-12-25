"""What the LLM cost cap counts, in the stores that keep it: the contract every BudgetStore keeps, and on Postgres that
processes share one cap, that a restart keeps it, that an abandoned hold expires, and what a cancel or a database
failure leaves behind.

Two processes are two pools here: Postgres sees their sessions the same way, and nothing of one is in the other's
objects.
"""

import logging
from collections.abc import AsyncGenerator, AsyncIterator, Generator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from typing import LiteralString

import anyio
import psycopg
import pytest
from psycopg import sql

from dure_mem.config import PoolSettings
from dure_mem.errors import LlmUnavailableError, LockTimeoutError, StoreUnavailableError
from dure_mem.infra.postgres import llm_budget
from dure_mem.infra.postgres.llm_budget import PgBudgetStore
from dure_mem.infra.postgres.migrate import apply_migrations
from dure_mem.infra.postgres.pool import close_pool
from dure_mem.infra.upstage.budget import BudgetGuard, MemoryBudgetStore
from dure_mem.ports.budget import BudgetHold, BudgetStore, OverCap
from tests.db import SQL_DIR, DbUnderTest, with_db
from tests.store_db import (
    ONE_CONNECTION,
    TEST_SETTINGS,
    app_backends_waiting_on_a_lock,
    default_to_repeatable_read,
    open_test_pool,
    short_write_bound,
    slow_inserts,
    table_locked,
    terminate_app_connections,
    wait_for,
)

pytestmark = pytest.mark.anyio

KEY = b"\x01" * 32
OTHER_KEY = b"\x02" * 32
# Long enough that a test's own release or cancel, not lock_timeout, ends a lock wait.
PATIENT = replace(TEST_SETTINGS, max_size=6, lock_timeout_s=10.0)


@asynccontextmanager
async def process(db: DbUnderTest, settings: PoolSettings = PATIENT) -> AsyncGenerator[PgBudgetStore]:
    """The budget store of one process: a pool of its own, closed at the end as when the process stops."""
    pool = await open_test_pool(db.app_url, settings)
    try:
        yield PgBudgetStore(pool, settings)
    finally:
        await close_pool(pool)


@pytest.fixture
async def pg(fresh_db: DbUnderTest) -> AsyncIterator[PgBudgetStore]:
    async with process(fresh_db) as store:
        yield store


@pytest.fixture(params=["memory", "postgres"])
async def any_store(request: pytest.FixtureRequest) -> AsyncIterator[BudgetStore]:
    if request.param == "memory":
        yield MemoryBudgetStore()
        return
    db = request.getfixturevalue("fresh_db")
    assert isinstance(db, DbUnderTest)
    async with process(db) as store:
        yield store


def held(result: BudgetHold | OverCap) -> BudgetHold:
    assert isinstance(result, BudgetHold)
    return result


def spent(db: DbUnderTest) -> dict[date, float]:
    """The cost counted per UTC day, over all keys."""
    rows = db.query("SELECT utc_day, sum(spent_usd)::float8 FROM llm_budget_spent GROUP BY utc_day")
    return {day: usd for day, usd in rows if isinstance(day, date) and isinstance(usd, float)}


def holds(db: DbUnderTest) -> list[float]:
    """The estimates held, expired ones that nobody has removed included."""
    return [
        usd
        for (usd,) in db.query("SELECT estimate_usd::float8 FROM llm_budget_holds")
        if isinstance(usd, float)
    ]


def change(db: DbUnderTest, statement: LiteralString) -> None:
    with psycopg.connect(db.migrator_url) as conn:
        changed = conn.execute(statement).rowcount
    assert changed == 1


@contextmanager
def key_locked(db: DbUnderTest, key: bytes) -> Generator[None]:
    """Hold the lock that a hold of key takes first, from another session, as a hold still being written does."""
    with psycopg.connect(db.migrator_url) as conn:
        name = "llm_budget:" + key.hex()
        _ = conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (name,))
        yield
        conn.rollback()


# The contract every store keeps


async def test_a_hold_up_to_the_cap_is_counted(any_store: BudgetStore) -> None:
    _ = held(await any_store.hold(KEY, 1.0, 1.0))
    assert await any_store.hold(KEY, 0.01, 1.0) == OverCap(1.0)


async def test_a_refused_hold_is_not_counted(any_store: BudgetStore) -> None:
    assert await any_store.hold(KEY, 1.5, 1.0) == OverCap(0.0)
    assert isinstance(await any_store.hold(KEY, 1.0, 1.0), BudgetHold)


async def test_a_settled_hold_counts_at_its_cost(any_store: BudgetStore) -> None:
    await any_store.settle(held(await any_store.hold(KEY, 1.0, 1.0)), 0.25)
    assert await any_store.hold(KEY, 1.0, 1.0) == OverCap(0.25)
    assert isinstance(await any_store.hold(KEY, 0.75, 1.0), BudgetHold)


async def test_costs_add_up_with_the_holds_in_flight(any_store: BudgetStore) -> None:
    for _ in range(2):
        await any_store.settle(held(await any_store.hold(KEY, 0.5, 2.0)), 0.25)
    _ = held(await any_store.hold(KEY, 0.5, 2.0))
    assert await any_store.hold(KEY, 1.5, 2.0) == OverCap(1.0)


async def test_a_hold_settled_at_nothing_leaves_nothing_counted(any_store: BudgetStore) -> None:
    await any_store.settle(held(await any_store.hold(KEY, 1.0, 1.0)), 0.0)
    assert await any_store.hold(KEY, 2.0, 1.0) == OverCap(0.0)


async def test_a_cost_above_its_estimate_is_counted_whole(any_store: BudgetStore) -> None:
    await any_store.settle(held(await any_store.hold(KEY, 0.5, 1.0)), 1.5)
    assert await any_store.hold(KEY, 0.0, 1.0) == OverCap(1.5)


async def test_no_cap_refuses_nothing_and_counts_all_the_same(any_store: BudgetStore) -> None:
    await any_store.settle(held(await any_store.hold(KEY, 5.0, None)), 5.0)
    assert await any_store.hold(KEY, 0.5, 1.0) == OverCap(5.0)


async def test_each_key_has_a_cap_of_its_own(any_store: BudgetStore) -> None:
    _ = held(await any_store.hold(KEY, 1.0, 1.0))
    assert isinstance(await any_store.hold(OTHER_KEY, 1.0, 1.0), BudgetHold)


@pytest.mark.parametrize("usd", [float("nan"), float("inf"), -1.0], ids=["nan", "inf", "negative"])
async def test_an_estimate_that_is_not_an_amount_is_refused_and_not_counted(any_store: BudgetStore, usd: float) -> None:
    with pytest.raises(ValueError, match="estimate_usd must be a finite number >= 0"):
        _ = await any_store.hold(KEY, usd, None)
    assert await any_store.hold(KEY, 2.0, 1.0) == OverCap(0.0)


@pytest.mark.parametrize("usd", [float("nan"), float("inf"), -1.0], ids=["nan", "inf", "negative"])
async def test_a_cost_that_is_not_an_amount_is_refused_and_keeps_the_hold(any_store: BudgetStore, usd: float) -> None:
    hold = held(await any_store.hold(KEY, 1.0, 1.0))
    with pytest.raises(ValueError, match="spent_usd must be a finite number >= 0"):
        await any_store.settle(hold, usd)
    assert await any_store.hold(KEY, 1.0, 1.0) == OverCap(1.0)


async def test_the_day_is_the_utc_day(any_store: BudgetStore) -> None:
    before = datetime.now(UTC).date()
    hold = held(await any_store.hold(KEY, 1.0, 1.0))
    assert hold.utc_day in {before, datetime.now(UTC).date()}  # midnight may pass meanwhile


# The day


async def test_in_memory_the_next_utc_day_starts_from_zero_and_a_late_cost_counts_on_its_own_day() -> None:
    now = [datetime(2026, 12, 20, 23, 59, tzinfo=UTC)]
    store = MemoryBudgetStore(clock=lambda: now[0])
    late = held(await store.hold(KEY, 1.0, 1.0))
    now[0] += timedelta(minutes=2)
    assert isinstance(await store.hold(KEY, 0.5, 1.0), BudgetHold)
    await store.settle(late, 1.0)
    assert isinstance(await store.hold(KEY, 0.5, 1.0), BudgetHold)


async def test_what_was_spent_on_another_day_does_not_count_today(pg: PgBudgetStore, fresh_db: DbUnderTest) -> None:
    await pg.settle(held(await pg.hold(KEY, 1.0, 1.0)), 1.0)
    assert await pg.hold(KEY, 1.0, 1.0) == OverCap(1.0)
    change(fresh_db, "UPDATE llm_budget_spent SET utc_day = utc_day - 1")
    assert isinstance(await pg.hold(KEY, 1.0, 1.0), BudgetHold)


async def test_a_call_that_ends_after_midnight_counts_on_the_day_it_was_held(
    pg: PgBudgetStore, fresh_db: DbUnderTest
) -> None:
    today = held(await pg.hold(KEY, 1.0, 1.0))
    yesterday = replace(today, utc_day=today.utc_day - timedelta(days=1))
    change(fresh_db, "UPDATE llm_budget_holds SET utc_day = utc_day - 1")

    # Its estimate does not count against the new day, and neither does its cost.
    after_midnight = held(await pg.hold(KEY, 1.0, 1.0))
    await pg.settle(yesterday, 0.75)
    await pg.settle(after_midnight, 0.5)

    assert spent(fresh_db) == {yesterday.utc_day: 0.75, today.utc_day: 0.5}


@pytest.mark.parametrize("zone", ["Etc/GMT-14", "Etc/GMT+12"])  # at any time, one of the two is on another date
async def test_the_day_is_the_utc_day_whatever_the_databases_time_zone(fresh_db: DbUnderTest, zone: str) -> None:
    alter = sql.SQL("ALTER DATABASE {} SET timezone TO {}")
    fresh_db.execute(alter.format(sql.Identifier(fresh_db.name), sql.Literal(zone)))
    async with process(fresh_db) as store:
        before = datetime.now(UTC).date()
        hold = held(await store.hold(KEY, 1.0, 1.0))
        assert hold.utc_day in {before, datetime.now(UTC).date()}


# Several processes, and a restart


async def test_two_guards_on_one_database_never_pass_the_cap_together(fresh_db: DbUnderTest) -> None:
    """Forty calls from two processes race for a cap with room for ten, and each costs its whole estimate."""
    answers: list[str] = []

    async def call(guard: BudgetGuard) -> None:
        try:
            async with guard.reserve(0.1) as reservation:
                reservation.charge(0.1)
            answers.append("sent")
        except LlmUnavailableError as e:
            answers.append(e.reason)

    async with process(fresh_db) as one, process(fresh_db) as two:
        guards = [BudgetGuard(1.0, api_key="test-key", store=store) for store in (one, two)]
        async with anyio.create_task_group() as tg:
            for i in range(40):
                tg.start_soon(call, guards[i % 2])

    assert answers.count("sent") == 10
    assert answers.count("budget_exceeded") == 30
    assert list(spent(fresh_db).values()) == [1.0]


@pytest.mark.parametrize("isolation", ["read committed", "repeatable read"])
async def test_two_processes_racing_for_the_last_of_the_cap_cannot_both_have_it(
    fresh_db: DbUnderTest, isolation: str
) -> None:
    """The first hold is still being written when the second one asks. Also on a server whose default isolation would
    show the second one the counts from before it waited."""
    if isolation == "repeatable read":
        default_to_repeatable_read(fresh_db)
    slow_inserts(fresh_db, "llm_budget_holds", 0.3)
    results: list[BudgetHold | OverCap] = []

    async def take(store: PgBudgetStore) -> None:
        results.append(await store.hold(KEY, 1.0, 1.0))

    async with process(fresh_db) as one, process(fresh_db) as two, anyio.create_task_group() as tg:
        tg.start_soon(take, one)
        tg.start_soon(take, two)

    assert [type(result) for result in results] == [BudgetHold, OverCap]
    assert results[1] == OverCap(1.0)


async def test_keys_do_not_wait_for_each_other(fresh_db: DbUnderTest) -> None:
    """While one key's hold is being written, another key's goes through."""
    slow_inserts(fresh_db, "llm_budget_holds", 0.5)
    order: list[bytes] = []

    async def take(store: PgBudgetStore, key: bytes, cap: float) -> None:
        _ = await store.hold(key, 1.0, cap)
        order.append(key)

    async with process(fresh_db) as one, process(fresh_db) as two, anyio.create_task_group() as tg:
        tg.start_soon(take, one, KEY, 1.0)
        await anyio.sleep(0.1)
        tg.start_soon(take, two, OTHER_KEY, 0.5)  # refused, so it inserts nothing and only a lock could slow it

    assert order == [OTHER_KEY, KEY]


async def test_a_restart_keeps_what_was_spent_and_what_is_held(fresh_db: DbUnderTest) -> None:
    async with process(fresh_db) as before:
        await before.settle(held(await before.hold(KEY, 0.5, 1.0)), 0.25)
        _ = held(await before.hold(KEY, 0.5, 1.0))
    async with process(fresh_db) as after:
        assert await after.hold(KEY, 0.5, 1.0) == OverCap(0.75)


async def test_running_the_migrations_again_keeps_the_counts(pg: PgBudgetStore, fresh_db: DbUnderTest) -> None:
    await pg.settle(held(await pg.hold(KEY, 0.5, 1.0)), 0.25)
    with psycopg.connect(fresh_db.migrator_url) as conn:
        _ = apply_migrations(conn, SQL_DIR)
    assert await pg.hold(KEY, 1.0, 1.0) == OverCap(0.25)


# A hold nobody settles

EXPIRE = "UPDATE llm_budget_holds SET expires_at = now() - interval '1 second'"


async def test_a_hold_is_kept_for_fifteen_minutes(pg: PgBudgetStore, fresh_db: DbUnderTest) -> None:
    _ = held(await pg.hold(KEY, 1.0, 1.0))
    [(seconds,)] = fresh_db.query("SELECT extract(epoch FROM expires_at - now())::float8 FROM llm_budget_holds")
    assert isinstance(seconds, float)
    assert 15 * 60 - 30 < seconds <= 15 * 60


async def test_a_hold_left_by_a_process_that_died_stops_counting_once_it_expires(fresh_db: DbUnderTest) -> None:
    async with process(fresh_db) as died:
        _ = held(await died.hold(KEY, 1.0, 1.0))
    async with process(fresh_db) as next_one:
        assert await next_one.hold(KEY, 1.0, 1.0) == OverCap(1.0)
        change(fresh_db, EXPIRE)
        assert isinstance(await next_one.hold(KEY, 1.0, 1.0), BudgetHold)


async def test_the_next_call_of_a_key_removes_its_expired_holds(pg: PgBudgetStore, fresh_db: DbUnderTest) -> None:
    _ = held(await pg.hold(KEY, 1.0, 1.0))
    change(fresh_db, EXPIRE)
    _ = held(await pg.hold(KEY, 0.5, 1.0))
    assert holds(fresh_db) == [0.5]


async def test_a_call_that_outlived_its_hold_still_counts_its_cost(pg: PgBudgetStore, fresh_db: DbUnderTest) -> None:
    slow = held(await pg.hold(KEY, 1.0, 1.0))
    change(fresh_db, EXPIRE)
    await pg.settle(held(await pg.hold(KEY, 0.5, 1.0)), 0.25)  # removes the expired hold
    await pg.settle(slow, 0.5)
    assert list(spent(fresh_db).values()) == [0.75]


async def test_the_migration_gives_the_app_role_its_access_again_when_it_was_lost(fresh_db: DbUnderTest) -> None:
    """The default privileges of 001 cover only the tables of the role that ran it."""
    fresh_db.execute("REVOKE ALL ON llm_budget_spent, llm_budget_holds FROM dure_app")
    fresh_db.execute((SQL_DIR / "004_llm_budget.sql").read_text())
    async with process(fresh_db) as store:
        await store.settle(held(await store.hold(KEY, 1.0, 1.0)), 0.5)
        await store.settle(held(await store.hold(KEY, 0.5, 1.0)), 0.25)  # adds to the row that is there
    assert list(spent(fresh_db).values()) == [0.75]


# A cancel


async def test_a_cancel_while_waiting_for_the_key_holds_nothing(fresh_db: DbUnderTest) -> None:
    async with process(fresh_db) as store:
        with key_locked(fresh_db, KEY), anyio.move_on_after(0.3) as limit:
            _ = await store.hold(KEY, 1.0, 1.0)
        assert limit.cancelled_caught is True
        assert isinstance(await store.hold(KEY, 1.0, 1.0), BudgetHold)


async def test_a_cancel_while_the_hold_is_written_holds_nothing(fresh_db: DbUnderTest) -> None:
    async with process(fresh_db) as store:
        with table_locked(fresh_db, "llm_budget_holds"), anyio.move_on_after(0.3) as limit:
            _ = await store.hold(KEY, 1.0, 1.0)
        assert limit.cancelled_caught is True
        assert isinstance(await store.hold(KEY, 1.0, 1.0), BudgetHold)


def slow_hold_commits(db: DbUnderTest) -> None:
    """Make the COMMIT of a hold take 0.6 s, through a deferred trigger that runs at COMMIT."""
    db.execute(
        "CREATE FUNCTION slow_commit() RETURNS trigger LANGUAGE plpgsql AS"
        " $$ BEGIN PERFORM pg_sleep(0.6); RETURN NULL; END $$"
    )
    db.execute(
        "CREATE CONSTRAINT TRIGGER slow_commit AFTER INSERT ON llm_budget_holds"
        " DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION slow_commit()"
    )


async def test_a_cancel_during_the_commit_releases_the_hold(fresh_db: DbUnderTest) -> None:
    """The COMMIT goes through although the caller has gone, and nobody would settle the hold."""
    slow_hold_commits(fresh_db)
    fresh_db.execute("CREATE TABLE released (estimate_usd numeric)")
    fresh_db.execute("GRANT INSERT ON released TO dure_app")
    fresh_db.execute(
        "CREATE FUNCTION note_release() RETURNS trigger LANGUAGE plpgsql AS"
        " $$ BEGIN INSERT INTO released VALUES (OLD.estimate_usd); RETURN NULL; END $$"
    )
    fresh_db.execute(
        "CREATE TRIGGER note_release AFTER DELETE ON llm_budget_holds FOR EACH ROW EXECUTE FUNCTION note_release()"
    )
    async with process(fresh_db) as store:
        with anyio.move_on_after(0.3) as limit:
            _ = await store.hold(KEY, 1.0, 1.0)

    assert limit.cancelled_caught is True
    # The hold was committed, so the case is exercised, and then released.
    assert fresh_db.query("SELECT estimate_usd::float8 FROM released") == [(1.0,)]
    assert holds(fresh_db) == []


async def test_a_release_that_fails_after_a_cancel_is_logged_and_the_cancel_goes_on(
    fresh_db: DbUnderTest, caplog: pytest.LogCaptureFixture
) -> None:
    slow_hold_commits(fresh_db)
    fresh_db.execute(
        "CREATE FUNCTION refuse_release() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RAISE 'refused'; END $$"
    )
    fresh_db.execute(
        "CREATE TRIGGER refuse_release BEFORE DELETE ON llm_budget_holds"
        " FOR EACH ROW EXECUTE FUNCTION refuse_release()"
    )
    async with process(fresh_db) as store:
        with caplog.at_level(logging.WARNING, logger="dure_mem"), anyio.move_on_after(0.3) as limit:
            _ = await store.hold(KEY, 1.0, 1.0)

    assert limit.cancelled_caught is True
    assert holds(fresh_db) == [1.0]  # until it expires
    assert "a cancelled call's hold was not released (StoreError); it expires instead" in caplog.messages


async def test_a_settle_finishes_although_the_call_is_cancelled_meanwhile(fresh_db: DbUnderTest) -> None:
    async with process(fresh_db) as store:
        hold = held(await store.hold(KEY, 1.0, 1.0))
        with anyio.CancelScope() as scope:
            async with anyio.create_task_group() as tg:
                with table_locked(fresh_db, "llm_budget_spent") as locker:
                    tg.start_soon(store.settle, hold, 0.5)
                    await wait_for(lambda: app_backends_waiting_on_a_lock(fresh_db) == 1)
                    scope.cancel()
                    locker.rollback()

    assert list(spent(fresh_db).values()) == [0.5]
    assert holds(fresh_db) == []


# A database that fails


async def test_a_wait_for_the_key_that_times_out_holds_nothing_and_is_a_store_error(fresh_db: DbUnderTest) -> None:
    async with process(fresh_db, TEST_SETTINGS) as store:
        with key_locked(fresh_db, KEY), pytest.raises(LockTimeoutError):
            _ = await store.hold(KEY, 1.0, 1.0)
    assert holds(fresh_db) == []


async def test_a_wait_for_the_table_that_times_out_holds_nothing_and_is_a_store_error(fresh_db: DbUnderTest) -> None:
    async with process(fresh_db, TEST_SETTINGS) as store:
        with table_locked(fresh_db, "llm_budget_holds"), pytest.raises(LockTimeoutError):
            _ = await store.hold(KEY, 1.0, 1.0)
    assert holds(fresh_db) == []


async def test_a_settle_that_runs_past_its_bound_fails_and_gives_its_connection_back(
    fresh_db: DbUnderTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A call holds its slots until it has settled, so a stalled database must not hold a settle for long."""
    monkeypatch.setattr(llm_budget, "write_bound_s", short_write_bound)
    async with process(fresh_db, replace(ONE_CONNECTION, lock_timeout_s=5.0)) as store:
        hold = held(await store.hold(KEY, 1.0, 1.0))
        with table_locked(fresh_db, "llm_budget_spent"), pytest.raises(StoreUnavailableError) as e:
            await store.settle(hold, 0.5)
        assert isinstance(await store.hold(KEY, 0.0, 1.0), BudgetHold)  # the one connection is back in the pool

    assert e.value.retryable is False
    assert str(e.value) == "the budget's count did not finish within 0.3 s"
    assert spent(fresh_db) == {}


async def test_a_database_that_is_gone_refuses_the_call(fresh_db: DbUnderTest, caplog: pytest.LogCaptureFixture) -> None:
    """The guard on a real store whose server no longer answers it: the block that would send the call never runs."""
    sent = False
    async with process(fresh_db, replace(TEST_SETTINGS, checkout_timeout_s=0.5)) as store:
        guard = BudgetGuard(1.0, api_key="test-key", store=store)
        elsewhere = with_db(fresh_db.migrator_url, "postgres")  # a database cannot refuse connections from inside
        with psycopg.connect(elsewhere, autocommit=True) as conn:
            refuse = sql.SQL("ALTER DATABASE {} ALLOW_CONNECTIONS false")
            _ = conn.execute(refuse.format(sql.Identifier(fresh_db.name)))
        terminate_app_connections(elsewhere, fresh_db.name)
        with caplog.at_level(logging.ERROR, logger="dure_mem"), pytest.raises(LlmUnavailableError) as e:
            async with guard.reserve(0.5):
                sent = True
    assert (e.value.reason, sent) == ("llm_error", False)
    assert isinstance(e.value.__cause__, StoreUnavailableError)
    assert len([r for r in caplog.records if r.getMessage().startswith("LLM call not sent: ")]) == 1


@pytest.mark.parametrize("usd", ["NaN", "Infinity", "-1"])
@pytest.mark.parametrize(
    "insert",
    [
        "INSERT INTO llm_budget_spent VALUES (sha256('k'), current_date, %s)",
        "INSERT INTO llm_budget_holds VALUES (gen_random_uuid(), sha256('k'), current_date, %s, now())",
    ],
    ids=["spent", "holds"],
)
async def test_the_tables_refuse_what_is_not_an_amount(fresh_db: DbUnderTest, insert: str, usd: str) -> None:
    """For a writer that is not the store: NaN in a count would make every later comparison with the cap
    meaningless."""
    with pytest.raises(psycopg.errors.CheckViolation):
        fresh_db.execute(insert, usd)
