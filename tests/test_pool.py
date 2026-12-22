"""The connection pool: its settings, one connection per transaction, its timeouts and connect failures."""

import asyncio
import logging
import math
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import replace

import anyio
import psycopg
import pytest
from psycopg import conninfo
from psycopg.pq import TransactionStatus
from psycopg_pool import AsyncConnectionPool, ConnectionPool, PoolTimeout

from dure_mem.config import DbSettings, DbUrl, OperatorSettings, PoolSettings
from dure_mem.errors import DbConnectError, LockTimeoutError, StoreUnavailableError
from dure_mem.infra.postgres import pool as pool_module
from dure_mem.infra.postgres.pool import close_pool, open_pool
from dure_mem.infra.postgres.sync_pool import open_sync_pool
from tests.db import DbUnderTest
from tests.store_db import Seeded, caller, open_store, open_test_pool, open_test_sync_pool, pointer_locked

SECRET = "s3cret-Pa55word-xyz"
# Nothing listens on port 1, so every connection attempt is refused and the open waits until it gives up.
UNREACHABLE = "postgresql://dure_app:pw@127.0.0.1:1/dure"


def test_pool_settings_defaults() -> None:
    settings = PoolSettings()

    assert (
        settings.min_size,
        settings.max_size,
        settings.checkout_timeout_s,
        settings.lock_timeout_s,
        settings.statement_timeout_s,
        settings.idle_in_transaction_timeout_s,
        settings.transaction_timeout_s,
    ) == (1, 10, 5.0, 5.0, 30.0, 30.0, 60.0)


@pytest.mark.parametrize(
    ("field", "overrides"),
    [
        ("min_size", {"min_size": 3, "max_size": 2}),
        ("min_size", {"min_size": -1}),
        ("max_size", {"max_size": 0}),
        ("checkout_timeout_s", {"checkout_timeout_s": math.nan}),
        ("checkout_timeout_s", {"checkout_timeout_s": 0.0}),
        ("lock_timeout_s", {"lock_timeout_s": math.inf}),
        ("lock_timeout_s", {"lock_timeout_s": -1.0}),
        ("lock_timeout_s", {"lock_timeout_s": 0.0004}),
        ("lock_timeout_s", {"lock_timeout_s": 2_147_483.648}),
        ("statement_timeout_s", {"statement_timeout_s": math.nan}),
        ("statement_timeout_s", {"statement_timeout_s": 0.0004}),
        ("statement_timeout_s", {"statement_timeout_s": 2_147_483.648}),
        ("statement_timeout_s", {"statement_timeout_s": 5.0, "lock_timeout_s": 5.0}),
        ("idle_in_transaction_timeout_s", {"idle_in_transaction_timeout_s": math.inf}),
        ("idle_in_transaction_timeout_s", {"idle_in_transaction_timeout_s": 0.0}),
        ("idle_in_transaction_timeout_s", {"idle_in_transaction_timeout_s": 2_147_483.648}),
        ("transaction_timeout_s", {"transaction_timeout_s": math.nan}),
        ("transaction_timeout_s", {"transaction_timeout_s": 0.0}),
    ],
    ids=[
        "min-over-max",
        "negative-min",
        "zero-max",
        "nan-checkout",
        "zero-checkout",
        "inf-lock",
        "negative-lock",
        "lock-below-1ms",
        "lock-above-int-max-ms",
        "nan-statement",
        "statement-below-1ms",
        "statement-above-int-max-ms",
        "statement-not-above-lock",
        "inf-idle",
        "zero-idle",
        "idle-above-int-max-ms",
        "nan-transaction",
        "zero-transaction",
    ],
)
def test_pool_settings_reject_a_bad_value(field: str, overrides: dict[str, float]) -> None:
    with pytest.raises(ValueError, match=field):
        _ = replace(PoolSettings(), **overrides)


@pytest.mark.parametrize(
    "overrides",
    [
        {"lock_timeout_s": 0.001},
        {"statement_timeout_s": 2_147_483.647},
        {"lock_timeout_s": 0.001, "statement_timeout_s": 0.002},
        {"idle_in_transaction_timeout_s": 0.001},
        {"idle_in_transaction_timeout_s": 2_147_483.647},
    ],
    ids=["lock-1ms", "statement-int-max-ms", "statement-1ms-above-lock", "idle-1ms", "idle-int-max-ms"],
)
def test_pool_settings_accept_the_server_timeouts_at_their_limits(overrides: dict[str, float]) -> None:
    settings = replace(PoolSettings(), **overrides)

    assert {name: getattr(settings, name) for name in overrides} == overrides


@pytest.mark.anyio
async def test_every_pool_connection_has_the_server_settings(fresh_db: DbUnderTest) -> None:
    pool = await open_test_pool(fresh_db.app_url, PoolSettings(min_size=2, max_size=2))
    names = ("lock_timeout", "statement_timeout", "idle_in_transaction_session_timeout", "client_connection_check_interval")
    query = "SELECT array_agg(current_setting(n)) FROM unnest(%s::text[]) AS n"
    try:
        async with pool.connection() as first, pool.connection() as second:
            values = [await (await conn.execute(query, (list(names),))).fetchone() for conn in (first, second)]
    finally:
        await close_pool(pool)

    assert values == [(["5s", "30s", "30s", "1s"],), (["5s", "30s", "30s", "1s"],)]


@pytest.mark.anyio
async def test_a_statement_past_statement_timeout_fails(seeded: Seeded) -> None:
    settings = PoolSettings(min_size=1, max_size=1, lock_timeout_s=0.1, statement_timeout_s=0.2)
    pool = await open_test_pool(seeded.db.app_url, settings)
    try:
        with pytest.raises(psycopg.errors.QueryCanceled):
            async with pool.connection() as conn:
                _ = await conn.execute("SELECT pg_sleep(2)")
    finally:
        await close_pool(pool)


@pytest.mark.anyio
async def test_a_stalled_write_tx_loses_the_release_lock_after_the_idle_timeout(seeded: Seeded) -> None:
    # The first write takes the release lock and then stalls with its transaction open. The server ends its
    # session after the idle timeout, so the second write gets the lock within its lock_timeout.
    settings = PoolSettings(
        min_size=2, max_size=2, checkout_timeout_s=2.0, lock_timeout_s=2.0, idle_in_transaction_timeout_s=0.2
    )
    async with open_store(seeded.db.app_url, settings) as (store, _):
        with pytest.raises(StoreUnavailableError) as caught:
            async with store.write_tx(caller()) as stalled:
                _ = await stalled.commit_release_lock()
                await anyio.sleep(0.5)
                async with store.write_tx(caller()) as next_write:
                    _ = await next_write.commit_release_lock()

    assert caught.value.retryable is False


@pytest.mark.anyio
async def test_a_password_that_is_not_utf8_is_refused_without_echoing_it() -> None:
    # %FF decodes to a byte that is not UTF-8; the driver's UnicodeDecodeError would carry the password bytes.
    url = f"postgresql://dure_app:%FF{SECRET}@127.0.0.1:5432/dure"

    with pytest.raises(DbConnectError) as caught:
        _ = await open_pool(url, PoolSettings())

    shown = [str(caught.value), repr(caught.value), "".join(traceback.format_exception(caught.value))]
    assert [text for text in shown if SECRET in text] == []


def _db_settings(url: DbUrl) -> DbSettings:
    return DbSettings(app=url)


def _operator_settings(url: DbUrl) -> OperatorSettings:
    return OperatorSettings(migrator=url)


@pytest.mark.parametrize(
    ("settings", "env"),
    [(_db_settings, "DURE_DB_URL"), (_operator_settings, "DURE_MIGRATOR_DB_URL")],
    ids=["db", "operator"],
)
def test_settings_refuse_a_password_that_is_not_utf8_without_echoing_it(
    settings: Callable[[DbUrl], object], env: str
) -> None:
    # The driver fails to decode %FF with a UnicodeDecodeError whose .object holds the password bytes; DbUrl
    # must turn that into its placeholder, in the settings error and in its own repr.
    url = DbUrl(f"postgresql://dure_app:%FF{SECRET}@127.0.0.1:5432/dure")

    with pytest.raises(ValueError) as caught:
        settings(url)

    assert str(caught.value) == f"{env} is not a usable database url: <unparseable database url>"
    assert SECRET not in "".join(traceback.format_exception(caught.value))
    assert repr(url) == "DbUrl('<unparseable database url>')"


@pytest.mark.anyio
async def test_every_pool_connection_has_tcp_keepalives(fresh_db: DbUnderTest) -> None:
    # A dead network path would otherwise leave a socket read blocked with no limit.
    pool = await open_test_pool(fresh_db.app_url, PoolSettings(min_size=1, max_size=1))
    try:
        async with pool.connection() as conn:
            params = conn.info.get_parameters()
    finally:
        await close_pool(pool)

    names = ("keepalives", "keepalives_idle", "keepalives_interval", "keepalives_count", "tcp_user_timeout")
    assert {name: params.get(name) for name in names} == {
        "keepalives": "1",
        "keepalives_idle": "30",
        "keepalives_interval": "10",
        "keepalives_count": "3",
        "tcp_user_timeout": "60000",
    }


@pytest.mark.anyio
async def test_connection_returns_to_the_pool_when_the_transaction_ends(seeded: Seeded) -> None:
    settings = PoolSettings(min_size=1, max_size=1, checkout_timeout_s=0.5, lock_timeout_s=0.2)
    async with open_store(seeded.db.app_url, settings) as (store, _):
        for _ in range(3):
            async with store.read_tx(caller()) as uow:
                _ = await uow.releases.current_id()
            async with store.write_tx(caller()) as uow:
                _ = await uow.commit_release_lock()


@pytest.mark.anyio
async def test_checkout_timeout_raises_a_retryable_store_error(seeded: Seeded) -> None:
    settings = PoolSettings(min_size=1, max_size=1, checkout_timeout_s=0.2, lock_timeout_s=0.2)
    async with open_store(seeded.db.app_url, settings) as (store, pool), pool.connection():
        with pytest.raises(StoreUnavailableError) as caught:
            async with store.read_tx(caller()):
                pass

    assert caught.value.retryable is True


@pytest.mark.anyio
async def test_lock_wait_past_lock_timeout_rolls_back_with_lock_timeout(seeded: Seeded) -> None:
    async with open_store(seeded.db.app_url) as (store, _):
        with pointer_locked(seeded.db.migrator_url, "acme-org"), pytest.raises(LockTimeoutError):
            async with store.write_tx(caller()) as uow:
                _ = await uow.commit_release_lock()


@pytest.mark.anyio
async def test_pool_connect_failure_hides_the_password(
    fresh_db: DbUnderTest, caplog: pytest.LogCaptureFixture
) -> None:
    url = conninfo.make_conninfo(fresh_db.app_url, password=SECRET)
    assert SECRET in url

    with caplog.at_level(logging.DEBUG), pytest.raises(DbConnectError) as caught:
        _ = await open_pool(url, PoolSettings(checkout_timeout_s=0.5))

    shown = [str(caught.value), repr(caught.value), "".join(traceback.format_exception(caught.value)), caplog.text]
    assert [text for text in shown if SECRET in text] == []


@pytest.mark.anyio
async def test_open_pool_refuses_an_unparseable_url_without_echoing_it() -> None:
    url = f"postgresql://dure_app:{SECRET}@[::1"

    with pytest.raises(DbConnectError) as caught:
        _ = await open_pool(url, PoolSettings())

    assert SECRET not in str(caught.value)


@pytest.mark.anyio
@pytest.mark.parametrize("prefix", ["pw@", "pw/", "123/"], ids=["at-sign", "slash", "slash-after-digits"])
async def test_a_password_with_an_unescaped_separator_is_hidden(
    fresh_db: DbUnderTest, caplog: pytest.LogCaptureFixture, prefix: str
) -> None:
    # Written unescaped on purpose: libpq then splits the URL inside the password. After "123/" the port it
    # reads is a valid number, so only the database name shows the split.
    parts = conninfo.conninfo_to_dict(fresh_db.app_url)
    url = f"postgresql://dure_app:{prefix}{SECRET}@{parts['host']}:{parts['port']}/{parts['dbname']}"
    assert SECRET in "".join(str(v) for v in conninfo.conninfo_to_dict(url).values() if v is not None)

    with caplog.at_level(logging.DEBUG), pytest.raises(DbConnectError) as caught:
        _ = await open_pool(url, PoolSettings(checkout_timeout_s=0.5))

    shown = [str(caught.value), repr(caught.value), "".join(traceback.format_exception(caught.value)), caplog.text]
    assert [text for text in shown if SECRET in text] == []


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("url", "named"),
    [
        ("postgresql://dure_app:pw@[::1]:1/dure", "dure_app@::1:1/dure"),
        ("postgresql://dure_app:pw@/dure?host=/nonexistent-socket-dir", "dure_app@/nonexistent-socket-dir"),
        ("postgresql://app%40corp.com:pw@127.0.0.1:1/dure", "app@corp.com@127.0.0.1:1/dure"),
        ("postgresql://app:pw@127.0.0.1:1,%2Fnonexistent-socket-dir/dure", "app@127.0.0.1,/nonexistent-socket-dir:1,/dure"),
        ("postgresql://app:pw@%2Fnonexistent-socket-dir,127.0.0.1:1/dure", "app@/nonexistent-socket-dir,127.0.0.1:,1/dure"),
    ],
    ids=["ipv6-host", "socket-directory", "encoded-at-in-user", "default-port-last", "default-port-first"],
)
async def test_a_valid_url_is_not_taken_for_a_split_url(url: str, named: str) -> None:
    with pytest.raises(DbConnectError) as caught:
        _ = await open_pool(url, PoolSettings(checkout_timeout_s=0.2))

    assert named in str(caught.value)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("settings", "open_args", "waited_s", "named"),
    [
        (PoolSettings(checkout_timeout_s=0.3), {}, 0.3, "no connection within 0.3 s"),
        (PoolSettings(checkout_timeout_s=0.1), {"open_wait_s": 0.5}, 0.5, "no connection within 0.5 s"),
    ],
    ids=["checkout-timeout-by-default", "open-wait"],
)
async def test_open_pool_waits_for_the_first_connection_and_names_the_wait(
    settings: PoolSettings, open_args: dict[str, float], waited_s: float, named: str
) -> None:
    started = time.monotonic()
    with pytest.raises(DbConnectError) as caught:
        _ = await open_pool(UNREACHABLE, settings, **open_args)
    elapsed = time.monotonic() - started

    assert elapsed >= waited_s
    assert named in str(caught.value)


@pytest.mark.anyio
async def test_a_test_pool_checkout_waits_its_own_checkout_timeout(fresh_db: DbUnderTest) -> None:
    # open_test_pool gives the open a longer wait than this checkout timeout, and the checkout must not get it.
    settings = PoolSettings(min_size=1, max_size=1, checkout_timeout_s=0.2)
    pool = await open_test_pool(fresh_db.app_url, settings)
    try:
        async with pool.connection():
            with pytest.raises(PoolTimeout) as caught:
                _ = await pool.getconn()
    finally:
        await close_pool(pool)

    # psycopg_pool names the time the checkout waited.
    assert "after 0.20 sec" in str(caught.value)


@pytest.mark.anyio
@pytest.mark.parametrize("open_wait_s", [math.nan, math.inf, 0.0, -1.0], ids=["nan", "inf", "zero", "negative"])
async def test_open_pool_refuses_an_open_wait_that_is_not_a_finite_number_above_0(open_wait_s: float) -> None:
    with pytest.raises(ValueError, match="open_wait_s"):
        _ = await open_pool(UNREACHABLE, PoolSettings(checkout_timeout_s=0.2), open_wait_s=open_wait_s)


def _threads_started_since(before: set[threading.Thread]) -> list[str]:
    return [thread.name for thread in threading.enumerate() if thread not in before]


def test_a_sync_open_past_the_platform_wait_limit_leaves_no_pool_thread_running() -> None:
    # threading's waits refuse a timeout above TIMEOUT_MAX with OverflowError, so the open fails with that.
    before = set(threading.enumerate())
    with pytest.raises(OverflowError) as caught:
        _ = open_sync_pool(UNREACHABLE, PoolSettings(checkout_timeout_s=threading.TIMEOUT_MAX + 1))

    # caught keeps the traceback, and with it the pool, so a pool left open would still run its threads here.
    assert caught.value.__traceback__ is not None
    assert _threads_started_since(before) == []


def test_an_interrupted_sync_open_leaves_no_pool_thread_running(monkeypatch: pytest.MonkeyPatch) -> None:
    # The open starts the pool's threads and then waits, so an interrupt raised by the wait, as Ctrl-C would
    # raise it, finds them running. Raising it from the wait leaves the process's signal handlers and timers alone.
    def interrupted_wait(_pool: object, timeout: float = 30.0) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(ConnectionPool, "wait", interrupted_wait)
    before = set(threading.enumerate())
    with pytest.raises(KeyboardInterrupt) as caught:
        _ = open_sync_pool(UNREACHABLE, PoolSettings(checkout_timeout_s=5.0))

    assert caught.value.__traceback__ is not None
    assert _threads_started_since(before) == []


# An open of the async pool that fails or is cancelled closes the pool before the error leaves: no pool task, and so
# no connection attempt, is left running.


def _tasks_started_since(before: set[asyncio.Task[object]]) -> list[str]:
    return [task.get_name() for task in asyncio.all_tasks() if task not in before and not task.done()]


@pytest.mark.anyio
async def test_an_open_cancelled_by_a_cancel_scope_leaves_no_pool_task_running() -> None:
    before = asyncio.all_tasks()
    with anyio.move_on_after(0.2) as scope:
        _ = await open_pool(UNREACHABLE, PoolSettings(checkout_timeout_s=5.0))

    assert scope.cancelled_caught is True
    assert _tasks_started_since(before) == []


@pytest.mark.anyio
async def test_an_open_cancelled_by_wait_for_leaves_no_pool_task_running() -> None:
    before = asyncio.all_tasks()
    with pytest.raises(TimeoutError):
        _ = await asyncio.wait_for(open_pool(UNREACHABLE, PoolSettings(checkout_timeout_s=5.0)), 0.2)

    assert _tasks_started_since(before) == []


@pytest.mark.anyio
async def test_an_open_that_fails_with_another_error_leaves_no_pool_task_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The open starts the pool's tasks and then waits, so an error raised by the wait finds them running.
    async def failing_wait(_pool: object, timeout: float = 30.0) -> None:
        raise RuntimeError("the wait failed")

    monkeypatch.setattr(AsyncConnectionPool, "wait", failing_wait)
    before = asyncio.all_tasks()
    with pytest.raises(RuntimeError, match="the wait failed"):
        _ = await open_pool(UNREACHABLE, PoolSettings(checkout_timeout_s=5.0))

    assert _tasks_started_since(before) == []


@pytest.mark.anyio
async def test_an_open_that_times_out_leaves_no_pool_task_running() -> None:
    before = asyncio.all_tasks()
    with pytest.raises(DbConnectError):
        _ = await open_pool(UNREACHABLE, PoolSettings(checkout_timeout_s=0.2))

    assert _tasks_started_since(before) == []


# The pool configures each new connection in the background. Run inside a transaction, that would show the connection
# idle in a transaction, which a session that looks for the one app transaction would meet.


def _status_at_each_set_config(statuses: list[TransactionStatus]) -> Callable[..., object]:
    """A stand-in for a connection's execute that records the transaction status before each set_config."""

    def record(conn: psycopg.Connection[object] | psycopg.AsyncConnection[object], query: object) -> None:
        if "set_config" in str(query):
            statuses.append(conn.info.transaction_status)

    return record


@pytest.mark.anyio
async def test_the_async_pool_configures_a_connection_outside_a_transaction(
    fresh_db: DbUnderTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    statuses: list[TransactionStatus] = []
    record = _status_at_each_set_config(statuses)
    real_execute = psycopg.AsyncConnection.execute

    async def recording(self: psycopg.AsyncConnection[object], query: object, *args: object, **kwargs: object) -> object:
        _ = record(self, query)
        return await real_execute(self, query, *args, **kwargs)  # pyright: ignore[reportArgumentType, reportCallIssue, reportUnknownVariableType]

    monkeypatch.setattr(psycopg.AsyncConnection, "execute", recording)
    pool = await open_test_pool(fresh_db.app_url, PoolSettings(min_size=1, max_size=1))
    await close_pool(pool)

    assert statuses == [TransactionStatus.IDLE] * 4


def test_the_sync_pool_configures_a_connection_outside_a_transaction(
    fresh_db: DbUnderTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    statuses: list[TransactionStatus] = []
    record = _status_at_each_set_config(statuses)
    real_execute = psycopg.Connection.execute

    def recording(self: psycopg.Connection[object], query: object, *args: object, **kwargs: object) -> object:
        _ = record(self, query)
        return real_execute(self, query, *args, **kwargs)  # pyright: ignore[reportArgumentType, reportCallIssue, reportUnknownVariableType]

    monkeypatch.setattr(psycopg.Connection, "execute", recording)
    with open_test_sync_pool(fresh_db.app_url, PoolSettings(min_size=1, max_size=1)):
        pass

    assert statuses == [TransactionStatus.IDLE] * 4


# A server that cannot tell that a client has gone (the Windows build) refuses any client_connection_check_interval
# but 0. A value outside the setting's range is refused the same way (InvalidParameterValue), so it stands in here.
_REFUSED = "the database server refuses client_connection_check_interval"
_SETTINGS_QUERY = "SELECT current_setting('lock_timeout'), current_setting('client_connection_check_interval')"


@pytest.mark.anyio
async def test_the_async_pool_opens_without_the_client_check_when_the_server_refuses_it(
    fresh_db: DbUnderTest, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(pool_module, "CLIENT_CHECK_S", -1.0)
    pool = await open_test_pool(fresh_db.app_url, PoolSettings(min_size=2, max_size=2))
    try:
        async with pool.connection() as first, pool.connection() as second:
            values = [await (await conn.execute(_SETTINGS_QUERY)).fetchone() for conn in (first, second)]
    finally:
        await close_pool(pool)

    assert values == [("5s", "0"), ("5s", "0")]
    assert caplog.text.count(_REFUSED) == 1


def test_the_sync_pool_opens_without_the_client_check_when_the_server_refuses_it(
    fresh_db: DbUnderTest, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(pool_module, "CLIENT_CHECK_S", -1.0)
    with (
        open_test_sync_pool(fresh_db.app_url, PoolSettings(min_size=2, max_size=2)) as pool,
        pool.connection() as first,
        pool.connection() as second,
    ):
        values = [conn.execute(_SETTINGS_QUERY).fetchone() for conn in (first, second)]

    assert values == [("5s", "0"), ("5s", "0")]
    assert caplog.text.count(_REFUSED) == 1
