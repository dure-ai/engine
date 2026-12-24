"""finish_shielded and write_bound_s: a write for an attempt that already happened runs to its end although its caller
is cancelled, within a bound larger than every wait inside it. And what the entry audit, one of its callers, logs when
its write is cut at the bound: the row it was writing is lost, and only the log can say so."""

import logging
from typing import override

import anyio
import anyio.lowlevel
import pytest
from psycopg_pool import AsyncConnectionPool

from dure_mem.config import PoolSettings
from dure_mem.domain.models import CallerPrincipal
from dure_mem.errors import StoreUnavailableError
from dure_mem.infra.postgres import entry_audit
from dure_mem.infra.postgres.connection_type import AsyncConnection
from dure_mem.infra.postgres.entry_audit import pg_entry_audit
from dure_mem.infra.postgres.session import SETTLE_S, finish_shielded, write_bound_s
from dure_mem.infra.postgres.uow import PgStore
from dure_mem.ports.audit import SCOPE_REFUSAL, AuditPort
from tests.store_db import short_write_bound

pytestmark = pytest.mark.anyio


async def test_a_write_that_finishes_in_time_returns() -> None:
    done: list[str] = []

    async def write() -> None:
        await anyio.lowlevel.checkpoint()
        done.append("written")

    await finish_shielded(write, bound_s=1.0, what="the row")

    assert done == ["written"]


async def test_a_cancel_meanwhile_reaches_the_caller_once_the_write_is_done() -> None:
    reached: list[str] = []

    async def write() -> None:
        await anyio.sleep(0.1)
        reached.append("written")

    with anyio.CancelScope() as scope:
        scope.cancel()
        await finish_shielded(write, bound_s=1.0, what="the row")
        reached.append("returned")
        await anyio.sleep(1)
        reached.append("not cancelled")

    assert scope.cancelled_caught
    assert reached == ["written", "returned"]


async def test_a_write_past_its_bound_is_cut_and_is_not_retryable() -> None:
    reached: list[str] = []

    async def write() -> None:
        await anyio.sleep(5)
        reached.append("written")

    with pytest.raises(StoreUnavailableError) as caught:
        await finish_shielded(write, bound_s=0.05, what="the row")

    assert reached == []
    assert (str(caught.value), caught.value.retryable) == ("the row did not finish within 0.05 s", False)


async def test_a_pending_cancel_wins_over_a_write_past_its_bound() -> None:
    async def write() -> None:
        await anyio.sleep(5)

    with anyio.move_on_after(0.01) as scope:
        await finish_shielded(write, bound_s=0.1, what="the row")

    assert scope.cancelled_caught


def test_the_bound_with_the_default_settings_outlasts_every_wait_inside_it() -> None:
    """With the defaults the checkout times out at 5 s and a statement, its lock waits included, at 30 s; the bound
    must be longer than the checkout and every statement together, so each ends as its own error and a slow but
    healthy write is kept."""
    defaults = PoolSettings()
    assert (defaults.checkout_timeout_s, defaults.statement_timeout_s, SETTLE_S) == (5.0, 30.0, 5.0)
    assert write_bound_s(defaults, statements=1) == 5.0 + 30.0 + 5.0
    assert write_bound_s(defaults, statements=2) == 5.0 + 2 * 30.0 + 5.0


# The entry audit row cut at its bound


class StalledPool(AsyncConnectionPool[AsyncConnection]):
    """A pool that never hands out a connection and never times the checkout out, as a database that stopped
    answering: only the bound of the write ends the wait."""

    def __init__(self) -> None:
        super().__init__("", open=False)

    @override
    async def getconn(self, timeout: float | None = None) -> AsyncConnection:
        await anyio.sleep_forever()
        raise AssertionError("unreachable")


def _never_committed() -> None:
    raise AssertionError("a write on a stalled pool cannot commit")


BOB = CallerPrincipal("acme", "bob", "core", "member", "human", frozenset({"memory:read"}))
# How the line for BOB's refused memory_policy call starts, whatever lost the row.
BOB_ROW_LOST = "entry audit row lost: tool=memory_policy org=acme principal=bob result=rejected_scope"


@pytest.fixture
def stalled_audit(monkeypatch: pytest.MonkeyPatch) -> AuditPort:
    """The entry audit on a store whose pool is stalled, with its bound cut short."""
    monkeypatch.setattr(entry_audit, "write_bound_s", short_write_bound)
    store = PgStore(StalledPool(), transaction_timeout_s=30.0, write_committed=_never_committed)
    return pg_entry_audit(store, PoolSettings())


def _entry_audit_errors(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if (record.name, record.levelno) == ("dure_mem.infra.postgres.entry_audit", logging.ERROR)
    ]


async def test_an_audit_row_cut_at_its_bound_is_logged_as_lost_with_its_store_error(
    stalled_audit: AuditPort, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.ERROR), pytest.raises(StoreUnavailableError):
        await stalled_audit(BOB, "memory_policy", SCOPE_REFUSAL)

    assert _entry_audit_errors(caplog) == [f"{BOB_ROW_LOST} (StoreUnavailableError, sqlstate None)"]


async def test_an_audit_row_cut_at_its_bound_in_a_cancelled_request_is_logged_as_lost_and_the_cancel_goes_on(
    stalled_audit: AuditPort, caplog: pytest.LogCaptureFixture
) -> None:
    """finish_shielded lets a pending cancel win once the bound runs out, so the cancel, not a StoreError, leaves the
    audit: without the line, the refusal would have neither its row nor a trace in the log."""
    reached: list[str] = []

    with caplog.at_level(logging.ERROR), anyio.CancelScope() as scope:
        scope.cancel()
        await stalled_audit(BOB, "memory_policy", SCOPE_REFUSAL)
        reached.append("returned")

    assert scope.cancelled_caught
    assert reached == []
    assert _entry_audit_errors(caplog) == [f"{BOB_ROW_LOST} (cancelled before the write was confirmed)"]
