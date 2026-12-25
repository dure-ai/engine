"""The cost cap's guard: what it refuses, that a reservation is charged once or released, and what it does when the
store that keeps its counts fails. The stores themselves are tested in tests/test_llm_budget.py."""

import hashlib
import logging
from typing import override

import anyio
import pytest

from dure_mem.config import LlmSettings
from dure_mem.errors import LlmUnavailableError, StoreUnavailableError
from dure_mem.infra.upstage.budget import BudgetGuard, MemoryBudgetStore
from dure_mem.ports.budget import BudgetHold, OverCap
from tests.solar_doubles import cancel_when_blocked

pytestmark = pytest.mark.anyio

NO_CAP_WARNING = "DURE_LLM_BUDGET_USD is not set: LLM calls have no cost cap (development only)"


def guarded(cap: float | None, store: MemoryBudgetStore | None = None) -> tuple[BudgetGuard, MemoryBudgetStore]:
    counts = MemoryBudgetStore() if store is None else store
    return BudgetGuard(cap, api_key="test-key", store=counts), counts


async def test_a_reservation_over_the_cap_is_refused_and_holds_nothing():
    guard, counts = guarded(1.0)
    with pytest.raises(LlmUnavailableError) as e:
        async with guard.reserve(1.5):
            pass
    assert e.value.reason == "budget_exceeded"
    assert counts.reserved_usd == 0


async def test_a_reservation_up_to_the_cap_is_held_until_the_block_ends():
    guard, counts = guarded(1.0)
    async with guard.reserve(1.0):
        assert counts.reserved_usd == 1.0
    assert (counts.spent_usd, counts.reserved_usd) == (0.0, 0.0)


async def test_reservations_in_flight_count_against_the_cap_together():
    guard, counts = guarded(1.0)
    async with guard.reserve(0.6):
        with pytest.raises(LlmUnavailableError):
            async with guard.reserve(0.6):
                pass
    assert counts.reserved_usd == 0


async def test_a_charged_reservation_counts_its_cost_once_and_is_not_released():
    guard, counts = guarded(None)
    async with guard.reserve(1.0) as reservation:
        reservation.charge(0.5)
    assert (counts.spent_usd, counts.reserved_usd) == (0.5, 0.0)


async def test_a_reservation_is_charged_once():
    guard, counts = guarded(None)
    async with guard.reserve(1.0) as reservation:
        reservation.charge(0.5)
        with pytest.raises(RuntimeError):
            reservation.charge(0.5)
    assert counts.spent_usd == 0.5


async def test_a_block_that_fails_after_its_charge_keeps_the_charge():
    guard, counts = guarded(None)
    with pytest.raises(ZeroDivisionError):
        async with guard.reserve(1.0) as reservation:
            reservation.charge(0.5)
            raise ZeroDivisionError
    assert (counts.spent_usd, counts.reserved_usd) == (0.5, 0.0)


async def test_what_was_spent_counts_against_the_next_reservation():
    guard, _ = guarded(1.0)
    async with guard.reserve(0.5) as reservation:
        reservation.charge(0.8)
    with pytest.raises(LlmUnavailableError):
        async with guard.reserve(0.5):
            pass


async def test_the_store_is_given_the_keys_digest_and_not_the_key():
    digests: list[bytes] = []

    class Keeping(MemoryBudgetStore):
        @override
        async def hold(self, key_digest: bytes, estimate_usd: float, cap_usd: float | None) -> BudgetHold | OverCap:
            digests.append(key_digest)
            return await super().hold(key_digest, estimate_usd, cap_usd)

    guard, _ = guarded(1.0, Keeping())
    async with guard.reserve(0.5):
        pass
    assert digests == [hashlib.sha256(b"test-key").digest()]


# A store that fails


class Failing(MemoryBudgetStore):
    """Fails to hold, or to settle, as Postgres does when it is gone."""

    def __init__(self, *, on: str) -> None:
        super().__init__()
        self._on = on

    @override
    async def hold(self, key_digest: bytes, estimate_usd: float, cap_usd: float | None) -> BudgetHold | OverCap:
        if self._on == "hold":
            raise StoreUnavailableError("no database connection became free in time", retryable=True)
        return await super().hold(key_digest, estimate_usd, cap_usd)

    @override
    async def settle(self, hold: BudgetHold, spent_usd: float) -> None:
        raise StoreUnavailableError("the database connection was lost", retryable=False)


@pytest.mark.parametrize("cap", [None, 1.0], ids=["no-cap", "cap"])
async def test_a_call_is_refused_when_the_store_cannot_say_what_is_left(
    caplog: pytest.LogCaptureFixture, cap: float | None
):
    """As a provider failure, which the caller may retry, and not as the cap, which it may not. The log tells the
    operator that it was the store."""
    guard, _ = guarded(cap, Failing(on="hold"))
    entered = False
    caplog.clear()  # of the warning that there is no cap
    with caplog.at_level(logging.ERROR), pytest.raises(LlmUnavailableError) as e:
        async with guard.reserve(0.5):
            entered = True
    assert e.value.reason == "llm_error"
    assert entered is False
    [record] = caplog.records
    assert record.getMessage() == (
        "LLM call not sent: the budget could not be read"
        " (StoreUnavailableError: no database connection became free in time)"
    )


async def test_a_store_that_fails_to_settle_does_not_fail_the_call_and_logs_the_cost(caplog: pytest.LogCaptureFixture):
    guard, _ = guarded(1.0, Failing(on="settle"))
    with caplog.at_level(logging.ERROR):
        async with guard.reserve(0.5) as reservation:
            reservation.charge(0.25)
    [record] = caplog.records
    assert record.getMessage() == (
        "LLM budget not settled: 0.250000 USD may be uncounted"
        " (StoreUnavailableError: the database connection was lost)"
    )


async def test_a_store_that_fails_to_settle_keeps_the_error_of_the_block():
    guard, _ = guarded(1.0, Failing(on="settle"))
    with pytest.raises(ZeroDivisionError):
        async with guard.reserve(0.5):
            raise ZeroDivisionError


async def test_a_settle_that_is_cut_off_logs_the_cost_and_lets_the_cancel_on(caplog: pytest.LogCaptureFixture):
    class Stalled(MemoryBudgetStore):
        @override
        async def settle(self, hold: BudgetHold, spent_usd: float) -> None:
            await anyio.sleep_forever()

    guard, _ = guarded(1.0, Stalled())

    async def call() -> None:
        async with guard.reserve(0.5) as reservation:
            reservation.charge(0.25)

    with caplog.at_level(logging.ERROR):
        await cancel_when_blocked(call)  # fails unless the cancel leaves the call
    assert [r.getMessage() for r in caplog.records] == [
        "LLM budget settling cut off before it was confirmed: 0.250000 USD may be uncounted"
    ]


# Without a cap


async def test_a_budget_without_a_cap_says_so(caplog: pytest.LogCaptureFixture):
    with caplog.at_level(logging.WARNING):
        guarded(None)
    assert [r.getMessage() for r in caplog.records] == [NO_CAP_WARNING]


@pytest.mark.parametrize("cap", [0.0, 1.0])
async def test_a_budget_with_a_cap_does_not_warn(caplog: pytest.LogCaptureFixture, cap: float):
    with caplog.at_level(logging.WARNING):
        guarded(cap)
    assert caplog.records == []


@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
async def test_startup_without_a_budget_logs_one_warning_naming_the_variable(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, value: str | None
):
    monkeypatch.setenv("UPSTAGE_API_KEY", "test-key")
    if value is None:
        monkeypatch.delenv("DURE_LLM_BUDGET_USD", raising=False)
    else:
        monkeypatch.setenv("DURE_LLM_BUDGET_USD", value)
    with caplog.at_level(logging.WARNING):
        guarded(LlmSettings.from_env().budget_usd)
    assert [r.getMessage() for r in caplog.records] == [NO_CAP_WARNING]
