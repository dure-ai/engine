"""The in-process budget: reservations against the cap, charged once or released."""

import logging

import pytest

from dure_mem.config import LlmSettings
from dure_mem.errors import LlmUnavailableError
from dure_mem.infra.upstage.budget import BudgetGuard

NO_CAP_WARNING = "DURE_LLM_BUDGET_USD is not set: LLM calls have no cost cap (development only)"


def test_a_reservation_over_the_cap_is_refused_and_holds_nothing():
    guard = BudgetGuard(1.0)
    with pytest.raises(LlmUnavailableError) as e, guard.reserve(1.5):
        pass
    assert e.value.reason == "budget_exceeded"
    assert guard.reserved_usd == 0


def test_a_reservation_up_to_the_cap_is_held_until_the_block_ends():
    guard = BudgetGuard(1.0)
    with guard.reserve(1.0):
        assert guard.reserved_usd == 1.0
    assert (guard.spent_usd, guard.reserved_usd) == (0.0, 0.0)


def test_reservations_in_flight_count_against_the_cap_together():
    guard = BudgetGuard(1.0)
    with guard.reserve(0.6), pytest.raises(LlmUnavailableError), guard.reserve(0.6):
        pass
    assert guard.reserved_usd == 0


def test_a_charged_reservation_counts_its_cost_once_and_is_not_released():
    guard = BudgetGuard(None)
    with guard.reserve(1.0) as held:
        held.charge(0.5)
        assert (guard.spent_usd, guard.reserved_usd) == (0.5, 0.0)
    assert (guard.spent_usd, guard.reserved_usd) == (0.5, 0.0)


def test_a_reservation_is_charged_once():
    guard = BudgetGuard(None)
    with guard.reserve(1.0) as held:
        held.charge(0.5)
        with pytest.raises(RuntimeError):
            held.charge(0.5)
    assert guard.spent_usd == 0.5


def test_what_was_spent_counts_against_the_next_reservation():
    guard = BudgetGuard(1.0)
    with guard.reserve(0.5) as held:
        held.charge(0.8)
    with pytest.raises(LlmUnavailableError), guard.reserve(0.5):
        pass


def test_a_budget_without_a_cap_says_so(caplog: pytest.LogCaptureFixture):
    with caplog.at_level(logging.WARNING):
        BudgetGuard(None)
    assert [r.getMessage() for r in caplog.records] == [NO_CAP_WARNING]


@pytest.mark.parametrize("cap", [0.0, 1.0])
def test_a_budget_with_a_cap_does_not_warn(caplog: pytest.LogCaptureFixture, cap: float):
    with caplog.at_level(logging.WARNING):
        BudgetGuard(cap)
    assert caplog.records == []


@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
def test_startup_without_a_budget_logs_one_warning_naming_the_variable(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, value: str | None
):
    monkeypatch.setenv("UPSTAGE_API_KEY", "test-key")
    if value is None:
        monkeypatch.delenv("DURE_LLM_BUDGET_USD", raising=False)
    else:
        monkeypatch.setenv("DURE_LLM_BUDGET_USD", value)
    with caplog.at_level(logging.WARNING):
        BudgetGuard(LlmSettings.from_env().budget_usd)
    assert [r.getMessage() for r in caplog.records] == [NO_CAP_WARNING]
