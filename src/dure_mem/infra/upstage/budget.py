"""The in-process budget that every paid Upstage call is held against while it runs.

The budget is an internal measurement of what the calls cost, kept so a runaway caller stops before it spends past
the cap; it is not billing. It lives in process memory: a second process has its own, and a restart counts from
zero again. Every method runs on the event loop and none awaits, so each is atomic without a lock.
"""

import logging
from collections.abc import Callable, Generator
from contextlib import contextmanager

from dure_mem.config import LLM_BUDGET_ENV
from dure_mem.errors import LlmUnavailableError

log = logging.getLogger(__name__)


class Reservation:
    """One call's hold on the budget. It closes once: charged with what the call may have cost, or released. A charge
    after the reservation closed raises; a release after a charge does nothing, so the guard can release in a finally
    whatever happened before."""

    def __init__(self, close: Callable[[float], None]) -> None:
        """close settles the hold with the USD spent: the guard's own arithmetic for this reservation."""
        self._close: Callable[[float], None] | None = close  # None once closed

    def charge(self, spent_usd: float) -> None:
        """Swap the estimate for spent_usd, so the call counts once, at its cost."""
        self._closing()(spent_usd)

    def release(self) -> None:
        """Give the estimate back unspent. Does nothing once the reservation is charged."""
        if self._close is not None:
            self._closing()(0.0)

    def _closing(self) -> Callable[[float], None]:
        close = self._close
        if close is None:
            raise RuntimeError("reservation already closed")
        self._close = None
        return close


class BudgetGuard:
    """Keeps spent plus held reservations within the cap. One instance per API key, shared by every client on it."""

    def __init__(self, cap_usd: float | None) -> None:
        """cap_usd comes from LlmSettings, which refuses a cap that is not a finite number >= 0."""
        if cap_usd is None:
            # Logged here, not where the setting is read, so a budget built in code without a cap says so too.
            log.warning("%s is not set: LLM calls have no cost cap (development only)", LLM_BUDGET_ENV)
        self._cap_usd = cap_usd
        self._spent = 0.0
        self._reserved = 0.0

    @property
    def cap_usd(self) -> float | None:
        return self._cap_usd

    @property
    def spent_usd(self) -> float:
        return self._spent

    @property
    def reserved_usd(self) -> float:
        return self._reserved

    @contextmanager
    def reserve(self, estimate_usd: float) -> Generator[Reservation]:
        """Holds estimate_usd until the block exits, so calls in flight cannot each pass the check and overshoot
        together. Raises LlmUnavailableError("budget_exceeded") when the hold would pass the cap. On exit the
        reservation is released, unless it was charged."""
        committed = self._spent + self._reserved
        if self._cap_usd is not None and committed + estimate_usd > self._cap_usd:
            raise LlmUnavailableError(
                "budget_exceeded",
                f"committed {committed:.6f} + estimate {estimate_usd:.6f} > cap {self._cap_usd:.6f} USD",
            )
        self._reserved += estimate_usd

        def close(spent_usd: float) -> None:
            self._reserved -= estimate_usd
            self._spent += spent_usd

        reservation = Reservation(close)
        try:
            yield reservation
        finally:
            reservation.release()
