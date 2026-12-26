"""The cost cap that every paid Upstage call is held against while it runs.

The cap stops a runaway caller before it spends past it. What it counts is kept in a BudgetStore: on Postgres
(infra/postgres/llm_budget.py) for a server, so a restart does not reset it and every process on the same API key shares
it, or in memory for a run that has no database.
"""

import hashlib
import logging
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from datetime import UTC, date, datetime
from uuid import UUID, uuid4

import anyio

from dure_mem.config import LLM_BUDGET_ENV
from dure_mem.errors import LlmUnavailableError, StoreError
from dure_mem.ports.budget import BudgetHold, BudgetStore, OverCap, checked_usd

log = logging.getLogger(__name__)


class Reservation:
    """One call's hold on the budget, for the block that makes the call. The block charges it with what the call may
    have cost, once; one that is not charged is released when the block ends."""

    def __init__(self) -> None:
        self._charged_usd: float | None = None

    def charge(self, spent_usd: float) -> None:
        """Count the call at spent_usd in place of its estimate."""
        if self._charged_usd is not None:
            raise RuntimeError("reservation already charged")
        self._charged_usd = spent_usd

    @property
    def spent_usd(self) -> float:
        return 0.0 if self._charged_usd is None else self._charged_usd


class BudgetGuard:
    """Keeps what one API key's calls have cost today, plus what the calls in flight may still cost, within the cap."""

    def __init__(self, cap_usd: float | None, *, api_key: str, store: BudgetStore) -> None:
        """cap_usd comes from LlmSettings, which refuses a cap that is not a finite number >= 0. Without a cap nothing
        is refused for its cost, but calls are counted all the same, so a cap set later the same day includes them."""
        if cap_usd is None:
            # Logged here, not where the setting is read, so a budget built in code without a cap says so too.
            log.warning("%s is not set: LLM calls have no cost cap (development only)", LLM_BUDGET_ENV)
        self._cap_usd = cap_usd
        # The store names the key by its digest. A provider key is long and random, so the digest does not give it away.
        self._key_digest = hashlib.sha256(api_key.encode()).digest()
        self._store = store

    @asynccontextmanager
    async def reserve(self, estimate_usd: float) -> AsyncGenerator[Reservation]:
        """Holds estimate_usd until the block exits, so calls in flight, in this process or another, cannot each pass
        the check and overshoot together. On exit the hold is settled: with what the reservation was charged, or
        nothing.

        Raises LlmUnavailableError before the block runs: "budget_exceeded" when the hold would pass the cap, and
        "llm_error" when the store cannot say. A call the cap cannot see is not sent."""
        hold = await self._held(estimate_usd)
        reservation = Reservation()
        try:
            yield reservation
        finally:
            await self._settle(hold, reservation.spent_usd)

    async def _held(self, estimate_usd: float) -> BudgetHold:
        try:
            held = await self._store.hold(self._key_digest, estimate_usd, self._cap_usd)
        except StoreError as e:
            # Logged, because the caller is told only that the model call failed, which looks like a provider outage.
            log.error("LLM call not sent: the budget could not be read (%s: %s)", type(e).__name__, e)
            raise LlmUnavailableError("llm_error", "the budget store could not be reached; the call was not sent") from e
        if isinstance(held, OverCap):
            raise LlmUnavailableError(
                "budget_exceeded",
                f"committed {held.committed_usd:.6f} + estimate {estimate_usd:.6f} > cap {self._cap_usd:.6f} USD today",
            )
        return held

    async def _settle(self, hold: BudgetHold, spent_usd: float) -> None:
        """A store that fails here is logged and does not replace the call's answer or its error: the call is over. Its
        hold then counts until it expires, and spent_usd is missing from the day's count."""
        try:
            await self._store.settle(hold, spent_usd)
        except StoreError as e:
            log.error("LLM budget not settled: %.6f USD may be uncounted (%s: %s)", spent_usd, type(e).__name__, e)
        except Exception as e:  # noqa: BLE001 - as for the ledger row: a bug here must not drop a paid answer
            # By its class alone: a StoreError's message is written for the log, any other may hold anything.
            log.error("LLM budget not settled: %.6f USD may be uncounted (%s)", spent_usd, type(e).__name__)
        except anyio.get_cancelled_exc_class():
            log.error("LLM budget settling cut off before it was confirmed: %.6f USD may be uncounted", spent_usd)
            raise


def utc_now() -> datetime:
    return datetime.now(UTC)


class MemoryBudgetStore:
    """A BudgetStore in this process's memory, for a run that has no database, such as a one-off script: the cap covers
    that run alone. No method waits on anything, so each is atomic on the event loop, and a hold needs no expiry: it
    goes with the process. It adds floats where Postgres adds decimals, so a sum that lands exactly on the cap can be
    refused here, as 0.1 + 0.2 is against 0.3."""

    def __init__(self, clock: Callable[[], datetime] = utc_now) -> None:
        self._clock = clock
        self._spent: dict[tuple[bytes, date], float] = {}
        self._held: dict[UUID, tuple[BudgetHold, float]] = {}

    @property
    def spent_usd(self) -> float:
        """What every settled call has cost, over all keys and days."""
        return sum(self._spent.values())

    @property
    def reserved_usd(self) -> float:
        """What is held for the calls in flight, over all keys."""
        return sum(estimate for _, estimate in self._held.values())

    async def hold(self, key_digest: bytes, estimate_usd: float, cap_usd: float | None) -> BudgetHold | OverCap:
        estimate_usd = checked_usd("estimate_usd", estimate_usd)
        hold = BudgetHold(uuid4(), key_digest, self._clock().astimezone(UTC).date())
        day = (key_digest, hold.utc_day)
        in_flight = sum(usd for other, usd in self._held.values() if (other.key_digest, other.utc_day) == day)
        committed = self._spent.get(day, 0.0) + in_flight
        if cap_usd is not None and committed + estimate_usd > cap_usd:
            return OverCap(committed)
        self._held[hold.hold_id] = (hold, estimate_usd)
        return hold

    async def settle(self, hold: BudgetHold, spent_usd: float) -> None:
        spent_usd = checked_usd("spent_usd", spent_usd)
        del self._held[hold.hold_id]
        day = (hold.key_digest, hold.utc_day)
        self._spent[day] = self._spent.get(day, 0.0) + spent_usd
