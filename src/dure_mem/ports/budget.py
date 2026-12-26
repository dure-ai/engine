"""Budget port: where the LLM cost cap keeps what it counts, so that every process on one API key shares one cap.

The cap covers one UTC day of one key. Against it count what the day's calls have cost and, for each call still in
flight, the estimate held for it. The counts are an internal measurement that stops a runaway caller, not billing.
"""

import math
from dataclasses import dataclass
from datetime import date
from typing import Protocol
from uuid import UUID


@dataclass(frozen=True)
class BudgetHold:
    """One call's estimate, counted against the cap until settle. The call counts on utc_day, the day it was held,
    also when it ends after midnight."""

    hold_id: UUID
    key_digest: bytes
    utc_day: date


@dataclass(frozen=True)
class OverCap:
    """The refusal of a hold: with it, the day's count would pass the cap. committed_usd is the count without it."""

    committed_usd: float


def checked_usd(name: str, usd: float) -> float:
    """usd, or a ValueError when it is not an amount: a finite number >= 0. NaN compares false with everything, so one
    in the counts would switch the cap off."""
    if not (math.isfinite(usd) and usd >= 0):
        raise ValueError(f"{name} must be a finite number >= 0, got {usd!r}")
    return usd


class BudgetStore(Protocol):
    """Every implementation keeps the counts of each key_digest apart. A database failure leaves as a StoreError. An
    estimate or a cost that is not an amount (checked_usd) is a ValueError, and changes nothing."""

    async def hold(self, key_digest: bytes, estimate_usd: float, cap_usd: float | None) -> BudgetHold | OverCap:
        """Count estimate_usd against today's cap, unless that would pass cap_usd; None never refuses. Checking and
        counting are one step for every process on the store, so two calls cannot both take the last of the cap. When
        this raises, a cancel included, nothing is held, unless the outcome of its write is unknown or the hold could
        not be released again; a hold nobody settles stops counting after a bound."""
        ...

    async def settle(self, hold: BudgetHold, spent_usd: float) -> None:
        """Swap hold for what its call cost, 0.0 when nothing was billed. The call has already happened, so this
        finishes although the caller is cancelled meanwhile, within a bound of its own. The cost counts also when the
        hold has stopped counting already. Call it once per hold."""
        ...
