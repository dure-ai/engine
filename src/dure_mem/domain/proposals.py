"""What a record's proposal says as a whole: the verdict it is reviewed under, its confidence and the reasons a person
decides it for, in their order. Standard library only.

A record's candidates form one proposal, so each of these is one value for all of them.
"""

import math
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from typing import Literal, get_args

Verdict = Literal["same", "update", "contradict", "new", "deleted"]

# Why a proposal waits for a person: the pending_reason values of change_sets, in the order a proposal's reasons are
# listed in. First what no decision can get past, then an answer of the judge that cannot be trusted, then what kind
# of proposal it is, then its verdict and values, then the scope's policy, and the confidence last.
# reconfirm_superseded marks a proposal that a retract or a delete makes, never the answer to a recorded text.
PendingReason = Literal[
    "gate_failed",
    "judge_inconsistent",
    "reconfirm_superseded",
    "core_requires_human",
    "contradict",
    "deleted_verdict",
    "value_change_gate",
    "auto_mode_off",
    "shared_scope",
    "below_threshold",
]
# Why the proposal made of a recorded text waits: every PendingReason but the one a reconfirm proposal has.
DecisionReason = Literal[
    "gate_failed",
    "judge_inconsistent",
    "core_requires_human",
    "contradict",
    "deleted_verdict",
    "value_change_gate",
    "auto_mode_off",
    "shared_scope",
    "below_threshold",
]

# How confidences are combined: a candidate's confidence is the one the judge stated, and a proposal's is its lowest.
CONFIDENCE_FORMULA_VERSION = "conf-v0"
# A confidence is kept in thousandths.
_CONFIDENCE_STEPS = 1000

# The order a reviewer takes proposals in, and so the verdict a proposal with several is listed under.
REVIEW_ORDER: tuple[Verdict, ...] = ("contradict", "deleted", "update", "same", "new")

_REASON_ORDER: tuple[PendingReason, ...] = get_args(PendingReason)


def primary_verdict(verdicts: Iterable[Verdict]) -> Verdict:
    """The verdict among a proposal's candidates that a reviewer reads first. Raises ValueError for no candidate."""
    found = frozenset(verdicts)
    for verdict in REVIEW_ORDER:
        if verdict in found:
            return verdict
    raise ValueError("a proposal has at least one candidate")


def ordered_reasons(reasons: Iterable[PendingReason]) -> tuple[PendingReason, ...]:
    """reasons, each once, with the one a proposal is listed under first. Raises ValueError for a word that is not a
    reason: it would otherwise be left out without a trace."""
    given = frozenset[str](reasons)
    if unknown := sorted(given - frozenset(_REASON_ORDER)):
        raise ValueError(f"{', '.join(map(repr, unknown))}: not a reason a proposal waits for")
    return tuple(reason for reason in _REASON_ORDER if reason in given)


def kept_confidence(confidence: float) -> float:
    """confidence as a proposal keeps it, to three decimals. It is rounded down: a kept value above the one the judge
    stated could pass a threshold that the stated one does not reach."""
    return math.floor(confidence * _CONFIDENCE_STEPS) / _CONFIDENCE_STEPS


def proposal_confidence(confidences: Iterable[float]) -> float:
    """A proposal's confidence: that of its least certain candidate, as kept_confidence keeps it. Raises ValueError
    for no candidate."""
    lowest = min(confidences, default=None)
    if lowest is None:
        raise ValueError("a proposal has at least one candidate")
    return kept_confidence(lowest)


_SATURDAY = 5


def business_days_waiting(made_at: datetime, read_at: datetime) -> int:
    """How many business days a proposal made at made_at has waited when it is read at read_at: the weekdays after
    the day it was made, up to the day it is read. Days are those of the UTC calendar, and no holiday is known.
    Raises ValueError for a time without a zone."""
    if made_at.tzinfo is None or read_at.tzinfo is None:
        raise ValueError("counting the days a proposal has waited needs times with a zone")
    made, read = made_at.astimezone(UTC).date(), read_at.astimezone(UTC).date()
    waited = max((read - made).days, 0)
    return sum((made + timedelta(days=n)).weekday() < _SATURDAY for n in range(1, waited + 1))
