"""What a record's proposal says as a whole: the verdict it is reviewed under, its confidence and the reasons a person
decides it for, in their order. Standard library only.

A record's candidates form one proposal, so each of these is one value for all of them.
"""

from collections.abc import Iterable
from typing import Literal, get_args

Verdict = Literal["same", "update", "contradict", "new", "deleted"]

# Why a proposal waits for a person: the pending_reason values of change_sets. reconfirm_superseded marks a proposal
# that a retract or a delete makes, never the answer to a recorded text.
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

# How confidences are combined: a candidate's confidence is the one the judge stated, and a proposal's is its lowest.
CONFIDENCE_FORMULA_VERSION = "conf-v0"

# The order a reviewer takes proposals in, and so the verdict a proposal with several is listed under.
REVIEW_ORDER: tuple[Verdict, ...] = ("contradict", "deleted", "update", "same", "new")

# First what no decision can get past, then an answer of the judge that cannot be trusted, then what kind of proposal
# it is, then its verdict and values, then the scope's policy, and the confidence last.
_REASON_ORDER: tuple[PendingReason, ...] = (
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
)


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
    for word in sorted(given - frozenset(get_args(PendingReason))):
        raise ValueError(f"{word!r} is not a reason a proposal waits for")
    return tuple(reason for reason in _REASON_ORDER if reason in given)


def proposal_confidence(confidences: Iterable[float]) -> float:
    """A proposal's confidence: that of its least certain candidate. Raises ValueError for no candidate."""
    lowest = min(confidences, default=None)
    if lowest is None:
        raise ValueError("a proposal has at least one candidate")
    return lowest
