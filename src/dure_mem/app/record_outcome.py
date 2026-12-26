"""The memory_record answer: its outcomes, which keys each of them carries, and the answer made of a stored proposal.

It holds no step on a record. The use case that stores and judges a text and the one that makes its proposal both
answer with these values, so neither takes them from the other.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, TypeIs, get_args

from dure_mem.app.candidates import CandidateView, candidate_json, candidate_view
from dure_mem.domain.proposals import DecisionReason
from dure_mem.domain.text_norm import diff_hash_text
from dure_mem.ports.store import Waiting

Outcome = Literal["auto_approved", "needs_decision", "dedup_attached", "queued_for_judging", "no_change"]
# Why a record waits for judging. The LLM's failure reasons are folded into the three a caller can act on.
QueuedReason = Literal["llm_unavailable", "llm_rate_limited", "budget_exceeded"]


@dataclass(frozen=True)
class RecordOutcome:
    """The memory_record answer. Every key is present in every outcome; which hold a value depends on the outcome,
    and construction refuses any other combination."""

    outcome: Outcome
    record_id: int
    reason: QueuedReason | DecisionReason | None = None
    reasons: tuple[str, ...] = ()
    change_set_id: int | None = None
    release_id: int | None = None
    diff_hash: str | None = None
    effective_confidence: float | None = None
    threshold_used: float | None = None
    candidates: tuple[CandidateView, ...] = ()

    def __post_init__(self) -> None:
        if problems := _OUTCOME_RULES[self.outcome](self):
            raise ValueError(f"invalid {self.outcome} outcome: " + "; ".join(problems))

    def to_json(self) -> dict[str, object]:
        return {
            "outcome": self.outcome,
            "reason": self.reason,
            "reasons": list(self.reasons),
            "record_id": self.record_id,
            "change_set_id": self.change_set_id,
            "release_id": self.release_id,
            "diff_hash": self.diff_hash,
            "effective_confidence": self.effective_confidence,
            "threshold_used": self.threshold_used,
            "candidates": [candidate_json(c) for c in self.candidates],
        }


def _confirmed_problems(o: RecordOutcome) -> list[str]:
    return [
        *(
            ["needs release_id, effective_confidence and threshold_used"]
            if None in (o.release_id, o.effective_confidence, o.threshold_used)
            else []
        ),
        *(
            ["carries no proposal and no reason"]
            if (o.change_set_id, o.diff_hash, o.reason) != (None, None, None) or o.reasons
            else []
        ),
        *(["carries no candidates"] if o.candidates else []),
    ]


def _decision_problems(o: RecordOutcome) -> list[str]:
    return [
        *(
            ["needs change_set_id, diff_hash, effective_confidence and candidates"]
            if None in (o.change_set_id, o.diff_hash, o.effective_confidence) or not o.candidates
            else []
        ),
        *(["needs a reason that reasons also lists"] if o.reason is None or o.reason not in o.reasons else []),
        *(
            ["needs a reason that says why a person decides"]
            if o.reason is not None and o.reason not in get_args(DecisionReason)
            else []
        ),
        *(["has no release yet"] if o.release_id is not None else []),
    ]


def _plain_problems(o: RecordOutcome) -> list[str]:
    """dedup_attached, queued_for_judging and no_change: a record and at most a reason or the drop reasons."""
    scores = (o.change_set_id, o.diff_hash, o.release_id, o.effective_confidence, o.threshold_used)
    return [
        *(
            ["carries no proposal, release, scores or candidates"]
            if any(v is not None for v in scores) or o.candidates
            else []
        ),
        *(["carries no reason"] if o.outcome != "queued_for_judging" and o.reason is not None else []),
        *(["lists no reasons"] if o.outcome != "no_change" and o.reasons else []),
    ]


def _queued_problems(o: RecordOutcome) -> list[str]:
    return [
        *_plain_problems(o),
        *(
            ["needs a reason that says why judging waits, or none"]
            if o.reason is not None and o.reason not in get_args(QueuedReason)
            else []
        ),
    ]


_OUTCOME_RULES: dict[Outcome, Callable[[RecordOutcome], list[str]]] = {
    "auto_approved": _confirmed_problems,
    "needs_decision": _decision_problems,
    "dedup_attached": _plain_problems,
    "queued_for_judging": _queued_problems,
    "no_change": _plain_problems,
}


def _is_decision_reason(reason: str) -> TypeIs[DecisionReason]:
    return reason in get_args(DecisionReason)


def decision_answer(waiting: Waiting) -> RecordOutcome:
    """The needs_decision answer for a stored proposal, the same for the request that made it and for the same text
    sent again: every value but the quotes of its targets is the one the store holds. No threshold is named: a
    stored proposal keeps none."""
    proposal = waiting.proposal
    if not _is_decision_reason(proposal.reason):
        raise ValueError(f"{proposal.reason!r} is not a reason a recorded text's proposal waits for")
    return RecordOutcome(
        "needs_decision",
        proposal.record_id,
        reason=proposal.reason,
        reasons=proposal.reasons,
        change_set_id=proposal.change_set_id,
        diff_hash=diff_hash_text(proposal.diff_hmac),
        effective_confidence=proposal.effective_confidence,
        candidates=tuple(candidate_view(item, waiting.target_quotes) for item in proposal.items),
    )


def waiting_answer(record_id: int, waiting: Waiting | None) -> RecordOutcome:
    """The answer for a record that a proposal was made of, from what the store's waiting_of read for it: the
    proposal while it waits, with the quotes of its targets as the store holds them now."""
    if waiting is None:
        # No proposal of the record waits: another request is still making it, or it was closed. The text is
        # answered as one that waits to be judged, so whatever closes a proposal must put its record back to be
        # judged, or answer for it another way.
        return RecordOutcome("queued_for_judging", record_id)
    return decision_answer(waiting)
