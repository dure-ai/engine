"""A proposal's candidate as an answer shows it: the claim and quote table that memory_record and memory_pending both
return. It holds no use case of its own."""

from collections.abc import Mapping
from dataclasses import dataclass

from dure_mem.domain.models import Condition
from dure_mem.domain.proposals import Verdict
from dure_mem.ports.store import ProposalItem


@dataclass(frozen=True)
class CandidateView:
    """One row of the claim and quote table of a proposal."""

    claim_id: int
    claim_text: str
    quote_text: str
    conditions: tuple[Condition, ...]
    verdict: Verdict
    confidence: float
    inconsistency: str | None
    target_revision_id: int | None
    target_quote_text: str | None


def candidate_view(item: ProposalItem, quotes: Mapping[int, str]) -> CandidateView:
    """item as an answer shows it. quotes holds the quote of each target that still has one to show, read for this
    answer."""
    target = item.target_revision_id
    return CandidateView(
        claim_id=item.claim_id,
        claim_text=item.claim_text,
        quote_text=item.quote_text,
        conditions=item.conditions,
        verdict=item.verdict,
        confidence=item.confidence,
        inconsistency=item.inconsistency,
        target_revision_id=target,
        target_quote_text=None if target is None else quotes.get(target),
    )


def candidate_json(candidate: CandidateView) -> dict[str, object]:
    return {
        "claim_id": candidate.claim_id,
        "claim_text": candidate.claim_text,
        "quote_text": candidate.quote_text,
        "conditions": [c.to_json() for c in candidate.conditions],
        "verdict": candidate.verdict,
        "confidence": candidate.confidence,
        "inconsistency": candidate.inconsistency,
        "target_revision_id": candidate.target_revision_id,
        "target_quote_text": candidate.target_quote_text,
    }
