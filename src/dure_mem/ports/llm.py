"""LLM port (design v1.3 11.4 section 2), copied from the spec."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from dure_mem.domain.models import ScopeRef

Verdict = Literal["same", "update", "contradict", "new", "deleted"]


@dataclass(frozen=True)
class Condition:
    """One condition or exception. Solar strict mode has no free-key objects, so this is an array item (13.5)."""

    key: str
    value: str
    quote_text: str  # the gate checks that this fragment is in the source text


@dataclass(frozen=True)
class ExtractedClaimDraft:
    claim_text: str
    quote_text: str  # the engine, not the LLM, finds quote_start/end in the source
    conditions: tuple[Condition, ...]


@dataclass(frozen=True)
class ExistingKnowledgeBrief:
    revision_id: int
    claim_text: str
    quote_text: str
    conditions: tuple[Condition, ...]


@dataclass(frozen=True)
class LlmComparisonResult:
    verdict: Verdict
    target_revision_id: int | None
    verbalized_confidence: float  # 0.0 ~ 1.0, no logprobs
    conditions_preserved: bool
    rationale_code: str  # a 13.5 enum value, not free text
    # Not in 11.4 yet. 13.3 judge inconsistency: verdict and target disagree. The values above stay as the judge gave
    # them; the pipeline routes the candidate to judge_inconsistent (and blanks the target for unread_target).
    inconsistency: Literal["new_with_target", "missing_target", "unread_target"] | None = None


@dataclass(frozen=True)
class LlmCallMeta:
    model_version: str  # "<pinned model id>@<prompt id>", e.g. solar-mini-4-5-261203@judge-v1
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    estimated_usd: float



class LlmPort(Protocol):
    """Extracts candidates and judges them against current knowledge (5 values).
    Raises LlmUnavailableError on failure, which sends the record to judging_pending."""

    @property
    def version_tag(self) -> str: ...

    def extract_claims(
        self, raw_text: str, *, scope: ScopeRef, record_id: int | None = None
    ) -> tuple[list[ExtractedClaimDraft], list[str], LlmCallMeta]:
        """(extracted claims, sentences no claim used, call meta)."""
        ...

    def compare_claim(
        self,
        candidate: ExtractedClaimDraft,
        existing: Sequence[ExistingKnowledgeBrief],
        *,
        scope: ScopeRef,
        record_id: int | None = None,
    ) -> tuple[LlmComparisonResult, LlmCallMeta]:
        """5-value verdict and verbalized confidence against current knowledge in the same scope."""
        ...
