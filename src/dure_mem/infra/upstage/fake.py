"""LlmPort with fixed answers, for tests and runs without network (E08)."""

from __future__ import annotations

from collections.abc import Sequence

from dure_mem.domain.models import ScopeRef
from dure_mem.errors import LlmUnavailableError
from dure_mem.ports.llm import (
    ExistingKnowledgeBrief,
    ExtractedClaimDraft,
    LlmCallMeta,
    LlmComparisonResult,
)

NEW_UNRELATED = LlmComparisonResult("new", None, 1.0, True, "unrelated")


class FakeLlm:
    """Returns the answers it was built with. Set `error` to make every call fail like the real port."""

    version_tag = "fake@extract-v1+judge-v1"

    def __init__(
        self,
        *,
        claims: Sequence[ExtractedClaimDraft] = (),
        unclaimed: Sequence[str] = (),
        comparison: LlmComparisonResult = NEW_UNRELATED,
        error: LlmUnavailableError | None = None,
    ) -> None:
        self.claims = list(claims)
        self.unclaimed = list(unclaimed)
        self.comparison = comparison
        self.error = error
        self.calls: list[tuple[str, int | None]] = []

    def extract_claims(
        self, raw_text: str, *, scope: ScopeRef, record_id: int | None = None
    ) -> tuple[list[ExtractedClaimDraft], list[str], LlmCallMeta]:
        self.calls.append(("extract", record_id))
        if self.error:
            raise self.error
        return list(self.claims), list(self.unclaimed), LlmCallMeta("fake@extract-v1", 0, 0, 0, 0.0)

    def compare_claim(
        self,
        candidate: ExtractedClaimDraft,
        existing: Sequence[ExistingKnowledgeBrief],
        *,
        scope: ScopeRef,
        record_id: int | None = None,
    ) -> tuple[LlmComparisonResult, LlmCallMeta]:
        self.calls.append(("compare", record_id))
        if self.error:
            raise self.error
        return self.comparison, LlmCallMeta("fake@judge-v1", 0, 0, 0, 0.0)
