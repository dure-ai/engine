"""LlmPort with fixed answers, for tests and runs without network."""

from collections.abc import Sequence

from dure_mem.domain.models import ScopeRef
from dure_mem.errors import LlmFailureReason, LlmUnavailableError
from dure_mem.ports.ledger import TokenUsage
from dure_mem.ports.llm import (
    Comparison,
    ExistingKnowledgeBrief,
    ExtractedClaimDraft,
    Extraction,
    LlmCallMeta,
    LlmComparisonResult,
)

_FAKE_META = LlmCallMeta("fake", TokenUsage(0, 0), 0.0)

NEW_UNRELATED = LlmComparisonResult(
    verdict="new",
    target_revision_id=None,
    verbalized_confidence=1.0,
    inconsistency=None,
    conditions_preserved=True,
    rationale_code="unrelated",
)


class FakeLlm:
    """Returns the answers it was built with. Set `fail_with` to make every call fail like the real port."""

    version_tag = "fake"

    def __init__(
        self,
        *,
        claims: Sequence[ExtractedClaimDraft] = (),
        unclaimed: Sequence[str] = (),
        comparison: LlmComparisonResult = NEW_UNRELATED,
        fail_with: LlmFailureReason | None = None,
    ) -> None:
        self._extraction = Extraction(tuple(claims), tuple(unclaimed), _FAKE_META)
        self._comparison = Comparison(comparison, _FAKE_META)
        self._fail_with: LlmFailureReason | None = fail_with
        self.calls: list[tuple[str, int | None]] = []

    def _fail_if_set(self) -> None:
        # A new exception each time: re-raising one object grows its traceback with every raise.
        if self._fail_with is not None:
            raise LlmUnavailableError(self._fail_with, "fake")

    async def extract_claims(
        self, raw_text: str, *, previous_text: str | None, scope: ScopeRef, record_id: int | None = None
    ) -> Extraction:
        self.calls.append(("extract", record_id))
        self._fail_if_set()
        return self._extraction

    async def compare_claim(
        self,
        candidate: ExtractedClaimDraft,
        existing: Sequence[ExistingKnowledgeBrief],
        *,
        scope: ScopeRef,
        record_id: int | None = None,
    ) -> Comparison:
        self.calls.append(("compare", record_id))
        self._fail_if_set()
        return self._comparison
