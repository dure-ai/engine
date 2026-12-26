"""What the memory_record tests share: the HMAC key, a text to record and a stand-in for the step that makes the
proposal."""

from dure_mem.app.candidates import CandidateView
from dure_mem.app.judging import Judged
from dure_mem.app.record_outcome import RecordOutcome
from dure_mem.domain.models import CallerPrincipal, HmacKey

KEY = HmacKey("test-key-1", b"k" * 32)
TEXT = "Deploys stop on Thursdays."


class Proposing:
    """A stand-in for the step that makes the proposal: every judged record needs a decision, on its first
    candidate."""

    def __init__(self) -> None:
        self.seen: list[tuple[CallerPrincipal, Judged]] = []

    async def __call__(self, caller: CallerPrincipal, judged: Judged) -> RecordOutcome:
        self.seen.append((caller, judged))
        draft = judged.candidates[0].candidate.draft
        view = CandidateView(1, draft.claim_text, draft.quote_text, draft.conditions, "new", 0.6, None, None, None)
        return RecordOutcome(
            "needs_decision",
            judged.record_id,
            reason="below_threshold",
            reasons=("below_threshold",),
            change_set_id=9,
            diff_hash="sha256:" + "0" * 64,
            effective_confidence=0.6,
            threshold_used=0.8,
            candidates=(view,),
        )
