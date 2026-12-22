"""memory_record up to judging: store the text once, extract candidates and keep those whose quotes are in it.

The record is stored and committed before the LLM is called, so no transaction waits on the network, and a failed
call leaves the record in judging_pending rather than losing it. While a request works on a collected record it holds
a lease on it. Once the lease has run out, whether its request stopped (a crash, a database error after the record
committed) or is only slow, the next request for the same text takes the record over, and the earlier request's
writes change nothing from then on. A request that is cancelled (the time limit, a client that went away) ends its
lease itself, so the next request does not wait for it to run out. Judging the kept candidates against current
knowledge is the next step; record() hands them over as an Admitted.
"""

import logging
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from typing import Literal, TypeIs, get_args

import anyio

from dure_mem.domain.access import WRITE_SCOPE, may_write, own_scope
from dure_mem.domain.gates import conditions_quoted, quote_span
from dure_mem.domain.models import CallerPrincipal, HmacKey, ScopeRef, ScopeType
from dure_mem.domain.text_norm import content_hmac, fold_whitespace, nfc, quote_norm_hmac
from dure_mem.errors import DureError, LlmUnavailableError, NoTimeForCallError
from dure_mem.ports.audit import ROLE_REFUSAL, SCOPE_REFUSAL, AuditPort, EntryRefusal
from dure_mem.ports.llm import Condition, ExtractedClaimDraft, LlmPort, Verdict
from dure_mem.ports.store import Lease, LiveRecord, NewRecord, StorePort

logger = logging.getLogger(__name__)

TOOL = "memory_record"
MAX_TEXT_CHARS = 65536

Outcome = Literal["auto_approved", "needs_decision", "dedup_attached", "queued_for_judging", "no_change"]
# Why a record waits for judging. The LLM's failure reasons are folded into the three a caller can act on.
QueuedReason = Literal["llm_unavailable", "llm_rate_limited", "budget_exceeded"]
# Why a proposal needs a person. The store's reconfirm_superseded is not one of these: it marks a proposal that a
# retract or a delete creates, never the answer to a recorded text.
DecisionReason = Literal[
    "gate_failed",
    "core_requires_human",
    "contradict",
    "deleted_verdict",
    "value_change_gate",
    "auto_mode_off",
    "shared_scope",
    "below_threshold",
    "judge_inconsistent",
]
# Why a candidate was dropped before judging. no_change lists these in reasons.
DropReason = Literal["quote_not_found", "suppressed_quote"]

# Read by a failure reason and by the code a record stores, which is plain text.
_QUEUED_REASON: Mapping[str, QueuedReason] = {
    "budget_exceeded": "budget_exceeded",
    "llm_rate_limited": "llm_rate_limited",
    "llm_error": "llm_unavailable",
    "invalid_response": "llm_unavailable",
}


@dataclass(frozen=True)
class CandidateView:
    """One row of the claim and quote table a needs_decision answer shows."""

    claim_id: int
    claim_text: str
    quote_text: str
    conditions: tuple[Condition, ...]
    verdict: Verdict
    confidence: float
    inconsistency: str | None
    target_revision_id: int | None
    target_quote_text: str | None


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
            "candidates": [_candidate_json(c) for c in self.candidates],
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


def _candidate_json(candidate: CandidateView) -> dict[str, object]:
    return {
        "claim_id": candidate.claim_id,
        "claim_text": candidate.claim_text,
        "quote_text": candidate.quote_text,
        "conditions": [{"key": c.key, "value": c.value, "quote_text": c.quote_text} for c in candidate.conditions],
        "verdict": candidate.verdict,
        "confidence": candidate.confidence,
        "inconsistency": candidate.inconsistency,
        "target_revision_id": candidate.target_revision_id,
        "target_quote_text": candidate.target_quote_text,
    }


@dataclass(frozen=True)
class GatedCandidate:
    """A candidate whose quote is in the text and not suppressed. quote_start and quote_end index the stored text, and
    draft's quote_text is what the stored text has there; its other strings are in NFC like the text.
    conditions_quoted is False when a condition's quote is not in the text: the candidate is still judged, so a
    person sees what it would change, but it fails the gate (gate_failed)."""

    draft: ExtractedClaimDraft
    quote_start: int
    quote_end: int
    quote_norm_hmac: bytes
    conditions_quoted: bool


@dataclass(frozen=True)
class Admitted:
    """A stored record with candidates left to judge. The record stays collected until judging ends; judging writes
    its result with lease, and writes nothing once another request has taken the record over."""

    lease: Lease
    scope: ScopeRef
    text: str
    candidates: tuple[GatedCandidate, ...]
    unclaimed_sentences: tuple[str, ...]

    @property
    def record_id(self) -> int:
        return self.lease.record_id


@dataclass
class LeaseHold:
    """The leases one request may hold on its record, the newest first. A write that sets a lease (the claim, a
    renewal) notes it inside its transaction, before the COMMIT, so a cancel that arrives during that COMMIT can
    still end it: holding releases whichever of these the record holds, and a lease whose COMMIT did not go through
    matches nothing, so the one held before it is released instead. Mutable on purpose: it carries what a
    transaction set out of a block that a cancel leaves."""

    leases: tuple[Lease, ...] = ()

    def note(self, lease: Lease) -> None:
        self.leases = (lease, *self.leases)


# How long a cancelled request may spend ending its record's lease before the cancel goes on. The write's own commit
# gets the store's bound, session.SETTLE_S, once the cancel has arrived, so a stalled database can hold the cancel for
# up to about RELEASE_S + SETTLE_S, 10 s with the defaults, plus however long the pool's own lock is held.
RELEASE_S = 5.0


def _write_refusal(caller: CallerPrincipal, kind: ScopeType) -> EntryRefusal | None:
    """Why caller may not write to their own scope of this kind, or None when they may: the entry's refusal rows, with
    a message that names the scope or the role. A missing scope is reported before the role."""
    if WRITE_SCOPE[kind] not in caller.scopes:
        return replace(SCOPE_REFUSAL, message=f"writing to the {kind} scope needs {WRITE_SCOPE[kind]}")
    if not may_write(caller, kind):
        return replace(ROLE_REFUSAL, message=f"the {caller.role} role may not write to the {kind} scope")
    return None


class IngestService:
    def __init__(self, store: StorePort, llm: LlmPort, audit: AuditPort, key: HmacKey) -> None:
        self._store: StorePort = store
        self._llm: LlmPort = llm
        self._audit: AuditPort = audit
        self._key: HmacKey = key

    async def record(
        self, caller: CallerPrincipal, text: str, *, scope_type: str = "team", external_doc_id: str | None = None
    ) -> RecordOutcome | Admitted:
        """Store text once in caller's own scope of scope_type and run it up to judging.

        Raises DureError: INVALID_ARGUMENT for an unknown scope type or a text that is blank or too long,
        INSUFFICIENT_SCOPE or PERMISSION_DENIED (both audited) for a scope the caller may not write, and
        SUPPRESSED_CONTENT for a text that was deleted from this scope. A refused call stores nothing.
        NOT_ENOUGH_TIME when the request has too little time left for the extraction call: the text is stored, its
        record stays collected with its lease ended, and the same call may be sent again.
        """
        scope = await self._target(caller, scope_type)
        stored = _checked_text(text, external_doc_id)
        new_record = NewRecord(scope, caller.principal_id, b"", self._key.key_id, stored, external_doc_id)
        # The claim runs inside holding too: a cancel that arrives during its COMMIT still ends the lease it set.
        async with self.holding(caller) as hold:
            claimed = await self._claim(caller, new_record, hold)
            if isinstance(claimed, RecordOutcome):
                return claimed
            return await self._extract_and_gate(caller, claimed, scope, stored, hold)

    @asynccontextmanager
    async def holding(self, caller: CallerPrincipal, lease: Lease | None = None) -> AsyncGenerator[LeaseHold]:
        """The work this request does on a stored record while it holds a lease on it: claiming, extracting and gating
        here, judging in the tool. The yielded LeaseHold starts with lease, and every write that sets a lease notes it
        there. When the request is cancelled (the time limit, a client that went away), the lease the record holds
        ends before the cancel goes on, also when the cancel arrived during the COMMIT that set it, and the record
        stays collected: the next request for the same text takes it over at once, rather than once a lease nobody
        holds has run out. No LLM call is shielded; only that one write is.

        A model call refused for too little time before the request's limit ends the lease the same way: that call was
        not made, so the record is not queued for judging, and the caller gets NOT_ENOUGH_TIME, which it may send
        again. A call made before it in the request, such as the extraction before judging, keeps its charge.
        Any other failure leaves the record collected until its lease runs out, and its id is logged."""
        hold = LeaseHold(() if lease is None else (lease,))
        try:
            yield hold
        except anyio.get_cancelled_exc_class():
            await self._release(caller, hold.leases)
            raise
        except NoTimeForCallError as e:
            await self._release(caller, hold.leases)
            raise DureError("NOT_ENOUGH_TIME", _not_enough_time(e.purpose)) from None
        except Exception as e:
            if hold.leases:
                # Only the class: the message, or that of an error it was raised from, can repeat the recorded text.
                logger.error("%s failed on stored record %d: %s", TOOL, hold.leases[0].record_id, type(e).__name__)
            raise

    async def _release(self, caller: CallerPrincipal, leases: Sequence[Lease]) -> None:
        """End the lease a stopped request's record holds, whichever of leases (newest first) that is: each release
        compares the lease, so at most one matches, and one another request has taken over since matches none. A
        request stops on a cancel, or on a model call refused for too little time. Never raises, so the error the
        request ends with stays the one that leaves; when the write fails or runs out of time, the record waits out its
        lease instead. With no lease, nothing was stored, or its COMMIT did not go through."""
        if not leases:
            return
        record_id = leases[0].record_id
        held = False
        with anyio.move_on_after(RELEASE_S, shield=True) as bound:
            try:
                async with self._store.write_tx(caller) as uow:
                    for lease in leases:
                        held = await uow.records.release(lease)
                        if held:
                            break
            except Exception as e:  # noqa: BLE001 - the request's own error must leave, whatever the write raised
                logger.error("%s could not release stopped record %d: %s", TOOL, record_id, type(e).__name__)
                return
        if bound.cancelled_caught:
            logger.warning("%s ran out of time releasing stopped record %d", TOOL, record_id)
        elif not held:
            logger.info("%s left stopped record %d to the request that took it over", TOOL, record_id)

    async def _claim(self, caller: CallerPrincipal, record: NewRecord, hold: LeaseHold) -> Lease | RecordOutcome:
        """Under the content lock: refuse a deleted text, answer for a text that a live record holds, and otherwise
        lease a record to this request, a new one or one whose lease ran out, noting the lease in hold before the
        COMMIT."""
        record = replace(record, content_hmac=content_hmac(self._key.secret, record.text))
        async with self._store.write_tx(caller) as uow:
            await uow.records.lock_content(record.scope, record.content_hmac)
            if await uow.records.is_tombstoned(record.scope, record.content_hmac):
                raise DureError(
                    "SUPPRESSED_CONTENT", "this text was deleted from this scope and cannot be recorded again"
                )
            existing = await uow.records.lock_live(record.scope, record.content_hmac)
            if existing is not None and not existing.lease_expired:
                return _answer_for(existing)
            # A new record, or one whose lease holder stopped or is too slow: this request carries on in its place.
            lease = await uow.records.add(record) if existing is None else await uow.records.take_over(existing.record_id)
            hold.note(lease)
            return lease

    async def _extract_and_gate(
        self, caller: CallerPrincipal, lease: Lease, scope: ScopeRef, text: str, hold: LeaseHold
    ) -> RecordOutcome | Admitted:
        """Every write here goes through lease, so a request that another took the record over from writes nothing
        and does not go on to judging. A renewal is noted in hold before its COMMIT."""
        record_id = lease.record_id
        try:
            extraction = await self._llm.extract_claims(text, previous_text=None, scope=scope, record_id=record_id)
        except LlmUnavailableError as e:
            async with self._store.write_tx(caller) as uow:
                held = await uow.records.mark_judging_pending(lease, e.reason)
            return (
                RecordOutcome("queued_for_judging", record_id, reason=_QUEUED_REASON[e.reason])
                if held
                else _taken_over(record_id)
            )

        kept, dropped = await self._gate(caller, scope, text, extraction.claims)
        reasons = tuple(dict.fromkeys(dropped))
        async with self._store.write_tx(caller) as uow:
            if kept:
                renewed = await uow.records.renew(lease)
                held = renewed is not None
                if renewed is not None:
                    hold.note(renewed)
            else:
                renewed = None
                held = await uow.records.mark_judged(lease, no_change_reasons=reasons)
        if not held:
            return _taken_over(record_id)
        if renewed is not None:
            return Admitted(renewed, scope, text, tuple(kept), extraction.unclaimed_sentences)
        return RecordOutcome("no_change", record_id, reasons=reasons)

    async def _target(self, caller: CallerPrincipal, scope_type: str) -> ScopeRef:
        if not _is_scope_type(scope_type):
            raise DureError("INVALID_ARGUMENT", f"scope must be one of {get_args(ScopeType)}", field="scope")
        kind = scope_type
        refusal = _write_refusal(caller, kind)
        if refusal is not None:
            await self._audit(caller, TOOL, refusal)
            raise refusal.error()
        return own_scope(caller, kind)

    async def _gate(
        self, caller: CallerPrincipal, scope: ScopeRef, text: str, drafts: Sequence[ExtractedClaimDraft]
    ) -> tuple[list[GatedCandidate], list[DropReason]]:
        dropped: list[DropReason] = []
        found: list[tuple[ExtractedClaimDraft, tuple[int, int]]] = []
        for draft in drafts:
            span = quote_span(text, draft.quote_text)
            if span is None:
                dropped.append("quote_not_found")
            else:
                found.append((draft, span))
        hmacs = [quote_norm_hmac(self._key.secret, draft.quote_text) for draft, _ in found]
        suppressed = await self._store.read(caller, lambda uow: uow.suppressions.suppressed_quotes(scope, hmacs))
        kept: list[GatedCandidate] = []
        for (draft, (start, end)), digest in zip(found, hmacs, strict=True):
            if digest in suppressed:
                dropped.append("suppressed_quote")
                continue
            quoted = conditions_quoted(text, [c.quote_text for c in draft.conditions])
            kept.append(GatedCandidate(_as_stored(draft, text[start:end]), start, end, digest, quoted))
        return kept, dropped


def _as_stored(draft: ExtractedClaimDraft, quote: str) -> ExtractedClaimDraft:
    """The draft with the quote the stored text has and its other strings in NFC. The model may answer in another
    form, whose length would not match the quote's offsets."""
    conditions = tuple(Condition(nfc(c.key), nfc(c.value), nfc(c.quote_text)) for c in draft.conditions)
    return ExtractedClaimDraft(nfc(draft.claim_text), quote, conditions)


# The model call a NOT_ENOUGH_TIME answer names, by the purpose of the call that was refused.
_CALL_NAMES: dict[str, str] = {"extract": "extraction", "judge": "judging", "embed": "embedding"}


def _not_enough_time(purpose: str) -> str:
    """The NOT_ENOUGH_TIME message. It names the call that was not made, and claims nothing of the calls before it: an
    extraction already made is charged when the judging call is the one refused."""
    call = _CALL_NAMES.get(purpose, "model")
    return (
        f"the request had too little time left for the {call} call, so that call was not made; the text is stored, "
        "and the same call may be sent again"
    )


def _is_scope_type(value: str) -> TypeIs[ScopeType]:
    return value in get_args(ScopeType)


def _checked_text(text: str, external_doc_id: str | None) -> str:
    """The text as stored (NFC), or INVALID_ARGUMENT for a text that is blank or too long, or for NUL in either
    argument: Postgres text cannot hold NUL, so the insert would fail as a server error rather than a refusal."""
    stored = nfc(text)
    if not fold_whitespace(stored):
        raise DureError("INVALID_ARGUMENT", "the text is blank", field="text")
    if "\x00" in stored:
        raise DureError("INVALID_ARGUMENT", "the text contains a NUL character", field="text")
    if external_doc_id is not None and "\x00" in external_doc_id:
        raise DureError("INVALID_ARGUMENT", "external_doc_id contains a NUL character", field="external_doc_id")
    if len(stored) > MAX_TEXT_CHARS:
        raise DureError("INVALID_ARGUMENT", f"the text is longer than {MAX_TEXT_CHARS} characters", field="text")
    return stored


def _taken_over(record_id: int) -> RecordOutcome:
    """The answer of a request that outlived its lease: another request took the record over and is judging it, so
    this one wrote nothing and has nothing of its own to report."""
    return RecordOutcome("queued_for_judging", record_id)


def _answer_for(existing: LiveRecord) -> RecordOutcome:
    """The answer to a text this scope already holds: the record's own state, not a second record."""
    match existing.status:
        case "judging_pending":
            reason = _QUEUED_REASON.get(existing.last_error_code or "")
            if reason is None:
                logger.warning("record %d waits with an unknown code; answered as llm_unavailable", existing.record_id)
                reason = "llm_unavailable"
            return RecordOutcome("queued_for_judging", existing.record_id, reason=reason)
        case "collected":
            # Another request holds its lease and is judging it now. Nothing has failed, so there is no reason.
            return RecordOutcome("queued_for_judging", existing.record_id)
        case "judged":
            if existing.dedup_attached:
                return RecordOutcome("dedup_attached", existing.record_id)
            return RecordOutcome("no_change", existing.record_id, reasons=existing.no_change_reasons)
