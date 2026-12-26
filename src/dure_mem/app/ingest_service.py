"""memory_record up to the proposal: store the text once, extract candidates, keep those whose quotes are in it and
judge them against the knowledge of the record's scope.

The record is stored and committed before a model is called, so no transaction waits on the network, and a failed
call leaves the record in judging_pending rather than losing it. While a request works on a collected record it holds
a lease on it. Once the lease has run out, whether its request stopped (a crash, a database error after the record
committed) or is only slow, the next request for the same text takes the record over, or the judging retry job
(app.judging_retry) moves it to wait and runs it again, whichever comes first; the earlier request's writes change
nothing from then on. A request that is cancelled (the time limit, a client that went away) ends its lease itself, so
neither waits for it to run out.

record() hands the kept candidates over as an Admitted and judge() takes them from there. A record whose candidates
only repeat what revisions already say ends in judge(); making a proposal of the rest is the next step, which gets
them as a Judged. A text sent again while its proposal waits is answered here, from what that step stored.
"""

import logging
from collections import Counter
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Literal, TypeIs, get_args

import anyio

from dure_mem.domain.access import WRITE_SCOPE, may_write, own_scope
from dure_mem.domain.gates import (
    conditions_quoted,
    quote_span,
    same_condition_quotes,
    same_quote,
    values_preserved,
)
from dure_mem.domain.models import CallerPrincipal, Condition, HmacKey, InternalCapability, ScopeRef, ScopeType
from dure_mem.domain.proposals import DecisionReason, Verdict
from dure_mem.domain.terms import passage_text
from dure_mem.domain.text_norm import (
    content_hmac,
    diff_hash_text,
    embed_text_hmac,
    fold_whitespace,
    nfc,
    quote_norm_hmac,
)
from dure_mem.errors import DureError, LlmFailureReason, LlmUnavailableError, NoTimeForCallError
from dure_mem.ports.audit import ROLE_REFUSAL, SCOPE_REFUSAL, AuditPort, EntryRefusal
from dure_mem.ports.embedder import EmbedderPort, Vector
from dure_mem.ports.ledger import LedgerPurpose
from dure_mem.ports.llm import (
    ExistingKnowledgeBrief,
    ExtractedClaimDraft,
    LlmComparisonResult,
    LlmPort,
)
from dure_mem.ports.store import (
    Lease,
    LineageInput,
    LiveRecord,
    NewRecord,
    Proposal,
    ProposalItem,
    StorePort,
    UnitOfWork,
    Waiting,
)

logger = logging.getLogger(__name__)

TOOL = "memory_record"
MAX_TEXT_CHARS = 65536

Outcome = Literal["auto_approved", "needs_decision", "dedup_attached", "queued_for_judging", "no_change"]
# Why a record waits for judging. The LLM's failure reasons are folded into the three a caller can act on.
QueuedReason = Literal["llm_unavailable", "llm_rate_limited", "budget_exceeded"]
# Why a candidate was dropped before judging. no_change lists these in reasons.
DropReason = Literal["quote_not_found", "suppressed_quote"]

# Read by a failure reason and by the code a record stores, which is plain text.
_QUEUED_REASON: Mapping[str, QueuedReason | None] = {
    "budget_exceeded": "budget_exceeded",
    "llm_rate_limited": "llm_rate_limited",
    "llm_error": "llm_unavailable",
    "invalid_response": "llm_unavailable",
    # A record that waits for a reason the provider did not give (ports.retry.RetryCode) is answered with no reason:
    # nothing is known to have failed there.
    "abandoned": None,
    "retry_time_limit": None,
    "retry_error": None,
    "author_unreachable": None,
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
        "conditions": [c.to_json() for c in candidate.conditions],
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
    extractor_version: str  # the model and prompt that extracted the candidates

    def __post_init__(self) -> None:
        if not self.candidates:
            # A record with nothing left to judge ends as no_change; judging one would end it as if every
            # candidate had been attached.
            raise ValueError("an admitted record has no candidate left to judge")

    @property
    def record_id(self) -> int:
        return self.lease.record_id


@dataclass(frozen=True)
class JudgedCandidate:
    """A candidate with the judge's answer about it.

    read_revision_ids are the revisions the judge was shown for it, nearest first. target is the one it named, and
    None when it named none or one it was not shown; comparison keeps the answer as the judge gave it, so the id to
    show or to store is target's, never comparison's. The one value judging sets in comparison is the inconsistency
    duplicate_target, for a candidate that names a revision another candidate left for the proposal names too.
    There, and where candidates are attached, a candidate names the revision whose id its answer gives, shown to
    the judge or not: an answer about a revision the judge did not read still keeps the others from being settled
    without a person.
    value_changed says that the candidate would change a number, a date, a negation or an exception marker of
    target."""

    candidate: GatedCandidate
    comparison: LlmComparisonResult
    read_revision_ids: tuple[int, ...]
    target: ExistingKnowledgeBrief | None
    value_changed: bool


@dataclass(frozen=True)
class Judged:
    """A record whose candidates were judged at base_release_id, with those a proposal is made of: a candidate that
    only repeated a revision has joined that revision's sources and is not among them. The record stays collected
    until the proposal is made, which writes with lease. extractor_version names the model and prompt that extracted
    the candidates, hmac_key_id the key their quote HMACs were made with."""

    lease: Lease
    scope: ScopeRef
    base_release_id: int
    judge_version: str
    candidates: tuple[JudgedCandidate, ...]
    unclaimed_sentences: tuple[str, ...]
    extractor_version: str
    hmac_key_id: str

    @property
    def record_id(self) -> int:
        return self.lease.record_id


# How many revisions of the record's scope each candidate is judged against.
NEIGHBOURS = 5

# The answer for a candidate in a scope that holds no knowledge: nothing there can be the same, updated or
# contradicted, so the candidate is new and the judge is not asked.
_NOTHING_TO_COMPARE = LlmComparisonResult("new", None, 1.0, None, True, "unrelated")

# The verdicts whose candidate would stand in its target's place. deleted retracts the target and states nothing new,
# so it has no values to compare.
_REPLACES_TARGET: frozenset[Verdict] = frozenset({"update", "contradict", "same"})


# Makes the proposal of a judged record's candidates and ends its judging, holding the record's lease.
type Propose = Callable[[CallerPrincipal, Judged], Awaitable[RecordOutcome]]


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
    def __init__(self, store: StorePort, llm: LlmPort, embedder: EmbedderPort, audit: AuditPort, key: HmacKey) -> None:
        self._store: StorePort = store
        self._llm: LlmPort = llm
        self._embedder: EmbedderPort = embedder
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

    async def judge(self, caller: CallerPrincipal, admitted: Admitted, hold: LeaseHold) -> RecordOutcome | Judged:
        """Judge admitted's candidates against the knowledge of its scope, and end the record where that alone
        decides it. Call it inside holding, with the LeaseHold that yields.

        Each candidate is compared with the NEIGHBOURS nearest active revisions of the record's own scope, at the
        release pinned here. A candidate the judge calls the same as a revision that quotes the same words, for the
        claim and for its conditions, joins that revision's sources and needs no proposal, unless another candidate
        names the revision without repeating it; when every candidate joins one, the record is judged and the
        answer is dedup_attached. Otherwise the candidates left are handed on as a Judged under a fresh lease,
        those that name one revision marked duplicate_target, their passage vectors cached for the confirm.

        Every model call is made before anything is written. When one fails, the record waits in judging_pending
        and the answer is queued_for_judging: nothing is kept of a judging that did not end, and no candidate goes
        on with a guessed answer. Every write goes through the lease, so a request that another took the record
        over from writes nothing. The renewed lease is noted in hold before its COMMIT, so a cancel during that
        COMMIT still ends it. A model call refused for too little time is not caught here: holding ends the lease
        and answers NOT_ENOUGH_TIME.
        """
        scope, record_id = admitted.scope, admitted.record_id
        passages = [_passage(candidate.draft) for candidate in admitted.candidates]
        try:
            vectors = (await self._embedder.embed_passages(passages, scope=scope, record_id=record_id)).vectors
            queries = [(await self._embedder.embed_query(passage, scope=scope)).vector for passage in passages]
            release_id, neighbours = await self._neighbours(caller, scope, queries)
            judged = [
                await self._judged(candidate, existing, scope, record_id)
                for candidate, existing in zip(admitted.candidates, neighbours, strict=True)
            ]
        except LlmUnavailableError as e:
            return await self._wait(caller, admitted.lease, e.reason)
        pairs = list(zip(judged, vectors, strict=True))
        return await self._attach_or_hand_on(caller, admitted, release_id, pairs, hold)

    async def _neighbours(
        self, caller: CallerPrincipal, scope: ScopeRef, queries: Sequence[Vector]
    ) -> tuple[int, list[list[ExistingKnowledgeBrief]]]:
        """The release this judging is pinned to and, for each query, the revisions of scope nearest to it."""

        async def read(uow: UnitOfWork) -> tuple[int, list[list[ExistingKnowledgeBrief]]]:
            release_id = await uow.releases.current_id()
            found = await uow.revision_search.nearest_in_scope(
                scope, queries, release_id, model=self._embedder.passage_model, k=NEIGHBOURS
            )
            return release_id, found

        return await self._store.read(caller, read)

    async def _judged(
        self, candidate: GatedCandidate, existing: Sequence[ExistingKnowledgeBrief], scope: ScopeRef, record_id: int
    ) -> JudgedCandidate:
        draft = candidate.draft
        if existing:
            comparison = (await self._llm.compare_claim(draft, existing, scope=scope, record_id=record_id)).result
        else:
            comparison = _NOTHING_TO_COMPARE
        # Looked up among the revisions the judge was shown, never in the store: an id it was not shown names
        # nothing here, whatever the port made of the answer.
        target = next((brief for brief in existing if brief.revision_id == comparison.target_revision_id), None)
        read = tuple(brief.revision_id for brief in existing)
        return JudgedCandidate(candidate, comparison, read, target, _value_changed(draft, comparison.verdict, target))

    async def _attach_or_hand_on(
        self,
        caller: CallerPrincipal,
        admitted: Admitted,
        release_id: int,
        judged: Sequence[tuple[JudgedCandidate, Vector]],
        hold: LeaseHold,
    ) -> RecordOutcome | Judged:
        """One transaction: add the record to the sources of the revisions its candidates repeat, then end the
        record as attached, or renew its lease and cache the passage vector of each candidate left. judged pairs
        each candidate with its passage vector. Those left that name one revision are handed on marked
        duplicate_target."""
        lease, scope = admitted.lease, admitted.scope
        repeated = _repeated_by_all([one for one, _ in judged])
        revisions = sorted({revision for revision in repeated if revision is not None})
        capability = InternalCapability("dedup_attach", caller.org_id, "same_quote") if revisions else None
        async with self._store.write_tx(caller, internal_capability=capability) as uow:
            attached = await uow.revision_sources.attach(lease, revisions) if revisions else frozenset[int]()
            # A revision that was replaced, held or retracted since it was read takes no source. Its candidate stays
            # for the proposal: a confirm must find that revision stale.
            left = [pair for pair, revision in zip(judged, repeated, strict=True) if revision not in attached]
            if not left:
                held = await uow.records.mark_attached(lease)
                return RecordOutcome("dedup_attached", lease.record_id) if held else _taken_over(lease.record_id)
            renewed = await uow.records.renew(lease)
            if renewed is None:
                return _taken_over(lease.record_id)
            hold.note(renewed)
            by_key = {embed_text_hmac(self._key.secret, _passage(one.candidate.draft)): vector for one, vector in left}
            # In the order of the keys, not of the candidates: two requests that cache the same passages wait for
            # each other's rows, and in one order neither holds a row the other waits for.
            for key in sorted(by_key):
                _ = await uow.embed_cache.put(
                    scope,
                    self._embedder.passage_model,
                    key,
                    by_key[key],
                    lineage=[LineageInput("record", str(lease.record_id))],
                )
        return Judged(
            renewed,
            scope,
            release_id,
            self._llm.version_tag,
            tuple(_with_duplicate_targets([one for one, _ in left])),
            admitted.unclaimed_sentences,
            admitted.extractor_version,
            self._key.key_id,
        )

    async def _wait(self, caller: CallerPrincipal, lease: Lease, reason: LlmFailureReason) -> RecordOutcome:
        """Leave the record waiting for judging after a model call failed, and answer queued_for_judging."""
        async with self._store.write_tx(caller) as uow:
            held = await uow.records.mark_judging_pending(lease, reason)
        if not held:
            return _taken_over(lease.record_id)
        return RecordOutcome("queued_for_judging", lease.record_id, reason=_QUEUED_REASON[reason])

    async def finish(
        self, caller: CallerPrincipal, admitted: Admitted, propose: Propose, hold: LeaseHold | None = None
    ) -> RecordOutcome:
        """The steps after record(), in the order every caller runs them: judge admitted, and hand what is left to
        propose. One holding covers both, since judging renews the lease that the proposal is made under: a stop
        while it judges, commits the renewal or proposes ends whichever lease the record holds. The leases are noted in
        hold when it is given."""
        async with self.holding(caller, admitted.lease, hold) as steps:
            judged = await self.judge(caller, admitted, steps)
            return judged if isinstance(judged, RecordOutcome) else await propose(caller, judged)

    async def resume(  # noqa: PLR0913 - the record as it is stored, and the two things its run needs
        self,
        caller: CallerPrincipal,
        lease: Lease,
        scope: ScopeRef,
        text: str,
        *,
        propose: Propose,
        hold: LeaseHold,
    ) -> RecordOutcome:
        """Run a stored record that lease holds again, from the extraction to the end of its judging, as record() and
        finish() do after a claim: the judging retry job runs it as the record's author once it has leased a record
        that waits. It refuses and checks nothing that record() checks before storing: the record is already stored, in
        caller's own scope, and its writes still go through the store's own scope checks. A model call that fails puts
        the record back to wait, and one refused for too little time raises NOT_ENOUGH_TIME with the lease ended, as
        for record(). Every lease the run may hold is noted in hold, so the job can put the record back whichever of
        them it holds when the run fails."""
        async with self.holding(caller, lease, hold):
            result = await self._extract_and_gate(caller, lease, scope, text, hold)
        return result if isinstance(result, RecordOutcome) else await self.finish(caller, result, propose, hold)

    @asynccontextmanager
    async def holding(
        self, caller: CallerPrincipal, lease: Lease | None = None, hold: LeaseHold | None = None
    ) -> AsyncGenerator[LeaseHold]:
        """The work this request does on a stored record while it holds a lease on it: claiming, extracting and gating
        in record(), and what the tool does after it, judging and making the proposal. The yielded LeaseHold, hold when
        it is given, starts with lease, and every write that sets a lease notes it there. When the request is
        cancelled (the time limit, a client that went away), the lease the record holds ends before the cancel goes
        on, also when the cancel arrived during the COMMIT that set it, and the record stays collected: the next
        request for the same text, or the judging retry job, takes it at once, rather than once a lease nobody holds
        has run out. No model call is shielded; only that one write is.

        A model call refused for too little time before the request's limit ends the lease the same way: that call was
        not made, so the record is not queued for judging, and the caller gets NOT_ENOUGH_TIME, which it may send
        again. A call made before it in the request, such as the extraction before judging, keeps its charge.
        Any other failure leaves the record collected until its lease runs out, and its id is logged. A refused call
        whose purpose is not a ledger purpose is such a failure, a bug in the adapter that raised it: its id is logged
        too, with its lease already ended."""
        hold = LeaseHold() if hold is None else hold
        if lease is not None:
            hold.note(lease)
        try:
            yield hold
        except anyio.get_cancelled_exc_class():
            await self._release(caller, hold.leases)
            raise
        except NoTimeForCallError as e:
            await self._release(caller, hold.leases)
            try:
                message = _not_enough_time(e.purpose)
            except ValueError as unnamed:
                # A sibling except clause does not see an error raised in this one, so it is logged from here.
                self._log_failure(hold, unnamed)
                raise
            raise DureError("NOT_ENOUGH_TIME", message) from None
        except Exception as e:
            self._log_failure(hold, e)
            raise

    @staticmethod
    def _log_failure(hold: LeaseHold, error: Exception) -> None:
        """Log the id of the record a failed request held, so the failure can be traced to it."""
        if hold.leases:
            # Only the class: the message, or that of an error it was raised from, can repeat the recorded text.
            logger.error("%s failed on stored record %d: %s", TOOL, hold.leases[0].record_id, type(error).__name__)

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
            logger.info("%s did not end the lease of stopped record %d: it no longer holds the record", TOOL, record_id)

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
                return await _answer_for(uow, existing)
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
            return await self._wait(caller, lease, e.reason)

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
            version = extraction.meta.model_version
            return Admitted(renewed, scope, text, tuple(kept), extraction.unclaimed_sentences, version)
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


def _passage(draft: ExtractedClaimDraft) -> str:
    """The text a candidate is embedded as, to be searched for and to be indexed once it is confirmed."""
    return passage_text(draft.claim_text, [(c.key, c.value) for c in draft.conditions])


def _value_changed(draft: ExtractedClaimDraft, verdict: Verdict, target: ExistingKnowledgeBrief | None) -> bool:
    """Whether a candidate that would stand in target's place states other values than it: in its claim, in its
    quote, or in its condition quotes taken together.

    Each is compared with its own counterpart. Counted over all the texts of a side, a negation that comes in the
    claim would stand in for one that goes with a dropped condition.
    """
    if target is None or verdict not in _REPLACES_TARGET:
        return False
    return not (
        values_preserved([draft.claim_text], [target.claim_text])
        and values_preserved([draft.quote_text], [target.quote_text])
        and values_preserved([c.quote_text for c in draft.conditions], [c.quote_text for c in target.conditions])
    )


def _with_duplicate_targets(judged: Sequence[JudgedCandidate]) -> list[JudgedCandidate]:
    """judged, with duplicate_target as the inconsistency of each candidate that names a revision another of them
    names too. An answer that was inconsistent already keeps its own. As in _repeated_by_all, a candidate names the
    revision whose id its answer gives, shown to the judge or not.

    A proposal that held two candidates for one revision would apply one and drop the other without a word, so such
    candidates may only be rejected. judged is what the attach left for the proposal. The attach takes every
    candidate that names a revision or none of them (_repeated_by_all), so those left that name one revision are
    all that named it. Candidates that all repeat a revision are among them when the revision took no source.
    """
    named = Counter(one.comparison.target_revision_id for one in judged)
    return [
        replace(one, comparison=replace(one.comparison, inconsistency="duplicate_target"))
        if _names_a_shared_revision(one.comparison, named)
        else one
        for one in judged
    ]


def _names_a_shared_revision(comparison: LlmComparisonResult, named: Mapping[int | None, int]) -> bool:
    revision = comparison.target_revision_id
    return revision is not None and comparison.inconsistency is None and named[revision] > 1


def _repeated_by_all(judged: Sequence[JudgedCandidate]) -> list[int | None]:
    """For each candidate, the revision it only repeats (_repeated_revision), or None when another candidate names
    that revision without repeating it.

    Candidates that all repeat one revision say nothing it does not, and attaching the record to it once drops none
    of them. One that would change the revision has to reach a person together with those that repeat it: attached,
    they would leave it looking like the only candidate that names the revision.
    """
    repeated = [_repeated_revision(one) for one in judged]
    # The id in the answer, also when the judge was not shown that revision: an answer about a revision it did not
    # read decides nothing, but with it the candidates do not all repeat the revision, and a person sees them.
    named, repeats = Counter(one.comparison.target_revision_id for one in judged), Counter(repeated)
    return [revision if repeats[revision] == named[revision] else None for revision in repeated]


def _repeated_revision(judged: JudgedCandidate) -> int | None:
    """The revision a candidate only repeats, or None. The judge calls it the same as a revision it was shown, with
    no inconsistency and with its conditions preserved, and the text bears that out: its quote is that revision's
    quote, and both state their conditions in the same words. The judge's answer can only keep a candidate from
    this; what each side quotes decides.

    A candidate that failed the gate repeats nothing: a person has to see a condition the text does not state. The
    values of the two claim texts are not compared here: with the same quotes they differ only in how each was put
    into words, and the candidate's wording is not kept.
    """
    comparison, target, draft = judged.comparison, judged.target, judged.candidate.draft
    if comparison.verdict != "same" or comparison.inconsistency is not None or target is None:
        return None
    if not (judged.candidate.conditions_quoted and comparison.conditions_preserved):
        return None
    if not same_quote(draft.quote_text, target.quote_text):
        return None
    stated, stored = (c.quote_text for c in draft.conditions), (c.quote_text for c in target.conditions)
    return target.revision_id if same_condition_quotes(stated, stored) else None


def _as_stored(draft: ExtractedClaimDraft, quote: str) -> ExtractedClaimDraft:
    """The draft with the quote the stored text has and its other strings in NFC. The model may answer in another
    form, whose length would not match the quote's offsets."""
    conditions = tuple(Condition(nfc(c.key), nfc(c.value), nfc(c.quote_text)) for c in draft.conditions)
    return ExtractedClaimDraft(nfc(draft.claim_text), quote, conditions)


# The model call a NOT_ENOUGH_TIME answer names, by the purpose of the call that was refused.
_CALL_NAMES: Mapping[LedgerPurpose, str] = MappingProxyType(
    {"extract": "extraction", "judge": "judging", "embed": "embedding"}
)


def _is_ledger_purpose(value: str) -> TypeIs[LedgerPurpose]:
    return value in get_args(LedgerPurpose)


def _not_enough_time(purpose: str) -> str:
    """The NOT_ENOUGH_TIME message. It names the call that was not made, and claims nothing of the calls before it: an
    extraction already made is charged when the judging call is the one refused.

    A purpose that is not a ledger purpose is a bug in the adapter that raised it, so it fails here instead of being
    answered with a call nobody can name."""
    if not _is_ledger_purpose(purpose):
        raise ValueError(f"not a ledger purpose: {purpose!r}")
    call = _CALL_NAMES[purpose]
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


def _is_decision_reason(reason: str) -> TypeIs[DecisionReason]:
    return reason in get_args(DecisionReason)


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


def decision_answer(proposal: Proposal, quotes: Mapping[int, str]) -> RecordOutcome:
    """The needs_decision answer for a stored proposal, the same for the request that made it and for the same text
    sent again: every value but the quotes of its targets is the one the store holds. No threshold is named: a
    stored proposal keeps none."""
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
        candidates=tuple(candidate_view(item, quotes) for item in proposal.items),
    )


def waiting_answer(record_id: int, waiting: Waiting | None) -> RecordOutcome:
    """The answer for a record that a proposal was made of, from what the store's waiting_of read for it: the
    proposal while it waits, with the quotes of its targets as the store holds them now."""
    if waiting is None:
        # No proposal of the record waits: another request is still making it, or it was closed. The text is
        # answered as one that waits to be judged, so whatever closes a proposal must put its record back to be
        # judged, or answer for it another way.
        return RecordOutcome("queued_for_judging", record_id)
    return decision_answer(waiting.proposal, waiting.target_quotes)


async def _answer_for(uow: UnitOfWork, existing: LiveRecord) -> RecordOutcome:
    """The answer to a text this scope already holds: the record's own state, not a second record."""
    match existing.status:
        case "judging_pending":
            code = existing.last_error_code or ""
            if code not in _QUEUED_REASON:
                logger.warning("record %d waits with an unknown code; answered as llm_unavailable", existing.record_id)
            return RecordOutcome("queued_for_judging", existing.record_id, reason=_QUEUED_REASON.get(code, "llm_unavailable"))
        case "collected":
            # Another request holds its lease and is judging it now. Nothing has failed, so there is no reason.
            return RecordOutcome("queued_for_judging", existing.record_id)
        case "judged":
            if existing.dedup_attached:
                return RecordOutcome("dedup_attached", existing.record_id)
            if existing.proposed:
                return waiting_answer(existing.record_id, await uow.proposals.waiting_of(existing.record_id))
            return RecordOutcome("no_change", existing.record_id, reasons=existing.no_change_reasons)
