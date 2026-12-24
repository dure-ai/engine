"""memory_record's last step: make the proposal of a judged record's candidates.

All candidates of a record form one change set, stored with the claims it is made of in one transaction that also
ends the record's judging. Nothing is confirmed here: every proposal waits for a person, and the answer says why.

The reasons given are the ones this step can tell from the judging alone: a candidate that failed the gate, an answer
of the judge that contradicts itself, and that nothing is confirmed without a person. The ones that depend on a
scope's policy are not looked at here.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from dure_mem.app.ingest_service import Judged, JudgedCandidate, RecordOutcome, decision_answer, waiting_answer
from dure_mem.domain.models import CallerPrincipal, ScopeRef
from dure_mem.domain.proposals import PendingReason, ordered_reasons
from dure_mem.domain.text_norm import DiffCondition, DiffItem, DiffSubject, diff_hmac, diff_payload
from dure_mem.ports.store import NewClaim, NewProposal, Proposal, ProposalItem, StorePort


class _NotProposed(Exception):
    """Leaves the proposing transaction so that nothing it wrote is kept."""


@dataclass(frozen=True)
class _DiffParts:
    """What a diff_hash covers besides the items and the quotes of their targets."""

    record_id: int
    scope: ScopeRef
    base_release_id: int
    previous_change_set_id: int | None


def diff_subject(proposal: Proposal, quotes: Mapping[int, str]) -> DiffSubject:
    """What the diff_hash of a stored proposal stands for now. quotes holds the quote of each target that still has
    one to show, read in the transaction that takes the hash: a target that has lost its quote since the proposal was
    made gives another hash than the one stored."""
    parts = _DiffParts(proposal.record_id, proposal.scope, proposal.base_release_id, proposal.previous_change_set_id)
    return _subject(parts, proposal.items, quotes)


def _subject(parts: _DiffParts, items: Sequence[ProposalItem], quotes: Mapping[int, str]) -> DiffSubject:
    return DiffSubject(
        parts.record_id,
        parts.base_release_id,
        parts.scope.scope_type,
        parts.scope.owner_id,
        parts.previous_change_set_id,
        tuple(_diff_item(item, quotes) for item in items),
    )


def _diff_item(item: ProposalItem, quotes: Mapping[int, str]) -> DiffItem:
    target = item.target_revision_id
    return DiffItem(
        item.claim_id,
        item.verdict,
        item.claim_text,
        item.quote_text,
        tuple(DiffCondition(c.key, c.value, c.quote_text) for c in item.conditions),
        target,
        None if target is None else quotes.get(target),
    )


class ProposalService:
    def __init__(self, store: StorePort, diff_key: bytes) -> None:
        self._store: StorePort = store
        self._diff_key: bytes = diff_key

    async def propose(self, caller: CallerPrincipal, judged: Judged) -> RecordOutcome:
        """Store judged's candidates and the change set made of them, end the record's judging, and answer
        needs_decision with the proposal as stored.

        Everything is written through judged's lease in one transaction. A request that no longer holds the record,
        or whose record already has a proposal waiting, keeps nothing of its own and answers with the proposal the
        record has, as the same text sent again would be answered; queued_for_judging while it has none yet."""
        try:
            stored, quotes = await self._stored(caller, judged)
        except _NotProposed:
            record_id = judged.record_id
            waiting = await self._store.read(caller, lambda uow: uow.proposals.waiting_of(record_id))
            return waiting_answer(record_id, waiting)
        return decision_answer(stored, quotes)

    async def _stored(self, caller: CallerPrincipal, judged: Judged) -> tuple[Proposal, Mapping[int, str]]:
        """One transaction: the claims, and the change set with the hash taken over both and the quotes of its targets
        as the store holds them here, which ends the record's judging. Returns the proposal and those quotes. Raises
        _NotProposed, which rolls the claims back, when the lease is no longer held or a proposal of the record
        already waits."""
        lease, candidates = judged.lease, judged.candidates
        targets = sorted({one.target.revision_id for one in candidates if one.target is not None})
        async with self._store.write_tx(caller) as uow:
            # Storing the claims locks the record's row, so what follows is read and written for one holder.
            claim_ids = await uow.proposals.add_claims(lease, [_claim(one, judged) for one in candidates])
            if claim_ids is None:
                raise _NotProposed
            previous = await uow.proposals.last_closed(lease.record_id)
            quotes = await uow.proposals.target_quotes(judged.scope, targets)
            items = tuple(_item(claim_id, one) for claim_id, one in zip(claim_ids, candidates, strict=True))
            parts = _DiffParts(lease.record_id, judged.scope, judged.base_release_id, previous)
            proposal = NewProposal(
                base_release_id=judged.base_release_id,
                read_revision_ids=tuple(revision for one in candidates for revision in one.read_revision_ids),
                items=items,
                unclaimed_sentences=judged.unclaimed_sentences,
                judge_version=judged.judge_version,
                diff_hmac=diff_hmac(self._diff_key, diff_payload(_subject(parts, items, quotes))),
                reasons=ordered_reasons(_reasons(candidates)),
                previous_change_set_id=previous,
            )
            stored = await uow.proposals.add(lease, proposal)
            if stored is None:
                raise _NotProposed
            return stored, quotes


def _reasons(candidates: Sequence[JudgedCandidate]) -> list[PendingReason]:
    """Why a person decides this proposal, in no order. auto_mode_off is always one of them: no proposal is confirmed
    without a person."""
    reasons: list[PendingReason] = ["auto_mode_off"]
    if not all(one.candidate.conditions_quoted for one in candidates):
        reasons.append("gate_failed")
    if any(one.comparison.inconsistency is not None for one in candidates):
        reasons.append("judge_inconsistent")
    return reasons


def _claim(judged_candidate: JudgedCandidate, judged: Judged) -> NewClaim:
    candidate = judged_candidate.candidate
    draft = candidate.draft
    return NewClaim(
        draft.claim_text,
        draft.quote_text,
        candidate.quote_norm_hmac,
        judged.hmac_key_id,
        candidate.quote_start,
        candidate.quote_end,
        draft.conditions,
        judged.extractor_version,
    )


def _item(claim_id: int, judged: JudgedCandidate) -> ProposalItem:
    draft, comparison = judged.candidate.draft, judged.comparison
    return ProposalItem(
        claim_id,
        draft.claim_text,
        draft.quote_text,
        draft.conditions,
        comparison.verdict,
        comparison.verbalized_confidence,
        comparison.inconsistency,
        # The revision the judge was shown and named, never an id it was not shown.
        None if judged.target is None else judged.target.revision_id,
    )
