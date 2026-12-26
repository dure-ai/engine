"""memory_record's last step: make the proposal of a judged record's candidates.

All candidates of a record form one change set, stored with the claims it is made of in one transaction that also
ends the record's judging. Nothing is confirmed here: every proposal waits for a person, and the answer says why.

The reasons given are the ones this step can tell from the judging alone: a candidate that failed the gate, an answer
of the judge that contradicts itself, and that nothing is confirmed without a person. The ones that depend on a
scope's policy are not looked at here.
"""

import logging
from collections.abc import Callable, Mapping, Sequence

from dure_mem.app.ingest_service import TOOL, Judged, JudgedCandidate, RecordOutcome, decision_answer, waiting_answer
from dure_mem.domain.models import CallerPrincipal, HmacKey
from dure_mem.domain.proposals import PendingReason, kept_confidence, ordered_reasons
from dure_mem.domain.text_norm import DiffCondition, DiffItem, DiffSubject, diff_hmac, diff_payload
from dure_mem.ports.store import Lease, NewClaim, NewProposal, Proposal, ProposalItem, StorePort, Waiting

logger = logging.getLogger(__name__)


class _NotProposed(Exception):
    """Leaves the proposing transaction so that nothing it wrote is kept."""


def _a_gate_failed(candidates: Sequence[JudgedCandidate]) -> bool:
    return not all(one.candidate.conditions_quoted for one in candidates)


def _an_answer_contradicts_itself(candidates: Sequence[JudgedCandidate]) -> bool:
    return any(one.comparison.inconsistency is not None for one in candidates)


def _auto_mode_is_off(_candidates: Sequence[JudgedCandidate]) -> bool:
    return True


# Why a person decides a proposal, each with what tells it from the candidates. auto_mode_off holds for every
# proposal: none is confirmed without a person.
_HOLDS: Mapping[PendingReason, Callable[[Sequence[JudgedCandidate]], bool]] = {
    "gate_failed": _a_gate_failed,
    "judge_inconsistent": _an_answer_contradicts_itself,
    "auto_mode_off": _auto_mode_is_off,
}


async def propose(store: StorePort, diff_key: HmacKey, caller: CallerPrincipal, judged: Judged) -> RecordOutcome:
    """Store judged's candidates and the change set made of them, end the record's judging, and answer
    needs_decision with the proposal as stored. The change set's diff_hash is made with diff_key.

    Everything is written through judged's lease in one transaction. A request whose proposal is not stored keeps
    nothing of its own and answers with the proposal the record has, as the same text sent again would be answered;
    queued_for_judging while it has none yet. When it still holds the record, it ends the record's judging with
    that proposal."""
    try:
        stored, quotes = await _stored(store, diff_key, caller, judged)
    except _NotProposed:
        return waiting_answer(judged.record_id, await _given_way(store, caller, judged.lease))
    return decision_answer(stored, quotes)


async def _given_way(store: StorePort, caller: CallerPrincipal, lease: Lease) -> Waiting | None:
    """For a request whose proposal was not stored: the proposal the record has, or None while it has none.

    A request that no longer holds the record changes nothing: the request that took the record over ends it. One
    that still holds it lost to a change set of the record that already waits. No request leaves a leased record
    with one, since a change set and the end of its record's judging are one write, so something else stored it.
    This request then ends the record with that change set rather than fail: left collected, the record would be
    taken over, extracted and judged again each time its lease ran out, and lose to the same change set each time.
    Ended, it is in the state a stored proposal leaves it in, and the same text sent again is answered with the
    proposal that waits."""
    async with store.write_tx(caller) as uow:
        ended_with = await uow.proposals.end_with_waiting(lease)
        if ended_with is None:
            return await uow.proposals.waiting_of(lease.record_id)
    # Once the record's end is committed. The line holds no text of the record.
    logger.warning(
        "%s ended leased record %d with change set %d, which already waited",
        TOOL,
        lease.record_id,
        ended_with.proposal.change_set_id,
    )
    return ended_with


async def _stored(
    store: StorePort, diff_key: HmacKey, caller: CallerPrincipal, judged: Judged
) -> tuple[Proposal, Mapping[int, str]]:
    """One transaction: the claims, and the change set with the hash taken over both and the quotes of its targets
    as the store holds them here, which ends the record's judging. Returns the proposal and those quotes. Raises
    _NotProposed, which rolls the claims back, when the lease is no longer held or a proposal of the record
    already waits."""
    lease, candidates = judged.lease, judged.candidates
    targets = sorted({one.target.revision_id for one in candidates if one.target is not None})
    async with store.write_tx(caller) as uow:
        # Storing the claims locks the record's row: until the transaction ends nothing takes the record over, and
        # no other proposal of it is stored. The targets are not locked, so a quote read here may be gone when the
        # proposal is decided; the hash then no longer matches.
        claim_ids = await uow.proposals.add_claims(lease, [_claim(one, judged) for one in candidates])
        if claim_ids is None:
            raise _NotProposed
        previous = await uow.proposals.last_closed(lease.record_id)
        quotes = await uow.proposals.target_quotes(judged.scope, targets)
        items = tuple(_item(claim_id, one) for claim_id, one in zip(claim_ids, candidates, strict=True))
        subject = DiffSubject(
            record_id=lease.record_id,
            base_release_id=judged.base_release_id,
            scope_type=judged.scope.scope_type,
            owner_id=judged.scope.owner_id,
            previous_change_set_id=previous,
            items=tuple(_diff_item(item, quotes) for item in items),
        )
        proposal = NewProposal(
            base_release_id=judged.base_release_id,
            read_revision_ids=tuple(revision for one in candidates for revision in one.read_revision_ids),
            items=items,
            unclaimed_sentences=judged.unclaimed_sentences,
            judge_version=judged.judge_version,
            diff_hmac=diff_hmac(diff_key.secret, diff_payload(subject)),
            reasons=ordered_reasons(reason for reason, holds in _HOLDS.items() if holds(candidates)),
            previous_change_set_id=previous,
        )
        stored = await uow.proposals.add(lease, proposal)
        if stored is None:
            raise _NotProposed
        return stored, quotes


def _claim(judged_candidate: JudgedCandidate, judged: Judged) -> NewClaim:
    candidate = judged_candidate.candidate
    draft = candidate.draft
    return NewClaim(
        claim_text=draft.claim_text,
        quote_text=draft.quote_text,
        quote_norm_hmac=candidate.quote_norm_hmac,
        hmac_key_id=judged.hmac_key_id,
        quote_start=candidate.quote_start,
        quote_end=candidate.quote_end,
        conditions=draft.conditions,
        extractor_version=judged.extractor_version,
    )


def _item(claim_id: int, judged: JudgedCandidate) -> ProposalItem:
    draft, comparison = judged.candidate.draft, judged.comparison
    return ProposalItem(
        claim_id=claim_id,
        claim_text=draft.claim_text,
        quote_text=draft.quote_text,
        conditions=draft.conditions,
        verdict=comparison.verdict,
        confidence=kept_confidence(comparison.verbalized_confidence),
        inconsistency=comparison.inconsistency,
        # The revision the judge was shown and named, never an id it was not shown.
        target_revision_id=None if judged.target is None else judged.target.revision_id,
        conditions_quoted=judged.candidate.conditions_quoted,
        value_changed=judged.value_changed,
    )


def _diff_item(item: ProposalItem, quotes: Mapping[int, str]) -> DiffItem:
    target = item.target_revision_id
    return DiffItem(
        claim_id=item.claim_id,
        verdict=item.verdict,
        claim_text=item.claim_text,
        quote_text=item.quote_text,
        conditions=tuple(DiffCondition(c.key, c.value, c.quote_text) for c in item.conditions),
        target_revision_id=target,
        target_quote_text=None if target is None else quotes.get(target),
    )
