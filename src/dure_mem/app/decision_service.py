"""memory_pending: the review queue, for the people who decide proposals.

A member reads no queue. A reviewer reads what waits in their own team's scope. An admin reads every scope of the org
through admin review, and each change set or held revision shown outside the admin's own scopes leaves an audit row,
written after the read in a short transaction of its own: no answer goes out before its rows are stored.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Never, TypeIs, get_args

from dure_mem.app.candidates import CandidateView, candidate_json, candidate_view
from dure_mem.domain.access import can_see_scope
from dure_mem.domain.models import CallerPrincipal, ScopeType
from dure_mem.domain.proposals import Verdict, business_days_waiting
from dure_mem.domain.text_norm import diff_hash_text
from dure_mem.errors import DureError
from dure_mem.ports.audit import ROLE_REFUSAL, AuditPort
from dure_mem.ports.store import HeldRevision, Opened, Queued, ReviewQueue, StorePort

TOOL = "memory_pending"
DEFAULT_LIMIT = 20
MAX_LIMIT = 100


@dataclass(frozen=True)
class HeldView:
    """A held revision as the queue shows it. No change set is linked to a hold yet: the link names the proposal of
    the canon change that made the hold, and nothing reads a canon here."""

    revision_id: int
    knowledge_id: int
    scope_type: ScopeType
    owner_id: str
    hold_reason: str
    claim_text: str | None
    quote_text: str | None
    linked_change_set_id: int | None


@dataclass(frozen=True)
class PendingView:
    """A waiting proposal as the queue shows it. canon_ahead and quote_lost_count say what a canon change leaves
    behind until its proposal is decided; with no canon read, they are always false and 0."""

    change_set_id: int
    scope_type: ScopeType
    owner_id: str
    reason: str
    primary_verdict: Verdict
    effective_confidence: float
    canon_ahead: bool
    quote_lost_count: int
    pending_business_days: int
    diff_hash: str
    candidates: tuple[CandidateView, ...]


@dataclass(frozen=True)
class PendingQueue:
    """The memory_pending answer: held revisions, then proposals, each list in the order a reviewer takes it."""

    held_revisions: tuple[HeldView, ...]
    pending_change_sets: tuple[PendingView, ...]

    def to_json(self) -> dict[str, object]:
        return {
            "held_revisions": [
                {
                    "revision_id": held.revision_id,
                    "knowledge_id": held.knowledge_id,
                    "scope_type": held.scope_type,
                    "owner_id": held.owner_id,
                    "hold_reason": held.hold_reason,
                    "claim_text": held.claim_text,
                    "quote_text": held.quote_text,
                    "linked_change_set_id": held.linked_change_set_id,
                }
                for held in self.held_revisions
            ],
            "pending_change_sets": [
                {
                    "change_set_id": one.change_set_id,
                    "scope_type": one.scope_type,
                    "owner_id": one.owner_id,
                    "reason": one.reason,
                    "primary_verdict": one.primary_verdict,
                    "effective_confidence": one.effective_confidence,
                    "canon_ahead": one.canon_ahead,
                    "quote_lost_count": one.quote_lost_count,
                    "pending_business_days": one.pending_business_days,
                    "diff_hash": one.diff_hash,
                    "candidates": [candidate_json(c) for c in one.candidates],
                }
                for one in self.pending_change_sets
            ],
        }


class DecisionService:
    def __init__(self, store: StorePort, audit: AuditPort) -> None:
        self._store: StorePort = store
        self._audit: AuditPort = audit

    async def pending(
        self, caller: CallerPrincipal, *, scope_type: str | None = None, limit: int = DEFAULT_LIMIT
    ) -> PendingQueue:
        """The top of the review queue caller may read, at most limit entries, in the scopes of scope_type or in
        every kind of scope caller reviews.

        Raises DureError: PERMISSION_DENIED (audited) for a member, and for a reviewer who names another kind of
        scope than team; INVALID_ARGUMENT for an unknown scope type or a limit outside 1..MAX_LIMIT.
        """
        if caller.role == "member":
            await self._refuse(caller, "the member role reads no review queue")
        if scope_type is not None and not _is_scope_type(scope_type):
            raise DureError("INVALID_ARGUMENT", f"scope must be one of {get_args(ScopeType)}", field="scope")
        if not 1 <= limit <= MAX_LIMIT:
            raise DureError("INVALID_ARGUMENT", f"limit must be between 1 and {MAX_LIMIT}", field="limit")
        if caller.is_admin:
            kinds: tuple[ScopeType, ...] = get_args(ScopeType) if scope_type is None else (scope_type,)
        else:
            # A personal proposal is decided by an admin, its author's own included, and an org one too.
            if scope_type not in (None, "team"):
                await self._refuse(caller, f"the {caller.role} role reviews its own team's scope only")
            kinds = ("team",)
        queue = await self._store.read(caller, lambda uow: uow.review.queue(kinds, limit), admin_review=caller.is_admin)
        await self._note_opened(caller, queue)
        return PendingQueue(
            tuple(_held_view(held) for held in queue.held),
            tuple(_pending_view(one, queue) for one in queue.proposals),
        )

    async def _refuse(self, caller: CallerPrincipal, message: str) -> Never:
        refusal = replace(ROLE_REFUSAL, message=message)
        await self._audit(caller, TOOL, refusal)
        raise refusal.error()

    async def _note_opened(self, caller: CallerPrincipal, queue: ReviewQueue) -> None:
        """Record what the queue shows outside caller's own scopes, which only admin review opens."""
        opened: Sequence[Opened] = [
            *(
                Opened("change_set", one.waiting.proposal.change_set_id)
                for one in queue.proposals
                if not can_see_scope(caller, one.waiting.proposal.scope)
            ),
            *(Opened("revision", held.revision_id) for held in queue.held if not can_see_scope(caller, held.scope)),
        ]
        if not opened:
            return
        async with self._store.write_tx(caller, admin_review=True) as uow:
            await uow.audit.add_admin_review(TOOL, opened)


def _is_scope_type(value: str) -> TypeIs[ScopeType]:
    return value in get_args(ScopeType)


def _held_view(held: HeldRevision) -> HeldView:
    return HeldView(
        held.revision_id,
        held.knowledge_id,
        held.scope.scope_type,
        held.scope.owner_id,
        held.hold_reason,
        held.claim_text,
        held.quote_text,
        linked_change_set_id=None,
    )


def _pending_view(queued: Queued, queue: ReviewQueue) -> PendingView:
    proposal, quotes = queued.waiting.proposal, queued.waiting.target_quotes
    return PendingView(
        change_set_id=proposal.change_set_id,
        scope_type=proposal.scope.scope_type,
        owner_id=proposal.scope.owner_id,
        reason=proposal.reason,
        primary_verdict=proposal.primary_verdict,
        effective_confidence=proposal.effective_confidence,
        canon_ahead=False,
        quote_lost_count=0,
        pending_business_days=business_days_waiting(queued.created_at, queue.read_at),
        diff_hash=diff_hash_text(proposal.diff_hmac),
        candidates=tuple(candidate_view(item, quotes) for item in proposal.items),
    )
