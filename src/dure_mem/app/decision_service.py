"""memory_pending: the review queue, for the people who decide proposals.

A member reads no queue. A reviewer reads what waits in their own team's scope. An admin reads every scope of the org
through admin review, and each change set or held revision shown outside the admin's own scopes leaves an audit row,
written after the read in a short transaction of its own: no answer goes out before its rows are stored.
"""

import logging
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from types import MappingProxyType
from typing import get_args

from dure_mem.app.candidates import CandidateView, candidate_json, candidate_view
from dure_mem.app.scope_arg import scope_type_arg
from dure_mem.domain.access import can_see_scope
from dure_mem.domain.models import CallerPrincipal, ScopeType
from dure_mem.domain.proposals import PendingReason, Verdict, business_days_waiting
from dure_mem.domain.text_norm import diff_hash_text
from dure_mem.domain.tokens import Role
from dure_mem.errors import DureError, StoreError
from dure_mem.ports.audit import ROLE_REFUSAL, AuditPort
from dure_mem.ports.store import HeldRevision, HoldReason, Opened, ReviewQueue, StorePort, Waiting

logger = logging.getLogger(__name__)

TOOL = "memory_pending"
DEFAULT_LIMIT = 20
MAX_LIMIT = 100

# The kinds of scope each role reviews; a role with no row reviews none. A personal proposal is decided by an admin,
# its author's own included, and an org one too.
_REVIEWED: Mapping[Role, tuple[ScopeType, ...]] = MappingProxyType(
    {"reviewer": ("team",), "admin": get_args(ScopeType)}
)


@dataclass(frozen=True)
class HeldView:
    """A held revision as the queue shows it."""

    revision_id: int
    knowledge_id: int
    scope_type: ScopeType
    owner_id: str
    hold_reason: HoldReason
    claim_text: str | None
    quote_text: str | None


@dataclass(frozen=True)
class PendingView:
    """A waiting proposal as the queue shows it."""

    change_set_id: int
    scope_type: ScopeType
    owner_id: str
    reason: PendingReason
    primary_verdict: Verdict
    effective_confidence: float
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
                    # The proposal of the canon change that made the hold; nothing reads a canon.
                    "linked_change_set_id": None,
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
                    # What a canon change leaves behind until its proposal is decided; nothing reads a canon.
                    "canon_ahead": False,
                    "quote_lost_count": 0,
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
        every kind of scope caller's role reviews.

        A role that reviews nothing is refused before the arguments are checked, and a role that does not review
        scope_type once they are valid. Raises DureError: PERMISSION_DENIED (audited) for both refusals;
        INVALID_ARGUMENT for an unknown scope type or a limit outside 1..MAX_LIMIT. Raises StoreError when the store
        returns an entry outside what caller reviews.
        """
        reviewed = _REVIEWED.get(caller.role, ())
        if not reviewed:
            raise await self._refused(caller, f"the {caller.role} role reads no review queue")
        asked = None if scope_type is None else scope_type_arg(scope_type)
        # bool is an int in Python; True is not a count.
        if isinstance(limit, bool) or not 1 <= limit <= MAX_LIMIT:
            raise DureError("INVALID_ARGUMENT", f"limit must be a whole number from 1 to {MAX_LIMIT}", field="limit")
        if asked is not None and asked not in reviewed:
            raise await self._refused(caller, f"the {caller.role} role does not review the {asked} scope")
        kinds = reviewed if asked is None else (asked,)
        queue = _exported(
            caller,
            kinds,
            await self._store.read(caller, lambda uow: uow.review.queue(kinds, limit), admin_review=caller.is_admin),
        )
        await self._note_opened(caller, queue)
        return PendingQueue(
            tuple(_held_view(held) for held in queue.held),
            tuple(_pending_view(one, queue.read_at) for one in queue.proposals),
        )

    async def _refused(self, caller: CallerPrincipal, message: str) -> DureError:
        """The audited refusal of caller's role, for the caller to raise."""
        refusal = replace(ROLE_REFUSAL, message=message)
        await self._audit(caller, TOOL, refusal)
        return refusal.error()

    async def _note_opened(self, caller: CallerPrincipal, queue: ReviewQueue) -> None:
        """Record what the queue shows outside caller's own scopes, which only admin review opens."""
        opened: Sequence[Opened] = [
            *(
                Opened("change_set", one.proposal.change_set_id)
                for one in queue.proposals
                if not can_see_scope(caller, one.proposal.scope)
            ),
            *(Opened("revision", held.revision_id) for held in queue.held if not can_see_scope(caller, held.scope)),
        ]
        if not opened:
            return
        async with self._store.write_tx(caller, admin_review=True) as uow:
            await uow.audit.add_admin_review(TOOL, opened)


def _exported(caller: CallerPrincipal, kinds: Collection[ScopeType], queue: ReviewQueue) -> ReviewQueue:
    """queue, once every entry is checked against the kinds of scope asked for and against caller with the domain's
    own scope rule. The store's SQL already filtered them, so an entry that fails here is a bug in that filter: the
    call fails rather than answer with the rest, and leaves no row that says admin review opened it.

    The quote of a candidate's target is not checked here: it comes without its scope, and the store alone keeps it
    to a revision of the proposal's own scope."""
    entries = [
        *((f"revision {held.revision_id}", held.scope) for held in queue.held),
        *((f"change set {one.proposal.change_set_id}", one.proposal.scope) for one in queue.proposals),
    ]
    leaked = [
        name
        for name, scope in entries
        if scope.scope_type not in kinds or not can_see_scope(caller, scope, admin_review=caller.is_admin)
    ]
    if leaked:
        logger.error("pending: the store returned %s outside what the caller reviews", leaked)
        raise StoreError("the store returned an entry outside what the caller reviews")
    return queue


def _held_view(held: HeldRevision) -> HeldView:
    return HeldView(
        revision_id=held.revision_id,
        knowledge_id=held.knowledge_id,
        scope_type=held.scope.scope_type,
        owner_id=held.scope.owner_id,
        hold_reason=held.hold_reason,
        claim_text=held.claim_text,
        quote_text=held.quote_text,
    )


def _pending_view(waiting: Waiting, read_at: datetime) -> PendingView:
    proposal = waiting.proposal
    return PendingView(
        change_set_id=proposal.change_set_id,
        scope_type=proposal.scope.scope_type,
        owner_id=proposal.scope.owner_id,
        reason=proposal.reason,
        primary_verdict=proposal.primary_verdict,
        effective_confidence=proposal.effective_confidence,
        pending_business_days=business_days_waiting(proposal.created_at, read_at),
        diff_hash=diff_hash_text(proposal.diff_hmac),
        candidates=tuple(candidate_view(item, waiting.target_quotes) for item in proposal.items),
    )
