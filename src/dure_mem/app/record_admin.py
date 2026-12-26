"""An admin's review of the memory_record records that wait for judging: list them, retry one now, or discard one.

A record waits for an admin when its timed retries are spent, when the model gives an answer that cannot be retried
(invalid_response), or when no retry can run as its author; the judging retry job reports each one. This is how such a
record leaves that wait. The admin sees every scope of their own org through admin review, and never a record's text.
Each record a call lists or changes outside the admin's own scopes leaves an admin_review_used row in the audit log.
"""

from dataclasses import dataclass

from dure_mem.domain.access import can_see_scope
from dure_mem.domain.models import CallerPrincipal, ScopeRef
from dure_mem.errors import DureError
from dure_mem.ports.store import DiscardReason, Opened, StorePort, UnitOfWork, WaitingRecord

TOOL = "memory_admin"
MAX_LIST = 200


@dataclass(frozen=True)
class RecordAdmin:
    store: StorePort

    async def waiting(self, admin: CallerPrincipal, *, limit: int = 50) -> list[WaitingRecord]:
        """The records that wait for judging in admin's org, those waiting for an admin first. Raises INVALID_ARGUMENT
        for a limit outside 1..MAX_LIST."""
        _require_admin(admin)
        if not 1 <= limit <= MAX_LIST:
            raise DureError("INVALID_ARGUMENT", f"limit must be between 1 and {MAX_LIST}", field="limit")
        found = await self.store.read(admin, lambda uow: uow.waiting_records.waiting(limit=limit), admin_review=True)
        # Written before the list leaves, so an admin never sees a record whose opening is not on the log.
        opened = [Opened("record", one.record_id) for one in found if not can_see_scope(admin, one.scope)]
        if opened:
            async with self.store.write_tx(admin, admin_review=True) as uow:
                await uow.audit.add_admin_review(TOOL, opened)
        return found

    async def retry(self, admin: CallerPrincipal, record_id: int) -> None:
        """Make the record due now, with its timed retries reset. Raises NOT_FOUND_OR_HIDDEN when no record in admin's
        org waits for judging with this id, as when it is being worked on, judged or discarded."""
        _require_admin(admin)
        async with self.store.write_tx(admin, admin_review=True) as uow:
            await _note_changed(uow, admin, record_id, await uow.waiting_records.retry_now(record_id))

    async def discard(self, admin: CallerPrincipal, record_id: int, reason: DiscardReason) -> None:
        """Discard the record with reason. Raises NOT_FOUND_OR_HIDDEN as retry does."""
        _require_admin(admin)
        async with self.store.write_tx(admin, admin_review=True) as uow:
            await _note_changed(uow, admin, record_id, await uow.waiting_records.discard(record_id, reason))


async def _note_changed(uow: UnitOfWork, admin: CallerPrincipal, record_id: int, scope: ScopeRef | None) -> None:
    """Record the change in the transaction that makes it, when only admin review opened the record's scope. Raises
    NOT_FOUND_OR_HIDDEN when no record was changed."""
    if scope is None:
        raise _not_waiting()
    if not can_see_scope(admin, scope):
        await uow.audit.add_admin_review(TOOL, [Opened("record", record_id)])


def _require_admin(caller: CallerPrincipal) -> None:
    # The entry checks the role first; this keeps the service closed when it is called some other way.
    if not caller.is_admin:
        raise DureError("PERMISSION_DENIED", "reviewing records that wait for judging needs the admin role")


def _not_waiting() -> DureError:
    return DureError("NOT_FOUND_OR_HIDDEN", "no record that waits for judging has this id", field="record_id")
