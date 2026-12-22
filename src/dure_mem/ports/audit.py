"""Audit port for tool calls refused at the entry check (the decision_audit_log table).

The database writer records the row in a short transaction of its own after the refusal, so the row stays even though
the call itself changes nothing. The refusal has already happened, so the writer finishes the row even when the request
is cancelled meanwhile, within a bound of its own. The port is async: the writer waits on the database, and the entry
check awaits it on the event loop.
"""

from dataclasses import dataclass
from typing import Literal, Protocol

from dure_mem.domain.models import CallerPrincipal
from dure_mem.errors import DureError, ErrorCode

EntryRejection = Literal["rejected_scope", "rejected_role"]

# A call refused at the entry has no target yet, so its row names no record.
ENTRY_TARGET_KIND = "query"
ENTRY_TARGET_ID = "-"


@dataclass(frozen=True)
class EntryRefusal:
    """Why a call was refused at the entry: the result its audit row records, and the code and message the caller
    gets. Carried as one value so the row and the answer cannot disagree."""

    result: EntryRejection
    error_code: ErrorCode
    message: str

    def error(self) -> DureError:
        return DureError(self.error_code, self.message)


SCOPE_REFUSAL = EntryRefusal("rejected_scope", "INSUFFICIENT_SCOPE", "the token does not carry the scope this tool needs")
ROLE_REFUSAL = EntryRefusal("rejected_role", "PERMISSION_DENIED", "this tool needs the admin role")


class AuditPort(Protocol):
    async def __call__(self, caller: CallerPrincipal, tool: str, refusal: EntryRefusal) -> None:
        """Record a call refused at the tool entry, with target ENTRY_TARGET_KIND and ENTRY_TARGET_ID. A database
        failure leaves as a StoreError."""
        ...
