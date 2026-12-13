"""In-memory AuditPort for tests and until the Postgres audit writer (#5) exists."""

from __future__ import annotations

from dataclasses import dataclass, field

from dure_mem.domain.models import CallerPrincipal
from dure_mem.ports.audit import EntryRejection


@dataclass(frozen=True)
class AuditRow:
    org_id: str
    actor_principal_id: str
    actor_role: str
    tool: str
    target_kind: str
    target_id: str
    result: str
    error_code: str


@dataclass
class MemoryAudit:
    rows: list[AuditRow] = field(default_factory=list)

    def record_entry_rejection(
        self, caller: CallerPrincipal, tool: str, result: EntryRejection, error_code: str
    ) -> None:
        self.rows.append(
            AuditRow(caller.org_id, caller.principal_id, caller.role, tool, "query", "-", result, error_code)
        )
