"""Audit port for rejected tool calls (decision_audit_log). The Postgres writer runs as a short write_tx of its
own after the rejection (12.2 section 11, 12.5) and comes with the storage layer (#5)."""

from __future__ import annotations

from typing import Literal, Protocol

from dure_mem.domain.models import CallerPrincipal

EntryRejection = Literal["rejected_scope", "rejected_role"]


class AuditPort(Protocol):
    def record_entry_rejection(
        self, caller: CallerPrincipal, tool: str, result: EntryRejection, error_code: str
    ) -> None:
        """Record a call refused at the tool entry. It has no target id, so the row is target_kind='query',
        target_id='-'."""
        ...
