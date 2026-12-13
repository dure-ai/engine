"""Checks every tool call passes before its handler runs (13.2): unknown arguments, then the token's scopes,
then roles the tool table requires. The transport has already checked the token itself.

Row visibility and owner rules (a forged scope or owner_id) need the storage layer's scope rule (#5) and are
checked inside each tool, not here.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import ValidationError

from dure_mem.adapters.mcp.errors import DureToolError
from dure_mem.domain.models import CallerPrincipal
from dure_mem.ports.audit import AuditPort

WRITE_SCOPES = frozenset({"memory:write:personal", "memory:write:team", "memory:write:org"})
Args = Mapping[str, Any]


def _always(scopes: frozenset[str]) -> Callable[[Args], frozenset[str]]:
    return lambda _args: scopes


def _never_admin(_args: Args) -> bool:
    return False


@dataclass(frozen=True)
class EntryRule:
    """any_of: the call needs at least one of these scopes. admin_only: the call also needs the admin role."""

    any_of: Callable[[Args], frozenset[str]]
    admin_only: Callable[[Args], bool] = _never_admin


READ = EntryRule(_always(frozenset({"memory:read"})))

# 13.2 per-tool scope table. Write tools check one of the write scopes here; the exact scope for the target
# range is checked after the target is resolved (12.5).
TOOL_RULES: dict[str, EntryRule] = {
    "memory_record": EntryRule(_always(WRITE_SCOPES)),
    "propose": EntryRule(_always(WRITE_SCOPES)),
    "memory_recall": READ,
    "memory_check_current": READ,
    "memory_pending": READ,
    "report_feedback": READ,
    "memory_decide": EntryRule(_always(frozenset({"memory:decide"}))),
    "memory_retract": EntryRule(_always(frozenset({"memory:retract"}))),
    "memory_delete": EntryRule(
        lambda args: frozenset({"memory:delete"}) if args.get("action") == "delete" else WRITE_SCOPES,
        lambda args: args.get("action") == "delete",
    ),
    "memory_policy": EntryRule(_always(frozenset({"memory:policy"})), lambda _args: True),
}


def tool_caller(ctx: Context) -> CallerPrincipal:
    """The authenticated caller, as the bearer middleware resolved it. Tools take identity from here only, never
    from their arguments or from clientInfo."""
    request = ctx.request_context.request
    caller = getattr(getattr(request, "state", None), "caller", None)
    if not isinstance(caller, CallerPrincipal):
        raise TypeError("tool called without an authenticated caller; is BearerAuthMiddleware installed?")
    return caller


class DureMCPServer(MCPServer):
    def __init__(self, audit: AuditPort, rules: Mapping[str, EntryRule] | None = None) -> None:
        super().__init__(name="dure-mem")
        self._audit = audit
        self._rules = dict(TOOL_RULES if rules is None else rules)

    def add_entry_rule(self, tool: str, rule: EntryRule) -> None:
        self._rules[tool] = rule

    async def call_tool(
        self, name: str, arguments: dict[str, Any], context: Context[Any, Any] | None = None
    ) -> Any:
        schema = next((t.input_schema for t in await self.list_tools() if t.name == name), None)
        if schema is None or context is None:
            return await super().call_tool(name, arguments, context)  # unknown tool: the SDK's own error
        rule = self._rules.get(name)
        if rule is None:
            # Fail closed: a tool registered without an entry rule is a server bug, not a free pass.
            raise RuntimeError(f"tool {name} has no entry rule")
        try:
            self._check_entry(name, schema, arguments, tool_caller(context), rule)
            return await super().call_tool(name, arguments, context)
        except DureToolError as e:
            return e.result()
        except ToolError as e:
            if isinstance(e.__cause__, DureToolError):
                return e.__cause__.result()
            if isinstance(e.__cause__, ValidationError):
                errors = e.__cause__.errors()
                field = ".".join(str(p) for p in errors[0]["loc"]) if errors else None
                return DureToolError("INVALID_ARGUMENT", "the arguments do not match the tool schema", field=field).result()
            raise

    def _check_entry(
        self, name: str, schema: Mapping[str, Any], arguments: Args, caller: CallerPrincipal, rule: EntryRule
    ) -> None:
        # Unknown fields (user_id, role, team, ...) are refused, not ignored, and not audited (13.2).
        unknown = sorted(set(arguments) - set(schema.get("properties", {})))
        if unknown:
            raise DureToolError("INVALID_ARGUMENT", f"unknown argument {unknown[0]}", field=unknown[0])
        if not (rule.any_of(arguments) & caller.scopes):
            self._audit.record_entry_rejection(caller, name, "rejected_scope", "INSUFFICIENT_SCOPE")
            raise DureToolError("INSUFFICIENT_SCOPE", "the token does not carry the scope this tool needs")
        if rule.admin_only(arguments) and caller.role != "admin":
            self._audit.record_entry_rejection(caller, name, "rejected_role", "PERMISSION_DENIED")
            raise DureToolError("PERMISSION_DENIED", "this tool needs the admin role")
