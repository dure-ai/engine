"""The memory_admin MCP tool: an admin's review of the memory_record records that wait for judging."""

from typing import Annotated, Literal

from mcp.server.mcpserver import Context
from pydantic import Field

from dure_mem.adapters.mcp.entry import DureMCPServer, tool_caller
from dure_mem.app.record_admin import MAX_LIST, TOOL, RecordAdmin
from dure_mem.errors import DureError
from dure_mem.ports.store import DiscardReason, WaitingRecord

_DESCRIPTION = """Review the records that wait for judging in your org. Needs the admin role and memory:admin.

action waiting lists them, those that wait for an admin first: record_id, scope, code (why it waits), timed_retries and
due_at (when it is retried next, or null when it waits for an admin). action retry makes record_id due now with its
timed retries reset. action discard ends record_id with reason: not_knowledge, duplicate, unprocessable or other; the
same text sent again makes a new record. A record that is being worked on, judged or discarded is not found."""


def add_admin_tool(mcp: DureMCPServer, admin: RecordAdmin) -> None:
    @mcp.tool(name=TOOL, description=_DESCRIPTION)
    async def memory_admin(
        ctx: Context,
        action: Literal["waiting", "retry", "discard"],
        record_id: Annotated[int | None, Field(ge=1)] = None,
        reason: DiscardReason | None = None,
        limit: Annotated[int, Field(ge=1, le=MAX_LIST)] = 50,
    ) -> dict[str, object]:
        caller = tool_caller(ctx)
        match action, record_id, reason:
            case "waiting", None, None:
                return {"records": [_record_json(r) for r in await admin.waiting(caller, limit=limit)]}
            case "retry", int(), None:
                await admin.retry(caller, record_id)
                return {"record_id": record_id, "status": "judging_pending", "due": "now"}
            case "discard", int(), str():
                await admin.discard(caller, record_id, reason)
                return {"record_id": record_id, "status": "discarded"}
            case _:
                raise _argument_error(action, record_id, reason)


def _argument_error(action: str, record_id: int | None, reason: str | None) -> DureError:
    """Every argument that does not fit action, named in one error."""
    problems: list[tuple[str, str]] = []
    if action == "waiting":
        problems += [(f, f"{action} takes no {f}") for f, v in (("record_id", record_id), ("reason", reason)) if v is not None]
    else:
        if record_id is None:
            problems.append(("record_id", f"{action} needs record_id"))
        if action == "discard" and reason is None:
            problems.append(("reason", "discard needs reason"))
        if action == "retry" and reason is not None:
            problems.append(("reason", "retry takes no reason"))
    return DureError("INVALID_ARGUMENT", "; ".join(m for _, m in problems), field=problems[0][0])


def _record_json(record: WaitingRecord) -> dict[str, object]:
    return {
        "record_id": record.record_id,
        "scope": {"type": record.scope.scope_type, "owner_id": record.scope.owner_id},
        "code": record.code,
        "timed_retries": record.retry_count,
        "due_at": None if record.due_at is None else record.due_at.isoformat(),
    }
