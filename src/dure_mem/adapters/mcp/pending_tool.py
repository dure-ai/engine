"""The memory_pending MCP tool: its arguments and its answer."""

from typing import Annotated, Literal

from mcp.server.mcpserver import Context
from pydantic import Field

from dure_mem.adapters.mcp.entry import DureMCPServer, tool_caller
from dure_mem.app.decision_service import DEFAULT_LIMIT, MAX_LIMIT, TOOL, DecisionService

_DESCRIPTION = """List what waits for a person's decision, in the order to review it.

held_revisions comes first: knowledge that answers leave out until someone has looked at it. pending_change_sets
follows: proposals a retract or a delete made, then contradictions, deletions, updates, repeats to confirm and new
claims, the oldest first within each. limit counts both lists together, from the top. Each proposal carries the
diff_hash a decision on it must send back, and its candidates with the quote of the revision each would change.

A reviewer is shown their own team's scope; an admin every scope of the org, and may name one kind with scope. A
member may not call this tool."""


def add_pending_tool(mcp: DureMCPServer, decisions: DecisionService) -> None:
    @mcp.tool(name=TOOL, description=_DESCRIPTION)
    async def memory_pending(
        ctx: Context,
        scope: Literal["personal", "team", "org"] | None = None,
        limit: Annotated[int, Field(ge=1, le=MAX_LIMIT)] = DEFAULT_LIMIT,
    ) -> dict[str, object]:
        return (await decisions.pending(tool_caller(ctx), scope_type=scope, limit=limit)).to_json()
