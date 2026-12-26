"""The memory_pending MCP tool: its arguments and its answer."""

from typing import Annotated

from mcp.server.mcpserver import Context
from pydantic import Field

from dure_mem.adapters.mcp.entry import DureMCPServer, tool_caller
from dure_mem.app.decision_service import DEFAULT_LIMIT, MAX_LIMIT, TOOL, DecisionService
from dure_mem.domain.models import ScopeType

_DESCRIPTION = """List what waits for a person's decision, in the order to review it.

held_revisions comes first: knowledge that answers leave out until someone has looked at it, in the order it was
made. pending_change_sets follows: proposals a retract or a delete made, then contradictions, deletions, updates,
repeats to confirm and new claims, the oldest first within each. limit counts both lists together, from the top, and
nothing says what it left out: as many held revisions as limit leave no room for a proposal. Each proposal carries
the diff_hash a decision on it must send back, and its candidates with the quote of the revision each would change.
pending_business_days counts weekdays of the UTC calendar since the day the proposal was made, so it can be 1 for a
proposal made earlier the same local day.

A reviewer is shown their own team's scope; an admin every scope of the org, and may name one kind with scope. A
member may not call this tool."""


def add_pending_tool(mcp: DureMCPServer, decisions: DecisionService) -> None:
    @mcp.tool(name=TOOL, description=_DESCRIPTION)
    async def memory_pending(
        ctx: Context,
        scope: ScopeType | None = None,
        limit: Annotated[int, Field(ge=1, le=MAX_LIMIT, strict=True)] = DEFAULT_LIMIT,
    ) -> dict[str, object]:
        return (await decisions.pending(tool_caller(ctx), scope_type=scope, limit=limit)).to_json()
