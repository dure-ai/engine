"""The memory_recall MCP tool: its arguments and its answer."""

from typing import Annotated, Literal

from mcp.server.mcpserver import Context
from pydantic import Field

from dure_mem.adapters.mcp.entry import DureMCPServer, tool_caller
from dure_mem.app.recall_service import DEFAULT_K, MAX_K, MAX_QUERY_CHARS, TOOL, RecallService

_DESCRIPTION = """Search the confirmed knowledge you may see: your personal scope, your team's and your org's.

The search combines keywords and meaning, and reads everything at one release, the current one when its search
starts; the answer names it in release_id. Pending proposals are never returned. scope limits the search to your own
scope of that type. k is the most items returned, best first. abstained is true when nothing was found."""


def add_recall_tool(mcp: DureMCPServer, recall: RecallService) -> None:
    @mcp.tool(name=TOOL, description=_DESCRIPTION)
    async def memory_recall(
        ctx: Context,
        query: Annotated[str, Field(min_length=1, max_length=MAX_QUERY_CHARS)],
        scope: Literal["personal", "team", "org"] | None = None,
        k: Annotated[int, Field(ge=1, le=MAX_K, strict=True)] = DEFAULT_K,
    ) -> dict[str, object]:
        return (await recall.recall(tool_caller(ctx), query, scope_type=scope, k=k)).to_json()
