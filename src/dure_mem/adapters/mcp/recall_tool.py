"""The memory_recall MCP tool: its arguments and its answer."""

from typing import Annotated

from mcp.server.mcpserver import Context
from pydantic import Field

from dure_mem.adapters.mcp.entry import DureMCPServer, tool_caller
from dure_mem.app.recall_service import (
    DEFAULT_K,
    MAX_K,
    MAX_QUERY_CHARS,
    MAX_SENT_QUERY_CHARS,
    TOOL,
    RecallService,
)
from dure_mem.domain.models import ScopeType

_DESCRIPTION = f"""Search the confirmed knowledge you may see: your personal scope, your team's and your org's.

The search combines keywords and meaning, and reads everything at one release, the current one when its search
starts; the answer names it in release_id. The query is matched in Unicode NFC and
may be at most {MAX_QUERY_CHARS} characters in that form. Pending proposals are never returned. scope limits the search
to your own scope of that type. k is the most items returned, best first. Items are ranked, not filtered by a
relevance score, so an item may match the query weakly. abstained is true only when no item came back: no confirmed knowledge
you may see matched a word of the query or could be compared with its meaning."""


def add_recall_tool(mcp: DureMCPServer, recall: RecallService) -> None:
    @mcp.tool(name=TOOL, description=_DESCRIPTION)
    async def memory_recall(
        ctx: Context,
        # The schema counts the text as sent, longer in NFD than in NFC, so it bounds only what may be sent. The
        # service bounds the NFC form, the text that is embedded.
        query: Annotated[str, Field(min_length=1, max_length=MAX_SENT_QUERY_CHARS)],
        scope: ScopeType | None = None,
        k: Annotated[int, Field(ge=1, le=MAX_K, strict=True)] = DEFAULT_K,
    ) -> dict[str, object]:
        return (await recall.recall(tool_caller(ctx), query, scope_type=scope, k=k)).to_json()
