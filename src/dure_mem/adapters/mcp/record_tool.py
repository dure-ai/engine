"""The memory_record MCP tool: its arguments, its answer and the hand-off from ingest to judging."""

from collections.abc import Awaitable, Callable
from typing import Annotated, Literal

from mcp.server.mcpserver import Context
from pydantic import Field

from dure_mem.adapters.mcp.entry import DureMCPServer, tool_caller
from dure_mem.app.ingest_service import MAX_TEXT_CHARS, TOOL, Admitted, IngestService, RecordOutcome
from dure_mem.domain.models import CallerPrincipal

# Judges an admitted record's candidates and ends its judging.
Judge = Callable[[CallerPrincipal, Admitted], Awaitable[RecordOutcome]]

_DESCRIPTION = """Record a decision, rule or fact from text you were given, in your own personal, team or org scope.

The text is stored in Unicode NFC and otherwise as sent. Claims are kept only where their quote is found in it word for
word. The answer always has the same keys: outcome is one of auto_approved, needs_decision, dedup_attached,
queued_for_judging or no_change; reason says why a proposal needs a person or why judging waits; reasons lists every
reason, and for no_change the reasons candidates were dropped. Sending the same text to the same scope again returns
the first record."""


def add_record_tool(mcp: DureMCPServer, ingest: IngestService, judge: Judge) -> None:
    @mcp.tool(name=TOOL, description=_DESCRIPTION)
    async def memory_record(
        ctx: Context,
        text: Annotated[str, Field(min_length=1, max_length=MAX_TEXT_CHARS)],
        scope: Literal["personal", "team", "org"] = "team",
        external_doc_id: Annotated[str | None, Field(min_length=1, max_length=512)] = None,
    ) -> dict[str, object]:
        caller = tool_caller(ctx)
        result = await ingest.record(caller, text, scope_type=scope, external_doc_id=external_doc_id)
        if isinstance(result, RecordOutcome):
            return result.to_json()
        async with ingest.holding(caller, result.lease):
            return (await judge(caller, result)).to_json()
