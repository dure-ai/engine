"""The memory_record MCP tool: its arguments, its answer and the order of its steps, storing, judging and proposing."""

from collections.abc import Awaitable, Callable
from typing import Annotated

from mcp.server.mcpserver import Context
from pydantic import Field

from dure_mem.adapters.mcp.entry import DureMCPServer, tool_caller
from dure_mem.app.ingest_service import MAX_SENT_TEXT_CHARS, MAX_TEXT_CHARS, TOOL, IngestService, Judged, RecordOutcome
from dure_mem.domain.models import CallerPrincipal, ScopeType

# Makes the proposal of a judged record's candidates and ends its judging.
Propose = Callable[[CallerPrincipal, Judged], Awaitable[RecordOutcome]]

_DESCRIPTION = f"""Record a decision, rule or fact from text you were given, in your own personal, team or org scope.

The text is stored in Unicode NFC and otherwise as sent, and may be at most {MAX_TEXT_CHARS} characters in that form.
Claims are kept only where their quote is found in it word for word. The answer always has the same keys: outcome is
one of auto_approved, needs_decision, dedup_attached, queued_for_judging or no_change; reason says why a proposal
needs a person or why judging waits; reasons lists every reason, and for no_change the reasons candidates were
dropped. Sending the same text to the same scope again returns the first record."""


def add_record_tool(mcp: DureMCPServer, ingest: IngestService, propose: Propose) -> None:
    @mcp.tool(name=TOOL, description=_DESCRIPTION)
    async def memory_record(
        ctx: Context,
        # The schema counts the text as sent, longer in NFD than in NFC, so it bounds only what may be sent. The
        # service bounds the NFC form, the text that is stored.
        text: Annotated[str, Field(min_length=1, max_length=MAX_SENT_TEXT_CHARS)],
        scope: ScopeType = "team",
        external_doc_id: Annotated[str | None, Field(min_length=1, max_length=512)] = None,
    ) -> dict[str, object]:
        caller = tool_caller(ctx)
        admitted = await ingest.record(caller, text, scope_type=scope, external_doc_id=external_doc_id)
        if isinstance(admitted, RecordOutcome):
            return admitted.to_json()
        # One hold for both steps: judging notes the lease it renews there, so a request cancelled while it judges,
        # commits the renewal or proposes ends whichever lease the record holds.
        async with ingest.holding(caller, admitted.lease) as hold:
            judged = await ingest.judge(caller, admitted, hold)
            if isinstance(judged, RecordOutcome):
                return judged.to_json()
            return (await propose(caller, judged)).to_json()
