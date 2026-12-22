"""A time limit on each HTTP request, so a caller does not wait, and hold its connection and the proxy's slot,
without bound.

At the limit the work is cancelled where it can be, and the caller gets 504:
- An MCP tool runs in the MCP session's own task group, outside the request, so its 504 is sent at the limit without
  waiting for the tool. The tool is cancelled at its next await. A transaction it has open rolls back, and a commit
  already under way finishes first, so what it committed stays committed.
- memory_record ends the lease on a record it has stored before the cancel goes on, so the same text sent again takes
  the record over at once.
- A row for an attempt that has already happened, a refused call's audit row or a paid call's ledger row, is still
  written: that write is shielded, within a bound of its own (session.write_bound_s).
- The tool runs outside the request's cancel scope, so it learns the limit from ports.deadline.REQUEST_DEADLINE,
  which this middleware sets and the tool's task inherits. A model call with too little time left before it is not
  sent at all, nor retried after a 429, and memory_record answers NOT_ENOUGH_TIME with its record's lease ended. One cut off before its request is written whole is not charged; one cut off after it is charged its
  reservation and its ledger row is written (infra/upstage/paid_call.py).
- The bearer check runs inside the request, on the event loop, so a slow token lookup is cancelled at the limit, and
  the 504 is sent once its connection is rolled back, or closed, within session.SETTLE_S, and given back to the pool.

So a 504 does not mean nothing happened. A client must not send a write again after a 504 without first reading
whether the first one took effect.
"""

import logging

import anyio
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from dure_mem.ports.deadline import REQUEST_DEADLINE

http_log = logging.getLogger("dure_mem.http")


class RequestTimeLimitMiddleware:
    """Answers 504 to an HTTP request whose response has not started within limit_s seconds."""

    def __init__(self, app: ASGIApp, limit_s: float) -> None:
        self.app = app
        self.limit_s = limit_s

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        response_started = False

        async def tracking_send(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        # The tool's task copies this request's context, so it sees the same deadline as the scope below.
        deadline = REQUEST_DEADLINE.set(anyio.current_time() + self.limit_s)
        try:
            with anyio.move_on_after(self.limit_s) as limit:
                await self.app(scope, receive, tracking_send)
        finally:
            REQUEST_DEADLINE.reset(deadline)
        if not limit.cancelled_caught:
            return
        # The path is decoded client input, so %r keeps a newline in it from forging a log line.
        http_log.warning("request time limit reached: limit_s=%s path=%r", self.limit_s, scope["path"])
        if response_started:
            # A second status line cannot follow the first. Returning leaves the response unfinished, so the server
            # closes the connection and the client cannot take a cut-off body for a whole one.
            return
        await JSONResponse({"error": "timeout"}, status_code=504)(scope, receive, send)
