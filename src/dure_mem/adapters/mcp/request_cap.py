"""A cap on the HTTP requests in flight at once, so a burst cannot pile up without bound.

Every request runs on the event loop, so nothing else limits how many are admitted: the waits that follow (a pooled
connection, a model call's slot) would each hold a request, its body and its task for as long as they last. Over the
cap a request is answered 503 at once, before its token is looked up and before its time limit starts, so it costs
no database work. It does not wait for a place: a full cap means the server is overloaded, and a waiting request would
hold the client's connection and the proxy's slot while it waited. The client sends it again after Retry-After.

A request keeps its place from admission until its answer is sent, a 504 included. The cap does not tell a read from a
model call, which only the request body says, so while the cap has room a read runs at once, and when it is full a
read is refused like any request. Work a cancelled tool still finishes after its 504 (a shielded audit or ledger row)
is not counted; each such write is bounded on its own (session.write_bound_s).
"""

import logging

import anyio
from starlette.types import ASGIApp, Receive, Scope, Send

from dure_mem.adapters.mcp.http_answers import unavailable

http_log = logging.getLogger("dure_mem.http")


class RequestCapMiddleware:
    """Admits an HTTP request outside public_paths while fewer than limit are in flight, and answers 503 otherwise.
    A public path, such as the health check, is never counted or refused, so it answers while the server is busy."""

    def __init__(self, app: ASGIApp, limit: int, public_paths: frozenset[str]) -> None:
        """limit is ServerSettings.max_concurrent_requests, which is at least 1."""
        self.app = app
        self.limit = limit
        self.public_paths = public_paths
        # A semaphore rather than a CapacityLimiter: a limiter ties each place to the task that took it, and which task
        # runs a request is the server's choice.
        self._places = anyio.Semaphore(limit, max_value=limit)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"] in self.public_paths:
            await self.app(scope, receive, send)
            return
        try:
            self._places.acquire_nowait()
        except anyio.WouldBlock:
            # The path is decoded client input, so %r keeps a newline in it from forging a log line.
            http_log.warning("request cap reached: limit=%s path=%r", self.limit, scope["path"])
            await unavailable()(scope, receive, send)
            return
        try:
            await self.app(scope, receive, send)
        finally:
            self._places.release()  # does not await, so a cancel cannot keep the place
