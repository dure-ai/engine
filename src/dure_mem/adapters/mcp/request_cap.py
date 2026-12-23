"""A cap on the HTTP requests in flight at once, so a burst cannot pile up without bound.

Every request runs on the event loop, so nothing else in the engine limits how many are admitted: the waits that
follow (a pooled connection, a model call's slot) would each hold a request, its body and its task for as long as they
last. Over the cap a request is answered 503 at once, before its token is looked up and before its time limit starts,
so it costs no database work. It does not wait for a place: a full cap means the server is overloaded, and a waiting
request would hold the client's connection and the proxy's slot while it waited. The client sends it again after
Retry-After.

The cap does not tell a read from a model call, which only the request body says, so while the cap has room a read
runs at once, and when it is full a read is refused like any request. Nor does it tell one client from another. A
request without a valid token cannot hold a place for long: the bearer check reads only the headers, so it is answered
401 before its body arrives, and its place is given back at once. A token holder's request keeps its place while its
body arrives, so a token holder sending bodies slowly could keep the others out until the time limit cuts its requests.
The reverse proxy is what prevents that (it reads each body whole before passing the request on, and limits each
client's connections), and revoking the token stops a client that misbehaves.
"""

import math
from collections.abc import Callable

import anyio
from starlette.types import ASGIApp, Receive, Scope, Send

from dure_mem.adapters.mcp.http_answers import http_log, send_unavailable

# Under a flood every refused request would write the same line, on the loop the cap is there to protect: one line at
# most this often, with the number refused since the last.
REFUSAL_LOG_INTERVAL_S = 10.0


class RequestCapMiddleware:
    """Admits an HTTP request outside public_paths while fewer than limit are in flight, and answers 503 otherwise.
    A public path, such as the health check, is never counted or refused, so it answers while the server is busy.

    A request keeps its place from admission until its answer is sent, a 504 included. Work a cancelled tool still
    finishes after its 504 (a shielded audit or ledger row) is not counted; each such write is bounded on its own
    (session.write_bound_s)."""

    def __init__(
        self,
        app: ASGIApp,
        limit: int,
        public_paths: frozenset[str],
        clock: Callable[[], float] = anyio.current_time,
    ) -> None:
        if limit < 1:
            raise ValueError(f"the request cap must be at least 1, got {limit}; 0 would refuse every request")
        self.app = app
        self.public_paths = public_paths
        # A semaphore rather than a CapacityLimiter: a limiter ties each place to the task that took it, and which task
        # runs a request is the server's choice.
        self._places = anyio.Semaphore(limit, max_value=limit)
        self._refusals = _RefusalLog(limit, clock)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"] in self.public_paths:
            await self.app(scope, receive, send)
            return
        try:
            self._places.acquire_nowait()
        except anyio.WouldBlock:
            self._refusals.note(scope["path"])
            await send_unavailable(scope, receive, send)
            return
        try:
            await self.app(scope, receive, send)
        finally:
            self._places.release()  # does not await, so a cancel cannot keep the place


class _RefusalLog:
    """The cap's refusals, logged at most once per REFUSAL_LOG_INTERVAL_S with how many there were since the last line.
    The first refusal is logged at once."""

    def __init__(self, limit: int, clock: Callable[[], float]) -> None:
        self._limit = limit
        self._clock = clock
        self._unlogged = 0
        self._logged_at = -math.inf

    def note(self, path: str) -> None:
        self._unlogged += 1
        now = self._clock()
        if now - self._logged_at < REFUSAL_LOG_INTERVAL_S:
            return
        http_log.warning("request cap reached: limit=%s refused=%s path=%r", self._limit, self._unlogged, path)
        self._unlogged = 0
        self._logged_at = now
