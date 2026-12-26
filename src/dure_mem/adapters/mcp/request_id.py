"""Gives each HTTP request the id its log lines carry (ports/request_id.py).

The id comes from the reverse proxy, which makes one for each request and writes it in its own access log, so a line
of the engine's log can be matched with the proxy's line. The proxy sets the header itself and passes on none a client
sent. The engine still takes the value only when it has the proxy's form, 32 hex characters, and makes an id of its
own otherwise: a proxy set up wrongly, or a request that did not come through one, cannot put a string of its choice
into the log. Such a request can still choose which 32 hex characters its lines carry.

The id is not sent back to the caller.
"""

import re

from starlette.types import ASGIApp, Receive, Scope, Send

from dure_mem.ports.request_id import REQUEST_ID, new_request_id

# ASGI gives header names in lower case.
_HEADER = b"x-request-id"
_PROXY_ID = re.compile(rb"[0-9a-fA-F]{32}")


class RequestIdMiddleware:
    """Sets the request id for everything an HTTP request runs. It is added last, so every other middleware of the
    app runs inside it.

    When the app raises, the id stays set: the HTTP server logs the traceback after this returns, in the request's
    own task, and that line needs the id. This relies on the server being uvicorn, which runs each request in a task
    with its own copy of the context, so no later request and none of the engine's own lines sees the id. A caller
    that runs the app in its own task, as an in-process ASGI client does, keeps the id on that task after the app
    raised.

    One line of the server's own can carry the id after the request has ended. When a body is larger than uvicorn's
    64 KiB read buffer, uvicorn pauses reading and resumes it from inside the request's task, and asyncio then calls
    the connection's reader with that task's context for the rest of the connection. A line uvicorn writes there
    before the app has the next request, such as "Invalid HTTP request received.", has the earlier request's id."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        proxy_id = _proxy_id(scope["headers"])
        token = REQUEST_ID.set(new_request_id() if proxy_id is None else proxy_id)
        await self.app(scope, receive, send)
        REQUEST_ID.reset(token)


def _proxy_id(headers: list[tuple[bytes, bytes]]) -> str | None:
    """The id the proxy sent, or None when there is not exactly one header or its value is not 32 hex characters."""
    match [value for name, value in headers if name == _HEADER]:
        case [value] if _PROXY_ID.fullmatch(value) is not None:
            return value.decode("ascii")
        case _:
            return None
