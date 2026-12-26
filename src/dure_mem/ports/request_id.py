"""The id that ties the log lines of one request, or of one run of work that has no request, together.

The HTTP entry sets it for each request, and dure-serve's log handler writes it on every line logged while it is set. Like the request's
deadline it is a context variable, because an MCP tool runs in the MCP session's own task: that task is started from
the request's task and copies its context. For the same reason, a task that runs work with no request of its own (a
retry pass, a scheduled job) starts with the id of whatever created it, so such work calls run_id at its start.

The id only joins log lines. A line about a record still names the record, its org and the purpose itself: a record
can be worked on long after the request that created it has ended.
"""

import secrets
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Literal

# None when the work runs for no request and no run, such as startup.
REQUEST_ID: ContextVar[str | None] = ContextVar("request_id", default=None)

# The kinds of work that run for no request. The kind is the prefix of the run's id, which a request's id never has, so
# one line shows which of the two it came from.
type RunKind = Literal["retry", "job"]

_ID_BYTES = 16


def new_request_id() -> str:
    """32 lowercase hex characters, the form of the id a reverse proxy sends (nginx's $request_id)."""
    return secrets.token_hex(_ID_BYTES)


@contextmanager
def run_id(kind: RunKind) -> Generator[str]:
    """Gives the work inside the block an id of its own, "<kind>-<32 hex>", in place of any id it inherited, and puts
    the earlier one back afterwards.

    Use it in a with statement around the work. As a decorator on a coroutine function it would cover only the call
    that makes the coroutine, not the work the coroutine does when it is awaited."""
    made = f"{kind}-{new_request_id()}"
    token = REQUEST_ID.set(made)
    try:
        yield made
    finally:
        REQUEST_ID.reset(token)
