"""The time limit of the request a piece of work runs for, so that work which cannot finish in time is not started.

The HTTP entry sets it for each request. An MCP tool runs in the MCP session's own task group, outside the request's
cancel scope, so anyio's effective deadline does not reach it; a context variable does, because the session's task is
started from the request's task and copies its context. A model adapter reads it before a paid call.
"""

import math
from contextvars import ContextVar

# An absolute time on anyio's clock (anyio.current_time()); infinity when the work runs for no request.
REQUEST_DEADLINE: ContextVar[float] = ContextVar("request_deadline", default=math.inf)
