"""What the entry's middlewares share: the answer to a request the server cannot serve now but may serve when it is sent
again (a full request cap, a token check the store could not run), and the log they write their refusals to."""

import logging

from starlette.responses import JSONResponse
from starlette.types import Receive, Scope, Send

# The entry's refusals and time limits. A path in a line is decoded client input, so it is logged with %r, which keeps
# a newline in it from forging a second line.
http_log = logging.getLogger("dure_mem.http")

# Seconds a client is asked to wait before sending the request again: a burst that filled the cap, or a pool or lock
# wait that ran out, clears in about that time.
RETRY_AFTER_S = 1


async def send_unavailable(scope: Scope, receive: Receive, send: Send) -> None:
    """Answers 503: the client may send the same request again after RETRY_AFTER_S, which Retry-After says."""
    response = JSONResponse({"error": "unavailable"}, status_code=503, headers={"Retry-After": str(RETRY_AFTER_S)})
    await response(scope, receive, send)
