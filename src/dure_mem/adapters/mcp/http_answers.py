"""The HTTP answer for a request the server could not serve now but may serve when it is sent again: the same for a
full request cap and for a token check the store could not run, so a client handles both alike."""

from starlette.responses import JSONResponse

# Seconds a client is asked to wait before sending the request again: a burst that filled the cap, or a pool or lock
# wait that ran out, clears in about that time.
RETRY_AFTER_S = 1


def unavailable() -> JSONResponse:
    """503 with Retry-After."""
    return JSONResponse({"error": "unavailable"}, status_code=503, headers={"Retry-After": str(RETRY_AFTER_S)})
