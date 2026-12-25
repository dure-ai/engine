"""What the tests of a slow dependency share: the point a slow double waits at until the test lets it go, and the
check that the server still answers while it waits.

Both sides run on one event loop. A double the code under test calls from another thread cannot use these.
"""

import time

import anyio
from httpx2 import AsyncClient

# Long enough for a loaded machine, short enough that a test whose release or whose call never comes fails
# instead of hanging.
WAIT_S = 10.0
# A request that waits behind the held one would take as long as the hold; one answered on its own takes far less.
HEALTHZ_WITHIN_S = 1.0


class Blocker:
    """The point where a double waits until the test releases it.

    The double awaits hold(). The test awaits entered() to know a call has got there, and calls release() to let
    that call and every later one through. Each wait gives up with TimeoutError after timeout_s."""

    def __init__(self, *, timeout_s: float = WAIT_S) -> None:
        self._timeout_s: float = timeout_s
        self._entered: anyio.Event = anyio.Event()
        self._released: anyio.Event = anyio.Event()

    async def hold(self) -> None:
        self._entered.set()
        with anyio.fail_after(self._timeout_s):
            await self._released.wait()

    async def entered(self) -> None:
        with anyio.fail_after(self._timeout_s):
            await self._entered.wait()

    def release(self) -> None:
        self._released.set()

    @property
    def released(self) -> bool:
        return self._released.is_set()


async def assert_healthz_answers(client: AsyncClient, *, within_s: float = HEALTHZ_WITHIN_S) -> None:
    """/healthz answers 200 within within_s, so the request a test is holding does not hold up the others."""
    started = time.monotonic()
    with anyio.fail_after(within_s):
        response = await client.get("/healthz")
    # fail_after raises only when its cancel is delivered. An answer that arrives as soon as a blocked event loop is
    # free again is never cancelled, so the time it took is checked too.
    took_s = time.monotonic() - started
    assert took_s < within_s, f"/healthz took {took_s:.2f} s, over the {within_s} s allowed"
    assert response.status_code == 200
