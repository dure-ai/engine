"""A barrier for async tests, so a race between tasks happens on every run rather than by chance.

threading.Barrier would block the event loop that the waiting tasks run on, and the test would hang.
"""

import anyio


class Barrier:
    """parties tasks each call wait; none returns until all have called it. A wait that does not see every party
    within timeout_s raises TimeoutError, so a race missing a party fails instead of hanging."""

    def __init__(self, parties: int, *, timeout_s: float) -> None:
        if parties < 1:
            raise ValueError(f"a barrier needs at least one party, got {parties}")
        self._parties: int = parties
        self._timeout_s: float = timeout_s
        self._arrived: int = 0
        self._all_arrived: anyio.Event = anyio.Event()

    async def wait(self) -> None:
        self._arrived += 1
        if self._arrived >= self._parties:
            self._all_arrived.set()
        with anyio.fail_after(self._timeout_s):
            await self._all_arrived.wait()
