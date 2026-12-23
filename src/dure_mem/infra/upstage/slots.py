"""How many Solar calls may be in flight at once, per org and per API key."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import anyio


class CallSlots:
    """The concurrency limits: a bounded number of calls in flight per org and per API key.

    The provider's rate limit is per API key, so the key limit caps all orgs together, and the org limit keeps one
    org's burst from taking the whole key. A slot is held through the 429 waits too, so a throttled org backs off
    instead of queueing more requests. The slots belong to the event loop they are first used on.

    An org's semaphore is kept for the life of the process, not pruned when it is free: orgs are created by an
    operator command, so there are as many as a deployment has tenants, and a semaphore is a few hundred bytes.
    """

    def __init__(self, *, per_org: int, per_key: int) -> None:
        """Both limits come from LlmSettings, which refuses a limit below 1."""
        self._per_org = per_org
        self._org_slots: dict[str, anyio.Semaphore] = {}
        self._key_slot = anyio.Semaphore(per_key, max_value=per_key)

    @asynccontextmanager
    async def hold(self, org_id: str) -> AsyncGenerator[None]:
        """Takes the org's slot, then a key slot. A call waiting for its own org's slot holds no key slot, so one
        org's queue cannot take the key slots from the others. A call cancelled while it waits holds nothing."""
        async with self._org_slot(org_id), self._key_slot:
            yield

    def _org_slot(self, org_id: str) -> anyio.Semaphore:
        slot = self._org_slots.get(org_id)
        if slot is None:
            slot = self._org_slots[org_id] = anyio.Semaphore(self._per_org, max_value=self._per_org)
        return slot
