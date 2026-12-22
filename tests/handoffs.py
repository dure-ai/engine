"""Counts the work the event loop hands to another thread, so a test can show a path ran on the loop end to end.

Two entry points cover every hand-off:
- anyio's worker threads, through the backend method that anyio.to_thread.run_sync, Starlette's run_in_threadpool
  and the MCP SDK's sync tools all end in, so a name imported before the patch is still counted;
- the event loop's executor (loop.run_in_executor), which asyncio's getaddrinfo and the default executor use.
"""

import asyncio.base_events
from collections.abc import Awaitable, Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import cast

import pytest
from anyio._backends._asyncio import AsyncIOBackend


@dataclass
class Handoffs:
    """Mutable on purpose: the patched entry points add to it while the test runs."""

    worker_threads: int = 0
    executor: int = 0


@contextmanager
def counting_handoffs(monkeypatch: pytest.MonkeyPatch) -> Generator[Handoffs]:
    """Counts the hand-offs made inside the block; the patches stay until the test ends, uncounted."""
    handoffs = Handoffs()
    counting = True
    to_worker = cast(Callable[..., Awaitable[object]], AsyncIOBackend.run_sync_in_worker_thread)
    to_executor = cast(Callable[..., object], asyncio.base_events.BaseEventLoop.run_in_executor)

    async def counted_worker(_cls: type, *args: object, **kwargs: object) -> object:
        if counting:
            handoffs.worker_threads += 1
        return await to_worker(*args, **kwargs)

    def counted_executor(loop: asyncio.base_events.BaseEventLoop, *args: object) -> object:
        if counting:
            handoffs.executor += 1
        return to_executor(loop, *args)

    monkeypatch.setattr(AsyncIOBackend, "run_sync_in_worker_thread", classmethod[type, ..., Awaitable[object]](counted_worker))
    monkeypatch.setattr(asyncio.base_events.BaseEventLoop, "run_in_executor", counted_executor)
    try:
        yield handoffs
    finally:
        counting = False
