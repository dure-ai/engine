"""Whether a tool call has committed a write, so the entry knows whether the caller may send the call again.

The entry opens a record for each call with tool_call. The store is given note_write_committed as its
WriteCommitted, and calls it after each write transaction commits.
"""

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass


@dataclass
class CallWrites:
    """Whether a write transaction has committed during one tool call.

    Mutable on purpose. The SDK runs a sync tool in a worker thread, and work a tool starts in a task of its own
    runs there; both get a copy of the context, so the store cannot set a context variable that the entry would see.
    It marks this record instead, which a copied context still points to."""

    committed: bool = False

    def note(self) -> None:
        """Record that a write transaction of this call has committed."""
        self.committed = True


# None outside a tool call, such as in an operator command, where nothing reads the record.
_CALL_WRITES: ContextVar[CallWrites | None] = ContextVar("call_writes", default=None)


@contextmanager
def tool_call() -> Generator[CallWrites]:
    """A fresh record for one tool call. Each request runs in its own task with its own context, so concurrent
    calls never share a record."""
    writes = CallWrites()
    token = _CALL_WRITES.set(writes)
    try:
        yield writes
    finally:
        _CALL_WRITES.reset(token)


def note_write_committed() -> None:
    """The store's WriteCommitted: mark the current tool call's record. Outside a tool call it does nothing."""
    writes = _CALL_WRITES.get()
    if writes is not None:
        writes.note()
