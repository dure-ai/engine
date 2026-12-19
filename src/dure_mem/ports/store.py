"""The store port: every query runs in a unit of work bound to an authenticated caller."""

from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Protocol

from dure_mem.domain.models import (
    CallerPrincipal,
    InternalCapability,
    KnowledgeRevision,
)


class ReleaseReader(Protocol):
    def current_id(self) -> int:
        """The caller's org release that the request pins. Read it once at the start of a request and pass it
        to every query of that request."""
        ...


class KnowledgeReader(Protocol):
    """Reads only active revisions that are live at the given release and visible to the caller."""

    def list_visible(self, release_id: int, *, limit: int) -> list[KnowledgeRevision]: ...

    def get(self, revision_id: int, release_id: int) -> KnowledgeRevision | None:
        """None both when the revision does not exist and when the caller may not see it."""
        ...


class UnitOfWork(Protocol):
    """One transaction for one caller. Repositories reached through it apply the caller's scope filter
    and take the request's pinned release id as a bind parameter.

    When the block raises, the transaction rolls back and the original error propagates, even if the
    rollback fails too. When a failure inside the block was caught and the block still ended normally,
    the transaction rolls back and CommitRefusedError is raised.
    """

    @property
    def caller(self) -> CallerPrincipal: ...

    @property
    def releases(self) -> ReleaseReader: ...

    @property
    def knowledge(self) -> KnowledgeReader: ...

    @property
    def admin_review(self) -> bool:
        """True only when the entry granted admin review for this request; it widens visibility to the
        caller's whole org. It is a checked call argument, never a database setting."""
        ...

    def commit_release_lock(self) -> int:
        """Lock the caller's org release pointer with SELECT ... FOR UPDATE until the transaction ends, and
        return the release it names, read once the lock is granted. Confirm, retract, hold and delete all take
        this lock first and use the returned release, never one read before the lock. A wait longer than
        lock_timeout rolls back with LockTimeoutError."""
        ...


class StorePort(Protocol):
    """Opens units of work. Each one holds a database connection only while its block runs; the unit of
    work cannot be used after the block ends.

    Both methods raise StoreAccessError before touching the database when caller is not a
    CallerPrincipal, when admin_review is not a bool or is asked for by a caller whose role is not admin, or
    (write_tx) when internal_capability names another org. Every database failure leaves as a StoreError.
    A connection lost before the block starts raises a retryable ConnectionLostError, since nothing has run. One
    lost inside the block of write_tx, or at its commit, raises one that is not retryable, and the block is never
    run again. Reads go through read, the one place that runs a read again.

    write_tx calls note_write_committed once its transaction has committed, so the tool entry knows that sending
    the same call again could write twice.
    """

    def write_tx(
        self,
        caller: CallerPrincipal,
        *,
        admin_review: bool = False,
        internal_capability: InternalCapability | None = None,
    ) -> AbstractContextManager[UnitOfWork]: ...

    def read[T](self, caller: CallerPrincipal, block: Callable[[UnitOfWork], T], *, admin_review: bool = False) -> T:
        """Run block in a read-only transaction and return what it returns; a write through the unit of work fails
        with a StoreError. When the connection is lost, block runs once more on a new connection, so it must have
        no effect outside the transaction. A second loss in a row raises a retryable ConnectionLostError."""
        ...


@dataclass
class CallWrites:
    """Whether a write transaction has committed during one tool call.

    Mutable on purpose. The SDK runs a sync tool, and a tool runs the sync store, in a worker thread with a copy
    of the context, so the store cannot set a context variable that the entry would see. It marks this record
    instead, which the copied context still points to."""

    committed: bool = False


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
    """Record that a write transaction of the current tool call has committed."""
    writes = _CALL_WRITES.get()
    if writes is not None:
        writes.committed = True
