"""The store port: every query runs in a unit of work bound to an authenticated caller."""

from collections.abc import Collection, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Protocol

from dure_mem.domain.models import (
    CallerPrincipal,
    InternalCapability,
    KnowledgeRevision,
    ScopeRef,
)
from dure_mem.errors import LlmFailureReason

# The raw_records.ingest_status values of a record that a new submission of the same text answers with, rather
# than storing the text again. A discarded record is judged again when its text comes back, and a tombstoned one
# refuses the text.
LiveStatus = Literal["collected", "judging_pending", "judged"]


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


@dataclass(frozen=True)
class NewRecord:
    """A record to store. text is the NFC form the quote offsets index; content_hmac is computed from it."""

    scope: ScopeRef
    author_principal_id: str
    content_hmac: bytes
    hmac_key_id: str
    text: str
    external_doc_id: str | None


@dataclass(frozen=True)
class LiveRecord:
    """lease_expired: a collected record whose lease has run out, because its request stopped (a crash, or a database
    error after the record committed) or is still running slowly; the next request for the same text takes it over.
    no_change_reasons: what mark_judged stored for a record that ended with no candidate left."""

    record_id: int
    status: LiveStatus
    last_error_code: str | None
    lease_expired: bool
    no_change_reasons: tuple[str, ...]


@dataclass(frozen=True)
class Lease:
    """A request's hold on a collected record. until is both when the hold runs out and the hold's identity: every
    lease is taken in its own transaction at its own now(), so a request whose lease was taken over no longer
    matches the record and its writes change nothing. The time limit on a request does not stop its work, so this
    is what keeps a late request from overwriting the one that took over."""

    record_id: int
    until: datetime


class RecordWriter(Protocol):
    """raw_records and record_blobs. Every method refuses a scope the caller may not see with StoreAccessError, and
    a record id the caller may not see with StoreError."""

    def lock_content(self, scope: ScopeRef, content_hmac: bytes) -> None:
        """Take the transaction-scoped advisory lock for this text in this scope, so that two requests carrying the
        same text check for each other and store one record. A wait longer than lock_timeout raises
        LockTimeoutError."""
        ...

    def is_tombstoned(self, scope: ScopeRef, content_hmac: bytes) -> bool: ...

    def find_live(self, scope: ScopeRef, content_hmac: bytes) -> LiveRecord | None:
        """The oldest record of this text in this scope that is neither discarded nor tombstoned."""
        ...

    def lock_live(self, scope: ScopeRef, content_hmac: bytes) -> LiveRecord | None:
        """find_live, holding the record's row lock until the transaction ends, for a write transaction that decides
        on it. A request still working on the record cannot change its state between this read and the decision:
        its write waits, and then finds the lease taken over. Read-only transactions use find_live."""
        ...

    def add(self, record: NewRecord) -> Lease:
        """Store the metadata in raw_records and the text in record_blobs, as source_kind mcp_record and status
        collected, leased to this request."""
        ...

    def take_over(self, record_id: int) -> Lease:
        """Lease a collected record whose lease has expired to this request. Raises StoreError when the record is
        not collected, its lease is still held, or the caller may not see it."""
        ...

    def renew(self, lease: Lease) -> Lease | None:
        """A fresh lease on the same record, or None when the lease is no longer held: another request took the
        record over, or it is no longer collected. Taken before judging starts, so that only the holder judges."""
        ...

    def mark_judging_pending(self, lease: Lease, reason: LlmFailureReason) -> bool:
        """A leased record whose LLM call failed. Every reason but invalid_response is due for a retry in a minute;
        invalid_response gives the same answer again, so it waits for an admin. False, changing nothing, when the
        lease is no longer held."""
        ...

    def mark_judged(self, lease: Lease, *, no_change_reasons: Sequence[str] = ()) -> bool:
        """A leased record whose judging has ended. no_change_reasons are the gate's drop reasons of a record that
        ended with no candidate left, kept so that the same text sent again gets the same answer. False, changing
        nothing, when the lease is no longer held."""
        ...


class SuppressionReader(Protocol):
    def suppressed_quotes(self, scope: ScopeRef, quote_hmacs: Collection[bytes]) -> frozenset[bytes]:
        """Those of quote_hmacs that suppressed_hmacs holds for this scope. Refuses a scope the caller may not see
        with StoreAccessError."""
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
    def records(self) -> RecordWriter: ...

    @property
    def suppressions(self) -> SuppressionReader: ...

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
    A connection lost inside the block of write_tx raises a StoreUnavailableError that is not retryable;
    inside read_tx, or before the block starts, one that is.
    """

    def write_tx(
        self,
        caller: CallerPrincipal,
        *,
        admin_review: bool = False,
        internal_capability: InternalCapability | None = None,
    ) -> AbstractContextManager[UnitOfWork]: ...

    def read_tx(self, caller: CallerPrincipal, *, admin_review: bool = False) -> AbstractContextManager[UnitOfWork]:
        """A read-only transaction: a write through the unit of work fails with a StoreError."""
        ...
