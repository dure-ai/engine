"""The queue the judging retry job works from: memory_record records that wait for judging, one org at a time.

A record that waits is in judging_pending with next_retry_at as the time it is due, or NULL when it waits for an admin;
last_error_code says why it waits. A retry takes the record back to collected under a lease, the same lease a
memory_record request holds, so a request for the same text and the retry never work on the record at once, and the
one that loses the lease writes nothing afterwards.

Every method takes the job's judging_retry capability and refuses any other with StoreAccessError, so no request path
reaches these rows across scopes.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Literal, Protocol

from dure_mem.domain.models import CallerPrincipal, InternalCapability, ScopeRef
from dure_mem.ports.store import Lease

# Why a record waits that is not the model's answer. The model's own reasons are errors.LlmFailureReason.
# abandoned: a collected record whose lease ran out with no request left working on it (a cancel, a crash, a database
# error after the record committed). Nothing is known about the provider, so its retry is not one of the timed ones.
# retry_time_limit: a retry that did not finish within its own time bound.
# retry_error: a retry that failed for a reason other than the model's answer, such as a database error, or that left
# the record leased without putting it back, such as when the server stopped.
# author_unreachable: the record's author is gone, or no longer writes to the record's scope, so no retry can run as
# them; the record waits for an admin.
RetryCode = Literal["abandoned", "retry_time_limit", "retry_error", "author_unreachable"]

# How long a record waits before each of its timed retries. Once it has had them all, it waits for an admin.
TIMED_WAITS = (timedelta(minutes=1), timedelta(minutes=10), timedelta(hours=1))


@dataclass(frozen=True)
class DueRecord:
    """A record the job has leased to retry. caller is the record's author as the principals registry has them now,
    with only the write scope the record's scope needs. retry_count counts the timed retries made, this one included."""

    caller: CallerPrincipal
    lease: Lease
    scope: ScopeRef
    text: str = field(repr=False)
    retry_count: int

    @property
    def record_id(self) -> int:
        return self.lease.record_id


@dataclass(frozen=True)
class AdminNotice:
    """A record that waits for an admin: its timed retries are spent, its model answer cannot be retried, or no retry
    can run as its author. code is its last_error_code."""

    org_id: str
    record_id: int
    code: str | None
    retry_count: int


class RetryQueue(Protocol):
    async def orgs(self) -> list[str]:
        """Every org, so the job can visit each one. Reads org ids only."""
        ...

    async def sweep(self, capability: InternalCapability) -> int:
        """Move the org's collected records whose lease ran out with no request working on them to judging_pending.
        A record that has not been retried yet moves as abandoned and is due now. One that has was left by a retry
        that did not put it back: it moves as retry_error and waits like any failed retry, so a record that keeps
        failing that way still ends with an admin. A request that took the record over in time keeps it: the move
        compares the lease. Returns how many moved."""
        ...

    async def claim_due(self, capability: InternalCapability, *, limit: int) -> list[DueRecord]:
        """Lease up to limit of the org's due records to the job, oldest due first, counting a timed retry for each
        one that is not abandoned. It answers nothing while another claim for the same org is under way, so two
        processes do not claim for one org at once. A record whose author cannot be rebuilt is not returned: it is
        moved to wait for an admin as author_unreachable."""
        ...

    async def requeue(self, capability: InternalCapability, leases: Sequence[Lease], code: RetryCode) -> bool:
        """Put a record whose retry failed for code back to wait, counted like a model failure: due after its next
        timed wait, or for an admin once its timed retries are spent. leases are all those the retry may hold on the
        one record, since the newest may be one whose COMMIT did not go through. It matches whichever of them the
        record holds, or a lease the retry has already ended that no request has taken since. False, changing nothing,
        when it holds none of them: another request has it, or it is no longer collected."""
        ...

    async def take_notices(self, capability: InternalCapability) -> list[AdminNotice]:
        """The org's records that wait for an admin and have not been reported, each marked reported as it is
        returned. So each is reported at most once: one whose notice then fails to go out is not returned again, and
        an admin still finds it among the waiting records."""
        ...
