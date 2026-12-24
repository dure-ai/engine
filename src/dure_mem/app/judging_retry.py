"""The judging retry job: records that wait for judging are run again until they are judged or need an admin.

A record waits in judging_pending when its model call failed, or when its request left it collected with a lease that
ran out (a cancel, a crash, a database error once the record committed). The job visits every org in turn. For each
it moves those abandoned records to wait, leases a few due records, runs each one again as its author, from the
extraction on, with the same steps as memory_record, and reports to an admin each record that now waits for one.

A model failure waits a minute, then ten minutes, then an hour, and after three timed retries it waits for an admin;
an invalid_response, which the same call would answer again, waits for an admin at once. An abandoned record is retried
at once and is not counted, since its last attempt told nothing about the provider. A retry that ends without putting
its record back, such as when the server stops, is one that failed: the record takes its next wait, so none is retried
without an end.

The job runs in the dure-serve process, so its model calls share that process's cost budget and per-key concurrency
slots with live requests. It takes only a few of them: one org at a time, and at most RetrySettings.concurrency
records at once. That holds for one dure-serve process; a second process would run a second job with its own budget
and slots, and the store only keeps the two from claiming for one org at once or leasing one record twice.
"""

import logging
import math
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

import anyio

from dure_mem.app.ingest_service import Admitted, IngestService, LeaseHold, Propose, RecordOutcome
from dure_mem.domain.models import InternalCapability
from dure_mem.errors import DureError
from dure_mem.ports.deadline import REQUEST_DEADLINE
from dure_mem.ports.retry import AdminNotice, DueRecord, RetryCode, RetryQueue
from dure_mem.ports.store import LEASE_LENGTH, Lease

logger = logging.getLogger(__name__)
admin_log = logging.getLogger("dure_mem.admin")

# Tells an admin that a record waits for them.
type AdminNotify = Callable[[AdminNotice], Awaitable[None]]


async def log_admin_notice(notice: AdminNotice) -> None:
    """An AdminNotify that writes the notice to the dure_mem.admin log, which an operator routes to whoever administers
    the org. It names the record and the code, never the text."""
    admin_log.warning(
        "record %d in org %s waits for an admin: code=%s timed_retries=%d",
        notice.record_id,
        notice.org_id,
        notice.code,
        notice.retry_count,
    )


@dataclass(frozen=True)
class RetrySettings:
    """interval_s: how long the job waits between visits to every org. concurrency: how many records it runs at once,
    in one org at a time, so the job never holds more of the model's per-key slots than this. time_limit_s: how long
    one record's retry may take, extraction and judging together; there is no request whose time limit would bound
    it. It is shorter than a lease, so a record is not swept while its retry still runs."""

    interval_s: float = 30.0
    concurrency: int = 2
    time_limit_s: float = 120.0

    def __post_init__(self) -> None:
        problems = [
            f"{name} must be a finite number above 0, got {value!r}"
            for name, value in (("interval_s", self.interval_s), ("time_limit_s", self.time_limit_s))
            if not (isinstance(value, int | float) and math.isfinite(value) and value > 0)  # pyright: ignore[reportUnnecessaryIsInstance]
        ]
        if not isinstance(self.concurrency, int) or self.concurrency < 1:  # pyright: ignore[reportUnnecessaryIsInstance]
            problems.append(f"concurrency must be an int of 1 or more, got {self.concurrency!r}")
        if not problems and self.time_limit_s >= LEASE_LENGTH.total_seconds():
            problems.append(f"time_limit_s must be below a lease, {LEASE_LENGTH}, got {self.time_limit_s!r}")
        if problems:
            raise ValueError("invalid retry settings: " + "; ".join(problems))


class JudgingRetry:
    def __init__(
        self,
        queue: RetryQueue,
        ingest: IngestService,
        propose: Propose,
        notify: AdminNotify,
        settings: RetrySettings | None = None,
    ) -> None:
        self._queue: RetryQueue = queue
        self._ingest: IngestService = ingest
        self._propose: Propose = propose
        self._notify: AdminNotify = notify
        self._settings: RetrySettings = settings or RetrySettings()

    async def run(self) -> None:
        """Visit every org, wait interval_s, and again, until cancelled. A failure in one visit is logged and the next
        visit goes on, so a database that is briefly away does not end the job."""
        while True:
            await self.visit_all()
            await anyio.sleep(self._settings.interval_s)

    async def visit_all(self) -> None:
        """One visit to every org, one org after another. An org whose visit fails is logged and skipped."""
        try:
            orgs = await self._queue.orgs()
        except Exception as e:  # noqa: BLE001 - the job must outlive a failed visit; the next one tries again
            logger.error("judging retry could not list the orgs: %s", type(e).__name__)
            return
        for org in orgs:
            try:
                await self.visit(org)
            except Exception as e:  # noqa: BLE001 - one org's failure must not stop the others
                logger.error("judging retry failed in org %s: %s", org, type(e).__name__)

    async def visit(self, org_id: str) -> None:
        """Move the org's abandoned records to wait, retry up to concurrency of its due records at once, and report the
        records that now wait for an admin. A notice that cannot be sent is logged, and the others still go out."""
        capability = InternalCapability("judging_retry", org_id, "retry records waiting for judging")
        _ = await self._queue.sweep(capability)
        due = await self._queue.claim_due(capability, limit=self._settings.concurrency)
        async with anyio.create_task_group() as tasks:
            for record in due:
                tasks.start_soon(self._retry, capability, record)
        for notice in await self._queue.take_notices(capability):
            try:
                await self._notify(notice)
            except Exception as e:  # noqa: BLE001 - the record is marked reported already, so the rest must go on
                logger.error(
                    "judging retry could not tell an admin about record %d: %s", notice.record_id, type(e).__name__
                )

    async def _retry(self, capability: InternalCapability, record: DueRecord) -> None:
        """Run one record again within time_limit_s, and put it back to wait, counted, when the retry itself failed. A
        model failure has already put it back through IngestService. Never raises but for a cancel, so one record's
        failure does not cancel the others that run beside it."""
        limit = self._settings.time_limit_s
        hold = LeaseHold((record.lease,))
        code: RetryCode | None = None
        # Read by the model adapters, as for a request, so a call that cannot finish in time is not started.
        deadline = REQUEST_DEADLINE.set(anyio.current_time() + limit)
        try:
            with anyio.move_on_after(limit) as bound:
                try:
                    await self._attempt(record, hold)
                except Exception as e:  # noqa: BLE001 - logged, and the record waits again
                    if isinstance(e, DureError) and e.error_code == "NOT_ENOUGH_TIME":
                        code = "retry_time_limit"
                    else:
                        logger.error("judging retry of record %d failed: %s", record.record_id, type(e).__name__)
                        code = "retry_error"
            if bound.cancelled_caught:
                # holding ended the lease on the way out, as for a cancelled request.
                logger.warning("judging retry of record %d ran out of its %s s", record.record_id, limit)
                code = "retry_time_limit"
        finally:
            REQUEST_DEADLINE.reset(deadline)
        if code is not None:
            await self._requeue(capability, hold.leases, code)

    async def _attempt(self, record: DueRecord, hold: LeaseHold) -> None:
        """The record's run as memory_record runs it after its claim. Every lease judging may
        hold is kept in hold, so a retry that fails while judging puts the record back whichever of them it holds."""
        result: RecordOutcome | Admitted = await self._ingest.resume(
            record.caller, record.lease, record.scope, record.text
        )
        if isinstance(result, Admitted):
            # One hold for judging and the proposal, as memory_record runs them: judging notes the lease it renews.
            async with self._ingest.holding(record.caller, result.lease) as steps:
                try:
                    judged = await self._ingest.judge(record.caller, result, steps)
                    result = judged if isinstance(judged, RecordOutcome) else await self._propose(record.caller, judged)
                finally:
                    hold.leases = (*steps.leases, *hold.leases)
        logger.info("judging retry of record %d: %s %s", record.record_id, result.outcome, result.reason or "")

    async def _requeue(self, capability: InternalCapability, leases: Sequence[Lease], code: RetryCode) -> None:
        record_id = leases[0].record_id
        try:
            requeued = await self._queue.requeue(capability, leases, code)
        except Exception as e:  # noqa: BLE001 - the record's lease runs out and the job finds it again
            logger.error("judging retry could not put record %d back to wait: %s", record_id, type(e).__name__)
            return
        if not requeued:
            logger.info("judging retry did not put record %d back: it no longer holds the record", record_id)
