"""The judging retry job against the database: when a waiting record is retried, as whom, how its waits grow, when an
admin is told, and what keeps two runs, other orgs and other requests apart."""

import hashlib
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from typing import override

import anyio
import psycopg
import pytest

from dure_mem.adapters.mcp.entry import DureMCPServer
from dure_mem.adapters.mcp.server import create_app, rerun_with
from dure_mem.app.ingest_service import Admitted, IngestService, Judged, RecordOutcome
from dure_mem.app.judging_retry import JudgingRetry, RetrySettings, log_admin_notice
from dure_mem.app.proposal_service import propose
from dure_mem.config import LlmSettings, UpstageEndpoint
from dure_mem.domain.models import CallerPrincipal, HmacKey, InternalCapability, ScopeRef, ScopeType
from dure_mem.domain.tokens import Role, Scope
from dure_mem.errors import (
    DureError,
    LlmFailureReason,
    LlmUnavailableError,
    NoTimeForCallError,
    StoreAccessError,
    StoreError,
)
from dure_mem.infra.hash_embedder import HashEmbedder
from dure_mem.infra.postgres.llm_budget import PgBudgetStore
from dure_mem.infra.postgres.pool import AsyncPool
from dure_mem.infra.postgres.repos import PgEmbedCache, PgRecords
from dure_mem.infra.postgres.retry_queue import PgRetryQueue, author_caller
from dure_mem.infra.postgres.uow import PgStore
from dure_mem.infra.upstage.fake import FakeLlm
from dure_mem.infra.upstage.llm_client import SolarLlm
from dure_mem.infra.upstage.paid_call import PaidCalls
from dure_mem.infra.upstage.transport import HttpResponse
from dure_mem.ports.ledger import LedgerRow, TokenUsage
from dure_mem.ports.llm import (
    Comparison,
    ExistingKnowledgeBrief,
    ExtractedClaimDraft,
    Extraction,
    LlmCallMeta,
    LlmComparisonResult,
    LlmPort,
)
from dure_mem.ports.retry import AdminNotice, RetryCode
from dure_mem.ports.store import Lease
from tests.async_barrier import Barrier
from tests.auth_world import MemoryAudit, World
from tests.blocking import WAIT_S, Blocker
from tests.knowledge_db import add_knowledge
from tests.mcp_http_client import serving
from tests.solar_doubles import API_KEY, PROMPT_HMAC, Script
from tests.store_db import TEST_SETTINGS, Seeded, caller, open_store, slow_commits_of

KEY = HmacKey("test-key-1", b"k" * 32)
DIFF_KEY = HmacKey("test-diff-key-1", b"d" * 32)
TEXT = "Deploys stop on Thursdays. Hotfixes are the exception."
QUOTE = "Deploys stop on Thursdays."
HOTFIX_QUOTE = "Hotfixes are the exception."
ALL_WRITES: frozenset[Scope] = frozenset(
    {"memory:read", "memory:write:personal", "memory:write:team", "memory:write:org"}
)
# The key the claim's advisory lock takes for acme-org.
ACME_CLAIM_LOCK = '["judging_retry.claim", "acme-org"]'

pytestmark = pytest.mark.anyio

# One step of a scripted extraction: answer (None), fail with a model failure reason, or raise.
type Step = LlmFailureReason | Exception | None
# What a stand-in judge does before it ends judging: wait on something, or fail with an exception.
type Before = Callable[[], Awaitable[None]] | Exception


def writer(principal: str = "bob", org: str = "acme-org") -> CallerPrincipal:
    return replace(caller(org=org, principal=principal), scopes=ALL_WRITES)


def retry_capability(org: str = "acme-org") -> InternalCapability:
    return InternalCapability("judging_retry", org, "test")


class StepLlm(FakeLlm):
    """Extracts one candidate whose quote is in TEXT, after the scripted steps: each call takes the next step, and once
    they run out every call answers."""

    def __init__(self, *steps: Step, claims: Sequence[ExtractedClaimDraft] | None = None) -> None:
        super().__init__(claims=[ExtractedClaimDraft("No deploys on Thursday", QUOTE, ())] if claims is None else claims)
        self._steps: list[Step] = list(steps)

    @override
    async def extract_claims(
        self, raw_text: str, *, previous_text: str | None, scope: ScopeRef, record_id: int | None = None
    ) -> Extraction:
        step = self._steps.pop(0) if self._steps else None
        match step:
            case None:
                return await super().extract_claims(
                    raw_text, previous_text=previous_text, scope=scope, record_id=record_id
                )
            case Exception():
                self.calls.append(("extract", record_id))
                raise step
            case reason:
                self.calls.append(("extract", record_id))
                raise LlmUnavailableError(reason, "scripted")


class PartlyRepeating(StepLlm):
    """Extracts two candidates from TEXT, and calls the one that quotes QUOTE the same as the nearest revision and the
    other one new."""

    def __init__(self) -> None:
        super().__init__(
            claims=[
                ExtractedClaimDraft("No deploys on Thursday", QUOTE, ()),
                ExtractedClaimDraft("Hotfixes may be deployed", HOTFIX_QUOTE, ()),
            ]
        )

    @override
    async def compare_claim(
        self,
        candidate: ExtractedClaimDraft,
        existing: Sequence[ExistingKnowledgeBrief],
        *,
        scope: ScopeRef,
        record_id: int | None = None,
    ) -> Comparison:
        self.calls.append(("compare", record_id))
        if candidate.quote_text == QUOTE:
            answer = LlmComparisonResult("same", existing[0].revision_id, 0.9, None, True, "exact_match")
        else:
            answer = LlmComparisonResult("new", None, 0.9, None, True, "unrelated")
        return Comparison(answer, LlmCallMeta("fake", TokenUsage(0, 0), 0.0))


class HeldLlm(StepLlm):
    """Waits at blocker in each extraction."""

    def __init__(self) -> None:
        super().__init__()
        self.blocker = Blocker()

    @override
    async def extract_claims(
        self, raw_text: str, *, previous_text: str | None, scope: ScopeRef, record_id: int | None = None
    ) -> Extraction:
        await self.blocker.hold()
        return await super().extract_claims(raw_text, previous_text=previous_text, scope=scope, record_id=record_id)


# A chat completion that extracts nothing, so the record is judged with no further model call.
NO_CLAIMS = {
    "choices": [{"message": {"content": '{"claims": [], "unclaimed_sentences": []}'}, "finish_reason": "stop"}],
    "model": "m",
}


def capped_solar(pool: AsyncPool, script: Script) -> SolarLlm:
    """The real chat client on script, with a cap of 1 USD that is counted in Postgres."""

    async def drop(_: LedgerRow) -> None:
        return None

    settings = LlmSettings(UpstageEndpoint(API_KEY), budget_usd=1.0)
    calls = PaidCalls.from_settings(
        settings, budget_store=PgBudgetStore(pool, TEST_SETTINGS), ledger=drop, transport=script
    )
    return SolarLlm(settings, calls=calls, prompt_hmac=PROMPT_HMAC)


@dataclass
class Judging:
    """A stand-in for the step that makes the proposal, which ends the record's judging as that step will: mark_judged
    under the lease it was given. before, when set, runs first in each call (taken in order), to make it slow or
    fail."""

    store: PgStore
    before: list[Before | None] = field(default_factory=list)
    seen: list[tuple[CallerPrincipal, Judged]] = field(default_factory=list)

    async def __call__(self, who: CallerPrincipal, admitted: Judged) -> RecordOutcome:
        self.seen.append((who, admitted))
        step = self.before.pop(0) if self.before else None
        if isinstance(step, Exception):
            raise step
        if step is not None:
            await step()
        async with self.store.write_tx(who) as uow:
            if not await uow.records.mark_judged(admitted.lease):
                raise AssertionError("the judge lost its lease")
        return RecordOutcome("no_change", admitted.record_id)


class LosingQueue(PgRetryQueue):
    """A queue whose requeue fails, as when the database is away, so a failed retry leaves its record leased."""

    @override
    async def requeue(self, capability: InternalCapability, leases: Sequence[Lease], code: RetryCode) -> bool:
        raise StoreError("scripted")


class KeepingQueue(PgRetryQueue):
    """A queue that keeps the leases each requeue was given."""

    def __init__(self, pool: AsyncPool) -> None:
        super().__init__(pool)
        self.given: list[Sequence[Lease]] = []

    @override
    async def requeue(self, capability: InternalCapability, leases: Sequence[Lease], code: RetryCode) -> bool:
        self.given.append(leases)
        return await super().requeue(capability, leases, code)


@dataclass
class Notices:
    got: list[AdminNotice] = field(default_factory=list)

    async def __call__(self, notice: AdminNotice) -> None:
        self.got.append(notice)


@dataclass
class Rig:
    seeded: Seeded
    store: PgStore
    pool: AsyncPool
    notices: Notices = field(default_factory=Notices)

    def ingest(self, llm: LlmPort, embedder: HashEmbedder | None = None) -> IngestService:
        return IngestService(self.store, llm, embedder or HashEmbedder(), MemoryAudit(), KEY)

    def job(
        self,
        llm: LlmPort,
        judge: Judging,
        settings: RetrySettings | None = None,
        embedder: HashEmbedder | None = None,
    ) -> JudgingRetry:
        return JudgingRetry(PgRetryQueue(self.pool), rerun_with(self.ingest(llm, embedder), judge), self.notices, settings)

    async def waiting(
        self, failure: LlmFailureReason = "llm_error", who: CallerPrincipal | None = None, scope: ScopeType = "team"
    ) -> int:
        """Record TEXT with an extraction that fails, so the record waits, and return its id."""
        result = await self.ingest(StepLlm(failure)).record(who or writer(), TEXT, scope_type=scope)
        if not isinstance(result, RecordOutcome) or result.outcome != "queued_for_judging":
            raise AssertionError(f"the record does not wait: {result!r}")
        return result.record_id

    def make_due(self, *record_ids: int) -> None:
        self.seeded.db.execute(
            "UPDATE raw_records SET next_retry_at = now() - interval '1 second' WHERE record_id = ANY(%s)",
            list(record_ids),
        )

    def abandon(self, record_id: int) -> None:
        """Leave the record as a request that stopped leaves it: collected, its lease run out."""
        self.seeded.db.execute(
            "UPDATE raw_records SET ingest_status = 'collected', last_error_code = NULL,"
            " next_retry_at = now() - interval '1 second' WHERE record_id = %s",
            record_id,
        )

    def state(self, record_id: int) -> tuple[object, ...]:
        [row] = self.seeded.db.query(
            "SELECT ingest_status, last_error_code, retry_count FROM raw_records WHERE record_id = %s", record_id
        )
        return row

    def sources(self, revision_id: int) -> object:
        [(found,)] = self.seeded.db.query(
            "SELECT source_record_ids FROM knowledge_revisions WHERE revision_id = %s", revision_id
        )
        return found

    def wait_minutes(self, record_id: int) -> int | None:
        """How long until the record is due, in whole minutes; None when it waits for an admin."""
        [(minutes,)] = self.seeded.db.query(
            "SELECT round(extract(epoch FROM next_retry_at - now()) / 60)::int FROM raw_records WHERE record_id = %s",
            record_id,
        )
        return None if minutes is None else int(str(minutes))


@pytest.fixture
async def rig(seeded: Seeded) -> AsyncIterator[Rig]:
    async with open_store(seeded.db.app_url) as (store, pool):
        yield Rig(seeded, store, pool)


# When a record is retried


async def test_a_due_record_is_judged_as_its_author(rig: Rig) -> None:
    record_id = await rig.waiting()
    rig.make_due(record_id)
    judge = Judging(rig.store)

    await rig.job(StepLlm(), judge).visit("acme-org")

    assert [(who.principal_id, admitted.record_id, admitted.scope) for who, admitted in judge.seen] == [
        ("bob", record_id, ScopeRef("acme-org", "team", "team-a"))
    ]


async def test_a_judged_retry_leaves_the_record_judged_with_one_timed_retry(rig: Rig) -> None:
    record_id = await rig.waiting()
    rig.make_due(record_id)

    await rig.job(StepLlm(), Judging(rig.store)).visit("acme-org")

    assert rig.state(record_id) == ("judged", "llm_error", 1)


async def test_a_record_that_is_not_due_yet_is_left_waiting(rig: Rig) -> None:
    record_id = await rig.waiting()
    llm = StepLlm()

    await rig.job(llm, Judging(rig.store)).visit("acme-org")

    assert (llm.calls, rig.state(record_id)) == ([], ("judging_pending", "llm_error", 0))


async def test_the_retry_runs_the_extraction_again_for_the_record(rig: Rig) -> None:
    record_id = await rig.waiting()
    rig.make_due(record_id)
    llm = StepLlm()

    await rig.job(llm, Judging(rig.store)).visit("acme-org")

    assert llm.calls == [("extract", record_id)]


async def test_a_retry_whose_candidates_all_drop_ends_judged_without_judging(rig: Rig) -> None:
    record_id = await rig.waiting()
    rig.make_due(record_id)
    judge = Judging(rig.store)
    llm = StepLlm(claims=[ExtractedClaimDraft("Nothing", "not in the text", ())])

    await rig.job(llm, judge).visit("acme-org")

    assert (judge.seen, rig.state(record_id)) == ([], ("judged", "llm_error", 1))


async def test_a_retry_stores_the_records_proposal_as_memory_record_does(rig: Rig) -> None:
    record_id = await rig.waiting()
    rig.make_due(record_id)
    ingest = rig.ingest(StepLlm())
    rerun = rerun_with(ingest, partial(propose, rig.store, DIFF_KEY))

    await JudgingRetry(PgRetryQueue(rig.pool), rerun, rig.notices).visit("acme-org")

    assert rig.state(record_id)[0] == "judged"
    [(change_set_id, status)] = rig.seeded.db.query(
        "SELECT change_set_id, status FROM change_sets WHERE record_id = %s", record_id
    )
    assert status == "pending"
    again = await ingest.record(writer(), TEXT)
    assert isinstance(again, RecordOutcome)
    assert (again.outcome, again.record_id, again.change_set_id) == ("needs_decision", record_id, change_set_id)


# How long a record waits


async def test_each_failed_retry_waits_longer_and_the_third_waits_for_an_admin(rig: Rig) -> None:
    record_id = await rig.waiting()
    job = rig.job(StepLlm("llm_error", "llm_error", "llm_error"), Judging(rig.store))
    waits = [rig.wait_minutes(record_id)]
    for _ in range(3):
        rig.make_due(record_id)
        await job.visit("acme-org")
        waits.append(rig.wait_minutes(record_id))

    assert waits == [1, 10, 60, None]


async def test_a_record_whose_timed_retries_are_spent_is_reported_to_an_admin(rig: Rig) -> None:
    record_id = await rig.waiting("llm_rate_limited")
    job = rig.job(StepLlm("llm_rate_limited", "llm_rate_limited", "llm_rate_limited"), Judging(rig.store))
    for _ in range(3):
        rig.make_due(record_id)
        await job.visit("acme-org")

    assert rig.notices.got == [AdminNotice("acme-org", record_id, "llm_rate_limited", 3)]


async def test_a_record_waiting_for_an_admin_is_not_retried(rig: Rig) -> None:
    record_id = await rig.waiting("invalid_response")
    llm = StepLlm()

    await rig.job(llm, Judging(rig.store)).visit("acme-org")

    assert (llm.calls, rig.state(record_id)) == ([], ("judging_pending", "invalid_response", 0))


async def test_an_invalid_response_is_reported_to_an_admin_at_the_next_visit(rig: Rig) -> None:
    record_id = await rig.waiting("invalid_response")

    await rig.job(StepLlm(), Judging(rig.store)).visit("acme-org")

    assert rig.notices.got == [AdminNotice("acme-org", record_id, "invalid_response", 0)]


async def test_a_record_is_reported_to_an_admin_once(rig: Rig) -> None:
    _ = await rig.waiting("invalid_response")
    job = rig.job(StepLlm(), Judging(rig.store))

    await job.visit("acme-org")
    await job.visit("acme-org")

    assert len(rig.notices.got) == 1


async def test_an_invalid_response_on_a_retry_waits_for_an_admin(rig: Rig) -> None:
    record_id = await rig.waiting()
    rig.make_due(record_id)

    await rig.job(StepLlm("invalid_response"), Judging(rig.store)).visit("acme-org")

    assert (rig.state(record_id), rig.wait_minutes(record_id)) == (("judging_pending", "invalid_response", 1), None)


async def test_a_judging_step_that_fails_on_a_retry_waits_its_next_timed_wait(rig: Rig) -> None:
    record_id = await rig.waiting()
    rig.make_due(record_id)
    judge = Judging(rig.store)

    await rig.job(StepLlm(), judge, embedder=HashEmbedder(fail_with="llm_error")).visit("acme-org")

    assert (judge.seen, rig.state(record_id), rig.wait_minutes(record_id)) == (
        [],
        ("judging_pending", "llm_error", 1),
        10,
    )


async def test_a_retry_over_the_cost_cap_sends_nothing_and_goes_through_once_the_cap_has_room(rig: Rig) -> None:
    record_id = await rig.waiting("budget_exceeded")
    script = Script(HttpResponse(200, {}, json.dumps(NO_CLAIMS).encode()))
    llm = capped_solar(rig.pool, script)
    rig.seeded.db.execute(
        "INSERT INTO llm_budget_spent (key_digest, utc_day, spent_usd) VALUES (%s, (now() AT TIME ZONE 'UTC')::date, 1)",
        hashlib.sha256(API_KEY.encode()).digest(),
    )
    job = rig.job(llm, Judging(rig.store))
    rig.make_due(record_id)

    await job.visit("acme-org")

    assert (script.sent, rig.state(record_id), rig.wait_minutes(record_id)) == (
        [],
        ("judging_pending", "budget_exceeded", 1),
        10,
    )
    rig.seeded.db.execute("UPDATE llm_budget_spent SET utc_day = utc_day - 1")  # as after midnight
    rig.make_due(record_id)
    await job.visit("acme-org")
    assert (len(script.sent), rig.state(record_id)) == (1, ("judged", "budget_exceeded", 2))
    assert rig.seeded.db.query("SELECT count(*) FROM llm_budget_holds") == [(0,)]


# Records left by a request that stopped


async def test_a_record_left_by_a_request_refused_for_time_is_retried_without_counting(rig: Rig) -> None:
    with pytest.raises(DureError, match="NOT_ENOUGH_TIME"):
        _ = await rig.ingest(StepLlm(NoTimeForCallError("extract", "test"))).record(writer(), TEXT)
    [(stored,)] = rig.seeded.db.query("SELECT record_id FROM raw_records")
    record_id = int(str(stored))
    judge = Judging(rig.store)

    await rig.job(StepLlm(), judge).visit("acme-org")

    assert (len(judge.seen), rig.state(record_id)) == (1, ("judged", "abandoned", 0))


async def test_a_record_a_retry_left_leased_takes_its_next_timed_wait(rig: Rig) -> None:
    record_id = await rig.waiting()
    rig.make_due(record_id)
    judge = Judging(rig.store, before=[RuntimeError("judging broke")])
    await JudgingRetry(LosingQueue(rig.pool), rerun_with(rig.ingest(StepLlm()), judge), rig.notices).visit("acme-org")
    assert rig.state(record_id) == ("collected", "llm_error", 1)
    rig.make_due(record_id)

    swept = await PgRetryQueue(rig.pool).sweep(retry_capability())

    assert (swept, rig.state(record_id), rig.wait_minutes(record_id)) == (1, ("judging_pending", "retry_error", 1), 10)


async def test_a_record_every_retry_leaves_leased_ends_with_an_admin(rig: Rig) -> None:
    record_id = await rig.waiting()
    rig.abandon(record_id)
    judge = Judging(rig.store, before=[RuntimeError("judging broke") for _ in range(10)])
    job = JudgingRetry(LosingQueue(rig.pool), rerun_with(rig.ingest(StepLlm()), judge), rig.notices)

    # Each round lets a lease run out or a wait pass, whichever the record is in. The retry of the abandoned record is
    # not counted, so four retries end with an admin; ten rounds would let more of them run.
    for _ in range(10):
        if rig.wait_minutes(record_id) is not None:
            rig.make_due(record_id)
        await job.visit("acme-org")

    assert (len(judge.seen), rig.notices.got) == (4, [AdminNotice("acme-org", record_id, "retry_error", 3)])


async def test_a_record_whose_lease_ran_out_waits_as_abandoned_and_due_now(rig: Rig) -> None:
    record_id = await rig.waiting()
    rig.abandon(record_id)

    swept = await PgRetryQueue(rig.pool).sweep(retry_capability())

    assert (swept, rig.state(record_id), rig.wait_minutes(record_id)) == (1, ("judging_pending", "abandoned", 0), 0)


async def test_an_abandoned_record_that_fails_again_waits_its_first_timed_wait(rig: Rig) -> None:
    record_id = await rig.waiting()
    rig.abandon(record_id)

    await rig.job(StepLlm("llm_error"), Judging(rig.store)).visit("acme-org")

    assert (rig.state(record_id), rig.wait_minutes(record_id)) == (("judging_pending", "llm_error", 0), 1)


async def test_a_collected_record_that_is_already_a_source_is_judged_again_and_stays_a_source_once(rig: Rig) -> None:
    revision = add_knowledge(
        rig.seeded.db, ScopeRef("acme-org", "team", "team-a"), "No deploys on Thursday", quote=QUOTE
    )
    ingest = rig.ingest(PartlyRepeating())
    admitted = await ingest.record(writer(), TEXT)
    assert isinstance(admitted, Admitted)
    # The request's judging attaches the record for one candidate, and the step that proposes the other then fails.
    with pytest.raises(RuntimeError, match="proposing broke"):
        async with ingest.holding(writer(), admitted.lease) as hold:
            assert isinstance(await ingest.judge(writer(), admitted, hold), Judged)
            raise RuntimeError("proposing broke")
    record_id = admitted.record_id
    assert (rig.state(record_id), rig.sources(revision)) == (("collected", None, 0), [record_id])
    rig.make_due(record_id)
    judge = Judging(rig.store)

    await rig.job(PartlyRepeating(), judge).visit("acme-org")

    # Only the candidate that repeats nothing is proposed: the other one was attached again, which added nothing.
    [(_, judged)] = judge.seen
    assert [one.candidate.draft.quote_text for one in judged.candidates] == [HOTFIX_QUOTE]
    assert rig.state(record_id) == ("judged", "abandoned", 0)
    assert rig.sources(revision) == [record_id]


async def test_a_request_holds_its_record_for_ten_minutes(rig: Rig) -> None:
    admitted = await rig.ingest(StepLlm()).record(writer(), TEXT)
    assert isinstance(admitted, Admitted)

    assert rig.wait_minutes(admitted.record_id) == 10


async def test_a_record_a_request_still_holds_is_not_swept(rig: Rig) -> None:
    admitted = await rig.ingest(StepLlm()).record(writer(), TEXT)
    assert isinstance(admitted, Admitted)

    swept = await PgRetryQueue(rig.pool).sweep(retry_capability())

    assert (swept, rig.state(admitted.record_id)) == (0, ("collected", None, 0))


async def test_an_abandoned_record_sent_again_is_answered_with_no_reason(rig: Rig) -> None:
    record_id = await rig.waiting()
    rig.abandon(record_id)
    _ = await PgRetryQueue(rig.pool).sweep(retry_capability())

    again = await rig.ingest(StepLlm()).record(writer(), TEXT)

    assert again == RecordOutcome("queued_for_judging", record_id)


async def test_a_text_sent_again_while_its_retry_runs_waits_for_the_retry(rig: Rig) -> None:
    record_id = await rig.waiting()
    rig.make_due(record_id)
    answers: list[RecordOutcome | Admitted] = []
    resend_llm = StepLlm()

    async def resend() -> None:
        answers.append(await rig.ingest(resend_llm).record(writer(), TEXT))

    await rig.job(StepLlm(), Judging(rig.store, before=[resend])).visit("acme-org")

    assert (answers, resend_llm.calls) == ([RecordOutcome("queued_for_judging", record_id)], [])


# Failures of the retry itself


async def test_a_retry_that_runs_out_of_time_waits_counted(rig: Rig) -> None:
    record_id = await rig.waiting()
    rig.make_due(record_id)
    judge = Judging(rig.store, before=[lambda: anyio.sleep(5)])

    await rig.job(StepLlm(), judge, RetrySettings(time_limit_s=0.5)).visit("acme-org")

    assert (rig.state(record_id), rig.wait_minutes(record_id)) == (("judging_pending", "retry_time_limit", 1), 10)


async def test_a_model_call_refused_for_too_little_time_waits_counted(rig: Rig) -> None:
    record_id = await rig.waiting()
    rig.make_due(record_id)

    await rig.job(StepLlm(NoTimeForCallError("extract", "test")), Judging(rig.store)).visit("acme-org")

    assert (rig.state(record_id), rig.wait_minutes(record_id)) == (("judging_pending", "retry_time_limit", 1), 10)


async def test_the_retry_gives_the_model_adapters_its_time_limit(rig: Rig) -> None:
    record_id = await rig.waiting()
    rig.make_due(record_id)
    left: list[float] = []

    async def read_deadline() -> None:
        from dure_mem.ports.deadline import REQUEST_DEADLINE  # noqa: PLC0415

        left.append(REQUEST_DEADLINE.get() - anyio.current_time())

    await rig.job(StepLlm(), Judging(rig.store, before=[read_deadline]), RetrySettings(time_limit_s=30)).visit(
        "acme-org"
    )

    assert 0 < left[0] <= 30


async def test_a_retry_that_fails_while_judging_waits_counted(rig: Rig) -> None:
    record_id = await rig.waiting()
    rig.make_due(record_id)

    await rig.job(StepLlm(), Judging(rig.store, before=[RuntimeError("judging broke")])).visit("acme-org")

    assert (rig.state(record_id), rig.wait_minutes(record_id)) == (("judging_pending", "retry_error", 1), 10)


async def test_a_refusal_from_the_proposal_step_waits_counted_and_leaves_the_retry_beside_it_running(rig: Rig) -> None:
    team = await rig.waiting()
    personal = await rig.waiting(scope="personal")
    rig.make_due(team, personal)
    judge = Judging(rig.store, before=[DureError("STALE_CHANGE_SET", "scripted"), lambda: anyio.sleep(0.2)])

    await rig.job(StepLlm(), judge).visit("acme-org")

    assert sorted((str(status), str(code)) for status, code, _ in (rig.state(team), rig.state(personal))) == [
        ("judged", "llm_error"),
        ("judging_pending", "retry_error"),
    ]


async def test_a_retry_whose_renewed_lease_was_never_committed_waits_counted(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    record_id = await rig.waiting()
    rig.make_due(record_id)

    # Judging renews the lease and then caches the passage in the same transaction, so this rolls the renewal back.
    async def fail(*_: object, **__: object) -> bool:
        raise StoreError("scripted")

    monkeypatch.setattr(PgEmbedCache, "put", fail)

    await rig.job(StepLlm(), Judging(rig.store)).visit("acme-org")

    assert (rig.state(record_id), rig.wait_minutes(record_id)) == (("judging_pending", "retry_error", 1), 10)


async def test_a_failed_retry_hands_back_each_lease_it_held_once(rig: Rig) -> None:
    rig.make_due(await rig.waiting())
    queue = KeepingQueue(rig.pool)
    judge = Judging(rig.store, before=[RuntimeError("judging broke")])

    await JudgingRetry(queue, rerun_with(rig.ingest(StepLlm()), judge), rig.notices).visit("acme-org")

    # The claim's, the one renewed after the extraction and the one renewed by judging.
    [leases] = queue.given
    assert (len(leases), len(set(leases))) == (3, 3)


async def test_the_log_of_a_failed_retry_names_the_record_and_not_the_text(
    rig: Rig, caplog: pytest.LogCaptureFixture
) -> None:
    record_id = await rig.waiting()
    rig.make_due(record_id)

    with caplog.at_level(logging.ERROR):
        await rig.job(StepLlm(), Judging(rig.store, before=[RuntimeError(TEXT)])).visit("acme-org")

    assert [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR] == [
        f"memory_record failed on stored record {record_id}: RuntimeError",
        f"judging retry of record {record_id} failed: RuntimeError",
    ]


async def test_one_failed_retry_does_not_stop_the_other_in_the_same_visit(rig: Rig) -> None:
    team = await rig.waiting()
    personal = await rig.waiting(scope="personal")
    rig.make_due(team, personal)

    await rig.job(StepLlm(), Judging(rig.store, before=[RuntimeError("first"), None])).visit("acme-org")

    assert sorted(str(rig.state(r)[0]) for r in (team, personal)) == ["judged", "judging_pending"]


async def test_a_notice_that_cannot_be_sent_does_not_stop_the_others(
    rig: Rig, caplog: pytest.LogCaptureFixture
) -> None:
    ids = {await rig.waiting("invalid_response"), await rig.waiting("invalid_response", scope="personal")}
    sent: list[int] = []

    async def notify(notice: AdminNotice) -> None:
        sent.append(notice.record_id)
        if len(sent) == 1:
            raise RuntimeError(TEXT)

    job = JudgingRetry(PgRetryQueue(rig.pool), rerun_with(rig.ingest(StepLlm()), Judging(rig.store)), notify)
    with caplog.at_level(logging.ERROR):
        await job.visit("acme-org")

    assert set(sent) == ids
    assert [r.getMessage() for r in caplog.records] == [
        f"judging retry could not tell an admin about record {sent[0]}: RuntimeError"
    ]


# Who the retry runs as


async def test_a_record_whose_author_moved_team_waits_for_an_admin(rig: Rig) -> None:
    record_id = await rig.waiting()
    rig.make_due(record_id)
    rig.seeded.db.execute(
        "UPDATE principals SET team_id = 'team-b' WHERE org_id = 'acme-org' AND principal_id = 'bob'"
    )
    judge = Judging(rig.store)

    await rig.job(StepLlm(), judge).visit("acme-org")

    assert (judge.seen, rig.state(record_id), rig.notices.got) == (
        [],
        ("judging_pending", "author_unreachable", 1),
        [AdminNotice("acme-org", record_id, "author_unreachable", 1)],
    )


@pytest.mark.parametrize(
    ("scope", "role", "allowed"),
    [
        (ScopeRef("acme-org", "team", "team-a"), "member", True),
        (ScopeRef("acme-org", "team", "team-b"), "member", False),
        (ScopeRef("acme-org", "personal", "bob"), "member", True),
        (ScopeRef("acme-org", "personal", "alice"), "member", False),
        (ScopeRef("acme-org", "org", "*"), "admin", True),
        (ScopeRef("acme-org", "org", "*"), "reviewer", False),
    ],
)
def test_the_author_is_rebuilt_only_for_a_scope_they_still_write_to(scope: ScopeRef, role: Role, allowed: bool) -> None:
    rebuilt = author_caller("acme-org", "bob", "team-a", role, scope)

    assert (rebuilt is not None) == allowed


def test_the_rebuilt_author_holds_only_the_write_scope_of_the_record() -> None:
    rebuilt = author_caller("acme-org", "bob", "team-a", "admin", ScopeRef("acme-org", "team", "team-a"))

    assert rebuilt is not None
    assert (rebuilt.scopes, rebuilt.token_kind) == (frozenset({"memory:write:team"}), "agent")


# What keeps the job to one org and one run


async def test_a_visit_to_one_org_leaves_another_orgs_records_alone(rig: Rig) -> None:
    record_id = await rig.waiting(who=writer(org="globex-org"))
    rig.make_due(record_id)

    await rig.job(StepLlm(), Judging(rig.store)).visit("acme-org")

    assert rig.state(record_id) == ("judging_pending", "llm_error", 0)


async def test_a_sweep_of_one_org_leaves_another_orgs_records_alone(rig: Rig) -> None:
    record_id = await rig.waiting(who=writer(org="globex-org"))
    rig.abandon(record_id)

    swept = await PgRetryQueue(rig.pool).sweep(retry_capability())

    assert (swept, rig.state(record_id)[0]) == (0, "collected")


async def test_a_record_is_reported_for_its_own_org_only(rig: Rig) -> None:
    record_id = await rig.waiting("invalid_response", who=writer(org="globex-org"))
    job = rig.job(StepLlm(), Judging(rig.store))

    await job.visit("acme-org")
    reported_for_acme = list(rig.notices.got)
    await job.visit("globex-org")

    assert (reported_for_acme, rig.notices.got) == (
        [],
        [AdminNotice("globex-org", record_id, "invalid_response", 0)],
    )


async def test_an_org_whose_visit_fails_does_not_stop_the_next(rig: Rig) -> None:
    class AcmeDown(PgRetryQueue):
        @override
        async def sweep(self, capability: InternalCapability) -> int:
            if capability.org_id == "acme-org":
                raise StoreError("scripted")
            return await super().sweep(capability)

    record_id = await rig.waiting(who=writer(org="globex-org"))
    rig.make_due(record_id)

    await JudgingRetry(AcmeDown(rig.pool), rerun_with(rig.ingest(StepLlm()), Judging(rig.store)), rig.notices).visit_all()

    assert rig.state(record_id)[0] == "judged"


async def test_a_failed_retry_does_not_pull_back_a_record_a_request_took_over(rig: Rig) -> None:
    record_id = await rig.waiting()
    rig.make_due(record_id)
    [claimed] = await PgRetryQueue(rig.pool).claim_due(retry_capability(), limit=1)
    rig.make_due(record_id)  # the retry's lease runs out
    assert isinstance(await rig.ingest(StepLlm()).record(writer(), TEXT), Admitted)

    requeued = await PgRetryQueue(rig.pool).requeue(retry_capability(), [claimed.lease], "retry_error")

    assert (requeued, rig.state(record_id)[0]) == (False, "collected")


async def test_no_claim_runs_while_another_claim_for_the_org_holds_its_lock(rig: Rig) -> None:
    record_id = await rig.waiting()
    rig.make_due(record_id)
    with psycopg.connect(rig.seeded.db.migrator_url) as conn:
        _ = conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", [ACME_CLAIM_LOCK])
        claimed = await PgRetryQueue(rig.pool).claim_due(retry_capability(), limit=5)

    assert (claimed, rig.state(record_id)) == ([], ("judging_pending", "llm_error", 0))


async def test_a_claim_for_another_org_does_not_wait_for_that_lock(rig: Rig) -> None:
    record_id = await rig.waiting(who=writer(org="globex-org"))
    rig.make_due(record_id)
    with psycopg.connect(rig.seeded.db.migrator_url) as conn:
        _ = conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", [ACME_CLAIM_LOCK])
        claimed = await PgRetryQueue(rig.pool).claim_due(retry_capability("globex-org"), limit=5)

    assert [r.record_id for r in claimed] == [record_id]


async def test_a_record_another_transaction_has_locked_is_skipped(rig: Rig) -> None:
    record_id = await rig.waiting()
    rig.make_due(record_id)
    with psycopg.connect(rig.seeded.db.migrator_url) as conn:
        _ = conn.execute("SELECT 1 FROM raw_records WHERE record_id = %s FOR UPDATE", [record_id])
        claimed = await PgRetryQueue(rig.pool).claim_due(retry_capability(), limit=5)

    assert claimed == []


async def test_a_visit_leases_no_more_records_than_its_concurrency(rig: Rig) -> None:
    ids = [
        await rig.waiting(),
        await rig.waiting(scope="personal"),
        await rig.waiting(who=writer("alice"), scope="personal"),
    ]
    rig.make_due(*ids)
    judge = Judging(rig.store)

    await rig.job(StepLlm(), judge, RetrySettings(concurrency=2)).visit("acme-org")

    assert len(judge.seen) == 2


async def test_the_records_of_one_visit_are_retried_at_once(rig: Rig, barrier: Callable[[int], Barrier]) -> None:
    ids = [await rig.waiting(), await rig.waiting(scope="personal")]
    rig.make_due(*ids)
    both = barrier(2)
    judge = Judging(rig.store, before=[both.wait, both.wait])

    await rig.job(StepLlm(), judge, RetrySettings(concurrency=2)).visit("acme-org")

    assert sorted(str(rig.state(r)[0]) for r in ids) == ["judged", "judged"]


@pytest.mark.parametrize("kind", ["auto_confirm", "canon_sync", "delete_sql"])
async def test_the_claim_refuses_any_capability_but_judging_retry(rig: Rig, kind: str) -> None:
    capability = InternalCapability(kind, "acme-org", "test")  # pyright: ignore[reportArgumentType]

    with pytest.raises(StoreAccessError):
        _ = await PgRetryQueue(rig.pool).claim_due(capability, limit=1)


async def test_the_sweep_refuses_any_capability_but_judging_retry(rig: Rig) -> None:
    with pytest.raises(StoreAccessError):
        _ = await PgRetryQueue(rig.pool).sweep(InternalCapability("auto_confirm", "acme-org", "test"))


# Running beside the server


async def test_the_job_keeps_visiting_until_it_is_cancelled(rig: Rig) -> None:
    record_id = await rig.waiting()
    rig.make_due(record_id)
    job = rig.job(StepLlm(), Judging(rig.store), RetrySettings(interval_s=0.05))

    with anyio.move_on_after(2):
        await job.run()

    assert rig.state(record_id)[0] == "judged"


async def stop_once(job: JudgingRetry, reached: Callable[[], Awaitable[None]]) -> None:
    """Cancel the job from outside, as the server does when it stops, once reached returns."""
    with anyio.fail_after(WAIT_S):
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(job.run)
            await reached()
            tasks.cancel_scope.cancel()


LEASE_ENDED = "SELECT ingest_status, next_retry_at <= now() FROM raw_records WHERE record_id = %s"


async def test_a_job_stopped_while_a_retry_extracts_ends_the_records_lease(rig: Rig) -> None:
    record_id = await rig.waiting()
    rig.make_due(record_id)
    llm = HeldLlm()

    await stop_once(rig.job(llm, Judging(rig.store)), llm.blocker.entered)

    assert rig.seeded.db.query(LEASE_ENDED, record_id) == [("collected", True)]


async def test_a_job_stopped_while_a_retry_proposes_ends_the_records_lease(rig: Rig) -> None:
    record_id = await rig.waiting()
    rig.make_due(record_id)
    proposing = Blocker()

    await stop_once(rig.job(StepLlm(), Judging(rig.store, before=[proposing.hold])), proposing.entered)

    assert rig.seeded.db.query(LEASE_ENDED, record_id) == [("collected", True)]


async def test_a_job_stopped_while_a_retry_commits_its_renewed_lease_ends_that_lease(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    record_id = await rig.waiting()
    rig.make_due(record_id)
    slow_commits_of(rig.seeded, "UPDATE")
    renewed = anyio.Event()
    real = PgRecords.renew

    async def then_commit(self: PgRecords, lease: Lease) -> Lease | None:
        result = await real(self, lease)
        renewed.set()
        return result

    monkeypatch.setattr(PgRecords, "renew", then_commit)

    async def committing() -> None:
        await renewed.wait()
        await anyio.sleep(0.2)  # the renewal's COMMIT waits on the slow trigger

    # The proposal waits too, so a cancel that a loaded machine delivers late still finds the record under a lease.
    await stop_once(rig.job(StepLlm(), Judging(rig.store, before=[Blocker().hold])), committing)

    assert rig.seeded.db.query(LEASE_ENDED, record_id) == [("collected", True)]


async def test_a_visit_that_cannot_list_the_orgs_is_logged_and_does_not_raise(
    rig: Rig, caplog: pytest.LogCaptureFixture
) -> None:
    class Down(PgRetryQueue):
        @override
        async def orgs(self) -> list[str]:
            raise RuntimeError("down")

    job = JudgingRetry(Down(rig.pool), rerun_with(rig.ingest(StepLlm()), Judging(rig.store)), Notices())

    with caplog.at_level(logging.ERROR):
        await job.visit_all()

    assert [r.getMessage() for r in caplog.records] == ["judging retry could not list the orgs: RuntimeError"]


async def test_the_server_runs_its_jobs_while_it_serves_and_cancels_them_when_it_stops(world: World) -> None:
    events: list[str] = []

    async def job() -> None:
        events.append("started")
        try:
            await anyio.sleep_forever()
        finally:
            events.append("cancelled")

    app = create_app(world.verifier, DureMCPServer(MemoryAudit()), jobs=[job])
    # A job the server did not cancel would hold its shutdown forever.
    with anyio.fail_after(5):
        async with serving(app):
            await anyio.sleep(0.05)
            running = list(events)

    assert (running, events) == (["started"], ["started", "cancelled"])


# Settings and the admin log


@pytest.mark.parametrize(
    "settings",
    [
        {"interval_s": 0},
        {"interval_s": float("nan")},
        {"time_limit_s": float("inf")},
        {"time_limit_s": -1},
        {"time_limit_s": 600},
        {"concurrency": 0},
    ],
)
def test_retry_settings_refuse_values_that_would_disable_a_bound(settings: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="invalid retry settings"):
        _ = RetrySettings(**settings)  # pyright: ignore[reportArgumentType]


async def test_the_admin_log_names_the_record_and_its_code(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="dure_mem.admin"):
        await log_admin_notice(AdminNotice("acme-org", 7, "invalid_response", 0))

    assert [r.getMessage() for r in caplog.records] == [
        "record 7 in org acme-org waits for an admin: code=invalid_response timed_retries=0"
    ]
