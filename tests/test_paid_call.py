"""The paid-call step every Upstage client goes through: what each outcome charges and writes, the time-limit check
before a slot, what a cancel at each point of a call charges and writes, and that its slots are free again after.

| cancelled while                                   | sent? | reservation | ledger row |
|---------------------------------------------------|-------|-------------|------------|
| waiting for a slot                                | no    | none held   | none       |
| sleeping between 429 retries                      | no    | released    | none       |
| connecting (TCP, TLS, a proxy's CONNECT)          | no    | released    | none       |
| writing the request body                          | no    | released    | none       |
| the body written whole, waiting for the response  | yes   | charged     | written    |
"""

import inspect
import logging
import re
import socket
import threading
from collections.abc import Callable, Coroutine, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import override

import anyio
import httpx2
import pytest
from anyio import wait_all_tasks_blocked

from dure_mem.config import EmbedSettings, LlmSettings, UpstageEndpoint
from dure_mem.domain.models import ScopeRef
from dure_mem.errors import LlmUnavailableError, LockTimeoutError, NoTimeForCallError, StoreUnavailableError
from dure_mem.infra.upstage.budget import MemoryBudgetStore
from dure_mem.infra.upstage.embedder import SolarEmbedder
from dure_mem.infra.upstage.llm_client import SolarLlm
from dure_mem.infra.upstage.paid_call import Endpoint, Paid, PaidCalls, PaidRequest, paid_request
from dure_mem.infra.upstage.pricing import PriceBand
from dure_mem.infra.upstage.transport import (
    ErrorStatus,
    HttpResponse,
    HttpTransport,
    SentWhenWritten,
    Transport,
    Unreadable,
)
from dure_mem.ports.budget import BudgetHold, OverCap
from dure_mem.ports.deadline import REQUEST_DEADLINE
from dure_mem.ports.ledger import LedgerRow, TokenUsage
from tests.solar_doubles import (
    API_KEY,
    PROMPT_HMAC,
    SCOPE,
    BlockingLedger,
    Gate,
    Hang,
    Rig,
    Script,
    Unsent,
    cancel_when_blocked,
    rig,
)

pytestmark = pytest.mark.anyio

NOW = datetime(2026, 12, 20, 3, 0, tzinfo=UTC)
BAND = PriceBand("test/flat", None, None, 1.0, 2.0, 0.5)
ANSWER = HttpResponse(200, {}, b"{}")
LIMITED = HttpResponse(429, {}, b"{}")
PAYLOAD = '{"input": "x"}'
# Reserved for every request here: one token per payload character in, ten out, at BAND.
RESERVED = TokenUsage(len(PAYLOAD), 10, is_estimate=True)
RESERVED_USD = (len(PAYLOAD) * 1.0 + 10 * 2.0) / 1e6
FIVE_EACH = TokenUsage(5, 5)
FIVE_EACH_USD = (5 * 1.0 + 5 * 2.0) / 1e6


@dataclass(frozen=True)
class Reply:
    """What the test reader makes of a 200: no model named, five tokens in and out."""

    model_id: str | None = None
    usage: TokenUsage = FIVE_EACH


def read(body: bytes) -> Reply | Unreadable:
    """Any body but an empty one is a Reply; an empty one cannot be read."""
    return Unreadable("envelope: empty") if body == b"" else Reply()


def endpoint(url: str = "https://api.upstage.ai/v1/test", *, min_seconds_left: float = 0.0) -> Endpoint:
    return Endpoint("Test", url, 5.0, (BAND,), min_seconds_left)


def request(at: Endpoint | None = None, *, org: str = SCOPE.org_id, max_output_tokens: int = 10) -> PaidRequest:
    return paid_request(
        endpoint() if at is None else at,
        PAYLOAD,
        scope=SCOPE if org == SCOPE.org_id else ScopeRef(org, "team", "t"),
        record_id=7,
        purpose="embed",
        model="test-model",
        max_output_tokens=max_output_tokens,
        prompt_hmac=PROMPT_HMAC,
    )


def row_of(usage: TokenUsage, usd: float, model: str = "test-model") -> LedgerRow:
    return LedgerRow(SCOPE, 7, model, "embed", usage, usd, "test/flat", PROMPT_HMAC(PAYLOAD.encode()))


def assert_nothing_spent(r: Rig) -> None:
    assert r.rows == []
    assert (r.budget.spent_usd, r.budget.reserved_usd) == (0.0, 0.0)


def assert_charged_its_reservation(r: Rig) -> None:
    assert r.rows == [row_of(RESERVED, RESERVED_USD)]
    assert (r.budget.spent_usd, r.budget.reserved_usd) == (RESERVED_USD, 0.0)


async def answered(r: Rig, *, within_s: float = 5.0) -> bool:
    """Whether a call on r is answered within within_s: its slots are free."""
    with anyio.move_on_after(within_s):
        _ = await r.calls.run(request(), read)
        return True
    return False


def step_log(caplog: pytest.LogCaptureFixture) -> list[str]:
    """The lines the step itself logged."""
    return [record.getMessage() for record in caplog.records if record.name == "dure_mem.infra.upstage.paid_call"]


# The step's own contract


async def test_an_answer_is_charged_its_usage_and_its_row_written_once_the_slots_are_free():
    """With one slot, a second call is sent while the first call's row is still being written."""
    ledger = BlockingLedger()
    script = Script(ANSWER, ANSWER)
    r = rig(script, now=NOW, per_org=1, per_key=1, ledger=ledger)
    results: list[Paid[Reply]] = []

    async def call() -> None:
        results.append(await r.calls.run(request(), read))

    async with anyio.create_task_group() as tg:
        tg.start_soon(call)
        await wait_all_tasks_blocked()  # the first call waits in its ledger write
        assert await answered(r, within_s=2.0)
        ledger.blocker.release()

    assert [result.row for result in results] == [row_of(FIVE_EACH, FIVE_EACH_USD)]
    assert ledger.rows == [row_of(FIVE_EACH, FIVE_EACH_USD)] * 2
    assert (r.budget.spent_usd, r.budget.reserved_usd) == (2 * FIVE_EACH_USD, 0.0)


async def test_a_clock_without_a_timezone_is_refused():
    with pytest.raises(ValueError, match="timezone-aware"):
        rig(Script(), now=datetime(2026, 12, 20))  # naive on purpose


async def test_paid_calls_has_no_default_budget_store():
    """Pins that a wiring cannot leave it out and count in memory, where every process and restart has a cap of its
    own."""
    assert inspect.signature(PaidCalls.from_settings).parameters["budget_store"].default is inspect.Parameter.empty


async def test_paid_calls_has_no_default_ledger():
    """Pins that the ledger has no default, so a wiring that leaves it out fails to type-check and to run instead of
    writing no rows."""
    assert inspect.signature(PaidCalls).parameters["ledger"].default is inspect.Parameter.empty


async def test_every_request_carries_the_key_and_says_it_is_json():
    script = Script(ANSWER)
    r = rig(script, now=NOW)

    _ = await r.calls.run(request(), read)

    (sent,) = script.sent
    assert sent.headers == {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}


async def test_from_settings_takes_the_key_the_cap_and_the_limits_from_the_settings():
    script = Script(ANSWER)
    rows: list[LedgerRow] = []

    async def keep(row: LedgerRow) -> None:
        rows.append(row)

    endpoint = UpstageEndpoint("settings-key")
    settings = LlmSettings(endpoint, budget_usd=0.0, max_concurrent_per_org=1, max_concurrent_per_key=1)
    calls = PaidCalls.from_settings(
        settings, budget_store=MemoryBudgetStore(), ledger=keep, transport=script, clock=lambda: NOW
    )

    with pytest.raises(LlmUnavailableError) as e:
        await calls.run(request(), read)

    assert e.value.reason == "budget_exceeded"  # the cap of 0.0 came from the settings
    calls.check_key("settings-key")


@pytest.mark.parametrize("client", ["llm", "embedder"])
async def test_a_client_on_another_keys_calls_is_refused(client: str):
    """One PaidCalls is one key's cap and limits; a client configured with another key must not share them."""
    calls = rig(Script(), now=NOW).calls
    with pytest.raises(ValueError, match="another API key"):
        if client == "llm":
            SolarLlm(LlmSettings(UpstageEndpoint("another-key"), budget_usd=None), calls=calls, prompt_hmac=PROMPT_HMAC)
        else:
            SolarEmbedder(EmbedSettings(UpstageEndpoint("another-key")), calls=calls, prompt_hmac=PROMPT_HMAC)


async def test_a_request_and_its_endpoint_show_no_key_body_or_hash():
    r = rig(Script(), now=NOW)
    payload = '{"input": "private note"}'
    req = paid_request(
        endpoint(),
        payload,
        scope=SCOPE,
        record_id=None,
        purpose="embed",
        model="m",
        max_output_tokens=0,
        prompt_hmac=PROMPT_HMAC,
    )

    shown = " ".join([repr(req), str(req), repr(req.endpoint), repr(r.calls)])

    assert API_KEY not in shown
    assert "private note" not in shown
    assert PROMPT_HMAC(payload.encode()).hex() not in shown
    assert repr(PROMPT_HMAC(payload.encode())) not in shown


async def test_a_response_body_stays_out_of_its_repr():
    """A body can quote the input, and a log line that prints the value is out of reach of a targeted delete."""
    assert "private note" not in repr(HttpResponse(400, {}, b"private note"))
    assert "private note" not in repr(ErrorStatus(400, b"private note"))


# What each outcome costs


@pytest.mark.parametrize(
    ("steps", "reason", "row"),
    [
        ([Unsent(httpx2.ConnectError("refused"))], "llm_error", None),
        ([httpx2.ReadError("reset")], "llm_error", row_of(RESERVED, RESERVED_USD)),
        ([HttpResponse(500, {}, b"oops")], "llm_error", None),
        ([LIMITED, LIMITED, LIMITED, LIMITED], "llm_rate_limited", None),
        ([HttpResponse(200, {}, b"")], "invalid_response", row_of(RESERVED, RESERVED_USD)),
        ([ANSWER], None, row_of(FIVE_EACH, FIVE_EACH_USD)),
    ],
    ids=["never-sent", "sent-and-lost", "error-status", "rate-limited", "unreadable-200", "answered"],
)
async def test_each_outcome_is_charged_as_the_billing_table_says(
    steps: list[HttpResponse | Exception | Unsent], reason: str | None, row: LedgerRow | None
):
    """Never sent, an error status and running out of 429 retries are not billed. A lost request and an unreadable
    200 may have been billed, so they charge the reservation as an estimate. An answer charges the usage it reports."""
    r = rig(Script(*steps), now=NOW)
    try:
        _ = await r.calls.run(request(), read)
        failed = None
    except LlmUnavailableError as e:
        failed = e.reason

    assert failed == reason
    assert r.rows == ([] if row is None else [row])
    assert (r.budget.spent_usd, r.budget.reserved_usd) == (0.0 if row is None else row.estimated_usd, 0.0)


@pytest.mark.parametrize(
    "failure",
    [
        httpx2.ConnectError("refused"),
        httpx2.ConnectError("Name or service not known"),
        httpx2.ConnectTimeout("timed out"),
        httpx2.ConnectError("handshake failure"),
        httpx2.ProxyError("tunnel refused"),
        httpx2.PoolTimeout("no connection free"),
        httpx2.WriteError("Broken pipe"),
        httpx2.UnsupportedProtocol("unknown url type"),
        httpx2.InvalidURL("bad url"),
    ],
    ids=["refused", "dns", "connect-timeout", "tls", "proxy", "pool", "body-write", "protocol", "invalid-url"],
)
async def test_any_transport_failure_before_the_body_is_written_whole_costs_nothing(failure: Exception):
    r = rig(Script(Unsent(failure)), now=NOW)

    with pytest.raises(LlmUnavailableError) as e:
        await r.calls.run(request(), read)

    assert e.value.reason == "llm_error"
    assert_nothing_spent(r)


@pytest.mark.parametrize(
    "failure",
    [
        httpx2.ReadTimeout("timed out"),
        httpx2.ReadError("reset"),
        httpx2.RemoteProtocolError("incomplete body"),
        httpx2.RemoteProtocolError("Server disconnected without sending a response."),
        httpx2.DecodingError("bad gzip"),
        httpx2.StreamError("stream consumed"),
    ],
    ids=["timeout", "reset", "incomplete-read", "remote-disconnected", "decoding", "stream"],
)
async def test_any_transport_failure_after_the_body_is_written_whole_is_charged_its_reservation(failure: Exception):
    r = rig(Script(failure), now=NOW)

    with pytest.raises(LlmUnavailableError) as e:
        await r.calls.run(request(), read)

    assert e.value.reason == "llm_error"
    assert_charged_its_reservation(r)


@pytest.mark.parametrize("step", [Unsent(httpx2.ConnectError("refused")), httpx2.ReadError("reset")], ids=str)
async def test_a_transport_failure_keeps_the_transport_error_as_its_cause(step: Exception | Unsent):
    failure = step.error if isinstance(step, Unsent) else step
    r = rig(Script(step), now=NOW)

    with pytest.raises(LlmUnavailableError) as e:
        await r.calls.run(request(), read)

    assert str(e.value).endswith(type(failure).__name__)
    assert e.value.__cause__ is failure


class Failing:
    """A Transport that raises an error no transport is documented to raise, before or after the body is written."""

    def __init__(self, *, written: bool) -> None:
        self._written = written

    async def __call__(
        self, url: str, headers: Mapping[str, str], body: bytes, timeout: float, *, on_sent: Callable[[], None]
    ) -> HttpResponse:
        if self._written:
            on_sent()
        raise RuntimeError("a bug")


@pytest.mark.parametrize("written", [False, True], ids=["before-sending", "after-sending"])
async def test_an_unforeseen_error_is_raised_as_it_is_and_charged_only_once_the_request_is_out(written: bool):
    """It is a bug, not a provider failure, so it is not turned into LlmUnavailableError, which would queue the record
    for a retry every minute. Its call is still billed as the cancel rule says."""
    r = rig(Failing(written=written), now=NOW)

    with pytest.raises(RuntimeError, match="a bug"):
        await r.calls.run(request(), read)

    if written:
        assert_charged_its_reservation(r)
    else:
        assert_nothing_spent(r)


@pytest.mark.parametrize(
    ("step", "expected"),
    [
        (Unsent(httpx2.ConnectError("secret detail")), "Test call failed before it was sent whole (ConnectError); not charged"),
        (httpx2.ReadError("secret detail"), "Test call lost after it was sent (ReadError); charged its reservation"),
        (HttpResponse(500, {}, b"secret detail"), "Test HTTP 500 (13-byte body); not charged"),
        (HttpResponse(200, {}, b""), "Test 200 could not be read (envelope: empty); charged its reservation"),
    ],
    ids=["never-sent", "sent-and-lost", "error-status", "unreadable"],
)
async def test_a_failed_call_is_logged_once_without_its_body_or_its_errors_message(
    caplog: pytest.LogCaptureFixture, step: HttpResponse | Exception | Unsent, expected: str
):
    r = rig(Script(step), now=NOW)

    with caplog.at_level(logging.WARNING, logger="dure_mem.infra.upstage.paid_call"), pytest.raises(
        LlmUnavailableError
    ):
        await r.calls.run(request(), read)

    assert step_log(caplog) == [expected]


async def test_a_call_still_rate_limited_is_logged_once(caplog: pytest.LogCaptureFixture):
    r = rig(Script(LIMITED, LIMITED, LIMITED, LIMITED), now=NOW)

    with caplog.at_level(logging.WARNING, logger="dure_mem.infra.upstage.paid_call"), pytest.raises(
        LlmUnavailableError
    ):
        await r.calls.run(request(), read)

    assert step_log(caplog) == ["Test call still rate limited after 3 retries; not charged"]


# The ledger


async def test_a_failing_ledger_keeps_the_answer_and_logs_the_row_without_its_hmac(caplog: pytest.LogCaptureFixture):
    async def failing(row: LedgerRow) -> None:
        raise RuntimeError("db down: " + row.prompt_hmac.hex())

    r = rig(Script(ANSWER), now=NOW, ledger=failing)

    with caplog.at_level(logging.ERROR):
        paid = await r.calls.run(request(), read)

    assert paid.answer == Reply()
    (message,) = [record.getMessage() for record in caplog.records if record.levelno == logging.ERROR]
    assert message.startswith("Test ledger write failed: LedgerRow(scope=")
    assert message.endswith("(RuntimeError)")
    assert PROMPT_HMAC(PAYLOAD.encode()).hex() not in message
    assert "db down" not in message


async def test_a_store_failure_of_the_ledger_is_logged_with_its_class_and_sqlstate(caplog: pytest.LogCaptureFixture):
    """A StoreError's message is the engine's own and holds no row, so it is logged, telling a lock timeout from a
    lost connection."""

    async def locked(row: LedgerRow) -> None:
        raise LockTimeoutError("lock wait timed out (LockNotAvailable, 55P03)", sqlstate="55P03")

    r = rig(Script(ANSWER), now=NOW, ledger=locked)

    with caplog.at_level(logging.ERROR):
        _ = await r.calls.run(request(), read)

    (message,) = [record.getMessage() for record in caplog.records if record.levelno == logging.ERROR]
    assert message.endswith("(LockTimeoutError: lock wait timed out (LockNotAvailable, 55P03))")


async def test_the_row_of_a_cancelled_call_reaches_a_sink_that_shields_its_own_write():
    """The ledger sink finishes its row under a cancel by shielding itself (pg_ledger_sink does, with finish_shielded).
    The step must reach it with nothing that could be cancelled first, and the cancel goes on after the row."""
    rows: list[LedgerRow] = []

    async def shielding(row: LedgerRow) -> None:
        with anyio.CancelScope(shield=True):
            await anyio.sleep(0.01)
            rows.append(row)

    r = rig(Hang(written=True), now=NOW, ledger=shielding)

    await cancel_when_blocked(lambda: r.calls.run(request(), read))

    assert rows == [row_of(RESERVED, RESERVED_USD)]


async def test_a_ledger_write_that_a_cancel_cuts_off_is_logged_and_the_cancel_goes_on(caplog: pytest.LogCaptureFixture):
    """pg_ledger_sink lets a pending cancel win once its bound runs out (session.finish_shielded), so the cancel, not a
    StoreError, leaves the sink. The row it was writing may be lost, and only the log can say so."""

    async def cut_off(row: LedgerRow) -> None:
        await anyio.sleep_forever()  # not shielded: a pending cancel lands here

    r = rig(Hang(written=True), now=NOW, ledger=cut_off)

    with caplog.at_level(logging.ERROR):
        await cancel_when_blocked(lambda: r.calls.run(request(), read))

    (message,) = [record.getMessage() for record in caplog.records if record.levelno == logging.ERROR]
    assert message.startswith("Test ledger write cancelled before it was confirmed, the row may be lost: LedgerRow(")
    assert PROMPT_HMAC(PAYLOAD.encode()).hex() not in message


# The budget's store


async def test_a_call_whose_budget_cannot_be_read_is_not_sent():
    class Gone(MemoryBudgetStore):
        @override
        async def hold(self, key_digest: bytes, estimate_usd: float, cap_usd: float | None) -> BudgetHold | OverCap:
            raise StoreUnavailableError("no database connection became free in time", retryable=True)

    script = Script(ANSWER)
    r = rig(script, now=NOW, budget=Gone())

    with pytest.raises(LlmUnavailableError) as e:
        await r.calls.run(request(), read)

    assert e.value.reason == "llm_error"
    assert script.sent == []
    assert_nothing_spent(r)


async def test_an_answer_whose_cost_cannot_be_counted_is_kept_with_its_row():
    class Lost(MemoryBudgetStore):
        @override
        async def settle(self, hold: BudgetHold, spent_usd: float) -> None:
            raise StoreUnavailableError("the database connection was lost", retryable=False)

    r = rig(Script(ANSWER), now=NOW, budget=Lost())

    paid = await r.calls.run(request(), read)

    assert paid.answer == Reply()
    assert r.rows == [row_of(FIVE_EACH, FIVE_EACH_USD)]


async def test_a_call_whose_settle_is_cut_off_by_a_cancel_still_writes_its_row():
    """PgBudgetStore lets a pending cancel win once its bound runs out, as the ledger sink does."""

    class Stalled(MemoryBudgetStore):
        @override
        async def settle(self, hold: BudgetHold, spent_usd: float) -> None:
            await anyio.sleep_forever()

    r = rig(Hang(written=True), now=NOW, budget=Stalled())

    await cancel_when_blocked(lambda: r.calls.run(request(), read))

    assert r.rows == [row_of(RESERVED, RESERVED_USD)]


async def test_a_call_that_runs_short_while_its_budget_is_read_is_not_sent():
    """A store that waits on a lock can use up the time the call needs."""

    class Slow(MemoryBudgetStore):
        @override
        async def hold(self, key_digest: bytes, estimate_usd: float, cap_usd: float | None) -> BudgetHold | OverCap:
            REQUEST_DEADLINE.set(anyio.current_time() + 2)  # as if the wait had taken the rest
            return await super().hold(key_digest, estimate_usd, cap_usd)

    script = Script(ANSWER)
    r = rig(script, now=NOW, budget=Slow())
    token = REQUEST_DEADLINE.set(anyio.current_time() + 60)
    try:
        with pytest.raises(NoTimeForCallError):
            await r.calls.run(request(endpoint(min_seconds_left=5.0)), read)
    finally:
        REQUEST_DEADLINE.reset(token)

    assert script.sent == []
    assert_nothing_spent(r)


# The time limit before a slot


async def test_a_call_with_too_little_time_left_fails_before_taking_a_slot_and_spends_nothing(
    caplog: pytest.LogCaptureFixture,
):
    script = Script(ANSWER)
    r = rig(script, now=NOW)

    with caplog.at_level(logging.WARNING), anyio.fail_after(1), pytest.raises(NoTimeForCallError) as e:
        await r.calls.run(request(endpoint(min_seconds_left=5.0)), read)

    assert "before the request's time limit" in str(e.value)
    assert script.sent == []
    assert_nothing_spent(r)
    (message,) = step_log(caplog)
    assert re.fullmatch(r"Test call not sent: [01]\.\d s left before the request's time limit, under the 5.0 s it needs", message)


async def test_the_request_deadline_the_http_entry_sets_is_honoured_without_a_cancel_scope():
    """An MCP tool runs outside the request's cancel scope (adapters/mcp/time_limit.py), so the step reads the
    request's deadline from REQUEST_DEADLINE too."""
    script = Script(ANSWER)
    r = rig(script, now=NOW)
    token = REQUEST_DEADLINE.set(anyio.current_time() + 1)
    try:
        with pytest.raises(NoTimeForCallError):
            await r.calls.run(request(endpoint(min_seconds_left=5.0)), read)
    finally:
        REQUEST_DEADLINE.reset(token)

    assert script.sent == []


async def test_a_call_with_too_little_time_left_does_not_wait_for_a_slot():
    """It is refused at once, instead of queueing behind the calls that hold the slots until its time limit cancels
    it."""
    gate = Gate(lambda body: "org-1", lambda body: ANSWER)
    r = rig(gate, now=NOW, per_key=1)
    failed: list[BaseException] = []

    async def short() -> None:
        with anyio.move_on_after(1):
            try:
                await r.calls.run(request(endpoint(min_seconds_left=5.0), org="org-2"), read)
            except NoTimeForCallError as e:
                failed.append(e)

    async with anyio.create_task_group() as tg:
        tg.start_soon(r.calls.run, request(), read)
        await wait_all_tasks_blocked()
        await short()
        gate.blocker.release()

    assert [type(e) for e in failed] == [NoTimeForCallError]


async def test_a_call_with_enough_time_left_is_sent():
    r = rig(Script(ANSWER), now=NOW)

    with anyio.fail_after(10):
        await r.calls.run(request(endpoint(min_seconds_left=5.0)), read)

    assert len(r.rows) == 1


async def test_a_call_with_no_time_limit_is_not_refused():
    r = rig(Script(ANSWER), now=NOW)

    await r.calls.run(request(endpoint(min_seconds_left=3600.0)), read)

    assert len(r.rows) == 1


async def test_a_call_that_runs_short_while_waiting_for_its_slot_does_not_send():
    """The second call has time left when it asks for the key slot and too little once it gets it. Its deadline is
    moved while it waits, so the test does not depend on how fast the machine is."""
    gate = Gate(lambda body: "org-1", lambda body: ANSWER)
    r = rig(gate, now=NOW, per_key=1)
    at = endpoint(min_seconds_left=5.0)
    refused: list[BaseException] = []

    async with anyio.create_task_group() as tg:
        tg.start_soon(r.calls.run, request(at), read)
        await wait_all_tasks_blocked()
        with anyio.CancelScope(deadline=anyio.current_time() + 60) as limit:

            async def second() -> None:
                try:
                    await r.calls.run(request(at, org="org-2"), read)
                except NoTimeForCallError as e:
                    refused.append(e)

            async with anyio.create_task_group() as inner:
                inner.start_soon(second)
                await wait_all_tasks_blocked()  # the second call waits for the key slot
                limit.deadline = anyio.current_time() + 2  # under the 5 s it needs
                gate.blocker.release()

    assert [type(e) for e in refused] == [NoTimeForCallError]
    assert gate.peak_total == 1
    assert len(r.rows) == 1  # the first call only
    assert await answered(r)  # the refused call gave its key slot back


def retry_in(seconds: int) -> HttpResponse:
    """A 429 whose retry header names a time seconds after the rig's clock."""
    return HttpResponse(429, {"x-upstage-ratelimit-retry-after-tokens": str(int(NOW.timestamp()) + seconds)}, b"{}")


def sleeping_moves_the_deadline() -> Callable[[float], Coroutine[object, object, None]]:
    """A sleep that returns at once and moves REQUEST_DEADLINE nearer by what it slept, as time passing would."""

    async def sleep(seconds: float) -> None:
        REQUEST_DEADLINE.set(REQUEST_DEADLINE.get() - seconds)

    return sleep


@pytest.mark.parametrize(
    ("left", "steps", "posts"),
    [
        (20.0, [retry_in(16), ANSWER], 1),  # 16 s would leave 4 s, under the 5 s it needs
        (70.0, [retry_in(60), retry_in(8), ANSWER], 2),  # 60 s leaves 10 s; then 8 s would leave 2 s
    ],
    ids=["first-retry", "second-retry"],
)
async def test_a_429_is_not_retried_when_its_wait_would_leave_too_little_time(
    left: float, steps: list[HttpResponse], posts: int
):
    """Retried late, the call would be sent with seconds left, cut off at the limit and charged its whole reservation
    for no answer. It ends as a time refusal: every request sent was answered 429, so nothing is charged."""
    script = Script(*steps)
    r = rig(script, now=NOW, sleep=sleeping_moves_the_deadline())
    token = REQUEST_DEADLINE.set(anyio.current_time() + left)
    try:
        with pytest.raises(NoTimeForCallError):
            await r.calls.run(request(endpoint(min_seconds_left=5.0)), read)
    finally:
        REQUEST_DEADLINE.reset(token)

    assert len(script.sent) == posts
    assert_nothing_spent(r)


async def test_a_429_whose_wait_leaves_enough_time_is_retried():
    script = Script(retry_in(10), ANSWER)
    r = rig(script, now=NOW, sleep=sleeping_moves_the_deadline())
    token = REQUEST_DEADLINE.set(anyio.current_time() + 20)
    try:
        _ = await r.calls.run(request(endpoint(min_seconds_left=5.0)), read)
    finally:
        REQUEST_DEADLINE.reset(token)

    assert len(script.sent) == 2
    assert r.rows == [row_of(FIVE_EACH, FIVE_EACH_USD)]


async def test_a_429_not_retried_for_time_is_logged_once(caplog: pytest.LogCaptureFixture):
    r = rig(Script(retry_in(16)), now=NOW)
    token = REQUEST_DEADLINE.set(anyio.current_time() + 20)
    try:
        with caplog.at_level(logging.WARNING), pytest.raises(NoTimeForCallError):
            await r.calls.run(request(endpoint(min_seconds_left=5.0)), read)
    finally:
        REQUEST_DEADLINE.reset(token)

    assert step_log(caplog) == ["Test call not retried after a 429: the wait would leave too little time; not charged"]


# Slots are free again after a call that did not answer


class InTurn:
    """A Transport that hands each call to the next transport in turn."""

    def __init__(self, *transports: Transport) -> None:
        self._transports = list(transports)

    async def __call__(
        self, url: str, headers: Mapping[str, str], body: bytes, timeout: float, *, on_sent: Callable[[], None]
    ) -> HttpResponse:
        return await self._transports.pop(0)(url, headers, body, timeout, on_sent=on_sent)


@pytest.mark.parametrize("first", [Hang(written=True), Hang(written=False)], ids=["request-out", "not-sent"])
async def test_the_slots_are_free_again_after_a_cancelled_call(first: Transport):
    r = rig(InTurn(first, Script(ANSWER)), now=NOW, per_org=1, per_key=1)

    await cancel_when_blocked(lambda: r.calls.run(request(), read))

    assert await answered(r)


@pytest.mark.parametrize(
    ("first", "error"),
    [(Script(HttpResponse(500, {}, b"")), LlmUnavailableError), (Failing(written=True), RuntimeError)],
    ids=["error-status", "unforeseen-error"],
)
async def test_the_slots_are_free_again_after_a_call_that_failed(first: Transport, error: type[Exception]):
    r = rig(InTurn(first, Script(ANSWER)), now=NOW, per_org=1, per_key=1)

    with pytest.raises(error):
        await r.calls.run(request(), read)

    assert await answered(r)


async def test_the_slots_are_free_again_after_a_call_over_the_budget():
    """The budget refuses a call once it holds its slots."""
    r = rig(Script(ANSWER), now=NOW, per_org=1, per_key=1, cap=RESERVED_USD * 1.5)

    with pytest.raises(LlmUnavailableError) as e:
        await r.calls.run(request(max_output_tokens=10**6), read)

    assert e.value.reason == "budget_exceeded"
    assert await answered(r)


# The same rule on a real socket: where the cancel lands decides the charge


@contextmanager
def silent_server(*, read_request: bool) -> Generator[tuple[int, threading.Event]]:
    """A local TCP server that accepts one connection and never answers. With read_request it reads the HTTP request
    whole first, then sets the event; without, it sets the event on accepting, so a TLS handshake never finishes."""
    listener = socket.create_server(("127.0.0.1", 0))
    ready = threading.Event()
    stop = threading.Event()

    def serve() -> None:
        conn, _ = listener.accept()
        with conn:
            if read_request:
                data = b""
                while b"\r\n\r\n" not in data:
                    data += conn.recv(65536)
                head, _, body = data.partition(b"\r\n\r\n")
                length = next(
                    int(line.split(b":", 1)[1]) for line in head.split(b"\r\n") if line.lower().startswith(b"content-length")
                )
                while len(body) < length:
                    body += conn.recv(65536)
            ready.set()
            stop.wait(10)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        yield listener.getsockname()[1], ready
    finally:
        stop.set()
        listener.close()
        thread.join(5)


async def cancel_once(ready: threading.Event, run: Callable[[], object]) -> None:
    with anyio.CancelScope() as scope:
        async with anyio.create_task_group() as tg:
            tg.start_soon(run)  # pyright: ignore[reportArgumentType]
            assert await anyio.to_thread.run_sync(ready.wait, 5)
            await wait_all_tasks_blocked()
            scope.cancel()
    assert scope.cancelled_caught


async def test_a_call_cancelled_while_connecting_counts_as_not_sent():
    """The decision for the open question in #119: a cancel during the TLS handshake (or the TCP connect, or a proxy's
    CONNECT) is treated as a request that never arrived, like a connect failure. No byte of the request has left, so
    the provider cannot bill it."""
    transport = HttpTransport(max_connections=4)
    r = rig(transport, now=NOW)
    try:
        with silent_server(read_request=False) as (port, accepted):
            at = endpoint(f"https://127.0.0.1:{port}/v1/test")
            await cancel_once(accepted, lambda: r.calls.run(request(at), read))
    finally:
        await transport.aclose()

    assert_nothing_spent(r)


async def test_a_call_cancelled_once_the_server_has_its_whole_request_is_charged():
    transport = HttpTransport(max_connections=4)
    r = rig(transport, now=NOW)
    try:
        with silent_server(read_request=True) as (port, got_request):
            at = endpoint(f"http://127.0.0.1:{port}/v1/test")
            await cancel_once(got_request, lambda: r.calls.run(request(at), read))
    finally:
        await transport.aclose()

    assert_charged_its_reservation(r)


# The hook that says when the body is written whole


@dataclass(frozen=True)
class FakeRequest:
    method: bytes


async def test_the_hook_counts_the_posts_body_and_not_a_proxys_connect():
    sent: list[str] = []
    hook = SentWhenWritten(lambda: sent.append("sent"))

    for event, info in [
        ("connection.connect_tcp.complete", {}),
        ("http11.send_request_headers.started", {"request": FakeRequest(b"CONNECT")}),
        ("http11.send_request_body.started", {"request": FakeRequest(b"CONNECT")}),
        ("http11.send_request_body.complete", {"return_value": None}),
        ("http11.receive_response_headers.complete", {}),
        ("connection.start_tls.complete", {}),
        ("http11.send_request_headers.started", {"request": FakeRequest(b"POST")}),
        ("http11.send_request_body.started", {"request": FakeRequest(b"POST")}),
    ]:
        await hook(event, info)
    assert sent == []

    await hook("http11.send_request_body.complete", {"return_value": None})
    assert sent == ["sent"]
