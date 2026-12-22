"""The paid-call step every Upstage client goes through: the time-limit check before a slot, and what a cancel at
each point of a call charges and writes.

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
import socket
import threading
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime

import anyio
import httpx2
import pytest
from anyio import wait_all_tasks_blocked

from dure_mem.domain.models import ScopeRef
from dure_mem.errors import LlmUnavailableError
from dure_mem.infra.upstage.paid_call import Endpoint, Paid, PaidCalls, PaidRequest, paid_request
from dure_mem.infra.upstage.pricing import PriceBand
from dure_mem.infra.upstage.transport import HttpResponse, HttpTransport, SentWhenWritten, Unreadable
from dure_mem.ports.ledger import LedgerRow, TokenUsage
from tests.solar_doubles import PROMPT_HMAC, SCOPE, Gate, Rig, Script, Unsent, rig

pytestmark = pytest.mark.anyio

NOW = datetime(2026, 12, 20, 3, 0, tzinfo=UTC)
BAND = PriceBand("test/flat", None, None, 1.0, 2.0, 0.5)
ANSWER = HttpResponse(200, {}, b"{}")
PAYLOAD = '{"input": "x"}'
# Reserved for every request here: one token per payload character in, ten out, at BAND.
RESERVED_USD = (len(PAYLOAD) * 1.0 + 10 * 2.0) / 1e6


FIVE_EACH = TokenUsage(5, 5)


@dataclass(frozen=True)
class Reply:
    """What the test reader makes of any 200: no model named, five tokens in and out."""

    model_id: str | None = None
    usage: TokenUsage = FIVE_EACH


def read(body: bytes) -> Reply | Unreadable:
    return Reply()


def endpoint(url: str = "https://api.upstage.ai/v1/test", *, min_seconds_left: float = 0.0) -> Endpoint:
    return Endpoint("Test", url, {"Authorization": "Bearer k"}, 5.0, (BAND,), min_seconds_left)


def request(at: Endpoint | None = None, *, org: str = "org-1") -> PaidRequest:
    return paid_request(
        endpoint() if at is None else at,
        PAYLOAD,
        scope=SCOPE if org == SCOPE.org_id else ScopeRef(org, "team", "t"),
        record_id=7,
        purpose="embed",
        model="test-model",
        max_output_tokens=10,
        prompt_hmac=PROMPT_HMAC,
    )


def assert_nothing_spent(r: Rig) -> None:
    assert r.rows == []
    assert (r.budget.spent_usd, r.budget.reserved_usd) == (0.0, 0.0)


def assert_charged_its_reservation(r: Rig) -> None:
    (row,) = r.rows
    assert (row.usage, row.estimated_usd, row.model) == (TokenUsage(len(PAYLOAD), 10, is_estimate=True), RESERVED_USD, "test-model")
    assert (r.budget.spent_usd, r.budget.reserved_usd) == (RESERVED_USD, 0.0)


async def cancel_when_blocked(run: Callable[[], object]) -> None:
    """Starts run, cancels it once every task is waiting, and checks that the cancel left it."""
    with anyio.CancelScope() as scope:
        async with anyio.create_task_group() as tg:
            tg.start_soon(run)  # pyright: ignore[reportArgumentType]
            await wait_all_tasks_blocked()
            scope.cancel()
    assert scope.cancelled_caught


# The step's own contract


async def test_an_answer_is_charged_its_usage_and_written_once_the_slots_are_free():
    r = rig(Script(ANSWER), now=NOW)

    paid = await r.calls.run(request(), read)

    assert paid == Paid(Reply(), "test-model", TokenUsage(5, 5), 15 / 1e6)
    assert r.rows == [
        LedgerRow(SCOPE, 7, "test-model", "embed", TokenUsage(5, 5), 15 / 1e6, "test/flat", PROMPT_HMAC(PAYLOAD.encode()))
    ]


async def test_a_clock_without_a_timezone_is_refused():
    with pytest.raises(ValueError, match="timezone-aware"):
        rig(Script(), now=datetime(2026, 12, 20))  # naive on purpose


async def test_paid_calls_has_no_default_ledger():
    """A forgotten wiring must fail where the step is built, not write no rows."""
    assert inspect.signature(PaidCalls).parameters["ledger"].default is inspect.Parameter.empty


def unreadable_when_empty(body: bytes) -> Reply | Unreadable:
    return Unreadable("envelope") if body == b"" else Reply()


@pytest.mark.parametrize(
    ("step", "reason", "charged"),
    [
        (Unsent(httpx2.ConnectError("refused")), "llm_error", False),
        (Unsent(httpx2.WriteError("broken pipe")), "llm_error", False),
        (httpx2.ReadError("reset"), "llm_error", True),
        (httpx2.ReadTimeout("timed out"), "llm_error", True),
        (HttpResponse(500, {}, b""), "llm_error", False),
        (HttpResponse(200, {}, b""), "invalid_response", True),
    ],
    ids=["refused", "write-failed", "reset-after-sending", "read-timeout", "error-status", "unreadable-200"],
)
async def test_a_failed_call_is_charged_only_when_it_may_have_been_billed(
    step: HttpResponse | Exception | Unsent, reason: str, charged: bool
):
    """A transport error counts as billed only once the request body was written whole, whatever its type."""
    r = rig(Script(step), now=NOW)

    with pytest.raises(LlmUnavailableError) as e:
        await r.calls.run(request(), unreadable_when_empty)

    assert e.value.reason == reason
    if charged:
        assert_charged_its_reservation(r)
    else:
        assert_nothing_spent(r)


async def test_a_failing_ledger_keeps_the_answer_and_logs_the_row_without_its_hmac(caplog: pytest.LogCaptureFixture):
    async def failing(row: LedgerRow) -> None:
        raise RuntimeError("db down: " + row.prompt_hmac.hex())

    r = rig(Script(ANSWER), now=NOW, ledger=failing)

    with caplog.at_level(logging.ERROR):
        paid = await r.calls.run(request(), read)

    assert paid.answer == Reply()
    (message,) = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert message.startswith("Test ledger write failed: LedgerRow(scope=")
    assert message.endswith("(RuntimeError)")
    assert PROMPT_HMAC(PAYLOAD.encode()).hex() not in message
    assert "db down" not in message


# The time limit before a slot


async def test_a_call_with_too_little_time_left_fails_before_taking_a_slot_and_spends_nothing():
    script = Script(ANSWER)
    r = rig(script, now=NOW)

    with anyio.fail_after(1), pytest.raises(LlmUnavailableError) as e:
        await r.calls.run(request(endpoint(min_seconds_left=5.0)), read)

    assert e.value.reason == "llm_error"
    assert "before the request's time limit" in str(e.value)
    assert script.sent == []
    assert_nothing_spent(r)


async def test_a_call_with_too_little_time_left_does_not_wait_for_a_slot():
    """It fails at once as an LLM failure, instead of queueing behind the calls that hold the slots until its time
    limit cancels it."""
    gate = Gate(lambda body: "org-1", lambda body: ANSWER)
    r = rig(gate, now=NOW, per_key=1)
    failed: list[BaseException] = []

    async def short() -> None:
        with anyio.move_on_after(1):
            try:
                await r.calls.run(request(endpoint(min_seconds_left=5.0), org="org-2"), read)
            except LlmUnavailableError as e:
                failed.append(e)

    async with anyio.create_task_group() as tg:
        tg.start_soon(r.calls.run, request(), read)
        await wait_all_tasks_blocked()
        await short()
        gate.release.set()

    assert [type(e) for e in failed] == [LlmUnavailableError]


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
    """The second call has time left when it asks for the key slot and too little once it gets it."""
    gate = Gate(lambda body: "org-1", lambda body: ANSWER)
    r = rig(gate, now=NOW, per_key=1)
    at = endpoint(min_seconds_left=0.5)
    refused: list[str] = []

    async def second() -> None:
        with anyio.fail_after(0.8):
            try:
                await r.calls.run(request(at, org="org-2"), read)
            except LlmUnavailableError as e:
                refused.append(e.reason)

    async with anyio.create_task_group() as tg:
        tg.start_soon(r.calls.run, request(at), read)
        await wait_all_tasks_blocked()
        tg.start_soon(second)
        await wait_all_tasks_blocked()
        await anyio.sleep(0.4)  # the second call now has about 0.4 s left, under its 0.5 s
        gate.release.set()

    assert refused == ["llm_error"]
    assert gate.peak_total == 1
    assert len(r.rows) == 1  # the first call only


# Cancels


async def test_a_call_cancelled_while_waiting_for_a_slot_writes_no_row_and_holds_nothing():
    gate = Gate(lambda body: "org-1", lambda body: ANSWER)
    r = rig(gate, now=NOW, per_org=1)

    async with anyio.create_task_group() as tg:
        tg.start_soon(r.calls.run, request(), read)
        await wait_all_tasks_blocked()
        await cancel_when_blocked(lambda: r.calls.run(request(), read))
        assert r.budget.reserved_usd == RESERVED_USD  # the first call's only
        gate.release.set()

    assert len(r.rows) == 1
    assert gate.peak_total == 1


async def test_a_call_cancelled_between_429_retries_writes_no_row_and_releases_its_reservation():
    script = Script(HttpResponse(429, {}, b""), ANSWER)
    r = rig(script, now=NOW, sleep=lambda seconds: anyio.sleep_forever())

    await cancel_when_blocked(lambda: r.calls.run(request(), read))

    assert len(script.sent) == 1
    assert_nothing_spent(r)


class Hang:
    """A transport that hangs, before or after it reports the body written whole."""

    def __init__(self, *, written: bool) -> None:
        self._written = written

    async def __call__(
        self, url: str, headers: Mapping[str, str], body: bytes, timeout: float, *, on_sent: Callable[[], None]
    ) -> HttpResponse:
        if self._written:
            on_sent()
        await anyio.sleep_forever()
        raise AssertionError("unreachable")


async def test_a_call_cancelled_before_its_body_is_written_whole_is_not_charged():
    r = rig(Hang(written=False), now=NOW)

    await cancel_when_blocked(lambda: r.calls.run(request(), read))

    assert_nothing_spent(r)


async def test_a_call_cancelled_with_its_request_out_is_charged_and_its_row_written():
    r = rig(Hang(written=True), now=NOW)

    await cancel_when_blocked(lambda: r.calls.run(request(), read))

    assert_charged_its_reservation(r)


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

    assert len(rows) == 1
    assert rows[0].usage.is_estimate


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
    transport = HttpTransport()
    r = rig(transport, now=NOW)
    try:
        with silent_server(read_request=False) as (port, accepted):
            at = endpoint(f"https://127.0.0.1:{port}/v1/test")
            await cancel_once(accepted, lambda: r.calls.run(request(at), read))
    finally:
        await transport.aclose()

    assert_nothing_spent(r)


async def test_a_call_cancelled_once_the_server_has_its_whole_request_is_charged():
    transport = HttpTransport()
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
