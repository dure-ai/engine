"""One paid Upstage call, the same for every client: the order of its steps and what each outcome costs.

PaidCalls.run takes a request that a client has built and returns what the provider answered, with what it cost:

1. the request's time limit is checked, so a call with too little time left spends nothing;
2. the org slot, then a key slot, are taken (CallSlots), and the time limit is checked again;
3. the price band in force now is read, and the request's estimate is reserved at it (BudgetGuard). The band is read
   only once the slots are held: a call can wait for them across a price change. A call whose estimate would pass the
   cap, or whose budget cannot be read, goes no further. The time limit is checked once more, since the budget is
   kept in a store that can be slow;
4. the request is sent, with 429 retries (transport.send), and what it came to is settled: the answer or the error,
   and what it may have cost. A 429 is retried only if the wait before the retry still leaves the call its minimum
   time;
5. the reservation is charged with that cost, or released when nothing was billed. The slots are still held, so the
   next call on them finds this one counted at its cost, not at its estimate;
6. the slots are released, then the call's ledger row is written, so a slow ledger holds no slot;
7. every outcome but an answer raises LlmUnavailableError, except running short of time, which raises
   NoTimeForCallError: the provider did not fail, and that call is not charged.

A cancel (the request's time limit, a client that went away) follows the same rule, and so does an error nobody
foresaw: while the call waits for a slot, sleeps between 429s, connects or writes its request, nothing can have been
billed, so it holds nothing and writes no row. Once its request is written whole, the provider may bill it, so the
reservation is charged and the row written, and the cancel or the error goes on after that. The budget's store and the
ledger sink finish their writes under a cancel themselves; no LLM call is shielded.

The time limit is the request's (ports.deadline), as the HTTP entry set it, or the enclosing cancel scope's, whichever
ends first.
"""

import hmac
import logging
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from typing import Protocol, Self, assert_never

import anyio

from dure_mem.config import LlmSettings
from dure_mem.domain.models import ScopeRef
from dure_mem.errors import LlmFailureReason, LlmUnavailableError, NoTimeForCallError, StoreError
from dure_mem.infra.upstage.budget import BudgetGuard, Reservation
from dure_mem.infra.upstage.pricing import PriceBand, cost_usd, estimated_usage, price_at
from dure_mem.infra.upstage.slots import CallSlots
from dure_mem.infra.upstage.transport import (
    MAX_RETRIES,
    ErrorStatus,
    HttpResponse,
    NeverSent,
    Ok,
    Outcome,
    OutOfTime,
    RateLimited,
    SendProgress,
    SentAndLost,
    Sleep,
    Transport,
    Unreadable,
    send,
)
from dure_mem.ports.budget import BudgetStore
from dure_mem.ports.deadline import REQUEST_DEADLINE
from dure_mem.ports.ledger import LedgerPurpose, LedgerRow, LedgerSink, TokenUsage

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Endpoint:
    """Where a client's calls go and what they need, fixed when the client is built."""

    name: str  # names the client in log lines, such as "LLM"
    url: str
    # Seconds httpx2 waits at each step of a request: connecting, writing, each read, a free connection. Not a bound on
    # the whole call; the request's time limit is.
    timeout: float
    prices: tuple[PriceBand, ...]
    # A call with less time than this left before its request's time limit is not sent (config.CHAT_MIN_SECONDS_LEFT).
    min_seconds_left: float

    @classmethod
    def under(  # noqa: PLR0913 - each is a different part of the endpoint
        cls,
        base_url: str,
        path: str,
        *,
        name: str,
        timeout: float,
        prices: tuple[PriceBand, ...],
        min_seconds_left: float,
    ) -> Self:
        """The endpoint at path under base_url, which config.UpstageEndpoint has already checked."""
        return cls(name, base_url.rstrip("/") + path, timeout, prices, min_seconds_left)


@dataclass(frozen=True)
class PaidRequest:
    """One call as it is sent and billed. Built by paid_request, so the sent, hashed and estimated text cannot differ."""

    endpoint: Endpoint
    scope: ScopeRef
    record_id: int | None
    purpose: LedgerPurpose
    model: str  # the model the call is logged under when the answer names none
    body: bytes = field(repr=False)  # what is sent and what prompt_hmac hashed
    estimate: TokenUsage  # held against the budget during the call; charged when the provider may have billed it
    prompt_hmac: bytes = field(repr=False)  # of body, computed before the send, so a failing hash costs nothing


def paid_request(  # noqa: PLR0913 - each argument is a different part of the request
    endpoint: Endpoint,
    payload: str,
    *,
    scope: ScopeRef,
    record_id: int | None,
    purpose: LedgerPurpose,
    model: str,
    max_output_tokens: int,
    prompt_hmac: Callable[[bytes], bytes],
) -> PaidRequest:
    """payload, encoded once, as the request to send, with its estimate and its keyed hash."""
    body = payload.encode()
    return PaidRequest(
        endpoint=endpoint,
        scope=scope,
        record_id=record_id,
        purpose=purpose,
        model=model,
        body=body,
        estimate=estimated_usage(payload, max_output_tokens),
        prompt_hmac=prompt_hmac(body),
    )


class Answer(Protocol):
    """What an endpoint's reader makes of a readable 200: the model that answered, when it says, and the token counts
    to charge, as reported or estimated."""

    @property
    def model_id(self) -> str | None: ...

    @property
    def usage(self) -> TokenUsage: ...


@dataclass(frozen=True)
class Paid[A]:
    """An answer and the ledger row of its call: the model that answered, its token counts and its cost."""

    answer: A
    row: LedgerRow


def _utc_now() -> datetime:
    return datetime.now(UTC)


class PaidCalls:
    """Runs every paid call on one API key: the order of a call's steps, and the billing and cancellation rules.

    It holds the key and adds it to every request, so a client cannot send another key's calls through it. It owns
    no state of its own beyond that: the slots, the budget and the ledger each own theirs, and this decides when each
    is asked. Build one per API key (from_settings) and pass it to every client on that key, so they share one per-key
    limit. The cap is shared further, by every process whose budget is on the same store.
    """

    def __init__(  # noqa: PLR0913 - each is a collaborator a test can replace
        self,
        *,
        api_key: str,
        budget: BudgetGuard,
        slots: CallSlots,
        ledger: LedgerSink,
        transport: Transport,
        clock: Callable[[], datetime] = _utc_now,
        sleep: Sleep = anyio.sleep,
    ) -> None:
        """api_key is one that config.UpstageEndpoint has checked, so it can go in a header."""
        if clock().utcoffset() is None:
            raise ValueError("clock must return a timezone-aware datetime")
        self._api_key = api_key
        self._budget = budget
        self._slots = slots
        self._ledger = ledger
        self._transport = transport
        self._clock = clock
        self._sleep = sleep

    @classmethod
    def from_settings(
        cls,
        settings: LlmSettings,
        *,
        budget_store: BudgetStore,
        ledger: LedgerSink,
        transport: Transport,
        clock: Callable[[], datetime] = _utc_now,
    ) -> Self:
        """The PaidCalls of settings' API key, with its cost cap and its concurrency limits: the one place that reads
        them. budget_store keeps what counts against the cap."""
        return cls(
            api_key=settings.endpoint.api_key,
            budget=BudgetGuard(settings.budget_usd, api_key=settings.endpoint.api_key, store=budget_store),
            slots=CallSlots(per_org=settings.max_concurrent_per_org, per_key=settings.max_concurrent_per_key),
            ledger=ledger,
            transport=transport,
            clock=clock,
        )

    def check_key(self, api_key: str) -> None:
        """Raises ValueError unless api_key is the key these calls are sent with. A client calls it when it is built,
        so a client configured with another key cannot share this key's cap and limits unnoticed."""
        if not hmac.compare_digest(api_key.encode(), self._api_key.encode()):
            raise ValueError("this PaidCalls sends another API key's calls; build one per key")

    def check_prices_cover_now(self, prices: tuple[PriceBand, ...]) -> None:
        """Raises LookupError when no band of prices covers now. A client calls it when it is built, so a table with
        a gap fails at startup, not on the first call."""
        _ = self._band_now(prices)

    async def run[A: Answer](self, request: PaidRequest, read: Callable[[bytes], A | Unreadable]) -> Paid[A]:
        """Sends request and returns its answer, read by read, with its ledger row. Raises LlmUnavailableError for
        every other outcome, and NoTimeForCallError when the request's time limit leaves the call too little time,
        before it is sent or before a 429 retry."""
        _refuse_if_short(request)
        row: LedgerRow | None = None  # written once the slots are free, whatever ends the call
        try:
            async with self._held(request) as (band, reservation):
                match await self._attempt(request, read):
                    case _Answered(answer, usage, model):
                        row = _charged(request, band, reservation, usage, model)
                        result: Paid[A] | BaseException = Paid(answer, row)
                    case _Failed(error, billed):
                        row = None if billed is None else _charged(request, band, reservation, billed, request.model)
                        result = error
        finally:
            if row is not None:
                await self._write(request.endpoint, row)
        if isinstance(result, BaseException):
            raise result
        return result

    @asynccontextmanager
    async def _held(self, request: PaidRequest) -> AsyncGenerator[tuple[PriceBand, Reservation]]:
        """The org and key slots, then the band in force and the request's estimate reserved at it, held until the
        block exits. A call that has too little time left once it holds the slots goes no further."""
        async with self._slots.hold(request.scope.org_id):
            _refuse_if_short(request)
            band = self._band_now(request.endpoint.prices)
            async with self._budget.reserve(cost_usd(band, request.estimate)) as reservation:
                _refuse_if_short(request)
                yield band, reservation

    async def _attempt[A: Answer](
        self, request: PaidRequest, read: Callable[[bytes], A | Unreadable]
    ) -> _Answered[A] | _Failed:
        """Sends request and settles what it came to. A cancel, or an error that is not a transport failure, while
        it is sent is settled too: billed when the request was out, and raised again by run once the row is written."""
        progress = SendProgress()
        try:
            outcome = await send(
                partial(self._post, request),
                progress=progress,
                read=read,
                sleep=self._sleep,
                can_wait=partial(_leaves_time_after, request.endpoint),
                clock=self._clock,
            )
        except BaseException as interruption:  # noqa: BLE001 - raised again by run, after the row
            return _Failed(interruption, request.estimate if progress.is_out else None)
        return _settled(request, outcome)

    async def _post(self, request: PaidRequest, on_sent: Callable[[], None]) -> HttpResponse:
        headers = {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}
        endpoint = request.endpoint
        return await self._transport(endpoint.url, headers, request.body, endpoint.timeout, on_sent=on_sent)

    async def _write(self, endpoint: Endpoint, row: LedgerRow) -> None:
        """Writes row. A sink that fails is logged and does not replace the call's answer or its error: the call is
        paid and already counted in the budget, and raising would drop a paid answer and invite a second paid retry.

        The row's repr leaves out its prompt HMAC, so the usage can be entered by hand from the log. A StoreError's
        message keeps only the driver error's class and sqlstate; of any other error only the class is logged, since a
        database error's message can repeat the row. A cancel that reaches the write means the sink gave up on its
        bound first (session.finish_shielded): the row may be lost, so it is logged before the cancel goes on.
        """
        try:
            await self._ledger(row)
        except StoreError as e:
            log.error("%s ledger write failed: %s (%s: %s)", endpoint.name, row, type(e).__name__, e)
        except Exception as e:  # noqa: BLE001 - any other sink failure; only its class name is logged
            log.error("%s ledger write failed: %s (%s)", endpoint.name, row, type(e).__name__)
        except anyio.get_cancelled_exc_class():
            log.error("%s ledger write cancelled before it was confirmed, the row may be lost: %s", endpoint.name, row)
            raise

    def _band_now(self, prices: tuple[PriceBand, ...]) -> PriceBand:
        return price_at(self._clock(), prices)


def _seconds_left() -> float:
    """The time left before the request's time limit or the enclosing cancel scope's deadline, whichever ends first;
    infinite without either."""
    return min(REQUEST_DEADLINE.get(), anyio.current_effective_deadline()) - anyio.current_time()


def _refuse_if_short(request: PaidRequest) -> None:
    """Raises NoTimeForCallError when less time is left than the request's endpoint needs."""
    endpoint = request.endpoint
    left = max(_seconds_left(), 0.0)
    if left >= endpoint.min_seconds_left:
        return
    # Logged, because a time limit set too short would refuse every call of the endpoint.
    log.warning(
        "%s call not sent: %.1f s left before the request's time limit, under the %s s it needs",
        endpoint.name,
        left,
        endpoint.min_seconds_left,
    )
    raise NoTimeForCallError(request.purpose, f"{left:.1f} s left before the request's time limit")


def _leaves_time_after(endpoint: Endpoint, wait_s: float) -> bool:
    """Whether a wait of wait_s before a 429 retry would still leave the endpoint the time it needs."""
    return _seconds_left() - wait_s >= endpoint.min_seconds_left


@dataclass(frozen=True)
class _Answered[A]:
    """A call that was answered: the answer, the token counts to charge and the model to log them under."""

    answer: A
    usage: TokenUsage
    model: str


@dataclass(frozen=True)
class _Failed:
    """A call that was not answered: the error it ends with (an LlmUnavailableError, a NoTimeForCallError, or the
    cancel or error that interrupted it), and what to charge, None when nothing can have been billed."""

    error: BaseException
    billed: TokenUsage | None


def _settled[A: Answer](request: PaidRequest, outcome: Outcome[A]) -> _Answered[A] | _Failed:  # noqa: PLR0911 - one return per outcome
    """What the call came to and what it may have cost, decided here for every outcome. Every outcome but an answer
    is logged, without its body or its error's message: a log line is out of reach of a targeted delete."""
    name = request.endpoint.name
    match outcome:
        case NeverSent(cause):
            log.warning("%s call failed before it was sent whole (%s); not charged", name, type(cause).__name__)
            return _Failed(_llm_error("llm_error", type(cause).__name__, cause), billed=None)
        case SentAndLost(cause):
            log.warning("%s call lost after it was sent (%s); charged its reservation", name, type(cause).__name__)
            return _Failed(_llm_error("llm_error", type(cause).__name__, cause), billed=request.estimate)
        case RateLimited():
            log.warning("%s call still rate limited after %d retries; not charged", name, MAX_RETRIES)
            return _Failed(_llm_error("llm_rate_limited", f"429 after {MAX_RETRIES} retries"), billed=None)
        case OutOfTime():
            log.warning("%s call not retried after a 429: the wait would leave too little time; not charged", name)
            refusal = NoTimeForCallError(request.purpose, "a 429 retry would leave too little time before the limit")
            return _Failed(refusal, billed=None)
        case ErrorStatus(status, body):
            log.warning("%s HTTP %d (%d-byte body); not charged", name, status, len(body))
            return _Failed(_llm_error("llm_error", f"HTTP {status}"), billed=None)
        case Unreadable(problem):
            log.warning("%s 200 could not be read (%s); charged its reservation", name, problem)
            return _Failed(_llm_error("invalid_response", problem), billed=request.estimate)
        case Ok(answer):
            model = request.model if answer.model_id is None else answer.model_id
            return _Answered(answer, answer.usage, model)
        case _:
            assert_never(outcome)


def _llm_error(reason: LlmFailureReason, detail: str, cause: BaseException | None = None) -> LlmUnavailableError:
    """The error a failed call raises, with the transport's error as its cause when there is one."""
    error = LlmUnavailableError(reason, detail)
    error.__cause__ = cause
    return error


def _charged(
    request: PaidRequest, band: PriceBand, reservation: Reservation, usage: TokenUsage, model: str
) -> LedgerRow:
    """Charges the reservation with usage at band, and returns the call's ledger row. Charged before the row is
    written: while it is written, the call counts once, not twice."""
    usd = cost_usd(band, usage)
    reservation.charge(usd)
    return LedgerRow(
        scope=request.scope,
        record_id=request.record_id,
        model=model,
        purpose=request.purpose,
        usage=usage,
        estimated_usd=usd,
        price_table_id=band.id,
        prompt_hmac=request.prompt_hmac,
    )
