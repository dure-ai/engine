"""One paid Upstage call, the same for every client: the order of its steps and what each outcome costs.

PaidCalls.run takes a request that a client has built and returns what the provider answered, with what it cost:

1. the request's time limit is checked, so a call with too little time left spends nothing;
2. the org slot, then a key slot, are taken (CallSlots), and the time limit is checked again;
3. the price band in force now is read, and the request's estimate is reserved at it (BudgetGuard). The band is read
   only once the slots are held: a call can wait for them across a price change;
4. the request is sent, with 429 retries (transport.send);
5. the reservation is charged with what the outcome may have cost, or released when nothing was billed;
6. the slots are released, then the call's ledger row is written, so a slow ledger holds no slot;
7. every outcome but an answer raises LlmUnavailableError.

A cancel (the request's time limit, a client that went away) follows the same rule: while the call waits for a slot,
sleeps between 429s, connects or writes its request, nothing can have been billed, so it holds nothing and writes no
row. Once its request is written whole, the provider may bill it, so the reservation is charged and the row written,
and the cancel goes on after that. The ledger sink finishes its row under a cancel itself; no LLM call is shielded.
"""

import logging
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from typing import Protocol

import anyio

from dure_mem.domain.models import ScopeRef
from dure_mem.errors import LlmUnavailableError
from dure_mem.infra.upstage.budget import BudgetGuard, Reservation
from dure_mem.infra.upstage.pricing import PriceBand, cost_usd, estimated_usage, price_at
from dure_mem.infra.upstage.slots import CallSlots
from dure_mem.infra.upstage.transport import (
    MAX_RETRIES,
    ErrorStatus,
    HttpResponse,
    NeverSent,
    Outcome,
    RateLimited,
    SendProgress,
    SentAndLost,
    Sleep,
    Transport,
    Unreadable,
    send,
)
from dure_mem.ports.ledger import LedgerPurpose, LedgerRow, LedgerSink, TokenUsage

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Endpoint:
    """Where a client's calls go and what they need, fixed when the client is built."""

    name: str  # names the client in log lines, such as "LLM"
    url: str
    headers: Mapping[str, str] = field(repr=False)  # holds the API key
    timeout: float  # seconds per HTTP request
    prices: tuple[PriceBand, ...]
    # A call with less time than this left before its request's time limit is not sent: it would most likely be cut
    # off with its request out, and be charged for no answer.
    min_seconds_left: float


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
    """An answer and what its call cost."""

    answer: A
    model: str  # the model id that answered, or the request's model when the answer named none
    usage: TokenUsage
    estimated_usd: float


def _utc_now() -> datetime:
    return datetime.now(UTC)


class PaidCalls:
    """Runs every paid call on one API key: the order of a call's steps, and the billing and cancellation rules.

    It owns no state of its own. The slots, the budget and the ledger each own theirs; this decides when each is
    asked. Build one per API key and pass it to every client on that key, so they count against one cap and one
    per-key limit.
    """

    def __init__(  # noqa: PLR0913 - each is a collaborator a test can replace
        self,
        *,
        budget: BudgetGuard,
        slots: CallSlots,
        ledger: LedgerSink,
        transport: Transport,
        clock: Callable[[], datetime] = _utc_now,
        sleep: Sleep = anyio.sleep,
    ) -> None:
        if clock().tzinfo is None:
            raise ValueError("clock must return a timezone-aware datetime")
        self._budget = budget
        self._slots = slots
        self._ledger = ledger
        self._transport = transport
        self._clock = clock
        self._sleep = sleep

    def band_now(self, prices: tuple[PriceBand, ...]) -> PriceBand:
        """The band of prices in force now. A client calls it when it is built, so a table with a gap fails at
        startup, not on the first call."""
        return price_at(self._clock(), prices)

    async def run[A: Answer](self, request: PaidRequest, read: Callable[[bytes], A | Unreadable]) -> Paid[A]:
        """Sends request and returns its answer, read by read, with its cost. Raises LlmUnavailableError for every
        other outcome, and for too little time left before the request's time limit."""
        _refuse_if_short(request.endpoint)
        row: LedgerRow | None = None
        try:
            async with self._held(request) as (band, reservation):
                progress = SendProgress()
                try:
                    outcome = await send(
                        partial(self._post, request), progress=progress, read=read, sleep=self._sleep, clock=self._clock
                    )
                except anyio.get_cancelled_exc_class():
                    if progress.is_out:
                        row = _charged(request, band, reservation, request.estimate, request.model)
                    raise
                row, result = _billed(request, band, reservation, outcome)
        finally:
            if row is not None:
                await self._write(request.endpoint, row)
        if isinstance(result, LlmUnavailableError):
            raise result
        return result

    @asynccontextmanager
    async def _held(self, request: PaidRequest) -> AsyncGenerator[tuple[PriceBand, Reservation]]:
        """The org and key slots, then the band in force and the request's estimate reserved at it, held until the
        block exits. A call that has too little time left once it holds the slots goes no further."""
        async with self._slots.hold(request.scope.org_id):
            _refuse_if_short(request.endpoint)
            band = self.band_now(request.endpoint.prices)
            with self._budget.reserve(cost_usd(band, request.estimate)) as reservation:
                yield band, reservation

    async def _post(self, request: PaidRequest, on_sent: Callable[[], None]) -> HttpResponse:
        endpoint = request.endpoint
        return await self._transport(endpoint.url, endpoint.headers, request.body, endpoint.timeout, on_sent=on_sent)

    async def _write(self, endpoint: Endpoint, row: LedgerRow) -> None:
        """Writes row. A sink that raises is logged and does not replace the call's answer or its
        LlmUnavailableError: the call is paid and already counted in the budget, and raising would drop a paid answer
        and invite a second paid retry. The row's repr leaves out its prompt HMAC, so the usage can be entered by
        hand from the log. Of the error only the class name is logged: a database error's message can repeat the
        row."""
        try:
            await self._ledger(row)
        except Exception as e:  # noqa: BLE001 - any sink failure; only its class name is logged
            log.error("%s ledger write failed: %s (%s)", endpoint.name, row, type(e).__name__)


def _refuse_if_short(endpoint: Endpoint) -> None:
    """Raises LlmUnavailableError("llm_error") when the enclosing time limit leaves less than the endpoint needs.
    Without a time limit the deadline is infinite and every call goes ahead."""
    left = anyio.current_effective_deadline() - anyio.current_time()
    if left < endpoint.min_seconds_left:
        raise LlmUnavailableError(
            "llm_error",
            f"{max(left, 0.0):.1f} s left before the request's time limit, under {endpoint.min_seconds_left} s",
        )


@dataclass(frozen=True)
class _Failed:
    """An outcome that is not an answer: the error it fails with, and whether the provider may have billed it."""

    error: LlmUnavailableError
    may_be_billed: bool


def _settled[A: Answer](request: PaidRequest, outcome: Outcome[A]) -> A | _Failed:
    """The answer, or how the call failed. A request lost after it was written whole, and an unreadable 200, may have
    been billed; a request never sent whole, a 429 past the retries and an error status were not. A transport error
    stays the failure's cause."""
    match outcome:
        case NeverSent(cause) | SentAndLost(cause):
            error = LlmUnavailableError("llm_error", type(cause).__name__)
            error.__cause__ = cause
            return _Failed(error, may_be_billed=isinstance(outcome, SentAndLost))
        case RateLimited():
            return _Failed(LlmUnavailableError("llm_rate_limited", f"429 after {MAX_RETRIES} retries"), False)
        case ErrorStatus(status, body):
            # The body can quote the input, and a log line is out of reach of a targeted delete, so only its length
            # is logged.
            log.warning("%s HTTP %d (%d-byte body)", request.endpoint.name, status, len(body))
            return _Failed(LlmUnavailableError("llm_error", f"HTTP {status}"), may_be_billed=False)
        case Unreadable(problem):
            return _Failed(LlmUnavailableError("invalid_response", problem), may_be_billed=True)
        case answer:
            return answer


def _billed[A: Answer](
    request: PaidRequest, band: PriceBand, reservation: Reservation, outcome: Outcome[A]
) -> tuple[LedgerRow | None, Paid[A] | LlmUnavailableError]:
    """Charges what outcome may have cost, and returns the call's ledger row (None when nothing was billed) with its
    answer and cost, or the error it fails with."""
    match _settled(request, outcome):
        case _Failed(error, may_be_billed=True):
            return _charged(request, band, reservation, request.estimate, request.model), error
        case _Failed(error):
            return None, error
        case answer:
            row = _charged(request, band, reservation, answer.usage, _model_of(request, answer))
            return row, Paid(answer, row.model, row.usage, row.estimated_usd)


def _model_of(request: PaidRequest, answer: Answer) -> str:
    return request.model if answer.model_id is None else answer.model_id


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
