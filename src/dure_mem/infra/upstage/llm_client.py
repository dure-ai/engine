"""Solar mini 4.5 behind LlmPort.

Guards owned here: the pre-call budget check, the 429 wait, the concurrency limits (per org and per API key), the cost
row per call. The limits and the budget are per SolarLlm instance and live in process memory: a second process has its
own, and a restart counts the budget from zero again.
Not owned here: writing llm_usage_ledger to Postgres (the injected `ledger` sink does that)
and moving a record to judging_pending (the pipeline does that on LlmUnavailableError).
A sink that raises is logged with the row (without its prompt HMAC) and the exception's class name, and the call
still returns its answer or raises its LlmUnavailableError: the call is paid and already counted in the budget.
"""

from __future__ import annotations

import hmac
import http.client
import json
import logging
import socket
import threading
import time
import urllib.error
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime

from dure_mem.config import llm_api_key_problem
from dure_mem.domain.models import ScopeRef
from dure_mem.errors import LlmUnavailableError
from dure_mem.infra.upstage.answers import content_object, extract_result, judge_result
from dure_mem.infra.upstage.pricing import (
    BudgetGuard,
    PriceBand,
    Reservation,
    Usage,
    cost_usd,
    price_at,
)
from dure_mem.infra.upstage.prompts import EXTRACT_PROMPT, JUDGE_PROMPT, Prompt, as_data
from dure_mem.infra.upstage.transport import (
    MAX_RETRIES,
    HttpResponse,
    Transport,
    backoff_seconds,
    urllib_transport,
)
from dure_mem.ports.ledger import LedgerRow, LedgerSink
from dure_mem.ports.llm import (
    ExistingKnowledgeBrief,
    ExtractedClaimDraft,
    LlmCallMeta,
    LlmComparisonResult,
)

log = logging.getLogger(__name__)

BASE_URL = "https://api.upstage.ai/v1"
MODEL_ALIAS = "solar-mini-4-5"
# version_tag names this id. Each call's meta names the id the response returned, which is the one that answered.
PINNED_MODEL_ID = "solar-mini-4-5-261203"
DEFAULT_MAX_TOKENS = 2048


def hmac_sha256(key: bytes) -> Callable[[bytes], bytes]:
    """The `prompt_hmac` for SolarLlm: HMAC-SHA256 of the request body under key."""
    if not key:
        # An empty key still gives a digest, but anyone can compute it, so it is no longer a keyed hash.
        raise ValueError("the prompt HMAC key is empty")
    return lambda body: hmac.new(key, body, "sha256").digest()


@dataclass(frozen=True)
class _Request:
    """One call as it is sent and billed, built in one place so the sent, hashed and estimated text cannot differ."""

    prompt: Prompt
    scope: ScopeRef
    record_id: int | None
    payload: str
    band: PriceBand  # the price when the call starts
    reservation: Usage  # held against the budget during the call; charged when the provider may have billed it
    prompt_hmac: bytes  # of body, computed before the send, so a failing hash costs nothing

    @property
    def body(self) -> bytes:
        """What is sent and what prompt_hmac hashes."""
        return self.payload.encode()

    @property
    def reservation_usd(self) -> float:
        return cost_usd(self.band, self.reservation)


# What a send came to. SolarLlm._bill decides the charge for each one.


@dataclass(frozen=True)
class _NeverSent:
    """The request failed before it left, so the provider cannot have billed it."""

    cause: Exception


@dataclass(frozen=True)
class _SentAndLost:
    """The request may have reached the provider, but no response came back."""

    cause: Exception


@dataclass(frozen=True)
class _RateLimited:
    """Still a 429 once the retries have run out. Not billed."""


@dataclass(frozen=True)
class _ErrorStatus:
    """A status other than 200 and 429. The provider does not bill these."""

    status: int
    body: bytes


@dataclass(frozen=True)
class _Unreadable:
    """A 200 whose chat completion envelope cannot be read. It was still paid for."""

    problem: str


@dataclass(frozen=True)
class _Answered:
    """A 200 with a readable envelope."""

    content: str
    finish_reason: object
    model_id: str | None
    usage: Usage | None  # None when the response has no usable usage block


type _Outcome = _NeverSent | _SentAndLost | _RateLimited | _ErrorStatus | _Unreadable | _Answered


@dataclass
class _PendingRow:
    """The one ledger row a call may produce, held until SolarLlm._ledger_after writes it."""

    row: LedgerRow | None = None


def _never_sent(e: Exception) -> bool:
    """True when the failure is classified as a request that never arrived whole, so the call is treated as not
    billed.

    urllib wraps every failure while it connects or writes the request (refused, DNS, connect timeout, TLS, an
    unreachable network, a broken pipe mid-body) in URLError, whatever the reason, and every such URLError is
    classified as never arrived whole. That does not show how far the send got: a reset while writing the last bytes
    may still reach the provider and be billed, so the rule leans toward under-billing. A failure while urllib waits
    for or reads the response is not wrapped and is classified as possibly billed. The bare refusal and DNS errors
    cover transports that do not wrap. HTTPError is a URLError that carries a response, so the request arrived.
    """
    if isinstance(e, urllib.error.HTTPError):
        return False
    return isinstance(e, urllib.error.URLError | ConnectionRefusedError | socket.gaierror)


def _check_api_key(api_key: str) -> None:
    if problem := llm_api_key_problem(api_key):
        raise ValueError(f"API key {problem}")


class CallSlots:
    """The concurrency limits: a bounded number of calls in flight per org and per API key.

    The provider's rate limit is per API key, so the key limit caps all orgs together, and the org limit keeps one
    org's burst from taking the whole key. A slot is held through the 429 waits too, so a throttled org backs off
    instead of queueing more requests.
    """

    def __init__(self, *, per_org: int, per_key: int) -> None:
        for name, limit in (("max_concurrent_per_org", per_org), ("max_concurrent_per_key", per_key)):
            if limit < 1:
                raise ValueError(f"{name} must be at least 1, got {limit}")
        self._per_org = per_org
        self._lock = threading.Lock()
        self._org_slots: dict[str, threading.BoundedSemaphore] = {}
        self._key_slot = threading.BoundedSemaphore(per_key)

    @contextmanager
    def hold(self, org_id: str) -> Generator[None]:
        """Takes the org's slot, then a key slot. A call waiting for its own org's slot holds no key slot, so one
        org's queue cannot take the key slots from the others."""
        with self._org_slot(org_id), self._key_slot:
            yield

    def _org_slot(self, org_id: str) -> threading.BoundedSemaphore:
        with self._lock:
            slot = self._org_slots.get(org_id)
            if slot is None:
                slot = self._org_slots[org_id] = threading.BoundedSemaphore(self._per_org)
            return slot


class ModelIdWarnings:
    """Logs once per model id when an answer comes from a model other than the pinned one."""

    def __init__(self, pinned: str) -> None:
        self._pinned = pinned
        self._lock = threading.Lock()
        self._seen: set[str] = set()

    def note(self, model_id: str) -> None:
        if model_id == self._pinned:
            return
        with self._lock:
            first = model_id not in self._seen
            self._seen.add(model_id)
        if first:
            log.warning("LLM answered with model %s, not the pinned %s", model_id, self._pinned)


class SolarLlm:
    """LlmPort on Upstage Solar mini 4.5 (OpenAI-compatible chat completions).

    Synchronous: an async caller runs it in a worker thread (for example `anyio.to_thread.run_sync`).
    """

    def __init__(
        self,
        api_key: str,
        *,
        budget_usd: float | None,
        prompt_hmac: Callable[[bytes], bytes],
        model: str = MODEL_ALIAS,
        base_url: str = BASE_URL,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        ledger: LedgerSink = lambda row: None,
        transport: Transport = urllib_transport,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        sleep: Callable[[float], None] = time.sleep,
        timeout: float = 60.0,
        max_concurrent_per_org: int = 4,
        max_concurrent_per_key: int = 8,
    ) -> None:
        _check_api_key(api_key)
        now = clock()
        if now.tzinfo is None:
            raise ValueError("clock must return a timezone-aware datetime")
        _ = price_at(now)  # a price table with a gap fails here, at startup, not on the first call
        self._api_key = api_key
        self._budget = BudgetGuard(budget_usd)
        self._prompt_hmac = prompt_hmac  # keyed hash of the request body, so the prompt itself is never stored
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._max_tokens = max_tokens
        self._ledger = ledger
        self._transport = transport
        self._clock = clock
        self._sleep = sleep
        self._timeout = timeout
        self._slots = CallSlots(per_org=max_concurrent_per_org, per_key=max_concurrent_per_key)
        self._model_id_warnings = ModelIdWarnings(PINNED_MODEL_ID)

    @property
    def model(self) -> str:
        return self._model

    @property
    def budget_usd(self) -> float | None:
        return self._budget.cap_usd

    @property
    def spent_usd(self) -> float:
        return self._budget.spent_usd

    @property
    def reserved_usd(self) -> float:
        return self._budget.reserved_usd

    @property
    def version_tag(self) -> str:
        """The configured pinned id and both prompt ids. A call's meta names the model id that actually answered."""
        return f"{PINNED_MODEL_ID}@{EXTRACT_PROMPT.id}+{JUDGE_PROMPT.id}"

    def extract_claims(
        self, raw_text: str, *, previous_text: str | None, scope: ScopeRef, record_id: int | None = None
    ) -> tuple[list[ExtractedClaimDraft], list[str], LlmCallMeta]:
        texts = {"text": raw_text} if previous_text is None else {"previous_text": previous_text, "text": raw_text}
        data, meta = self._call(EXTRACT_PROMPT, as_data(texts), scope, record_id)
        claims, unclaimed = extract_result(data)
        return claims, unclaimed, meta

    def compare_claim(
        self,
        candidate: ExtractedClaimDraft,
        existing: Sequence[ExistingKnowledgeBrief],
        *,
        scope: ScopeRef,
        record_id: int | None = None,
    ) -> tuple[LlmComparisonResult, LlmCallMeta]:
        user = as_data({"candidate": asdict(candidate), "existing": [asdict(e) for e in existing]})
        data, meta = self._call(JUDGE_PROMPT, user, scope, record_id)
        return judge_result(data, {e.revision_id for e in existing}), meta

    def _call(
        self, prompt: Prompt, user: str, scope: ScopeRef, record_id: int | None
    ) -> tuple[Mapping[str, object], LlmCallMeta]:
        request = self._request(prompt, user, scope, record_id)
        # Exits run in reverse: the reservation is settled, then the slots are released, then the ledger row is
        # written, so a slow sink holds no slot. The slots come before the reservation: a call queued behind its own
        # org's 429s, or waiting for a free key slot, holds no reservation that could push another call over the cap.
        with (
            self._ledger_after() as pending,
            self._slots.hold(scope.org_id),
            self._budget.reserve(request.reservation_usd) as held,
        ):
            answer, meta = self._bill(request, held, pending, self._send(request.body))
        if answer.finish_reason == "length":
            raise LlmUnavailableError("invalid_response", f"output truncated at max_tokens={self._max_tokens}")
        return content_object(answer.content), meta

    @contextmanager
    def _ledger_after(self) -> Generator[_PendingRow]:
        """Writes the call's ledger row, if it has one, once the block exits, also when it exits by an error.

        A sink that raises is logged and does not replace the call's answer or its LlmUnavailableError.
        """
        pending = _PendingRow()
        try:
            yield pending
        finally:
            if pending.row is not None:
                self._write_ledger(pending.row)

    def _write_ledger(self, row: LedgerRow) -> None:
        try:
            self._ledger(row)
        except Exception as e:  # noqa: BLE001 - any sink failure; only its class name is logged
            # The call is paid and already counted in the budget. Raising would drop a paid answer, invite a
            # second paid retry, and replace LlmUnavailableError, the one failure the port promises.
            # Only the class name is logged: a database error can repeat the failing row, HMAC included.
            log.error("LLM ledger write failed: %s (%s)", replace(row, prompt_hmac=b""), type(e).__name__)

    def _bill(
        self, request: _Request, held: Reservation, pending: _PendingRow, outcome: _Outcome
    ) -> tuple[_Answered, LlmCallMeta]:
        """Charges what the outcome may have cost, and raises for every outcome but an answer."""
        match outcome:
            case _NeverSent(cause):
                raise LlmUnavailableError("llm_error", type(cause).__name__) from cause
            case _RateLimited():
                raise LlmUnavailableError("llm_rate_limited", f"429 after {MAX_RETRIES} retries")
            case _ErrorStatus(status, body):
                # The body tells a bad key from a schema rejection, so it goes to the log only.
                log.warning("LLM HTTP %d: %s", status, body[:200].decode(errors="replace"))
                raise LlmUnavailableError("llm_error", f"HTTP {status}")
            case _SentAndLost(cause):
                # The provider may have finished and billed it, so charge the reservation.
                pending.row, _ = self._record(request, held, request.reservation, PINNED_MODEL_ID)
                raise LlmUnavailableError("llm_error", type(cause).__name__) from cause
            case _Unreadable(problem):
                # A 200 was still paid for.
                pending.row, _ = self._record(request, held, request.reservation, PINNED_MODEL_ID)
                raise LlmUnavailableError("invalid_response", problem)
            case _Answered() as answer:
                model_id = PINNED_MODEL_ID if answer.model_id is None else answer.model_id
                self._model_id_warnings.note(model_id)
                usage = (
                    answer.usage if answer.usage is not None else Usage.estimated(request.payload, len(answer.content))
                )
                pending.row, meta = self._record(request, held, usage, model_id)
                return answer, meta

    def _request(self, prompt: Prompt, user: str, scope: ScopeRef, record_id: int | None) -> _Request:
        message = {
            "model": self._model,
            "messages": [{"role": "system", "content": prompt.system}, {"role": "user", "content": user}],
            "max_tokens": self._max_tokens,
            "temperature": 0,
            # No logprobs and no reasoning_effort: confidence is verbalized, and the answer must not vary with effort.
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": prompt.schema_name, "strict": True, "schema": prompt.schema},
            },
        }
        payload = json.dumps(message, ensure_ascii=False)
        return _Request(
            prompt=prompt,
            scope=scope,
            record_id=record_id,
            payload=payload,
            band=price_at(self._clock()),
            reservation=Usage.estimated(payload, self._max_tokens),
            prompt_hmac=self._prompt_hmac(payload.encode()),
        )

    def _send(self, body: bytes) -> _Outcome:
        try:
            resp = self._post(body)
        except (OSError, http.client.HTTPException) as e:
            return _NeverSent(e) if _never_sent(e) else _SentAndLost(e)
        match resp.status:
            case 200:
                return self._read_200(resp.body)
            case 429:
                return _RateLimited()
            case status:
                return _ErrorStatus(status, resp.body)

    @staticmethod
    def _read_200(body: bytes) -> _Answered | _Unreadable:
        try:
            out = json.loads(body)
        except ValueError as e:
            return _Unreadable(f"envelope: {e}")
        match out:
            case {"choices": [{"message": {"content": str() | None as content}} as choice, *_]}:
                model_id = out.get("model")
                return _Answered(
                    content=content or "",
                    finish_reason=choice.get("finish_reason"),
                    model_id=model_id if isinstance(model_id, str) and model_id else None,
                    usage=Usage.reported(out.get("usage")),
                )
            case _:
                return _Unreadable("envelope: no choices[0].message.content string")

    def _post(self, body: bytes) -> HttpResponse:
        """The first response that is not a 429, or the last 429 once MAX_RETRIES retries have run out."""
        url = self._base_url + "/chat/completions"
        headers = {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}
        resp = self._transport(url, headers, body, self._timeout)
        for attempt in range(MAX_RETRIES):
            if resp.status != 429:
                break
            self._sleep(backoff_seconds(resp.headers, attempt, self._clock()))
            resp = self._transport(url, headers, body, self._timeout)
        return resp

    def _record(
        self, request: _Request, held: Reservation, usage: Usage, model_id: str
    ) -> tuple[LedgerRow, LlmCallMeta]:
        """Settles the call against the budget and returns its ledger row and meta."""
        usd = cost_usd(request.band, usage)
        # Settled before the sink runs: while the ledger row is written, the call counts once, not twice.
        self._budget.settle(held, usd)
        row = LedgerRow(
            org_id=request.scope.org_id,
            scope_type=request.scope.scope_type,
            owner_id=request.scope.owner_id,
            record_id=request.record_id,
            model=model_id,
            purpose=request.prompt.purpose,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cached_tokens=usage.cached_tokens,
            estimated_usd=usd,
            usd_is_estimate=usage.is_estimate,
            price_table_id=request.band.id,
            prompt_hmac=request.prompt_hmac,
        )
        return row, LlmCallMeta(
            f"{model_id}@{request.prompt.id}", usage.input_tokens, usage.output_tokens, usage.cached_tokens, usd
        )
