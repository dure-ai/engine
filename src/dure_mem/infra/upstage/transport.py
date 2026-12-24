"""The HTTP side of an Upstage call: the POST, the waits after a 429, and what the send came to.

send() classifies the outcome (never arrived, lost after sending, rate limited, an error status, an unreadable 200, an
answer); the caller passes the reader for its endpoint's 200 body and decides what each outcome costs.

A request counts as sent once its body has been written whole. Until then nothing can have reached the provider
whole, so a failure or a cancel up to that point (connecting, the TLS handshake, a proxy's CONNECT, writing the body)
is not billed. From then until its response, the provider may have billed it.
"""

import json
import logging
import math
import traceback
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from http import HTTPStatus
from typing import Protocol, Self, cast

import httpx2

from dure_mem.config import LlmSettings

log = logging.getLogger(__name__)

# A 429 is retried this many times after the first send, so a call sends at most four requests.
MAX_RETRIES = 3
BACKOFF_BASE_SECONDS = 1.0
# A server-given retry time is clamped to this, so one call cannot hold its slot and reservation for hours.
MAX_RETRY_WAIT_SECONDS = 60.0
RETRY_AFTER_HEADER_PREFIX = "x-upstage-ratelimit-retry-after"
# A 200 reader that raises is logged with this many of its innermost frames. A RecursionError's traceback is a
# thousand frames of the same function; the last few say where.
_LOGGED_FRAMES = 3


@dataclass(frozen=True)
class HttpResponse:
    status: int
    headers: Mapping[str, str]
    body: bytes = field(repr=False)  # can quote the input, so it stays out of a repr that a log line might print


class Transport(Protocol):
    """POSTs body to url and returns the response, an HTTP error status included.

    Calls on_sent once the request body has been written whole, and not before. Raises one of TRANSPORT_FAILURES for
    a failure that left no response; whether it counts as billed depends only on whether on_sent was called.
    """

    async def __call__(
        self, url: str, headers: Mapping[str, str], body: bytes, timeout: float, *, on_sent: Callable[[], None]
    ) -> HttpResponse: ...


class HttpTransport:
    """The Transport for Upstage calls, on the process's one httpx2 client, so connections are reused across calls.

    Build one per process at the entry point, share it between the clients, and close it on shutdown.

    - Redirects are not followed: a 3xx comes back as an error status, so the Authorization header is never resent to
      another host.
    - https goes through the proxy that HTTPS_PROXY or ALL_PROXY names, unless NO_PROXY names the host, as urllib did;
      a team server may reach the API only through a proxy. The environment is read when the client is built.
    - Plain http only ever goes to a loopback test server (config.UpstageEndpoint), and through a proxy the key would
      reach the proxy unencrypted, so it goes direct whatever HTTP_PROXY says.
    - Certificates are checked against the system's trust store, or SSL_CERT_FILE / SSL_CERT_DIR when set.
    - It holds at most max_connections connections, open and kept alive. httpx2's own default, 100 open and 20 kept
      alive, would hold back the calls over 100 that the key slots let through, and close and reopen connections past
      20; so the limit has no default here and comes from the settings (LlmSettings.connection_limit).
    """

    def __init__(self, *, max_connections: int) -> None:
        limits = httpx2.Limits(max_connections=max_connections, max_keepalive_connections=max_connections)
        self._client = httpx2.AsyncClient(
            follow_redirects=False, trust_env=True, mounts={"http://": None}, limits=limits
        )

    @classmethod
    def from_settings(cls, settings: LlmSettings) -> Self:
        """The transport for settings' calls, with as many connections as its key slots let calls through."""
        return cls(max_connections=settings.connection_limit)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __call__(
        self, url: str, headers: Mapping[str, str], body: bytes, timeout: float, *, on_sent: Callable[[], None]
    ) -> HttpResponse:
        response = await self._client.post(
            url, content=body, headers=dict(headers), timeout=timeout, extensions={"trace": SentWhenWritten(on_sent)}
        )
        return HttpResponse(response.status_code, dict(response.headers.items()), response.content)


# The httpcore2 trace events SentWhenWritten depends on (HTTP/1.1; the client does not use HTTP/2). The "started" event
# carries the request as info["request"]. If an upgrade renames either, on_sent never fires and every call counts as
# never sent: the real-socket tests in test_paid_call.py and the proxy test in test_solar_transport.py then fail.
_BODY_STARTED = "http11.send_request_body.started"
_BODY_COMPLETE = "http11.send_request_body.complete"


class SentWhenWritten:
    """A trace hook that calls on_sent once the POST's body has been written whole.

    Through a proxy, an https request first sends a CONNECT on the same hook; its body does not count.
    """

    def __init__(self, on_sent: Callable[[], None]) -> None:
        self._on_sent = on_sent
        self._writing_post = False

    async def __call__(self, event: str, info: Mapping[str, object]) -> None:
        if event == _BODY_STARTED:
            self._writing_post = getattr(info.get("request"), "method", None) == b"POST"
        elif event == _BODY_COMPLETE and self._writing_post:
            self._on_sent()


def _finite_float(value: str) -> float | None:
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def retry_wait_seconds(headers: Mapping[str, str], now: datetime) -> float | None:
    """Seconds until the latest X-Upstage-RateLimit-Retry-After-* time, or None when there is none.

    The values are Unix timestamps in seconds, not durations (https://console.upstage.ai/docs/guides/rate-limits).
    Only the exceeded category's header is sent on a 429; Reset-* headers are window ends, not retry times.
    """
    times = (
        _finite_float(value) for name, value in headers.items() if name.lower().startswith(RETRY_AFTER_HEADER_PREFIX)
    )
    return max((max(at - now.timestamp(), 0.0) for at in times if at is not None), default=None)


def backoff_seconds(headers: Mapping[str, str], attempt: int, now: datetime) -> float:
    """How long to wait after the 429 that answered send number `attempt`, counted from 0.

    The header can be in the past (clock skew) or missing, so the exponential backoff is the floor either way.
    """
    backoff = BACKOFF_BASE_SECONDS * 2.0**attempt
    header_wait = retry_wait_seconds(headers, now)
    return backoff if header_wait is None else min(max(header_wait, backoff), MAX_RETRY_WAIT_SECONDS)


# What a send came to. The caller decides the charge for each one.


@dataclass(frozen=True)
class NeverSent:
    """The request failed before its body was written whole, so it is treated as not billed."""

    cause: Exception


@dataclass(frozen=True)
class SentAndLost:
    """The request was written whole, but no response came back. The provider may have billed it."""

    cause: Exception


@dataclass(frozen=True)
class RateLimited:
    """Still a 429 once the retries have run out. Not billed."""


@dataclass(frozen=True)
class OutOfTime:
    """A 429 whose retry wait would leave less time than the call needs before its request's time limit, so it was not
    retried. Every request sent was answered 429, which is not billed."""


@dataclass(frozen=True)
class ErrorStatus:
    """A status other than 200 and 429. The provider does not bill these."""

    status: int
    body: bytes = field(repr=False)  # can quote the input


@dataclass(frozen=True)
class Ok[T]:
    """A 200 that the endpoint's reader read as T."""

    answer: T


@dataclass(frozen=True)
class Unreadable:
    """A 200 whose envelope cannot be read. It was still paid for."""

    problem: str


# T is what the endpoint's reader makes of a readable 200. The answer is wrapped, so a match over the classes is
# exhaustive and a new outcome class cannot pass for an answer.
type Outcome[T] = NeverSent | SentAndLost | RateLimited | OutOfTime | ErrorStatus | Unreadable | Ok[T]

# What the transport raises for a failure that left no response: httpx2's documented bases. StreamError and InvalidURL
# are not RequestErrors.
TRANSPORT_FAILURES = (httpx2.RequestError, httpx2.StreamError, httpx2.InvalidURL)

# One POST of the request, given the hook to call once its body is written whole.
type Post = Callable[[Callable[[], None]], Awaitable[HttpResponse]]
type Sleep = Callable[[float], Awaitable[None]]
# Whether a wait of this many seconds would still leave the call the time it needs before its request's time limit.
type CanWait = Callable[[float], bool]


class SendProgress:
    """Whether the request in flight may have been billed: from the moment its body is written whole until its
    response arrives. A cancel in that window leaves a call that may be paid; at any other moment it leaves none."""

    def __init__(self) -> None:
        self._out = False

    @property
    def is_out(self) -> bool:
        return self._out

    def mark_sent(self) -> None:
        self._out = True

    def mark_answered(self) -> None:
        self._out = False


async def send[T](  # noqa: PLR0913 - each is a different collaborator of one send
    post: Post,
    *,
    progress: SendProgress,
    read: Callable[[bytes], T | Unreadable],
    sleep: Sleep,
    can_wait: CanWait,
    clock: Callable[[], datetime],
) -> Outcome[T]:
    """Sends a request with post, retrying a 429 up to MAX_RETRIES times, and says what it came to. read turns the
    body of a 200 into the endpoint's answer, or Unreadable. progress follows the request in flight, so a caller
    that is cancelled meanwhile can tell whether it may have been billed. A 429 is retried only while can_wait says
    the wait before the retry still leaves the call its time; otherwise the send ends as OutOfTime."""
    try:
        resp = await _post_until_not_limited(post, progress, sleep, can_wait, clock)
    except TRANSPORT_FAILURES as e:
        return SentAndLost(e) if progress.is_out else NeverSent(e)
    if resp is None:
        return OutOfTime()
    match resp.status:
        case HTTPStatus.OK:
            return _read_or_unreadable(read, resp.body)
        case HTTPStatus.TOO_MANY_REQUESTS:
            return RateLimited()
        case status:
            return ErrorStatus(status, resp.body)


async def _post_until_not_limited(
    post: Post, progress: SendProgress, sleep: Sleep, can_wait: CanWait, clock: Callable[[], datetime]
) -> HttpResponse | None:
    """The first response that is not a 429, or the last 429 once MAX_RETRIES retries have run out; None when a 429's
    wait would leave the call too little time, so it is not retried."""
    resp = await _post_once(post, progress)
    for attempt in range(MAX_RETRIES):
        if resp.status != HTTPStatus.TOO_MANY_REQUESTS:
            break
        wait = backoff_seconds(resp.headers, attempt, clock())
        if not can_wait(wait):
            return None
        await sleep(wait)
        resp = await _post_once(post, progress)
    return resp


async def _post_once(post: Post, progress: SendProgress) -> HttpResponse:
    resp = await post(progress.mark_sent)
    progress.mark_answered()
    return resp


def _read_or_unreadable[T](read: Callable[[bytes], T | Unreadable], body: bytes) -> Ok[T] | Unreadable:
    """read(body), with any exception it raises turned into Unreadable, so a body no reader foresaw, such as JSON
    nested deep enough to raise RecursionError, still fails as a paid, unreadable 200 and not past the port.

    A bug in a reader lands here too and would look like a provider fault, so where the exception was raised is
    logged at ERROR. Its message is not: it can quote the body, as int() does with a bad literal.
    """
    try:
        answer = read(body)
    except Exception as e:  # noqa: BLE001 - any failure to read a paid 200 is an unreadable answer
        log.error("A 200 reader raised %s at %s", type(e).__name__, _raised_at(e))
        return Unreadable(f"envelope: {type(e).__name__}")
    return answer if isinstance(answer, Unreadable) else Ok(answer)


def _raised_at(e: BaseException) -> str:
    """The innermost frames of e's traceback as file:line in function, without e's message or any local value."""
    frames = traceback.extract_tb(e.__traceback__)[-_LOGGED_FRAMES:]
    return " <- ".join(f"{f.filename.rsplit('/', 1)[-1]}:{f.lineno} in {f.name}" for f in reversed(frames))


def json_envelope(body: bytes) -> dict[str, object] | Unreadable:
    """A 200 body as a JSON object, or Unreadable. The first step of every endpoint's reader."""
    try:
        out = json.loads(body)
    except ValueError as e:
        return Unreadable(f"envelope: {e}")
    return cast("dict[str, object]", out) if isinstance(out, dict) else Unreadable("envelope: not a JSON object")


def reported_model_id(value: object) -> str | None:
    """The model id an answer names, or None when it names none: a missing, empty or non-string id is no id."""
    return value if isinstance(value, str) and value else None
