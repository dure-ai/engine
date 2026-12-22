"""The HTTP side of an Upstage call: the POST, the waits after a 429, and what the send came to.

send() classifies the outcome (never arrived, lost after sending, rate limited, an error status, an unreadable 200, an
answer); the caller passes the reader for its endpoint's 200 body and decides what each outcome costs.

A request counts as sent once its body has been written whole. Until then nothing can have reached the provider
whole, so a failure or a cancel up to that point (connecting, the TLS handshake, a proxy's CONNECT, writing the body)
is not billed. From then until its response, the provider may have billed it.
"""

import logging
import math
import traceback
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from http import HTTPStatus
from typing import Protocol

import httpx2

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
    body: bytes


class Transport(Protocol):
    """POSTs body to url and returns the response, an HTTP error status included.

    Calls on_sent once the request body has been written whole, and not before. Raises httpx2.RequestError for a
    failure that left no response; whether it counts as billed depends only on whether on_sent was called.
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
    - Plain http only ever goes to a loopback test server (config.check_endpoint), and through a proxy the key would
      reach the proxy unencrypted, so it goes direct whatever HTTP_PROXY says.
    - Certificates are checked against the system's trust store, or SSL_CERT_FILE / SSL_CERT_DIR when set.
    """

    def __init__(self) -> None:
        self._client = httpx2.AsyncClient(follow_redirects=False, trust_env=True, mounts={"http://": None})

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __call__(
        self, url: str, headers: Mapping[str, str], body: bytes, timeout: float, *, on_sent: Callable[[], None]
    ) -> HttpResponse:
        response = await self._client.post(
            url, content=body, headers=dict(headers), timeout=timeout, extensions={"trace": SentWhenWritten(on_sent)}
        )
        return HttpResponse(response.status_code, dict(response.headers.items()), response.content)


class SentWhenWritten:
    """A trace hook that calls on_sent once the POST's body has been written whole.

    Through a proxy, an https request first sends a CONNECT on the same hook; its body does not count.
    """

    def __init__(self, on_sent: Callable[[], None]) -> None:
        self._on_sent = on_sent
        self._writing_post = False

    async def __call__(self, event: str, info: Mapping[str, object]) -> None:
        match event:
            case "http11.send_request_body.started":
                request = info.get("request")
                self._writing_post = getattr(request, "method", None) == b"POST"
            case "http11.send_request_body.complete" if self._writing_post:
                self._on_sent()
            case _:
                pass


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
class ErrorStatus:
    """A status other than 200 and 429. The provider does not bill these."""

    status: int
    body: bytes


@dataclass(frozen=True)
class Unreadable:
    """A 200 whose envelope cannot be read. It was still paid for."""

    problem: str


# T is what the endpoint's reader makes of a readable 200.
type Outcome[T] = NeverSent | SentAndLost | RateLimited | ErrorStatus | Unreadable | T

# One POST of the request, given the hook to call once its body is written whole.
type Post = Callable[[Callable[[], None]], Awaitable[HttpResponse]]
type Sleep = Callable[[float], Awaitable[None]]


class SendProgress:
    """Whether the request in flight may have been billed: from the moment its body is written whole until its
    response arrives. A cancel in that window leaves a call that may be paid; at any other moment it leaves none."""

    def __init__(self) -> None:
        self._out = False

    @property
    def is_out(self) -> bool:
        return self._out

    def sent(self) -> None:
        self._out = True

    def answered(self) -> None:
        self._out = False


async def send[T](
    post: Post,
    *,
    progress: SendProgress,
    read: Callable[[bytes], T | Unreadable],
    sleep: Sleep,
    clock: Callable[[], datetime],
) -> Outcome[T]:
    """Sends a request with post, retrying a 429 up to MAX_RETRIES times, and says what it came to. read turns the
    body of a 200 into the endpoint's answer, or Unreadable. progress follows the request in flight, so a caller
    that is cancelled meanwhile can tell whether it may have been billed."""
    try:
        resp = await _post_until_not_limited(post, progress, sleep, clock)
    except httpx2.RequestError as e:
        return SentAndLost(e) if progress.is_out else NeverSent(e)
    match resp.status:
        case HTTPStatus.OK:
            return _read_or_unreadable(read, resp.body)
        case HTTPStatus.TOO_MANY_REQUESTS:
            return RateLimited()
        case status:
            return ErrorStatus(status, resp.body)


async def _post_until_not_limited(
    post: Post, progress: SendProgress, sleep: Sleep, clock: Callable[[], datetime]
) -> HttpResponse:
    """The first response that is not a 429, or the last 429 once MAX_RETRIES retries have run out."""
    resp = await _post_once(post, progress)
    for attempt in range(MAX_RETRIES):
        if resp.status != HTTPStatus.TOO_MANY_REQUESTS:
            break
        await sleep(backoff_seconds(resp.headers, attempt, clock()))
        resp = await _post_once(post, progress)
    return resp


async def _post_once(post: Post, progress: SendProgress) -> HttpResponse:
    resp = await post(progress.sent)
    progress.answered()
    return resp


def _read_or_unreadable[T](read: Callable[[bytes], T | Unreadable], body: bytes) -> T | Unreadable:
    """read(body), with any exception it raises turned into Unreadable, so a body no reader foresaw, such as JSON
    nested deep enough to raise RecursionError, still fails as a paid, unreadable 200 and not past the port.

    A bug in a reader lands here too and would look like a provider fault, so where the exception was raised is
    logged at ERROR. Its message is not: it can quote the body, as int() does with a bad literal.
    """
    try:
        return read(body)
    except Exception as e:  # noqa: BLE001 - any failure to read a paid 200 is an unreadable answer
        log.error("A 200 reader raised %s at %s", type(e).__name__, _raised_at(e))
        return Unreadable(f"envelope: {type(e).__name__}")


def _raised_at(e: BaseException) -> str:
    """The innermost frames of e's traceback as file:line in function, without e's message or any local value."""
    frames = traceback.extract_tb(e.__traceback__)[-_LOGGED_FRAMES:]
    return " <- ".join(f"{f.filename.rsplit('/', 1)[-1]}:{f.lineno} in {f.name}" for f in reversed(frames))
