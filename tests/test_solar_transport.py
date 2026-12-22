"""The 429 retry wait, a 200 whose reader raises, which requests go through a proxy, and no redirect followed."""

import http.server
import logging
import socket
import threading
from collections.abc import Callable, Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import override

import httpx2
import pytest

from dure_mem.infra.upstage.transport import (
    HttpResponse,
    HttpTransport,
    SendProgress,
    Unreadable,
    backoff_seconds,
    retry_wait_seconds,
    send,
)
from tests.redirect_servers import serving_redirects

pytestmark = pytest.mark.anyio

NOW = datetime(2026, 12, 12, 3, 0, tzinfo=UTC)
EPOCH = int(NOW.timestamp())


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        ({"x-upstage-ratelimit-retry-after-requests": str(EPOCH + 7)}, 7.0),
        ({"X-Upstage-RateLimit-Retry-After-Tokens": str(EPOCH - 3)}, 0.0),
        ({"X-Upstage-RateLimit-Retry-After-Tokens": "soon"}, None),
        ({"X-Upstage-RateLimit-Retry-After-Tokens": "nan"}, None),
        ({"X-Other": str(EPOCH + 9)}, None),
    ],
    ids=["future", "past", "not-a-number", "nan", "other-header"],
)
def test_retry_header_is_a_unix_timestamp(headers: dict[str, str], expected: float | None):
    assert retry_wait_seconds(headers, NOW) == expected


@pytest.mark.parametrize(
    ("headers", "attempt", "expected"),
    [
        ({}, 0, 1.0),
        ({}, 2, 4.0),
        ({"X-Upstage-RateLimit-Retry-After-Tokens": str(EPOCH + 5)}, 0, 5.0),
        ({"X-Upstage-RateLimit-Retry-After-Tokens": str(EPOCH + 1)}, 2, 4.0),
        ({"X-Upstage-RateLimit-Retry-After-Tokens": str(EPOCH + 3 * 3600)}, 0, 60.0),
    ],
    ids=["no-header-first", "no-header-third", "header-later", "backoff-later", "clamped"],
)
def test_the_wait_after_a_429_is_the_later_of_backoff_and_header_clamped_to_a_minute(
    headers: dict[str, str], attempt: int, expected: float
):
    assert backoff_seconds(headers, attempt, NOW) == expected


def _reader_quoting_the_body(body: bytes) -> object:
    """A reader bug whose message quotes the body: int() of a body value."""
    return int(body.decode())


def _reader_with_a_typo(body: bytes) -> object:
    """A reader bug that a body cannot cause: an attribute that does not exist."""
    return getattr(body, "no_such_attribute")  # noqa: B009 - the missing attribute is the point


@pytest.mark.parametrize(
    ("reader", "error"),
    [(_reader_quoting_the_body, "ValueError"), (_reader_with_a_typo, "AttributeError")],
    ids=["value-error", "attribute-error"],
)
async def test_a_reader_that_raises_gives_an_unreadable_answer_and_logs_where(
    caplog: pytest.LogCaptureFixture, reader: Callable[[bytes], object], error: str
):
    async def post(on_sent: Callable[[], None]) -> HttpResponse:
        on_sent()
        return HttpResponse(200, {}, b"secret-text")

    async def no_sleep(seconds: float) -> None:
        raise AssertionError("a 200 is not retried")

    with caplog.at_level(logging.ERROR, logger="dure_mem.infra.upstage.transport"):
        outcome = await send(
            post,
            progress=SendProgress(),
            read=reader,
            sleep=no_sleep,
            can_wait=lambda seconds: True,
            clock=lambda: datetime(2026, 12, 20, tzinfo=UTC),
        )

    # Any exception, a reader's own bug included, is a paid 200 that could not be read; the log says where it was.
    assert outcome == Unreadable(f"envelope: {error}")
    (record,) = caplog.records
    assert error in record.getMessage()
    assert reader.__name__ in record.getMessage()
    # The exception's message can quote the body; neither it nor a traceback reaches the log.
    assert "secret-text" not in caplog.text
    assert record.exc_info is None


@contextmanager
def recording_server() -> Generator[tuple[int, list[str]]]:
    """A local server that answers every request with 200, and the request line of each request it got: a POST for a
    request sent to it, a CONNECT for one it was asked to tunnel, which it refuses."""
    seen: list[str] = []

    class Recording(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            _ = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            seen.append(self.requestline)
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_CONNECT(self) -> None:
            seen.append(self.requestline)
            self.send_response(403)
            self.end_headers()

        @override
        def log_message(self, format: str, *args: object) -> None:
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Recording)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        yield server.server_port, seen
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


PROXY_VARIABLES = ["http_proxy", "https_proxy", "all_proxy", "no_proxy"]


@pytest.fixture
def no_proxy_settings(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """The environment without any proxy variable, in either case. The transport reads them when it is built."""
    for name in PROXY_VARIABLES:
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.upper(), raising=False)
    return monkeypatch


async def post_once(url: str, sent: list[str] | None = None) -> HttpResponse:
    """One POST on a new transport. sent, when given, records each time the transport reports the body sent."""
    transport = HttpTransport()
    record = [] if sent is None else sent
    try:
        return await transport(url, {"Authorization": "Bearer k"}, b"{}", 5.0, on_sent=lambda: record.append("sent"))
    finally:
        await transport.aclose()


def closed_port() -> int:
    """A loopback port nothing listens on, so a connection to it is refused at once."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.mark.parametrize("variable", ["http_proxy", "HTTP_PROXY", "all_proxy"])
async def test_plain_http_to_a_loopback_host_does_not_go_through_a_proxy(
    no_proxy_settings: pytest.MonkeyPatch, variable: str
):
    """Through a proxy the key would reach it unencrypted; plain http only ever goes to a loopback test server."""
    with recording_server() as (api_port, api_seen), recording_server() as (proxy_port, proxy_seen):
        no_proxy_settings.setenv(variable, f"http://127.0.0.1:{proxy_port}")

        response = await post_once(f"http://127.0.0.1:{api_port}/v1/embeddings")

    assert response.status == 200
    assert api_seen == ["POST /v1/embeddings HTTP/1.1"]
    assert proxy_seen == []


@pytest.mark.parametrize("variable", ["https_proxy", "HTTPS_PROXY", "all_proxy"])
async def test_https_goes_through_the_proxy_https_proxy_names(no_proxy_settings: pytest.MonkeyPatch, variable: str):
    """A team server may reach the API only through a proxy. The proxy here refuses the tunnel and records the
    CONNECT it got. The CONNECT goes out on the same trace hook as the POST, and its body does not count as the
    request sent: nothing reached the provider."""
    sent: list[str] = []
    with recording_server() as (proxy_port, proxy_seen):
        no_proxy_settings.setenv(variable, f"http://127.0.0.1:{proxy_port}")

        with pytest.raises(httpx2.ProxyError):
            await post_once("https://api.upstage.invalid/v1/embeddings", sent)

    assert proxy_seen == ["CONNECT api.upstage.invalid:443 HTTP/1.1"]
    assert sent == []


async def test_a_host_that_no_proxy_names_goes_direct(no_proxy_settings: pytest.MonkeyPatch):
    with recording_server() as (proxy_port, proxy_seen):
        no_proxy_settings.setenv("https_proxy", f"http://127.0.0.1:{proxy_port}")
        no_proxy_settings.setenv("no_proxy", "127.0.0.1")

        with pytest.raises(httpx2.ConnectError):  # refused by the closed port, not by the proxy
            await post_once(f"https://127.0.0.1:{closed_port()}/v1/embeddings")

    assert proxy_seen == []


@pytest.mark.parametrize("code", [301, 302, 303, 307, 308])
async def test_a_redirect_is_returned_and_not_followed(no_proxy_settings: pytest.MonkeyPatch, code: int):
    """Following it would resend the Authorization header to another host."""
    sent: list[str] = []
    with serving_redirects(code) as servers:
        response = await post_once(f"http://127.0.0.1:{servers.api_port}/v1/embeddings", sent)

    assert response.status == code
    assert sent == ["sent"]  # the real hook fires once, for the POST's body
    assert servers.seen_elsewhere == []
