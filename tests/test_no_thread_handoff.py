"""The served engine hands nothing to a worker thread or an executor: on the event loop, one blocking step would stall
every request, not only its own.

The end-to-end tests run the app as dure-serve builds it (the token lookup, the entry audit and the store on one
Postgres pool), with memory_record wired to the real SolarLlm on the httpx2 transport and the real ledger sink,
served by uvicorn on a real socket. The model is a local stub reached by IP address, so no host name is resolved: the
one hand-off left in the path, getaddrinfo for the provider's host name, is the HTTP library's and does not occur.
"""

import asyncio
import json
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import anyio
import anyio.to_thread
import psycopg
import pytest
import uvicorn
from fastapi import FastAPI
from httpx2 import AsyncClient, Response
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from dure_mem.adapters import cli
from dure_mem.adapters.mcp.auth import TokenVerifier
from dure_mem.adapters.mcp.entry import DureMCPServer
from dure_mem.adapters.mcp.record_tool import add_record_tool
from dure_mem.adapters.mcp.server import create_app
from dure_mem.app.ingest_service import IngestService
from dure_mem.config import MIGRATOR_URL_ENV, LlmSettings, ServerSettings
from dure_mem.domain.text_norm import hmac_sha256
from dure_mem.infra.postgres.entry_audit import pg_entry_audit
from dure_mem.infra.postgres.token_store import pg_token_lookup
from dure_mem.infra.postgres.usage_ledger import pg_ledger_sink
from dure_mem.infra.upstage.llm_client import SolarLlm
from dure_mem.infra.upstage.paid_call import PaidCalls
from dure_mem.infra.upstage.transport import HttpTransport
from tests.auth_world import MemoryAudit, World
from tests.db import DbUnderTest
from tests.handoffs import Handoffs, counting_handoffs
from tests.mcp_http_client import HEADERS, rpc, serving
from tests.store_db import TEST_SETTINGS, open_store
from tests.test_record_tool import KEY, TEXT, Judged

pytestmark = pytest.mark.anyio

API_KEY = "test-key"
STARTUP_S = 10.0


async def test_the_counters_count_a_worker_thread_and_an_executor_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """So a zero below means nothing was handed off, not that the counters missed it."""
    with counting_handoffs(monkeypatch) as handoffs:
        await anyio.to_thread.run_sync(lambda: None)
        await run_in_threadpool(lambda: None)
        await asyncio.get_running_loop().run_in_executor(None, lambda: None)
    assert (handoffs.worker_threads, handoffs.executor) == (2, 1)


async def test_healthz_and_the_event_stream_refusal_run_on_the_loop(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FastAPI runs a sync route in its thread pool."""
    async with serving(create_app(world.verifier, DureMCPServer(MemoryAudit()))) as client:
        with counting_handoffs(monkeypatch) as handoffs:
            health = await client.get("/healthz")
            stream = await client.get("/mcp", headers={"Authorization": f"Bearer {world.issue()}"})
    assert (health.status_code, stream.status_code, handoffs) == (200, 405, Handoffs())


@asynccontextmanager
async def served(app: Starlette) -> AsyncGenerator[int]:
    """app under uvicorn on 127.0.0.1, in this test's event loop; yields the port."""
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning", access_log=False))
    async with anyio.create_task_group() as tg:
        tg.start_soon(server.serve)
        with anyio.fail_after(STARTUP_S):
            while not server.started:
                await anyio.sleep(0.01)
        try:
            yield server.servers[0].sockets[0].getsockname()[1]
        finally:
            server.should_exit = True


def solar_stub(sent: list[bytes]) -> Starlette:
    """A Solar-shaped chat completions endpoint that extracts one claim quoting TEXT whole."""

    async def completions(request: Request) -> JSONResponse:
        sent.append(await request.body())
        claim: dict[str, object] = {"claim_text": "No deploys on Thursday", "quote_text": TEXT, "conditions": []}
        extraction: dict[str, object] = {"claims": [claim], "unclaimed_sentences": []}
        return JSONResponse(
            {
                "model": "solar-mini-4-5-261203",
                "choices": [{"message": {"content": json.dumps(extraction)}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            }
        )

    return Starlette(routes=[Route("/v1/chat/completions", completions, methods=["POST"])])


def issued_tokens(db: DbUnderTest, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> tuple[str, str]:
    """The seeded admin's token, which may write to its team, and a token of the same admin that may only read."""
    monkeypatch.setenv(MIGRATOR_URL_ENV, db.migrator_url)
    assert cli.main(["seed-org", "--org", "acme", "--admin", "ada", "--team", "core"]) == 0
    writer = capsys.readouterr().out.strip().splitlines()[-1]
    read_only = ["token", "issue", "--org", "acme", "--principal", "ada", "--kind", "agent", "--scope", "memory:read"]
    assert cli.main(read_only) == 0
    reader = capsys.readouterr().out.strip().splitlines()[-1]
    monkeypatch.delenv(MIGRATOR_URL_ENV)
    return writer, reader


class Engine:
    def __init__(self, base_url: str, stub_requests: list[bytes]) -> None:
        self.client: AsyncClient = AsyncClient(base_url=base_url)
        self.stub_requests: list[bytes] = stub_requests

    async def record(self, token: str) -> Response:
        body = rpc("tools/call", {"name": "memory_record", "arguments": {"text": TEXT, "scope": "team"}}, 3)
        return await self.client.post("/mcp", json=body, headers=dict(HEADERS, Authorization=f"Bearer {token}"))


@asynccontextmanager
async def engine(db: DbUnderTest, settings: ServerSettings) -> AsyncGenerator[Engine]:
    """The engine as dure-serve builds it, plus memory_record on the real Solar client, behind uvicorn on a real
    socket, with the model stub reached by IP."""
    stub_requests: list[bytes] = []
    transport = HttpTransport()
    try:
        async with served(solar_stub(stub_requests)) as stub_port, open_store(db.app_url) as (store, pool):
            llm_settings = LlmSettings(API_KEY, budget_usd=None, base_url=f"http://127.0.0.1:{stub_port}/v1")
            calls = PaidCalls.from_settings(llm_settings, ledger=pg_ledger_sink(pool, TEST_SETTINGS), transport=transport)
            llm = SolarLlm(llm_settings, calls=calls, prompt_hmac=hmac_sha256(b"prompt-key"))
            audit = pg_entry_audit(store, TEST_SETTINGS)
            mcp = DureMCPServer(audit)
            add_record_tool(mcp, IngestService(store, llm, audit, KEY), Judged())
            app: FastAPI = create_app(TokenVerifier(pg_token_lookup(pool)), mcp, settings)
            async with served(app) as port:
                started = Engine(f"http://127.0.0.1:{port}", stub_requests)
                try:
                    yield started
                finally:
                    await started.client.aclose()
    finally:
        await transport.aclose()


def ledger_rows(db: DbUnderTest) -> int:
    with psycopg.connect(db.migrator_url) as conn:
        row = conn.execute("SELECT count(*) FROM llm_usage_ledger").fetchone()
    assert row is not None
    return int(row[0])


def audit_rows(db: DbUnderTest) -> list[tuple[str, str]]:
    with psycopg.connect(db.migrator_url) as conn:
        return [(str(r[0]), str(r[1])) for r in conn.execute("SELECT tool, result FROM decision_audit_log").fetchall()]


async def test_a_paid_tool_call_end_to_end_hands_nothing_to_a_thread(
    fresh_db: DbUnderTest, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The token lookup, the record's claim, the model call over a socket, its ledger row and the record's gate
    writes, all on the event loop."""
    writer, _ = issued_tokens(fresh_db, monkeypatch, capsys)
    async with engine(fresh_db, ServerSettings()) as served_engine:
        with counting_handoffs(monkeypatch) as handoffs:
            response = await served_engine.record(writer)
        sent = len(served_engine.stub_requests)
    result = response.json()["result"]
    assert (response.status_code, result["isError"], result["structuredContent"]["outcome"]) == (
        200,
        False,
        "needs_decision",
    )
    assert (sent, ledger_rows(fresh_db)) == (1, 1)
    assert handoffs == Handoffs()


async def test_a_refused_tool_call_end_to_end_hands_nothing_to_a_thread(
    fresh_db: DbUnderTest, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The entry refuses a read-only token and writes its audit row, shielded, on the event loop."""
    _, reader = issued_tokens(fresh_db, monkeypatch, capsys)
    async with engine(fresh_db, ServerSettings()) as served_engine:
        with counting_handoffs(monkeypatch) as handoffs:
            response = await served_engine.record(reader)
        sent = len(served_engine.stub_requests)
    result = response.json()["result"]
    assert (response.status_code, result["isError"], result["structuredContent"]["error_code"]) == (
        200,
        True,
        "INSUFFICIENT_SCOPE",
    )
    assert (sent, audit_rows(fresh_db)) == (0, [("memory_record", "rejected_scope")])
    assert handoffs == Handoffs()


async def test_a_call_over_the_request_cap_end_to_end_hands_nothing_to_a_thread(
    fresh_db: DbUnderTest, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    writer, _ = issued_tokens(fresh_db, monkeypatch, capsys)
    async with engine(fresh_db, ServerSettings(max_concurrent_requests=1)) as served_engine:
        release = anyio.Event()
        held: list[int] = []

        async def hold_the_place() -> None:
            # A request whose body has not all arrived holds its place until it has.
            async def body() -> AsyncGenerator[bytes]:
                yield b'{"jsonrpc": "2.0", "id": 1, '
                await release.wait()
                yield b'"method": "ping"}'

            headers = dict(HEADERS, Authorization=f"Bearer {writer}")
            held.append((await served_engine.client.post("/mcp", content=body(), headers=headers)).status_code)

        over: list[int] = []
        with counting_handoffs(monkeypatch) as handoffs:
            async with anyio.create_task_group() as tg:
                tg.start_soon(hold_the_place)
                await anyio.sleep(0.5)  # the held request is admitted and waits for the rest of its body
                over.append((await served_engine.record(writer)).status_code)
                release.set()
    assert (over, held, handoffs) == ([503], [200], Handoffs())
