"""The engine served on a real socket for end-to-end tests: server.build_app on Postgres, with memory_record and
memory_recall on the real Solar clients, the real budget store and the real ledger sink, under uvicorn in the test's
event loop, and a Solar stub reached by IP address, so no host name is resolved. Judging embeds with the hash embedder,
which makes no call."""

import json
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import cast

import anyio
import pytest
import uvicorn
from httpx2 import AsyncClient, Response
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.types import ASGIApp

from dure_mem.adapters import cli
from dure_mem.adapters.mcp.entry import DureMCPServer
from dure_mem.adapters.mcp.recall_tool import add_recall_tool
from dure_mem.adapters.mcp.record_tool import add_record_tool
from dure_mem.adapters.mcp.server import build_app
from dure_mem.app.ingest_service import IngestService
from dure_mem.app.recall_service import RecallService
from dure_mem.config import MIGRATOR_URL_ENV, EmbedSettings, LlmSettings, ServerSettings, UpstageEndpoint
from dure_mem.domain.text_norm import hmac_sha256
from dure_mem.infra.hash_embedder import HashEmbedder, hash_vector
from dure_mem.infra.postgres.llm_budget import PgBudgetStore
from dure_mem.infra.postgres.uow import PgStore
from dure_mem.infra.postgres.usage_ledger import pg_ledger_sink
from dure_mem.infra.upstage.embedder import SolarEmbedder
from dure_mem.infra.upstage.llm_client import SolarLlm
from dure_mem.infra.upstage.paid_call import PaidCalls
from dure_mem.infra.upstage.transport import HttpTransport
from dure_mem.ports.audit import AuditPort
from tests.db import DbUnderTest
from tests.mcp_http_client import HEADERS, rpc
from tests.record_world import KEY, TEXT, Proposing
from tests.store_db import TEST_SETTINGS, open_store

API_KEY = "test-key"
STARTUP_S = 10.0


@asynccontextmanager
async def served(app: ASGIApp) -> AsyncGenerator[int]:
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


@dataclass
class SolarStub:
    """A Solar-shaped chat completions endpoint that extracts one claim quoting TEXT whole, and an embeddings endpoint
    that answers hash_vector of each input. sent keeps each chat request's body. With hold, a chat call waits on it once
    it has arrived and set entered, so a test knows a request holds its place. Mutable on purpose: the endpoints record
    into it while the test runs."""

    hold: anyio.Event | None = None
    entered: anyio.Event = field(default_factory=anyio.Event)
    sent: list[bytes] = field(default_factory=list[bytes])

    def app(self) -> Starlette:
        return Starlette(
            routes=[
                Route("/v1/chat/completions", self._completions, methods=["POST"]),
                Route("/v1/embeddings", self._embeddings, methods=["POST"]),
            ]
        )

    async def _embeddings(self, request: Request) -> JSONResponse:
        body: dict[str, object] = json.loads(await request.body())
        sent = body["input"]
        assert isinstance(sent, list)
        texts = [str(text) for text in cast("list[object]", sent)]
        return JSONResponse(
            {
                "model": str(body["model"]),
                "data": [{"index": i, "embedding": list(hash_vector(text))} for i, text in enumerate(texts)],
                "usage": {"prompt_tokens": sum(len(text) for text in texts)},
            }
        )

    async def _completions(self, request: Request) -> JSONResponse:
        self.sent.append(await request.body())
        self.entered.set()
        if self.hold is not None:
            await self.hold.wait()
        claim: dict[str, object] = {"claim_text": "No deploys on Thursday", "quote_text": TEXT, "conditions": []}
        extraction: dict[str, object] = {"claims": [claim], "unclaimed_sentences": []}
        return JSONResponse(
            {
                "model": "solar-mini-4-5-261203",
                "choices": [{"message": {"content": json.dumps(extraction)}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            }
        )


def _last_line(capsys: pytest.CaptureFixture[str]) -> str:
    return capsys.readouterr().out.strip().splitlines()[-1]


def issued_tokens(
    db: DbUnderTest, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> tuple[str, str]:
    """The seeded admin's token, which may write to its team, and a token of the same admin that may only read."""
    monkeypatch.setenv(MIGRATOR_URL_ENV, db.migrator_url)
    assert cli.main(["seed-org", "--org", "acme", "--admin", "ada", "--team", "core"]) == 0
    writer = _last_line(capsys)
    read_only = ["token", "issue", "--org", "acme", "--principal", "ada", "--kind", "agent", "--scope", "memory:read"]
    assert cli.main(read_only) == 0
    reader = _last_line(capsys)
    monkeypatch.delenv(MIGRATOR_URL_ENV)
    return writer, reader


@asynccontextmanager
async def served_engine(db: DbUnderTest, settings: ServerSettings, stub: SolarStub) -> AsyncGenerator[AsyncClient]:
    """server.build_app on db, with memory_record and memory_recall on the Solar clients pointed at stub, served on a
    real socket; yields a client for it by IP."""
    async with served(stub.app()) as stub_port, open_store(db.app_url) as (_, pool):
        endpoint = UpstageEndpoint(API_KEY, base_url=f"http://127.0.0.1:{stub_port}/v1")
        llm_settings = LlmSettings(endpoint, budget_usd=None)
        transport = HttpTransport.from_settings(llm_settings)
        try:
            ledger = pg_ledger_sink(pool, TEST_SETTINGS)
            budget_store = PgBudgetStore(pool, TEST_SETTINGS)
            calls = PaidCalls.from_settings(
                llm_settings, budget_store=budget_store, ledger=ledger, transport=transport
            )
            llm = SolarLlm(llm_settings, calls=calls, prompt_hmac=hmac_sha256(b"prompt-key"))
            embedder = SolarEmbedder(EmbedSettings(endpoint), calls=calls, prompt_hmac=hmac_sha256(b"prompt-key"))

            def register_tools(mcp: DureMCPServer, store: PgStore, audit: AuditPort) -> None:
                add_record_tool(mcp, IngestService(store, llm, HashEmbedder(), audit, KEY), Proposing())
                add_recall_tool(mcp, RecallService(store, embedder))

            app = build_app(pool, TEST_SETTINGS, settings, register_tools)
            async with served(app) as port, AsyncClient(base_url=f"http://127.0.0.1:{port}") as client:
                yield client
        finally:
            await transport.aclose()


async def record(client: AsyncClient, token: str) -> Response:
    """memory_record of TEXT into the caller's team."""
    body = rpc("tools/call", {"name": "memory_record", "arguments": {"text": TEXT, "scope": "team"}}, 3)
    return await client.post("/mcp", json=body, headers=dict(HEADERS, Authorization=f"Bearer {token}"))


async def recall(client: AsyncClient, token: str, query: str) -> Response:
    body = rpc("tools/call", {"name": "memory_recall", "arguments": {"query": query}}, 4)
    return await client.post("/mcp", json=body, headers=dict(HEADERS, Authorization=f"Bearer {token}"))
