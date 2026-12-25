"""The served engine hands nothing to a worker thread or an executor: on the event loop, one blocking step would stall
every request, not only its own.

The end-to-end tests run server.build_app on Postgres with memory_record and memory_recall on the real Solar clients,
the real budget store and the real ledger sink, under uvicorn on a real socket (tests/served_engine.py). The model is a
local stub reached by IP address, so no host name is resolved: the one hand-off left in the path, getaddrinfo for the
provider's host name, is the HTTP library's and does not occur. The stub and the client run on the same loop, so a hand-off of theirs would count too.
"""

import asyncio

import anyio
import anyio.to_thread
import psycopg
import pytest
from starlette.concurrency import run_in_threadpool

from dure_mem.adapters.mcp.entry import DureMCPServer
from dure_mem.adapters.mcp.server import create_app
from dure_mem.config import ServerSettings
from dure_mem.domain.models import ScopeRef
from dure_mem.infra.upstage.embedder import EMBED_PASSAGE_MODEL
from tests.auth_world import MemoryAudit, World
from tests.db import DbUnderTest
from tests.handoffs import Handoffs, counting_handoffs
from tests.mcp_http_client import serving
from tests.recall_db import confirm, open_seed, publish
from tests.served_engine import SolarStub, issued_tokens, recall, record, served_engine

pytestmark = pytest.mark.anyio

WAIT_S = 10.0


async def test_the_counters_count_worker_threads_and_executor_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    """So a zero below means nothing was handed off, not that the counters missed it."""
    with counting_handoffs(monkeypatch) as handoffs:
        await anyio.to_thread.run_sync(lambda: None)
        await run_in_threadpool(lambda: None)
        await asyncio.get_running_loop().run_in_executor(None, lambda: None)
        await asyncio.to_thread(lambda: None)
    assert (handoffs.worker_threads, handoffs.executor) == (2, 2)


async def test_healthz_and_the_event_stream_refusal_run_on_the_loop(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FastAPI runs a sync route in its thread pool."""
    async with serving(create_app(world.verifier, DureMCPServer(MemoryAudit()))) as client:
        with counting_handoffs(monkeypatch) as handoffs:
            health = await client.get("/healthz")
            stream = await client.get("/mcp", headers={"Authorization": f"Bearer {world.issue()}"})
    assert (health.status_code, stream.status_code, handoffs) == (200, 405, Handoffs())


def ledger_rows(db: DbUnderTest) -> int:
    with psycopg.connect(db.migrator_url) as conn:
        row = conn.execute("SELECT count(*) FROM llm_usage_ledger").fetchone()
    assert row is not None
    return int(row[0])


def budget_counts(db: DbUnderTest) -> tuple[int, int]:
    """How many keys and days have a cost counted against the cap, and how many calls still hold an estimate."""
    with psycopg.connect(db.migrator_url) as conn:
        row = conn.execute(
            "SELECT (SELECT count(*) FROM llm_budget_spent WHERE spent_usd > 0), (SELECT count(*) FROM llm_budget_holds)"
        ).fetchone()
    assert row is not None
    return int(row[0]), int(row[1])


def audit_rows(db: DbUnderTest) -> list[tuple[str, str]]:
    with psycopg.connect(db.migrator_url) as conn:
        return [(str(r[0]), str(r[1])) for r in conn.execute("SELECT tool, result FROM decision_audit_log").fetchall()]


async def test_a_paid_tool_call_end_to_end_hands_nothing_to_a_thread(
    fresh_db: DbUnderTest, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The token lookup, the record's claim, the budget's hold, the model call over a socket, the budget's settle, its
    ledger row and the record's gate writes, all on the event loop."""
    writer, _ = issued_tokens(fresh_db, monkeypatch, capsys)
    stub = SolarStub()
    async with served_engine(fresh_db, ServerSettings(), stub) as client:
        with counting_handoffs(monkeypatch) as handoffs:
            response = await record(client, writer)
    result = response.json()["result"]
    assert (response.status_code, result["isError"], result["structuredContent"]["outcome"]) == (
        200,
        False,
        "needs_decision",
    )
    assert (len(stub.sent), ledger_rows(fresh_db)) == (1, 1)
    assert budget_counts(fresh_db) == (1, 0)
    assert handoffs == Handoffs()


async def test_a_refused_tool_call_end_to_end_hands_nothing_to_a_thread(
    fresh_db: DbUnderTest, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The entry refuses a read-only token and writes its audit row, shielded, on the event loop."""
    _, reader = issued_tokens(fresh_db, monkeypatch, capsys)
    stub = SolarStub()
    async with served_engine(fresh_db, ServerSettings(), stub) as client:
        with counting_handoffs(monkeypatch) as handoffs:
            response = await record(client, reader)
    result = response.json()["result"]
    assert (response.status_code, result["isError"], result["structuredContent"]["error_code"]) == (
        200,
        True,
        "INSUFFICIENT_SCOPE",
    )
    assert (stub.sent, audit_rows(fresh_db)) == ([], [("memory_record", "rejected_scope")])
    assert handoffs == Handoffs()


async def test_a_call_over_the_request_cap_end_to_end_hands_nothing_to_a_thread_and_goes_nowhere(
    fresh_db: DbUnderTest, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """With one place, a second call while the first is inside the model call is refused before it reaches the store
    or the model."""
    writer, _ = issued_tokens(fresh_db, monkeypatch, capsys)
    hold = anyio.Event()
    stub = SolarStub(hold=hold)
    statuses: dict[str, int] = {}
    async with served_engine(fresh_db, ServerSettings(max_concurrent_requests=1), stub) as client:

        async def first() -> None:
            statuses["first"] = (await record(client, writer)).status_code

        with counting_handoffs(monkeypatch) as handoffs:
            async with anyio.create_task_group() as tg:
                tg.start_soon(first)
                with anyio.fail_after(WAIT_S):
                    await stub.entered.wait()  # the first call holds the place, inside its model call
                statuses["second"] = (await record(client, writer)).status_code
                hold.set()
    assert statuses == {"second": 503, "first": 200}
    assert (len(stub.sent), ledger_rows(fresh_db), handoffs) == (1, 1, Handoffs())


async def test_a_recall_end_to_end_hands_nothing_to_a_thread(
    fresh_db: DbUnderTest, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The token lookup, the budget's hold and settle around the query embedding over a socket, its ledger row and the
    read at one release, all on the event loop."""
    _, reader = issued_tokens(fresh_db, monkeypatch, capsys)
    team = ScopeRef("acme", "team", "core")
    async with open_seed(fresh_db) as seed:
        release = confirm(seed.conn, team)
        revision = await seed.add_passage(team, "No deploys on Thursday", release=release, model=EMBED_PASSAGE_MODEL)
        publish(seed.conn, "acme", release)
    stub = SolarStub()
    async with served_engine(fresh_db, ServerSettings(), stub) as client:
        with counting_handoffs(monkeypatch) as handoffs:
            response = await recall(client, reader, "deploys on Thursday")
    result = response.json()["result"]
    assert (response.status_code, result["isError"]) == (200, False)
    assert [item["revision_id"] for item in result["structuredContent"]["items"]] == [revision]
    assert ledger_rows(fresh_db) == 1
    assert budget_counts(fresh_db) == (1, 0)
    assert handoffs == Handoffs()
