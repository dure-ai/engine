"""The bench server: the engine's app as dure-serve builds it, plus two bench-only tools.

The engine's own code, unchanged: create_app (the request cap, the time limit, the bearer check and the MCP route),
DureMCPServer and its entry checks, TokenVerifier on pg_token_lookup, the entry audit, the store's pool, PgStore, and
SolarLlm on PaidCalls with the httpx2 transport, the budget, the 429 retries and pg_ledger_sink. The model's base_url
points at the stub, and the transport is built from the run's model settings, so it holds as many connections as the
key slots, as a deployment's does.

What the bench adds:
- bench_call: 3 reads in one read transaction, then one extract_claims call through SolarLlm (its ledger row
  written by the engine's sink), a stand-in for memory_record;
- bench_read: the same 3 reads and nothing else, a stand-in for a search;
- instrumentation (probes.py): call slots that count and time their waiters, the transport and the retry sleep
  wrapped to time each stub attempt and each 429 wait, the token lookup and the ledger sink wrapped to mark their
  ends, phase events, the 1 s sampler and the loop hooks (loop_hooks.py).

    DURE_DB_URL=postgresql://dure_app:...@127.0.0.1:55520/dure_bench \\
        uv run python -m scripts.bench_concurrency.server --port 18470 --stub-url http://127.0.0.1:18469/v1 \\
        --pool 10 --per-key 8 --cap 128 --time-limit 900 --out-dir /tmp/run
"""

import argparse
import contextlib
import logging
import random
import sys
import time
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, override

import anyio
import uvicorn
from fastapi import FastAPI
from mcp.server.mcpserver import Context
from pydantic import Field

from dure_mem.adapters.mcp.auth import TokenVerifier
from dure_mem.adapters.mcp.call_writes import note_write_committed
from dure_mem.adapters.mcp.entry import READ, TOOL_RULES, DureMCPServer, tool_caller
from dure_mem.adapters.mcp.server import create_app
from dure_mem.config import DbSettings, LlmSettings, PoolSettings, ServerSettings, UpstageEndpoint
from dure_mem.domain.models import CallerPrincipal, ScopeRef
from dure_mem.domain.text_norm import hmac_sha256
from dure_mem.errors import DbConnectError, DbRoleError, LlmUnavailableError, NoTimeForCallError
from dure_mem.infra.postgres.entry_audit import pg_entry_audit
from dure_mem.infra.postgres.llm_budget import PgBudgetStore
from dure_mem.infra.postgres.pool import AsyncPool, close_pool, open_pool
from dure_mem.infra.postgres.role_check import check_app_role
from dure_mem.infra.postgres.token_store import pg_token_lookup
from dure_mem.infra.postgres.uow import PgStore
from dure_mem.infra.postgres.usage_ledger import pg_ledger_sink
from dure_mem.infra.upstage.budget import BudgetGuard
from dure_mem.infra.upstage.llm_client import SolarLlm
from dure_mem.infra.upstage.paid_call import PaidCalls
from dure_mem.infra.upstage.slots import CallSlots
from dure_mem.infra.upstage.transport import HttpResponse, HttpTransport, Sleep
from dure_mem.ports.ledger import LedgerRow, LedgerSink
from dure_mem.ports.tokens import TokenLookup, TokenMatch
from scripts.bench_concurrency.loop_hooks import LoopHooks
from scripts.bench_concurrency.probes import REQUEST_ID, ProbeApp, Probes

BENCH_TOOL = "bench_call"
READ_TOOL = "bench_read"
BENCH_API_KEY = "bench-key"
BENCH_BUDGET_USD = 1e9  # a cap, so the budget reserves and settles, that no run can reach
LIST_LIMIT = 20
# Seeded revision ids run from 1 to about this; a point read outside the caller's scope still runs its query.
SEEDED_ROWS = 10_000

RequestId = Annotated[str, Field(pattern=r"^[A-Za-z0-9-]{1,64}$")]


class CountedCallSlots(CallSlots):
    """CallSlots with the same limits, counting the calls waiting for a slot and holding one, and marking when a call
    gets its slots and gives them back."""

    def __init__(self, *, per_org: int, per_key: int, probes: Probes) -> None:
        super().__init__(per_org=per_org, per_key=per_key)
        self._probes = probes

    @override
    @asynccontextmanager
    async def hold(self, org_id: str) -> AsyncGenerator[None]:
        request_id = REQUEST_ID.get()
        async with AsyncExitStack() as slots:
            waited_from = time.perf_counter()
            with self._probes.slots_waiting.counted():
                await slots.enter_async_context(super().hold(org_id))
            self._probes.events.mark(request_id, "slot_wait", time.perf_counter() - waited_from)
            self._probes.events.mark(request_id, "slot_acquired")
            try:
                with self._probes.slots_holding.counted():
                    yield
            finally:
                self._probes.events.mark(request_id, "slot_released")


class TimedTransport:
    """The engine's transport, timing each attempt from send to answer as the engine sees it."""

    def __init__(self, inner: HttpTransport, probes: Probes) -> None:
        self._inner = inner
        self._probes = probes

    async def __call__(
        self, url: str, headers: Mapping[str, str], body: bytes, timeout: float, *, on_sent: Callable[[], None]
    ) -> HttpResponse:
        sent = time.perf_counter()
        try:
            return await self._inner(url, headers, body, timeout, on_sent=on_sent)
        finally:
            self._probes.events.mark(REQUEST_ID.get(), "stub_attempt", time.perf_counter() - sent)


def timed_sleep(probes: Probes) -> Sleep:
    """anyio.sleep, recording each wait after a 429 as the call's retry wait."""

    async def sleep(seconds: float) -> None:
        probes.events.mark(REQUEST_ID.get(), "retry_wait", seconds)
        await anyio.sleep(seconds)

    return sleep


def marking_lookup(lookup: TokenLookup, probes: Probes) -> TokenLookup:
    """The token lookup, marking when it starts and ends."""

    async def find(token_hash: bytes) -> TokenMatch | None:
        request_id = REQUEST_ID.get()
        probes.events.mark(request_id, "auth_start")
        try:
            return await lookup(token_hash)
        finally:
            probes.events.mark(request_id, "auth_end")

    return find


def marking_ledger(sink: LedgerSink, probes: Probes) -> LedgerSink:
    """The engine's ledger sink, marking when the row is committed."""

    async def write(row: LedgerRow) -> None:
        await sink(row)
        probes.events.mark(REQUEST_ID.get(), "ledger_end")

    return write


@dataclass(frozen=True)
class BenchOptions:
    port: int
    stub_url: str
    pool: int
    per_key: int
    per_org: int
    cap: int
    time_limit_s: float
    out_dir: Path


async def _three_reads(store: PgStore, caller: CallerPrincipal, rng: random.Random) -> int:
    async with store.read_tx(caller) as uow:
        release = await uow.releases.current_id()
        visible = await uow.knowledge.list_visible(release, limit=LIST_LIMIT)
        _ = await uow.knowledge.get(rng.randint(1, SEEDED_ROWS), release)
    return len(visible)


def register_bench_tools(mcp: DureMCPServer, store: PgStore, llm: SolarLlm, probes: Probes) -> None:
    rng = random.Random()

    @mcp.tool(name=BENCH_TOOL)
    async def bench_call(request_id: RequestId, ctx: Context) -> dict[str, object]:
        """3 reads in one read transaction, then one Solar call, whose ledger row the engine writes."""
        caller = tool_caller(ctx)
        probes.events.mark(request_id, "tool_start")
        with probes.tools_running.counted():
            visible = await _three_reads(store, caller, rng)
            probes.events.mark(request_id, "reads_end")
            try:
                _ = await llm.extract_claims(
                    f"bench request {request_id}",
                    previous_text=None,
                    scope=ScopeRef(caller.org_id, "personal", caller.principal_id),
                )
                llm_result = "ok"
            except LlmUnavailableError as e:
                # Not a tool failure: the pipeline would queue the record for judging. The client counts it apart.
                llm_result = e.reason
            except NoTimeForCallError:
                llm_result = "no_time"
        probes.events.mark(request_id, "tool_end")
        return {"request_id": request_id, "llm": llm_result, "visible": visible}

    @mcp.tool(name=READ_TOOL)
    async def bench_read(request_id: RequestId, ctx: Context) -> dict[str, object]:
        """The same 3 reads and nothing else: no model call, so no slot to wait for."""
        caller = tool_caller(ctx)
        probes.events.mark(request_id, "tool_start")
        with probes.tools_running.counted():
            visible = await _three_reads(store, caller, rng)
        probes.events.mark(request_id, "reads_end")
        probes.events.mark(request_id, "tool_end")
        return {"request_id": request_id, "llm": "none", "visible": visible}


def llm_settings(options: BenchOptions) -> LlmSettings:
    """The model client's settings for a run. The connection limit is left to its default, the per-key limit, as a
    deployment leaves it; the transport is built from these settings."""
    return LlmSettings(
        UpstageEndpoint(BENCH_API_KEY, base_url=options.stub_url),
        budget_usd=BENCH_BUDGET_USD,
        max_concurrent_per_org=options.per_org,
        max_concurrent_per_key=options.per_key,
    )


def build_app(pool: AsyncPool, pool_settings: PoolSettings, transport: HttpTransport, options: BenchOptions,
              probes: Probes) -> FastAPI:  # fmt: skip
    """The app as server.build_app makes it, with the bench tools and the instrumented model client."""
    store = PgStore(
        pool, transaction_timeout_s=pool_settings.transaction_timeout_s, write_committed=note_write_committed
    )
    settings = llm_settings(options)
    calls = PaidCalls(
        api_key=settings.endpoint.api_key,
        budget=BudgetGuard(
            settings.budget_usd, api_key=settings.endpoint.api_key, store=PgBudgetStore(pool, pool_settings)
        ),
        slots=CountedCallSlots(per_org=options.per_org, per_key=options.per_key, probes=probes),
        ledger=marking_ledger(pg_ledger_sink(pool, pool_settings), probes),
        transport=TimedTransport(transport, probes),
        sleep=timed_sleep(probes),
    )
    llm = SolarLlm(settings, calls=calls, prompt_hmac=hmac_sha256(BENCH_API_KEY.encode()))
    mcp = DureMCPServer(pg_entry_audit(store, pool_settings), rules={**TOOL_RULES, BENCH_TOOL: READ, READ_TOOL: READ})
    register_bench_tools(mcp, store, llm, probes)
    server_settings = ServerSettings(request_time_limit_s=options.time_limit_s, max_concurrent_requests=options.cap)
    return create_app(TokenVerifier(marking_lookup(pg_token_lookup(pool), probes)), mcp, server_settings)


def bench_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bench-server", description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--stub-url", required=True)
    parser.add_argument("--pool", type=int, required=True, help="pool max_size")
    parser.add_argument("--per-key", type=int, required=True, help="model max_concurrent_per_key")
    parser.add_argument("--per-org", type=int, help="model max_concurrent_per_org; default: the per-key limit")
    parser.add_argument("--cap", type=int, required=True, help="the request cap (max_concurrent_requests)")
    parser.add_argument("--time-limit", type=float, required=True, help="request time limit in seconds")
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser


async def serve(url: str, options: BenchOptions, hooks: LoopHooks) -> None:
    """Opens the pool and the model transport on this loop, serves until stopped, and closes both."""
    pool_settings = PoolSettings(max_size=options.pool)
    pool = await open_pool(url, pool_settings)
    transport = HttpTransport.from_settings(llm_settings(options))
    try:
        probes = Probes(out_dir=options.out_dir, db_url=url, pool=pool, hooks=hooks)
        app = ProbeApp(build_app(pool, pool_settings, transport, options, probes), probes)
        # The same uvicorn options as dure-serve: one process, the app object, no access log or proxy headers.
        config = uvicorn.Config(
            app,
            host="127.0.0.1",
            port=options.port,
            access_log=False,
            proxy_headers=False,
            server_header=False,
            workers=1,
            log_level="warning",
        )
        await uvicorn.Server(config).serve()
    finally:
        await transport.aclose()
        await close_pool(pool)


def main(argv: Sequence[str] | None = None) -> int:
    args = bench_parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    db = DbSettings.from_env()
    pool_settings = PoolSettings(max_size=args.pool)
    try:
        check_app_role(db.app.text, pool_settings)
    except (DbRoleError, DbConnectError) as e:
        print(f"bench-server: {e}", file=sys.stderr)
        return 2
    options = BenchOptions(
        args.port, args.stub_url, args.pool, args.per_key, args.per_org or args.per_key, args.cap, args.time_limit,
        args.out_dir,
    )  # fmt: skip
    hooks = LoopHooks()
    hooks.install()  # before the loop starts, so every hand-off of the run is counted
    # The runner stops the server with SIGINT; uvicorn stops gracefully and then hands the signal on.
    with contextlib.suppress(KeyboardInterrupt):
        anyio.run(serve, db.app.text, options, hooks)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
