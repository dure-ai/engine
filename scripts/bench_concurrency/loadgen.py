"""The load generator: N clients in a closed loop, each sending `tools/call` with a bearer token and sending the next
call as soon as the last one is answered, or, after a 503, once its Retry-After has passed, as a client should. Every
--read-every-th call of a client is the read-only bench_read, the rest are bench_call; each client starts at another
point of that cycle, so the reads are spread over time.

Clients start spread over the first second and stop sending at the end of warm-up plus the measured window. A
call already sent then runs to its answer or the client timeout. Every call's start, end, status and outcome go
to a CSV; the report keeps the calls that started inside the measured window.

    uv run python -m scripts.bench_concurrency.loadgen --url http://127.0.0.1:18470/mcp --token-file token \\
        --clients 20 --read-every 10 --warmup 30 --measure 180 --timeout 150 --out requests.csv \
        --meta loadgen.json --cpu-log loadgen_cpu.csv
"""

import argparse
import asyncio
import csv
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import astuple, dataclass, field
from pathlib import Path
from typing import Literal, cast

import httpx2

from scripts.bench_concurrency.cpu import CpuRecorder
from scripts.bench_concurrency.probes import BENCH_ID_HEADER

REQUEST_COLUMNS = ("request_id", "client", "kind", "start", "end", "http_status", "outcome", "llm")
UNAVAILABLE = 503
DEFAULT_RETRY_AFTER_S = 1.0
CallKind = Literal["call", "read"]
TOOLS: dict[CallKind, str] = {"call": "bench_call", "read": "bench_read"}
START_SPREAD_S = 1.0


@dataclass(frozen=True)
class Result:
    request_id: str
    client: int
    kind: CallKind
    start: float
    end: float
    http_status: int
    outcome: str  # ok, http_<status>, rpc_error, tool_error, bad_body, client_timeout, transport_<error>
    llm: str  # the model outcome the tool reports: ok, a failure reason or no_time; none for a read; empty otherwise


def _json_object(value: object) -> dict[str, object] | None:
    return cast(dict[str, object], value) if isinstance(value, dict) else None


def classify(status: int, body: bytes) -> tuple[str, str]:
    """The outcome and LLM outcome of one answer."""
    if status != 200:  # noqa: PLR2004 - the HTTP status
        return f"http_{status}", ""
    try:
        message = _json_object(json.loads(body))
    except ValueError:
        message = None
    if message is not None and "error" in message:
        return "rpc_error", ""
    result = None if message is None else _json_object(message.get("result"))
    if result is not None and result.get("isError") is True:
        return "tool_error", ""
    content = None if result is None else _json_object(result.get("structuredContent"))
    llm = None if content is None else content.get("llm")
    return ("ok", llm) if isinstance(llm, str) else ("bad_body", "")


def call_kind(client: int, seq: int, read_every: int) -> CallKind:
    """Every read_every-th call is a read, starting at another point of the cycle for each client; 0 sends no reads."""
    return "read" if read_every > 0 and (client + seq) % read_every == 0 else "call"


def call_body(request_id: str, seq: int, kind: CallKind) -> dict[str, object]:
    return {
        "jsonrpc": "2.0",
        "id": seq,
        "method": "tools/call",
        "params": {"name": TOOLS[kind], "arguments": {"request_id": request_id}},
    }


def retry_after_s(status: int, headers: Mapping[str, str]) -> float:
    """How long to wait before the next call: the Retry-After of a 503 (seconds), else nothing."""
    if status != UNAVAILABLE:
        return 0.0
    try:
        return max(0.0, float(headers.get("retry-after", DEFAULT_RETRY_AFTER_S)))
    except ValueError:
        return DEFAULT_RETRY_AFTER_S


@dataclass(frozen=True)
class Target:
    client: httpx2.AsyncClient
    url: str
    read_every: int
    token: str = field(repr=False)


async def one_call(target: Target, number: int, seq: int) -> tuple[Result, float]:
    """The call's result, and how long to wait before the next one."""
    request_id = f"c{number}-{seq}"
    headers = {
        "Authorization": f"Bearer {target.token}",
        "Accept": "application/json, text/event-stream",
        BENCH_ID_HEADER: request_id,
    }
    kind = call_kind(number, seq, target.read_every)
    start = time.time()
    wait_s = 0.0
    try:
        response = await target.client.post(target.url, json=call_body(request_id, seq, kind), headers=headers)
        status = response.status_code
        outcome, llm = classify(status, response.content)
        wait_s = retry_after_s(status, response.headers)
    except httpx2.TimeoutException:
        status, outcome, llm = 0, "client_timeout", ""
    except httpx2.TransportError as e:
        status, outcome, llm = 0, f"transport_{type(e).__name__}", ""
    return Result(request_id, number, kind, start, time.time(), status, outcome, llm), wait_s


async def client_loop(target: Target, number: int, stop_at: float, results: list[Result]) -> None:
    seq = 0
    while time.time() < stop_at:
        result, wait_s = await one_call(target, number, seq)
        results.append(result)
        seq += 1
        await asyncio.sleep(wait_s)


async def run(args: argparse.Namespace) -> tuple[list[Result], dict[str, float]]:
    token = Path(args.token_file).read_text(encoding="utf-8").strip()
    limits = httpx2.Limits(max_connections=args.clients, max_keepalive_connections=args.clients)
    results: list[Result] = []
    started = time.time()
    warm_end = started + args.warmup
    stop_at = warm_end + args.measure
    async with httpx2.AsyncClient(limits=limits, timeout=args.timeout, trust_env=False) as client:
        target = Target(client, args.url, args.read_every, token)

        async def delayed(number: int) -> None:
            await asyncio.sleep(START_SPREAD_S * number / args.clients)
            await client_loop(target, number, stop_at, results)

        _ = await asyncio.gather(*(delayed(n) for n in range(args.clients)))
    return results, {"started": started, "warm_end": warm_end, "measure_end": stop_at, "finished": time.time()}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="loadgen", description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--token-file", required=True)
    parser.add_argument("--clients", type=int, required=True)
    parser.add_argument("--read-every", type=int, default=0, help="every n-th call is bench_read; 0: none")
    parser.add_argument("--warmup", type=float, required=True)
    parser.add_argument("--measure", type=float, required=True)
    parser.add_argument("--timeout", type=float, required=True, help="client timeout per call, in seconds")
    parser.add_argument("--out", required=True)
    parser.add_argument("--meta", required=True)
    parser.add_argument("--cpu-log", type=Path, required=True, help="this process's CPU time, once a second")
    args = parser.parse_args(argv)
    with CpuRecorder(args.cpu_log):
        results, meta = asyncio.run(run(args))
    with Path(args.out).open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(REQUEST_COLUMNS)
        writer.writerows(astuple(r) for r in results)
    Path(args.meta).write_text(json.dumps(meta), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
