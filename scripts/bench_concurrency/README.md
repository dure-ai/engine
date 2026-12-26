# Concurrency bench (issues #69 and #120)

Puts the engine under the target load that issue #69 fixed and checks, on the async stack, that:

- the converted path keeps the numbers the async prototype measured in #69;
- a read-only call does not wait behind the calls that hold the model slots, before the request cap and after it;
- the path stays on the event loop: no worker-thread or executor hand-off in any run, which the verdict judges. Slow
  loop callbacks are reported, not judged: #69 saw a few of 52 to 68 ms per run too, and their cause is not traced
  yet.

The plan, the target load (20 concurrent requests steady, 80 in a burst) and the pass criteria are in
[issue #69](https://github.com/dure-ai/engine/issues/69). The read-only call and the before/after comparison are
from #120. The bench does not change the engine.

## What runs

Four processes on one machine, plus Postgres:

| process | module | what it is |
|---|---|---|
| bench server | `server.py` | the engine app as `dure-serve` builds it, in one uvicorn process, plus two bench tools |
| fake model | `stub_llm.py` | a Solar-shaped chat completions server with a latency drawn per request |
| load generator | `loadgen.py` | N clients in a closed loop, each sending `tools/call` with a bearer token |
| runner | `run.py` | starts the other three for one combination, waits for the work to drain, stops them |

Both tools are registered only in the bench app, with the entry rule `memory:read`:

- `bench_call`, a stand-in for `memory_record`:
  1. 3 reads in one `read_tx`: the release pointer, `list_visible` (20 rows) and one `get` by a random revision id,
     over 10,000 seeded knowledge rows;
  2. one `extract_claims` call through the real `SolarLlm` on `PaidCalls`: the call slots, the budget (on Postgres,
     with a cap no run reaches), the httpx2 transport and the 429 retries, over a real socket to the stub;
  3. the call's ledger row, written by the engine's `pg_ledger_sink`.
- `bench_read`, a stand-in for a search: the same 3 reads and nothing else, so no slot to wait for.

A model failure (`LlmUnavailableError`, or no time left for the call) is returned as the call's `llm` field, not
raised: the pipeline treats it as "queued for judging", not as a tool error.

Every tenth call of each client is `bench_read` (`--read-every 10`). Each client starts at another point of that
cycle, so the reads are spread over time. A client that gets a 503 waits out its `Retry-After` before its next call, as
a client should.

### What is the engine's code and what the bench adds

The engine's own, unchanged: `create_app` (the request cap, the time limit, the bearer check, the MCP route),
`DureMCPServer` and its entry checks, `TokenVerifier` on `pg_token_lookup`, `pg_entry_audit`, `open_pool`, `PgStore`,
and `SolarLlm` on `PaidCalls` with `HttpTransport`, `BudgetGuard` on `PgBudgetStore` and `pg_ledger_sink`. The
transport is built from the run's model settings (`HttpTransport.from_settings`), so it holds as many connections as
the key slots, as a deployment's does. uvicorn runs with `dure-serve`'s options (the app object, one worker, no access
log, no proxy headers).

Instrumentation, in the server process only (`probes.py`, `loop_hooks.py`):

- `CallSlots` replaced by a subclass with the same limits that counts the calls waiting for a slot and holding one,
  and records how long each call waited;
- the transport, the retry sleep, the token lookup and the ledger sink wrapped to record each stub attempt's time
  from send to answer, each wait after a 429, and when the token check and the ledger row end;
- an event log of each call's phases (arrival, token check, tool start, reads done, slot wait, slot acquired and
  released, each stub attempt, ledger row committed, tool end, response status), by request id, in wall-clock time;
- a sampler thread, once a second: OS threads, RSS and CPU time, pool size, available and waiting, slot waiters and
  holders, running tools, open HTTP requests, anyio's thread limiter (borrowed, waiting), the event loop's lag (a
  50 ms sleep's overshoot, measured by a task), the app role's connections in `pg_stat_activity`;
- the loop hooks: every `anyio.to_thread.run_sync` call and every `loop.run_in_executor` submission is counted, and
  every event-loop callback of 50 ms or longer is counted and logged.

The sampler is a plain thread and the lag probe a task, so neither counts as a hand-off.

The stub and the load generator each record their own CPU time once a second too (`cpu.py`), so a run shows that
neither was the limit.

## The combinations

The matrix is in `combos.py`:

| stage | latency | per-key limit | pool | clients | request cap |
|---|---|---|---|---|---|
| stage 1 (12) | short, long | 8 | 10 | 20, 80, 200 | before (10,000), after (128) |
| stage 2 (8) | long | 32, 128 | 10 | 80, 200 | before (10,000), after (128) |
| time-limit run (1) | long | 8 | 10 | 20 | 128 |

- **Before and after the cap.** "Before" is a cap no run reaches; "after" is the engine's default
  (`DURE_MAX_CONCURRENT_REQUESTS=128`). At 200 clients after the cap, more clients than places is the point: those
  runs show what the cap does under overload.
- **Latency:** lognormal by median and p95. Short is 1.5 s / 3 s; long is 12 s / 30 s.
- **Per-org limit:** equal to the per-key limit in every combination. All clients call as one member of one org, so
  with the default per-org limit of 4, the org limit would bind instead of the per-key limit.
- **Pool:** 10 only. In #69, pool 30 gave the same numbers in every case.
- **Request time limit:** 900 s in stages 1 and 2, so queueing for the model slots alone cannot reach it, and a 504
  there is a stack problem.
- **The time-limit run uses 15 s**, not #69's 5 s. A model call is now not started with less than 5 s left before its
  request's limit, so at 5 s every call would be refused unsent and the run would cut nothing.
- **429s:** off unless `--rate-429` is given. Then that share of calls is answered 429 at once, with `Retry-After: 1`
  and `X-Upstage-RateLimit-Retry-After-Requests`.

## Running it

Use a Postgres of its own: the seed drops and recreates the `dure_bench` database and sets the cluster-wide
`dure_app` role's password. Check the port is free first.

Three things limit what a mistaken `--admin-url` can do:

- **The seed refuses a URL that is not local**, before it connects. Every `host` and `hostaddr` entry has to be a
  loopback address (`127.0.0.1`, `::1`), `localhost` or a socket directory, and the URL has to name its host.
- **Each connection is checked again before any statement.** `PGHOSTADDR` or a service file can send a URL that
  names a local host to another server, so the seed also refuses a connection whose own address is not loopback
  and not a socket.
- **The password is made for the run** and written into `<out-dir>/app_url`, which the runner reads. It is not in
  the repository, and seeding again replaces it, so the runs after a new seed need the new `app_url`. `app_url`
  and `token` are written as new files readable by their owner only.

A tunnel or a forwarded port to another server looks local to both checks, so they do not replace pointing the seed
at the bench's own Postgres.

```bash
COMPOSE_PROJECT_NAME=dure-bench DURE_PG_PORT=55530 docker compose up -d --wait --renew-anon-volumes
uv run python -m scripts.bench_concurrency.seed \
    --admin-url postgresql://dure_migrator:dure_migrator@127.0.0.1:55530/dure --out-dir /tmp/bench
caffeinate -dims uv run python -m scripts.bench_concurrency.run matrix --bench-dir /tmp/bench --repeats 3
uv run python -m scripts.bench_concurrency.report --bench-dir /tmp/bench > /tmp/bench/results.md
COMPOSE_PROJECT_NAME=dure-bench DURE_PG_PORT=55530 docker compose down -v
```

`run matrix` runs stage 1, then the time-limit run, then stage 2, each repeat-major (every combination once, then
again). A run with a `run.json` is not run again, so the matrix continues where it stopped.

**When a run is recorded.** The runner writes `run.json` only when the run is complete:

- the load generator, the server and the stub all exited 0;
- the wall clock and the monotonic clock did not drift apart by more than 2 s.

A run that is not complete is set aside beside its place and run again, up to three times. A failed process gives
`r<n>.failed-<k>` and a sleep gives `r<n>.slept-<k>`, each taking the first free `k`. The report reads only `r<n>`
directories that have a `run.json`, so a set-aside attempt never counts.

**Laptops.** Keep the lid open and the power connected. `caffeinate` does not stop the sleep that closing the lid on
battery starts. A sleep stops the monotonic clock, which the time limit uses, but not the wall clock, which the logs
use, so every timing of that run is wrong; that is why the runner compares the two clocks.

**Shorter runs.** `run one --combo NAME` runs a single combination, and `--warmup` and `--measure` shorten the window
for a smoke test.

- **Use another bench dir for smoke runs.** A recorded run is kept only when it was made with the window and the 429
  rate asked for now, so a short run cannot stand in for a measured one.
- **Otherwise the measured run stops.** With a short run recorded in the same bench dir, `run one` and `run matrix`
  stop with a `RuntimeError` naming the run instead of skipping it. Move the run aside to measure it again.

**Timing of a run.** Each run has a 30 s warm-up, then 180 s measured:

- The clients stop sending at the end of the window. A call already sent runs to its answer.
- The report keeps the calls that started inside the window.
- The runner then waits until no tool is running, no slot is held and no pooled connection is in use, and records
  when. A run that is not idle within 180 s is recorded without a drain time.

**Files of one run** (`runs/<combination>/r<repeat>/`):

- from the load generator: `requests.csv`, `loadgen.json` (the window), `loadgen_cpu.csv`;
- from the stub: `stub.csv`, `stub_cpu.csv`, `stub.log`;
- from the server: `events.csv`, `samples.csv`, `loop_lag.csv`, `server.log`;
- from the runner: `run.json` (the combination, the org layout, the read share, the window, the 429 rate, clock
  drift, drain time, exit codes, the machine);
- from the report: `calls.csv`, one row per measured call, joined across the three logs by request id.

The report also writes `runs.csv` in the bench dir, one row per run, named as its directory (`r1`, `r2`, ...), with
every metric before the median.

## The report

`report.py` joins each call's rows from the load generator, the server and the stub by request id. The tables show
the median over the repeats, as #69 reports them.

**Model calls** (`bench_call`). Each admitted call's total latency (client side) is split into three parts:

- **slot wait**: the time it waited in `CallSlots`;
- **stub time**: the time in the stub call, from send to answer as the engine sees it, summed over attempts;
- **stack adds**: the rest, total − slot wait − stub time.

Two more columns go with the split:

- **calls/s** counts only the model calls the model answered. It leaves out reads, 503 refusals, calls refused unsent
  for too little time before the time limit, and model failures.
- **connection wait** is the stub time as the engine sees it, less the stub's own time for the same call. That is the
  engine's wait for a connection to the provider, at p50 and p95. It stays inside the stub time, and so outside the
  "stack adds" criterion, so that "stack adds" keeps #69's definition and its numbers still compare. It is reported so
  a client with too few connections shows: with httpx2's default of 100, per-key 128 at 200 clients waited about 4 s.

**Reads** (`bench_read`). A read has no slot wait and no stub time, so its whole latency is the stack's. The report
gives p50, p95 and p99 of the answered reads, the reads refused with 503, and how fast a 503 came back.

**Before and after the cap.** Each combination is shown next to its twin: read p95, stack adds p95, call total p95,
and the 503s.

**On the event loop.** For each combination the report gives:

- the `to_thread` and executor counts;
- the callbacks of 50 ms or more, and the slowest;
- the loop lag at p50, p95 and max.

The report also gives status counts, resources, where the stack's time went, CPU per process, and what ran on after
a 504.

### Pass criteria

**On the median, and on every repeat.**

- The latency criteria (stack adds, reads) are judged on the median of the repeats.
- The hard limits are judged on every repeat, so one bad repeat fails its combination. They are no failed answer, no
  504, memory, no thread hand-off, and for the time-limit run, work after a 504 and the drain.
- When a repeat fails, the pass table names it and the limit it broke (for example `r3: 40 500s, ...`). Its own
  numbers are in `runs.csv`, since the median tables hide one repeat.

**Stages 1 and 2**, from #69:

- **stack adds:** p95 ≤ 1 s, on the median;
- **errors:** no 500 and no 503 in any repeat, which also covers other failed answers (JSON-RPC or tool errors, broken
  connections, client timeouts);
- **no 504** in any repeat;
- **memory:** peak RSS ≤ 1 GB in every repeat;

and from #120:

- **reads:** p95 ≤ 1 s, on the median.

**Every combination, the time-limit run included:**

- **no thread hand-off:** the loop hooks count no `to_thread` call and no executor submission over the whole run, in
  every repeat. A run without the counters fails, since nothing shows it stayed on the loop.

Slow loop callbacks (50 ms or more) are reported in "On the event loop", not judged.

Slot wait, stub time, the connection wait and a model call's end-to-end latency are reported, not judged. A model
failure is an answer, not an error. Where a combination has more clients than the request cap, its 503s are the cap at
work: they are reported and not judged.

**The time-limit run.** In every repeat:

- **No work runs on after a 504.** Every call answered 504 has its last work event (the token check, the reads, the
  slot release, the tool end, the ledger commit) within 10 s of its 504.
  - A cut call that took a model slot and never gave it back counts as still running, so it fails this.
  - A call cut off with its request out is charged, and its ledger row is written right after the 504, as the
    engine's rule for a paid call. That write counts as work under this criterion, and the report gives the number
    of such rows.
- **The server comes back to idle once the load stops.** A run with no drain time fails, even when the other repeats
  drained.
