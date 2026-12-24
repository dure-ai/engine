"""The concurrency bench's own logic: the latency profiles, the statistics, the matrix, the read mix, the per-call
split, the pass criteria, the instrumented slots, transport, lookup and ledger, and the bench server's app on
Postgres. No load is generated here."""

import csv
import json
import math
import random
import subprocess
import sys
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import anyio
import pytest
from httpx2 import AsyncClient

from dure_mem.config import LlmSettings, UpstageEndpoint
from dure_mem.domain.models import ScopeRef
from dure_mem.infra.postgres.pool import AsyncPool
from dure_mem.infra.upstage.llm_client import SolarLlm
from dure_mem.infra.upstage.transport import HttpResponse, HttpTransport
from dure_mem.ports.ledger import LedgerRow
from dure_mem.ports.tokens import TokenMatch
from scripts.bench_concurrency import run as runner
from scripts.bench_concurrency.combos import (
    CAP_DEFAULT,
    CAP_OFF,
    MATRIX,
    STAGE1,
    STAGE2,
    TIME_LIMIT,
    TIME_LIMIT_RUN_S,
    Combination,
    by_name,
)
from scripts.bench_concurrency.cpu import CpuRecorder, core_percent
from scripts.bench_concurrency.latency import PROFILES, Z_95, LatencyName, LatencyProfile
from scripts.bench_concurrency.loadgen import call_body, call_kind, classify, retry_after_s
from scripts.bench_concurrency.loop_hooks import LoopHooks
from scripts.bench_concurrency.probes import BENCH_ID_HEADER, REQUEST_ID, ProbeApp, Probes
from scripts.bench_concurrency.report import (
    NO_EVENTS,
    RunData,
    RunMetrics,
    Verdict,
    broken_limits,
    call_events,
    call_row,
    cap_pairs,
    judge,
    render,
    repeats_that_broke_a_limit,
    run_metrics,
    stage_passes,
    work_after_504,
)
from scripts.bench_concurrency.run import Outcome, RunSpec, Window, plan, run_one
from scripts.bench_concurrency.server import (
    BenchOptions,
    CountedCallSlots,
    TimedTransport,
    build_app,
    llm_settings,
    marking_ledger,
    marking_lookup,
)
from scripts.bench_concurrency.stats import median, percentile
from scripts.bench_concurrency.stub_llm import StubLlm, completion, request_id_of
from scripts.bench_concurrency.stub_llm import build_app as build_stub
from tests.db import DbUnderTest
from tests.handoffs import Handoffs, counting_handoffs
from tests.served_engine import issued_tokens, served
from tests.solar_doubles import API_KEY, PROMPT_HMAC, Script, rig
from tests.store_db import TEST_SETTINGS, open_store

NOW = datetime(2026, 12, 22, 3, 0, tzinfo=UTC)

# ---- latency


@pytest.mark.parametrize("name", ["short", "long"])
def test_profile_parameters_give_the_planned_median_and_p95(name: LatencyName) -> None:
    profile = PROFILES[name]
    assert math.exp(profile.mu) == pytest.approx(profile.median_s)
    assert math.exp(profile.mu + Z_95 * profile.sigma) == pytest.approx(profile.p95_s)


def test_profiles_are_the_ones_the_plan_fixes() -> None:
    assert PROFILES["short"] == LatencyProfile(1.5, 3.0)
    assert PROFILES["long"] == LatencyProfile(12.0, 30.0)


def test_draws_follow_the_profile() -> None:
    rng = random.Random(1)
    draws = [PROFILES["long"].draw(rng) for _ in range(20_000)]
    assert percentile(draws, 50) == pytest.approx(12.0, rel=0.03)
    assert percentile(draws, 95) == pytest.approx(30.0, rel=0.05)


@pytest.mark.parametrize(("median_s", "p95_s"), [(3.0, 3.0), (3.0, 1.0), (0.0, 1.0)])
def test_profile_needs_a_positive_median_below_p95(median_s: float, p95_s: float) -> None:
    with pytest.raises(ValueError, match="median < p95"):
        _ = LatencyProfile(median_s, p95_s)


# ---- statistics


def test_percentile_interpolates_between_ranks() -> None:
    assert percentile([4.0, 1.0, 3.0, 2.0], 50) == 2.5
    assert percentile([1.0, 2.0, 3.0, 4.0], 0) == 1.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 100) == 4.0
    assert percentile([1.0, 2.0, 3.0, 4.0, 5.0], 95) == pytest.approx(4.8)


def test_percentile_of_nothing_is_nan() -> None:
    assert math.isnan(percentile([], 95))


@pytest.mark.parametrize("q", [-1.0, 100.5])
def test_percentile_refuses_q_outside_0_to_100(q: float) -> None:
    with pytest.raises(ValueError, match="between 0 and 100"):
        _ = percentile([1.0], q)


def test_median_skips_nan() -> None:
    assert median([3.0, math.nan, 1.0]) == 2.0
    assert math.isnan(median([math.nan]))


# ---- the matrix


def test_matrix_has_the_planned_combinations() -> None:
    """Stage 1 and the pool-10 half of stage 2 from #69, each before and after the cap: 20, plus the time-limit run."""
    assert {(c.latency, c.per_key, c.pool, c.clients, c.cap) for c in STAGE1} == {
        (latency, 8, 10, clients, cap)
        for latency in ("short", "long")
        for clients in (20, 80, 200)
        for cap in (10_000, 128)
    }
    assert {(c.latency, c.per_key, c.pool, c.clients, c.cap) for c in STAGE2} == {
        ("long", per_key, 10, clients, cap) for per_key in (32, 128) for clients in (80, 200) for cap in (10_000, 128)
    }
    assert len(STAGE1) + len(STAGE2) == 20
    assert [(c.latency, c.per_key, c.pool, c.clients, c.cap, c.time_limit_s) for c in TIME_LIMIT] == [
        ("long", 8, 10, 20, 128, 15.0)
    ]


def test_the_caps_are_one_no_run_reaches_and_the_engines_default() -> None:
    assert (CAP_OFF, CAP_DEFAULT) == (10_000, 128)
    assert max(c.clients for combos in MATRIX.values() for c in combos) < CAP_OFF


def test_only_the_200_client_combinations_after_the_cap_are_over_it() -> None:
    over = {c.name for combos in MATRIX.values() for c in combos if c.over_cap}
    assert over == {c.name for c in (*STAGE1, *STAGE2) if c.clients == 200 and c.cap == 128}


def test_combination_names_are_unique_and_found_again() -> None:
    names = [c.name for combos in MATRIX.values() for c in combos]
    assert len(names) == len(set(names))
    assert all(by_name(name).name == name for name in names)
    assert by_name("stage1-short-k8-p10-c20-cap128") == STAGE1[1]


def test_by_name_refuses_an_unknown_name() -> None:
    with pytest.raises(KeyError):
        _ = by_name("stage9")


def test_stages_get_a_time_limit_queueing_cannot_reach_and_the_org_limit_equals_the_key_limit() -> None:
    for c in (*STAGE1, *STAGE2):
        assert (c.time_limit_s, c.per_org, c.is_time_limit_run) == (900.0, c.per_key, False)


def test_the_time_limit_run_leaves_a_chat_call_room_to_be_sent() -> None:
    """At or under the 5 s a chat call needs, every call would be refused unsent and the run would cut nothing."""
    assert TIME_LIMIT_RUN_S == 15.0
    assert TIME_LIMIT[0].is_time_limit_run


def test_plan_finishes_each_stage_before_the_next_and_caps_stage2_repeats() -> None:
    runs = plan(["stage1", "timelimit", "stage2"], repeats=3, stage2_repeats=2)
    stages = [c.stage for c, _ in runs]
    assert stages == ["stage1"] * 36 + ["timelimit"] * 3 + ["stage2"] * 16
    assert [r for c, r in runs if c.stage == "stage1"][:13] == [1] * 12 + [2]


def test_cap_pairs_match_each_combination_before_the_cap_with_its_twin_after_it() -> None:
    pairs = cap_pairs([*STAGE1, *TIME_LIMIT])
    assert len(pairs) == 6
    assert all(before.cap == CAP_OFF and after == replace(before, cap=CAP_DEFAULT) for before, after in pairs)
    assert cap_pairs([STAGE1[0]]) == []


# ---- the read mix


@pytest.mark.parametrize("client", [0, 3, 7])
def test_every_tenth_call_of_a_client_is_a_read(client: int) -> None:
    kinds = [call_kind(client, seq, 10) for seq in range(100)]
    assert kinds.count("read") == 10
    assert all(kinds[i] == "read" for i in range(100) if (client + i) % 10 == 0)


def test_clients_start_at_another_point_of_the_cycle() -> None:
    assert [call_kind(client, 0, 10) for client in range(3)] == ["read", "call", "call"]
    assert call_kind(1, 9, 10) == "read"


def test_read_every_zero_sends_no_reads() -> None:
    assert {call_kind(c, s, 0) for c in range(3) for s in range(30)} == {"call"}


def test_each_kind_calls_its_tool() -> None:
    assert call_body("c1-0", 0, "read")["params"] == {"name": "bench_read", "arguments": {"request_id": "c1-0"}}
    assert call_body("c1-1", 1, "call")["params"] == {"name": "bench_call", "arguments": {"request_id": "c1-1"}}


@pytest.mark.parametrize(
    ("status", "headers", "wait_s"),
    [
        (503, {"retry-after": "1"}, 1.0),
        (503, {"retry-after": "2.5"}, 2.5),
        (503, {}, 1.0),
        (503, {"retry-after": "soon"}, 1.0),
        (503, {"retry-after": "-3"}, 0.0),
        (200, {"retry-after": "9"}, 0.0),
        (504, {}, 0.0),
    ],
    ids=["one", "fraction", "missing", "unreadable", "negative", "not-503", "504"],
)
def test_a_client_waits_out_the_retry_after_of_a_503_only(status: int, headers: dict[str, str], wait_s: float) -> None:
    assert retry_after_s(status, headers) == wait_s


# ---- CPU


def test_core_percent_is_cpu_seconds_over_wall_seconds_per_interval() -> None:
    samples = [(0.0, 1.0, 0.5), (1.0, 1.5, 0.75), (3.0, 3.0, 1.25)]
    assert core_percent(samples) == [75.0, 100.0]


def test_core_percent_skips_an_interval_without_time() -> None:
    assert core_percent([(1.0, 0.0, 0.0), (1.0, 1.0, 0.0)]) == []
    assert core_percent([(1.0, 0.0, 0.0)]) == []


def test_cpu_recorder_writes_cumulative_times_until_the_block_ends(tmp_path: Path) -> None:
    path = tmp_path / "cpu.csv"
    with CpuRecorder(path):
        sum(i * i for i in range(200_000))
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert list(rows[0]) == ["t", "user_s", "system_s"]
    assert len(rows) >= 1
    assert float(rows[-1]["user_s"]) >= float(rows[0]["user_s"]) >= 0


# ---- the stub as the engine sees it


@pytest.mark.anyio
async def test_stub_answer_reads_as_an_empty_extraction_and_carries_the_request_id() -> None:
    script = Script(lambda request: HttpResponse(200, {}, json.dumps(completion(1, 400)).encode()))
    r = rig(script, now=NOW)
    llm = SolarLlm(LlmSettings(UpstageEndpoint(API_KEY), budget_usd=1.0), calls=r.calls, prompt_hmac=PROMPT_HMAC)
    extraction = await llm.extract_claims(
        "bench request c7-41", previous_text=None, scope=ScopeRef("o", "personal", "p")
    )
    assert (extraction.claims, extraction.unclaimed_sentences) == ((), ())
    assert extraction.meta.usage.output_tokens == 12
    assert request_id_of(script.sent[0].raw) == "c7-41"


def test_request_id_of_a_body_without_one_is_empty() -> None:
    assert request_id_of(b'{"messages": []}') == ""


# ---- classifying answers


def _answer(result: dict[str, object]) -> bytes:
    return json.dumps({"jsonrpc": "2.0", "id": 1, "result": result}).encode()


@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [
        (504, b'{"error": "timeout"}', ("http_504", "")),
        (503, b'{"error": "unavailable"}', ("http_503", "")),
        (500, b"", ("http_500", "")),
        (200, _answer({"structuredContent": {"llm": "ok"}, "isError": False}), ("ok", "ok")),
        (200, _answer({"structuredContent": {"llm": "llm_error"}}), ("ok", "llm_error")),
        (200, _answer({"structuredContent": {"llm": "none", "visible": 20}}), ("ok", "none")),
        (200, _answer({"isError": True, "structuredContent": {"error_code": "X"}}), ("tool_error", "")),
        (200, b'{"jsonrpc": "2.0", "id": 1, "error": {"code": -32603}}', ("rpc_error", "")),
        (200, b"not json", ("bad_body", "")),
        (200, b"[]", ("bad_body", "")),
        (200, _answer({"structuredContent": {}}), ("bad_body", "")),
    ],
)
def test_classify(status: int, body: bytes, expected: tuple[str, str]) -> None:
    assert classify(status, body) == expected


# ---- joining a call's rows


def _events(rows: list[tuple[str, float, float | None]]) -> list[dict[str, str]]:
    return [
        {"request_id": "c1-0", "event": name, "t": str(t), "value": "" if value is None else str(value)}
        for name, t, value in rows
    ]


def _request(request_id: str, kind: str, span: tuple[float, float], outcome: str) -> dict[str, str]:
    """A load generator row; an http_<status> outcome carries that status, any other 200."""
    status = outcome.removeprefix("http_") if outcome.startswith("http_") else "200"
    return {
        "request_id": request_id,
        "kind": kind,
        "start": str(span[0]),
        "end": str(span[1]),
        "http_status": status,
        "outcome": outcome,
        "llm": "ok" if outcome == "ok" else "",
    }


def test_call_row_splits_total_into_slot_wait_stub_time_and_what_the_stack_adds() -> None:
    events = call_events(
        _events(
            [
                ("arrival", 100.0, None),
                ("auth_start", 100.25, None),
                ("auth_end", 100.5, None),
                ("tool_start", 101.0, None),
                ("reads_end", 101.5, None),
                ("slot_wait", 104.0, 2.5),
                ("stub_attempt", 106.0, 1.0),
                ("retry_wait", 107.0, 1.0),
                ("stub_attempt", 109.0, 2.0),
                ("slot_released", 109.0, None),
                ("ledger_end", 109.5, None),
            ]
        )
    )
    row = call_row(_request("c1-0", "call", (100.0, 110.0), "ok"), events["c1-0"], stub_service=2.75)
    assert (row.kind, row.total, row.slot_wait, row.stub_time, row.retry_wait) == ("call", 10.0, 2.5, 3.0, 1.0)
    assert row.stack_added == 4.5  # total - slot wait - stub time, as the plan defines it
    assert (row.auth_wait, row.to_tool, row.reads, row.ledger) == (0.25, 0.5, 0.5, 0.5)
    assert row.stub_service == 2.75


def test_a_read_is_all_stack_time() -> None:
    events = call_events(_events([("arrival", 1.0, None), ("tool_start", 1.01, None), ("reads_end", 1.02, None)]))
    row = call_row(_request("c1-0", "read", (1.0, 1.03), "ok"), events["c1-0"], stub_service=0.0)
    assert (row.kind, row.slot_wait, row.stub_time) == ("read", 0.0, 0.0)
    assert row.stack_added == pytest.approx(0.03)


def test_a_call_that_never_reached_the_tool_is_all_stack_time() -> None:
    row = call_row(_request("c2-0", "call", (1.0, 6.0), "http_504"), NO_EVENTS, stub_service=0.0)
    assert (row.slot_wait, row.stub_time, row.stack_added) == (0.0, 0.0, 5.0)
    assert math.isnan(row.to_tool)


def test_work_after_504_runs_to_the_last_work_event() -> None:
    assert work_after_504({"status_200": 1.0, "tool_end": 2.0}) is None
    assert work_after_504({"status_504": 5.0, "tool_end": 17.0, "ledger_end": 17.5}) == 12.5
    # Cancelled before its tool started: nothing ran on.
    assert work_after_504({"auth_end": 0.5, "status_504": 5.0}) == 0.0


def test_the_model_call_split_leaves_out_refusals_and_reads_are_reported_on_their_own() -> None:
    stub_attempt = call_events(_events([("stub_attempt", 3.5, 3.0)]))["c1-0"]
    rows = [
        call_row(_request("c1-0", "call", (0.0, 4.0), "ok"), stub_attempt, 2.5),
        call_row(_request("c1-1", "call", (4.0, 4.002), "http_503"), NO_EVENTS, 0.0),
        call_row(_request("c1-2", "read", (5.0, 5.02), "ok"), NO_EVENTS, 0.0),
        call_row(_request("c1-3", "read", (6.0, 6.004), "http_503"), NO_EVENTS, 0.0),
    ]
    data = RunData(rows, {}, [], [], [], [], (0.0, 10.0), math.nan, [], [])
    m = run_metrics(data)
    assert (m.calls, m.total_p50_s, m.http_503) == (4, 4.0, 2)
    assert m.throughput == 0.1  # one model call answered ok in 10 s; the reads and the refusals do not count
    # 3.0 s in the stub as the engine saw it, 2.5 s as the stub served it: 0.5 s waiting for a connection
    assert (m.conn_wait_p50_s, m.conn_wait_p95_s) == (0.5, 0.5)
    assert (m.reads, m.read_p50_s, m.read_503) == (2, pytest.approx(0.02), 1)
    assert m.refusal_p95_s == pytest.approx(0.0039, abs=1e-4)


def test_throughput_counts_only_the_calls_the_model_answered() -> None:
    """A call refused unsent for too little time, or a model failure, is an answer but not a model call answered."""
    answered = call_row(_request("c1-0", "call", (0.0, 1.0), "ok"), NO_EVENTS, 0.0)
    no_time = replace(answered, request_id="c1-1", llm="no_time")
    failed = replace(answered, request_id="c1-2", llm="llm_error")
    m = run_metrics(RunData([answered, no_time, failed], {}, [], [], [], [], (0.0, 10.0), math.nan, [], []))
    assert (m.throughput, m.ok) == (0.1, 3)


# ---- judging


def _metrics(**changes: float) -> RunMetrics:
    base = dict.fromkeys(RunMetrics.__dataclass_fields__, 0.0)
    return RunMetrics(**{**base, "peak_rss_mb": 200.0, "work_after_504_max_s": math.nan, **changes})


LONG = by_name("stage1-long-k8-p10-c20-cap128")
OVER_CAP = by_name("stage1-long-k8-p10-c200-cap128")
TIME_LIMIT_RUN = TIME_LIMIT[0]


def test_the_stack_may_add_up_to_one_second_at_p95() -> None:
    assert judge(LONG, [_metrics(stack_p95_s=1.0)]).stack_ok
    assert not judge(LONG, [_metrics(stack_p95_s=1.01)]).stack_ok


def test_a_read_may_take_up_to_one_second_at_p95() -> None:
    assert judge(LONG, [_metrics(read_p95_s=1.0)]).read_ok
    assert not judge(LONG, [_metrics(read_p95_s=1.01)]).read_ok


def test_slot_wait_and_stub_time_are_not_judged() -> None:
    assert judge(LONG, [_metrics(slot_wait_p95_s=300.0, stub_p95_s=60.0, total_p95_s=360.0)]).passed


@pytest.mark.parametrize("field", ["http_500", "http_503", "other_errors"])
def test_any_server_error_fails_the_error_criterion(field: str) -> None:
    assert judge(LONG, [_metrics(**{field: 1.0})]).errors_ok is False


def test_a_503_is_the_cap_at_work_where_the_clients_outnumber_its_places() -> None:
    assert judge(OVER_CAP, [_metrics(http_503=500.0, read_503=50.0)]).passed
    assert judge(OVER_CAP, [_metrics(http_500=1.0)]).errors_ok is False


def test_a_504_fails_a_stage_combination_on_its_own_criterion() -> None:
    verdict = judge(LONG, [_metrics(http_504=1.0, work_after_504_max_s=0.0)])
    assert (verdict.errors_ok, verdict.no_504_ok, verdict.passed) == (True, False, False)


def test_a_model_failure_is_an_answer() -> None:
    assert judge(LONG, [_metrics(llm_failed=5.0)]).passed


def test_rss_passes_up_to_one_gibibyte() -> None:
    assert judge(LONG, [_metrics(peak_rss_mb=1024.0)]).rss_ok
    assert not judge(LONG, [_metrics(peak_rss_mb=1024.5)]).rss_ok


def test_the_time_limit_run_is_judged_on_work_after_its_504s_only() -> None:
    assert judge(TIME_LIMIT_RUN, [_metrics(http_504=30.0, work_after_504_max_s=10.0, stack_p95_s=5.0)]).passed
    late = judge(TIME_LIMIT_RUN, [_metrics(http_504=30.0, work_after_504_max_s=10.5)])
    assert (late.back_to_idle_ok, late.stack_ok, late.read_ok, late.passed) == (False, None, None, False)


@pytest.mark.parametrize(
    "bad",
    [{"http_500": 40.0}, {"other_errors": 1.0}, {"http_504": 1.0}, {"peak_rss_mb": 2048.0}],
    ids=["500s", "other", "504", "rss"],
)
def test_one_bad_repeat_fails_its_combination_although_the_median_passes(bad: dict[str, float]) -> None:
    verdict = judge(LONG, [_metrics(), _metrics(), _metrics(**bad)])
    assert verdict.passed is False
    assert judge(LONG, [_metrics(), _metrics(), _metrics()]).passed


def test_one_repeat_with_work_long_after_its_504s_fails_the_time_limit_run() -> None:
    runs = [_metrics(http_504=30.0, work_after_504_max_s=w) for w in (0.0, 0.0, 95.0)]
    assert judge(TIME_LIMIT_RUN, runs).back_to_idle_ok is False


def test_a_time_limit_run_that_never_drained_fails() -> None:
    """A run that did not come back to idle has no drain time; the median would hide it."""
    drained = _metrics(http_504=30.0, work_after_504_max_s=0.0, drain_after_load_s=0.5)
    stuck = _metrics(http_504=30.0, work_after_504_max_s=0.0, drain_after_load_s=math.nan)
    assert judge(TIME_LIMIT_RUN, [drained, drained, drained]).back_to_idle_ok
    assert judge(TIME_LIMIT_RUN, [drained, drained, stuck]).back_to_idle_ok is False


def test_a_cut_call_that_still_holds_its_slot_counts_as_running() -> None:
    assert work_after_504({"slot_acquired": 1.0, "status_504": 5.0, "tool_end": 5.1}) == math.inf
    assert work_after_504({"slot_acquired": 1.0, "status_504": 5.0, "slot_released": 5.2}) == pytest.approx(0.2)


# ---- recording a run


def scripted_drives(monkeypatch: pytest.MonkeyPatch, *exits: tuple[int, int, int]) -> list[Path]:
    """Replaces the runner's drive with one that returns these (loadgen, server, stub) exit codes in turn and records
    the run directory it was given."""
    driven: list[Path] = []
    outcomes = iter(exits)

    def drive(spec: RunSpec) -> Outcome:
        driven.append(spec.out)
        loadgen, server, stub = next(outcomes)
        return Outcome(loadgen, server, stub, drained_at=1.0)

    monkeypatch.setattr(runner, "_drive", drive)
    return driven


def test_a_run_whose_process_failed_is_set_aside_and_run_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A run.json would make report read logs the failed process never wrote, and a second run skip the run."""
    driven = scripted_drives(monkeypatch, (1, 0, 0), (0, 0, 0))
    spec = RunSpec(tmp_path, LONG, 1, Window(), 0.0)
    out = run_one(spec)
    record = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert (len(driven), record["exit"]) == (2, {"loadgen": 0, "server": 0, "stub": 0})
    assert (out.with_name("r1.failed-1") / "run.json").exists() is False
    assert out.with_name("r1.failed-1").is_dir()


def test_a_failure_after_an_earlier_invocation_set_one_aside_takes_the_next_free_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run twice on a bench dir that fails every time: the second invocation must not rename onto r1.failed-1."""
    _ = scripted_drives(monkeypatch, *[(1, 0, 0)] * 6)
    for _invocation in range(2):
        with pytest.raises(RuntimeError, match="no complete attempt"):
            _ = run_one(RunSpec(tmp_path, LONG, 1, Window(), 0.0))
    names = sorted(d.name for d in (tmp_path / "runs" / LONG.name).iterdir())
    assert names == [f"r1.failed-{k}" for k in range(1, 7)]


def test_a_run_that_never_completes_is_reported_not_recorded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _ = scripted_drives(monkeypatch, (0, 1, 0), (0, 0, 2), (1, 0, 0))
    with pytest.raises(RuntimeError, match="no complete attempt"):
        _ = run_one(RunSpec(tmp_path, LONG, 1, Window(), 0.0))
    assert list(tmp_path.glob("runs/*/r1/run.json")) == []


@pytest.mark.parametrize(
    ("window", "rate_429"), [(Window(3.0, 15.0), 0.0), (Window(), 0.1)], ids=["short-window", "429s"]
)
def test_a_recorded_run_made_with_other_settings_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, window: Window, rate_429: float
) -> None:
    """A smoke run must not stand in for the measured run the matrix asks for."""
    _ = scripted_drives(monkeypatch, (0, 0, 0))
    _ = run_one(RunSpec(tmp_path, LONG, 1, window, rate_429))
    with pytest.raises(RuntimeError, match="move it aside"):
        _ = run_one(RunSpec(tmp_path, LONG, 1, Window(), 0.0))


def test_a_recorded_run_made_with_the_same_settings_is_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    driven = scripted_drives(monkeypatch, (0, 0, 0))
    first = run_one(RunSpec(tmp_path, LONG, 1, Window(), 0.0))
    assert (run_one(RunSpec(tmp_path, LONG, 1, Window(), 0.0)), len(driven)) == (first, 1)


def test_the_repeat_that_broke_a_limit_is_named_with_the_limit() -> None:
    """The tables show the median, which hides a failure in one repeat; the pass table names it."""
    runs = {"r1": _metrics(), "r2": _metrics(), "r3": _metrics(http_500=40.0, peak_rss_mb=2048.0)}
    assert repeats_that_broke_a_limit(LONG, runs) == "r3: 40 500s, 0 503s, 0 other failed answers; RSS 2048 MB"
    assert repeats_that_broke_a_limit(LONG, {"r1": _metrics()}) == "-"
    stuck = _metrics(http_504=30.0, work_after_504_max_s=math.inf, drain_after_load_s=math.nan)
    assert broken_limits(TIME_LIMIT_RUN, stuck) == ["did not drain", "work inf s after a 504"]
    report = render({LONG: runs})
    assert "**FAIL** | r3: 40 500s" in report


@pytest.mark.parametrize(
    "hand_off",
    [{"to_thread_total": 1.0}, {"executor_total": 1.0}, {"to_thread_total": math.nan}],
    ids=["to-thread", "executor", "no-counters"],
)
@pytest.mark.parametrize("combo", [LONG, TIME_LIMIT_RUN], ids=["stage", "time-limit"])
def test_one_repeat_that_hands_work_to_a_thread_fails_its_combination(
    combo: Combination, hand_off: dict[str, float]
) -> None:
    """The property #120 is about: the path stays on the event loop. A run without the counters shows nothing."""
    clean = _metrics(drain_after_load_s=0.5)
    verdict = judge(combo, [clean, clean, _metrics(drain_after_load_s=0.5, **hand_off)])
    assert (verdict.no_hand_off_ok, verdict.passed) == (False, False)
    assert judge(combo, [clean, clean, clean]).no_hand_off_ok is True


def test_slow_loop_callbacks_are_reported_not_judged() -> None:
    assert judge(LONG, [_metrics(slow_callbacks=3.0, slowest_callback_ms=97.0)]).passed


def test_the_repeat_that_handed_work_to_a_thread_is_named() -> None:
    runs = {"r1": _metrics(), "r2": _metrics(to_thread_total=2.0)}
    assert repeats_that_broke_a_limit(LONG, runs) == "r2: 2 to_thread, 0 executor"
    assert "| FAIL | **FAIL** | r2: 2 to_thread, 0 executor |" in render({LONG: runs})


PASS = Verdict(True, True, True, True, True)
FAIL = Verdict(stack_ok=False, read_ok=True, errors_ok=True, no_504_ok=True, rss_ok=True)


def test_a_stage_needs_every_combination() -> None:
    verdicts: dict[Combination, Verdict] = dict.fromkeys(STAGE1, PASS)
    assert stage_passes("stage1", verdicts) is True
    assert stage_passes("stage1", {**verdicts, STAGE1[0]: FAIL}) is False
    assert stage_passes("stage1", {c: PASS for c in STAGE1[1:]}) is None


# ---- the instrumented pieces

NO_POOL = cast(AsyncPool, cast(object, None))  # these read only the probes' gauges and event log


def test_the_probes_keep_the_database_url_out_of_their_repr(tmp_path: Path) -> None:
    probes = Probes(out_dir=tmp_path, db_url="postgresql://dure_app:secret@127.0.0.1/dure", pool=NO_POOL)
    assert "secret" not in repr(probes)


def probes_at(tmp_path: Path) -> Probes:
    return Probes(out_dir=tmp_path, db_url="", pool=NO_POOL)


def marks(probes: Probes) -> list[tuple[str, str]]:
    return [(rid, event) for rid, event, _, _ in probes.events.drain()]


@pytest.mark.anyio
async def test_counted_slots_count_waiters_and_holders(tmp_path: Path) -> None:
    probes = probes_at(tmp_path)
    slots = CountedCallSlots(per_org=1, per_key=1, probes=probes)
    release = anyio.Event()

    async def hold_until_released() -> None:
        async with slots.hold("o"):
            await release.wait()

    async with anyio.create_task_group() as tg:
        tg.start_soon(hold_until_released)
        tg.start_soon(hold_until_released)
        await anyio.wait_all_tasks_blocked()
        assert (probes.slots_waiting.value, probes.slots_holding.value) == (1, 1)
        release.set()
    assert (probes.slots_waiting.value, probes.slots_holding.value) == (0, 0)


@pytest.mark.anyio
async def test_counted_slots_mark_the_wait_and_the_hold_under_the_request_id(tmp_path: Path) -> None:
    probes = probes_at(tmp_path)
    slots = CountedCallSlots(per_org=1, per_key=1, probes=probes)
    token = REQUEST_ID.set("c3-0")
    try:
        async with slots.hold("o"):
            pass
    finally:
        REQUEST_ID.reset(token)
    assert marks(probes) == [("c3-0", "slot_wait"), ("c3-0", "slot_acquired"), ("c3-0", "slot_released")]


@pytest.mark.anyio
async def test_counted_slots_give_the_slot_back_when_the_call_raises(tmp_path: Path) -> None:
    probes = probes_at(tmp_path)
    slots = CountedCallSlots(per_org=1, per_key=1, probes=probes)
    with pytest.raises(RuntimeError):
        async with slots.hold("o"):
            raise RuntimeError("call failed")
    with anyio.fail_after(1):
        async with slots.hold("o"):  # the slot came back
            assert probes.slots_holding.value == 1
    assert probes.slots_holding.value == 0


class AnswersAt:
    """An HttpTransport stand-in that answers at once."""

    async def __call__(
        self, url: str, headers: Mapping[str, str], body: bytes, timeout: float, *, on_sent: object
    ) -> HttpResponse:
        return HttpResponse(200, {}, b"{}")


@pytest.mark.anyio
async def test_the_timed_transport_marks_each_attempt_with_its_duration(tmp_path: Path) -> None:
    probes = probes_at(tmp_path)
    transport = TimedTransport(cast(HttpTransport, cast(object, AnswersAt())), probes)
    token = REQUEST_ID.set("c4-0")
    try:
        response = await transport("http://127.0.0.1:1/v1", {}, b"{}", 1.0, on_sent=lambda: None)
    finally:
        REQUEST_ID.reset(token)
    [(rid, event, _, duration)] = probes.events.drain()
    assert (response.status, rid, event) == (200, "c4-0", "stub_attempt")
    assert duration is not None and duration >= 0


@pytest.mark.anyio
async def test_the_lookup_and_the_ledger_mark_their_ends(tmp_path: Path) -> None:
    probes = probes_at(tmp_path)
    rows: list[LedgerRow] = []

    async def lookup(token_hash: bytes) -> TokenMatch | None:
        return None

    async def sink(row: LedgerRow) -> None:
        rows.append(row)

    token = REQUEST_ID.set("c5-0")
    try:
        assert await marking_lookup(lookup, probes)(b"h") is None
        row = cast(LedgerRow, cast(object, "a row"))
        await marking_ledger(sink, probes)(row)
    finally:
        REQUEST_ID.reset(token)
    assert (marks(probes), rows) == ([("c5-0", "auth_start"), ("c5-0", "auth_end"), ("c5-0", "ledger_end")], [row])


HOOKS_PROBE = """
import asyncio, time
import anyio, anyio.to_thread
from starlette.concurrency import run_in_threadpool
from scripts.bench_concurrency.loop_hooks import LoopHooks

hooks = LoopHooks(slow_callback_s=0.05)
hooks.install()

async def main():
    await anyio.to_thread.run_sync(lambda: None)
    await run_in_threadpool(lambda: None)
    await asyncio.get_running_loop().run_in_executor(None, lambda: None)
    time.sleep(0.06)  # holds the loop: one slow callback

anyio.run(main)
print(hooks.to_thread_calls, hooks.executor_calls, hooks.slow_callbacks)
"""


def test_the_loop_hooks_count_hand_offs_and_slow_callbacks() -> None:
    """In a process of its own, since the hooks stay installed for the life of the process."""
    out = subprocess.run(  # noqa: S603 - this interpreter running a constant script
        [sys.executable, "-c", HOOKS_PROBE], capture_output=True, text=True, check=True, cwd=Path(__file__).parents[1]
    ).stdout
    assert out.split() == ["2", "1", "1"]


@pytest.mark.parametrize("per_key", [8, 128])
def test_the_bench_model_client_holds_as_many_connections_as_the_key_slots(tmp_path: Path, per_key: int) -> None:
    """Below the per-key limit, connections and not slots would bound the calls sent, as httpx2's default of 100 did."""
    options = BenchOptions(0, "http://127.0.0.1:1/v1", 10, per_key, per_key, CAP_DEFAULT, 900.0, tmp_path)
    assert llm_settings(options).connection_limit == per_key


# ---- the bench server's app on Postgres


@asynccontextmanager
async def bench_server(db: DbUnderTest, out_dir: Path, port_of_stub: int) -> AsyncGenerator[AsyncClient]:
    """The bench server's app behind ProbeApp under uvicorn, as server.main serves it, with the model stub at
    port_of_stub; a client for it by IP."""
    hooks = LoopHooks()
    options = BenchOptions(
        port=0,
        stub_url=f"http://127.0.0.1:{port_of_stub}/v1",
        pool=TEST_SETTINGS.max_size,
        per_key=8,
        per_org=8,
        cap=CAP_DEFAULT,
        time_limit_s=60.0,
        out_dir=out_dir,
    )
    transport = HttpTransport.from_settings(llm_settings(options))
    try:
        async with open_store(db.app_url, TEST_SETTINGS) as (_, pool):
            probes = Probes(out_dir=out_dir, db_url=db.app_url, pool=pool, hooks=hooks)
            app = ProbeApp(build_app(pool, TEST_SETTINGS, transport, options, probes), probes)
            async with served(app) as port, AsyncClient(base_url=f"http://127.0.0.1:{port}") as client:
                yield client
    finally:
        await transport.aclose()


@pytest.mark.anyio
async def test_the_bench_server_serves_a_model_call_and_a_read_on_the_loop(
    fresh_db: DbUnderTest, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """bench_call reaches the stub and writes its ledger row through the engine's sink; bench_read does neither;
    each phase is marked under its request id; and neither hands work to a thread."""
    token, _ = issued_tokens(fresh_db, monkeypatch, capsys)
    stub_log = (tmp_path / "stub.csv").open("w", newline="", encoding="utf-8")
    stub = StubLlm(LatencyProfile(0.01, 0.02), 0.0, random.Random(0), stub_log)
    statuses: dict[str, object] = {}
    async with served(build_stub(stub)) as stub_port, bench_server(fresh_db, tmp_path, stub_port) as client:
        with counting_handoffs(monkeypatch) as handoffs:
            for request_id, tool in (("c1-0", "bench_read"), ("c1-1", "bench_call")):
                body = {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": tool, "arguments": {"request_id": request_id}},
                }
                headers = {
                    "Authorization": f"Bearer {token}",
                    "Accept": "application/json, text/event-stream",
                    BENCH_ID_HEADER: request_id,
                }
                response = await client.post("/mcp", json=body, headers=headers)
                statuses[tool] = classify(response.status_code, response.content)
    stub_log.close()
    events = list(csv.DictReader((tmp_path / "events.csv").open(encoding="utf-8")))
    by_request = {rid: [e["event"] for e in events if e["request_id"] == rid] for rid in ("c1-0", "c1-1")}
    stubbed = [row["request_id"] for row in csv.DictReader((tmp_path / "stub.csv").open(encoding="utf-8"))]
    assert statuses == {"bench_read": ("ok", "none"), "bench_call": ("ok", "ok")}
    assert stubbed == ["c1-1"]
    assert {"auth_end", "tool_start", "reads_end", "tool_end", "status_200"} <= set(by_request["c1-0"])
    assert "slot_acquired" not in by_request["c1-0"]
    assert {"slot_wait", "stub_attempt", "slot_released", "ledger_end", "tool_end"} <= set(by_request["c1-1"])
    assert handoffs == Handoffs()

