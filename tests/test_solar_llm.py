"""E08: the Solar adapter's guards, with a scripted transport (no network, no waiting)."""

import hmac
import json
import threading
from datetime import UTC, datetime
from typing import Any

import pytest

from dure_mem.domain.models import ScopeRef
from dure_mem.errors import LlmUnavailableError
from dure_mem.infra.upstage.fake import FakeLlm
from dure_mem.infra.upstage.llm_client import (
    PRICES,
    HttpResponse,
    SolarLlm,
    cost_usd,
    price_at,
    retry_wait_seconds,
)
from dure_mem.ports.llm import (
    Condition,
    ExistingKnowledgeBrief,
    ExtractedClaimDraft,
    LlmComparisonResult,
    LlmPort,
)

SCOPE = ScopeRef("org-1", "team", "team-a")
NOW = datetime(2026, 12, 12, 3, 0, tzinfo=UTC)
CANDIDATE = ExtractedClaimDraft("Deploys freeze on Fridays", "Deploys freeze on Fridays", ())
EXISTING = [ExistingKnowledgeBrief(7, "Deploys freeze on Thursdays", "Deploys freeze on Thursdays", ())]


def ok(
    content: dict[str, Any], *, model: str | None = "solar-mini-4-5-261203", usage: dict[str, Any] | None = None
) -> HttpResponse:
    out: dict[str, Any] = {"choices": [{"message": {"content": json.dumps(content)}, "finish_reason": "stop"}]}
    if model:
        out["model"] = model
    out["usage"] = usage if usage is not None else {"prompt_tokens": 1000, "completion_tokens": 200}
    if usage == {}:
        del out["usage"]
    return HttpResponse(200, {}, json.dumps(out).encode())


def judge(**over: Any) -> dict[str, Any]:
    base = {
        "verdict": "update",
        "target_revision_id": 7,
        "confidence": 0.9,
        "conditions_preserved": True,
        "rationale_code": "value_changed",
    }
    return {**base, **over}


class Script:
    """Transport that answers from a list and keeps what it was sent."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.sent = []

    def __call__(self, url, headers, body, timeout):
        self.sent.append((url, dict(headers), json.loads(body)))
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def client(script, *, budget=None, now=NOW, **kw):
    rows, sleeps = [], []
    llm = SolarLlm(
        "test-key",
        budget_usd=budget,
        prompt_hmac=lambda b: hmac.new(b"test-hmac-key", b, "sha256").digest(),
        transport=script,
        clock=lambda: now,
        sleep=sleeps.append,
        ledger=rows.append,
        **kw,
    )
    return llm, rows, sleeps


def test_request_uses_alias_strict_schema_and_no_logprobs_or_reasoning_effort():
    script = Script(ok(judge()))
    llm, _, _ = client(script)
    llm.compare_claim(CANDIDATE, EXISTING, scope=SCOPE)
    url, headers, body = script.sent[0]
    assert url == "https://api.upstage.ai/v1/chat/completions"
    assert headers["Authorization"] == "Bearer test-key"
    assert body["model"] == "solar-mini-4-5"
    rf = body["response_format"]
    assert rf["type"] == "json_schema" and rf["json_schema"]["strict"] is True
    assert rf["json_schema"]["name"] == "judge_v2"
    assert "logprobs" not in body and "reasoning_effort" not in body


def test_meta_records_the_returned_pinned_id_with_the_prompt_id():
    llm, _, _ = client(Script(ok(judge())))
    _, meta = llm.compare_claim(CANDIDATE, EXISTING, scope=SCOPE)
    assert meta.model_version == "solar-mini-4-5-261203@judge-v2"


def test_meta_falls_back_to_the_configured_pinned_id_when_the_response_has_no_model():
    llm, _, _ = client(Script(ok(judge(), model=None)))
    _, meta = llm.compare_claim(CANDIDATE, EXISTING, scope=SCOPE)
    assert meta.model_version == "solar-mini-4-5-261203@judge-v2"


def test_budget_blocks_before_sending():
    script = Script()
    llm, rows, _ = client(script, budget=0.000001)
    with pytest.raises(LlmUnavailableError) as e:
        llm.compare_claim(CANDIDATE, EXISTING, scope=SCOPE)
    assert e.value.reason == "budget_exceeded"
    assert script.sent == [] and rows == []


def test_budget_counts_what_was_already_spent():
    # Each call costs ~ (1000*0.01 + 200*0.04)/1e6 = 1.8e-5; the ceiling adds max_tokens of output.
    script = Script(ok(judge()), ok(judge()))
    llm, _, _ = client(script, budget=0.00012, max_tokens=1000)
    llm.compare_claim(CANDIDATE, EXISTING, scope=SCOPE)
    llm.spent_usd = 0.0001  # as if earlier calls had spent most of it
    with pytest.raises(LlmUnavailableError) as e:
        llm.compare_claim(CANDIDATE, EXISTING, scope=SCOPE)
    assert e.value.reason == "budget_exceeded"
    assert len(script.sent) == 1


def test_429_waits_for_the_latest_retry_header_then_succeeds():
    # Upstage sends Unix timestamps in seconds (docs/guides/rate-limits, read 2026-12-10).
    epoch = int(NOW.timestamp())
    limited = HttpResponse(
        429,
        {
            "X-Upstage-RateLimit-Retry-After-Requests": str(epoch + 2),
            "X-Upstage-RateLimit-Retry-After-Tokens": str(epoch + 5),
            "X-Upstage-RateLimit-Reset-Requests": str(epoch + 60),  # reset is not a retry time
        },
        b"{}",
    )
    llm, _, sleeps = client(Script(limited, ok(judge())))
    result, _ = llm.compare_claim(CANDIDATE, EXISTING, scope=SCOPE)
    assert sleeps == [5.0]
    assert result.verdict == "update"


def test_429_without_headers_backs_off_three_times_then_gives_up():
    limited = HttpResponse(429, {}, b"{}")
    script = Script(limited, limited, limited, limited)
    llm, rows, sleeps = client(script)
    with pytest.raises(LlmUnavailableError) as e:
        llm.compare_claim(CANDIDATE, EXISTING, scope=SCOPE)
    assert e.value.reason == "llm_rate_limited"
    assert sleeps == [1.0, 2.0, 4.0]
    assert len(script.sent) == 4 and rows == []


def test_429_then_success_writes_one_ledger_row():
    """A 429 is not billed, so only the answered call is recorded."""
    llm, rows, _ = client(Script(HttpResponse(429, {}, b"{}"), ok(judge())))
    _, meta = llm.compare_claim(CANDIDATE, EXISTING, scope=SCOPE)
    (row,) = rows
    assert row.estimated_usd == meta.estimated_usd == llm.spent_usd


def test_retry_header_is_a_unix_timestamp():
    epoch = int(NOW.timestamp())
    assert retry_wait_seconds({"x-upstage-ratelimit-retry-after-requests": str(epoch + 7)}, NOW) == 7.0
    assert retry_wait_seconds({"X-Upstage-RateLimit-Retry-After-Tokens": str(epoch - 3)}, NOW) == 0.0
    assert retry_wait_seconds({"X-Upstage-RateLimit-Retry-After-Tokens": "soon"}, NOW) is None
    assert retry_wait_seconds({"X-Other": str(epoch + 9)}, NOW) is None


def test_http_error_and_network_error_are_llm_errors():
    llm, _, _ = client(Script(HttpResponse(500, {}, b"oops")))
    with pytest.raises(LlmUnavailableError) as e:
        llm.compare_claim(CANDIDATE, EXISTING, scope=SCOPE)
    assert e.value.reason == "llm_error"
    llm, _, _ = client(Script(ConnectionResetError()))
    with pytest.raises(LlmUnavailableError) as e:
        llm.compare_claim(CANDIDATE, EXISTING, scope=SCOPE)
    assert e.value.reason == "llm_error"


def test_ledger_row_uses_usage_and_the_price_band_of_the_call():
    usage = {"prompt_tokens": 1000, "completion_tokens": 200, "prompt_tokens_details": {"cached_tokens": 400}}
    llm, rows, _ = client(Script(ok(judge(), usage=usage)))
    _, meta = llm.compare_claim(CANDIDATE, EXISTING, scope=SCOPE, record_id=42)
    (row,) = rows
    expected = (600 * 0.01 + 400 * 0.001 + 200 * 0.04) / 1e6
    assert row.estimated_usd == pytest.approx(expected) and meta.estimated_usd == pytest.approx(expected)
    assert (row.input_tokens, row.output_tokens, row.cached_tokens) == (1000, 200, 400)
    assert row.price_table_id == "solar-mini-4-5/promo-2026-12"
    assert (row.org_id, row.scope_type, row.owner_id) == ("org-1", "team", "team-a")
    assert (row.record_id, row.purpose, row.model, row.usd_is_estimate) == (42, "judge", "solar-mini-4-5-261203", False)
    assert len(row.prompt_hmac) == 32 and b"Fridays" not in row.prompt_hmac


def test_missing_usage_is_estimated_and_marked():
    llm, rows, _ = client(Script(ok(judge(), usage={})))
    llm.compare_claim(CANDIDATE, EXISTING, scope=SCOPE)
    (row,) = rows
    assert row.usd_is_estimate is True and row.input_tokens > 0 and row.estimated_usd > 0


def test_price_band_switches_at_the_end_of_2026_12_15_utc():
    assert price_at(datetime(2026, 12, 15, 23, 59, tzinfo=UTC)).id == "solar-mini-4-5/promo-2026-12"
    assert price_at(datetime(2026, 12, 16, 0, 0, tzinfo=UTC)).id == "solar-mini-4-5/list"
    list_band = PRICES[1]
    assert cost_usd(list_band, 1_000_000, 1_000_000, 0) == pytest.approx(0.50)


@pytest.mark.parametrize(
    "bad",
    [
        {"confidence": 1.2},
        {"confidence": -0.1},
        {"confidence": True},
        {"verdict": "maybe"},
        {"rationale_code": "because"},
        {"conditions_preserved": "yes"},
        {"target_revision_id": True},
    ],
)
def test_judge_values_outside_the_contract_fail_instead_of_being_clamped(bad):
    llm, rows, _ = client(Script(ok(judge(**bad))))
    with pytest.raises(LlmUnavailableError) as e:
        llm.compare_claim(CANDIDATE, EXISTING, scope=SCOPE)
    assert e.value.reason == "invalid_response"
    assert len(rows) == 1  # the call was paid for, so it is still in the ledger


@pytest.mark.parametrize(
    ("over", "kind"),
    [
        ({"verdict": "new", "target_revision_id": 7}, "new_with_target"),
        ({"verdict": "update", "target_revision_id": None}, "missing_target"),
        ({"target_revision_id": 0}, "unread_target"),  # seen from Solar on 2026-12-10
        ({"verdict": "new", "target_revision_id": 0}, "unread_target"),  # judge-v2 on 2026-12-10: 1 and 3 overlap
        ({"verdict": "new", "target_revision_id": 99}, "unread_target"),
    ],
)
def test_inconsistent_judgment_is_returned_as_given_and_flagged(over, kind):
    """13.3 judge inconsistency: no raise (a raise would go to timed retry and be dropped), no rewrite."""
    llm, _, _ = client(Script(ok(judge(**over))))
    result, _ = llm.compare_claim(CANDIDATE, EXISTING, scope=SCOPE)
    assert (result.verdict, result.target_revision_id) == (judge(**over)["verdict"], over["target_revision_id"])
    assert result.inconsistency == kind


def test_thursday_friday_pair_from_2026_12_10_is_flagged_not_failed():
    """E08: the live judge-v1 answer for this pair, replayed as a fixed response."""
    seen = {
        "verdict": "new",
        "target_revision_id": 7,
        "confidence": 0.95,
        "conditions_preserved": True,
        "rationale_code": "unrelated",
    }
    llm, _, _ = client(Script(ok(seen)))
    result, _ = llm.compare_claim(CANDIDATE, EXISTING, scope=SCOPE)
    assert result == LlmComparisonResult("new", 7, 0.95, True, "unrelated", inconsistency="new_with_target")


def test_consistent_judgments_carry_no_flag():
    llm, _, _ = client(
        Script(ok(judge()), ok(judge(verdict="new", target_revision_id=None, rationale_code="unrelated")))
    )
    assert llm.compare_claim(CANDIDATE, EXISTING, scope=SCOPE)[0].inconsistency is None
    result, _ = llm.compare_claim(CANDIDATE, EXISTING, scope=SCOPE)
    assert result == LlmComparisonResult("new", None, 0.9, True, "unrelated")


def test_extract_parses_claims_conditions_and_unclaimed_sentences():
    content = {
        "claims": [
            {
                "claim_text": "Deploys freeze on Fridays",
                "quote_text": "We freeze deploys on Fridays",
                "conditions": [{"key": "except", "value": "hotfixes", "quote_text": "except hotfixes"}],
            }
        ],
        "unclaimed_sentences": ["Thanks all."],
    }
    llm, _, _ = client(Script(ok(content)))
    claims, unclaimed, meta = llm.extract_claims("We freeze deploys on Fridays, except hotfixes. Thanks all.", scope=SCOPE)
    assert claims == [
        ExtractedClaimDraft(
            "Deploys freeze on Fridays", "We freeze deploys on Fridays", (Condition("except", "hotfixes", "except hotfixes"),)
        )
    ]
    assert unclaimed == ["Thanks all."]
    assert meta.model_version.endswith("@extract-v1")


def test_content_that_is_not_json_is_an_invalid_response():
    bad = HttpResponse(200, {}, json.dumps({"choices": [{"message": {"content": "sure!"}}]}).encode())
    llm, _, _ = client(Script(bad))
    with pytest.raises(LlmUnavailableError) as e:
        llm.extract_claims("x", scope=SCOPE)
    assert e.value.reason == "invalid_response"


def test_repr_does_not_show_the_key():
    llm, _, _ = client(Script())
    assert "test-key" not in repr(llm)


def test_fake_answers_what_it_was_given_and_can_fail():
    fake: LlmPort = FakeLlm(claims=[CANDIDATE], unclaimed=["hi"])
    claims, unclaimed, _ = fake.extract_claims("text", scope=SCOPE, record_id=1)
    assert claims == [CANDIDATE] and unclaimed == ["hi"]
    result, _ = fake.compare_claim(CANDIDATE, EXISTING, scope=SCOPE)
    assert result.verdict == "new"
    failing = FakeLlm(error=LlmUnavailableError("llm_rate_limited"))
    with pytest.raises(LlmUnavailableError):
        failing.compare_claim(CANDIDATE, EXISTING, scope=SCOPE)


@pytest.mark.parametrize("code", [301, 302, 303, 307, 308])
def test_redirect_is_not_followed_so_the_key_stays_on_base_url(code):
    """The real urllib transport against local servers: a 3xx fails the call and the other host gets nothing."""
    import http.server
    import threading

    seen = []

    class Elsewhere(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(self.headers.get("Authorization"))
            self.send_response(200)
            self.end_headers()

        do_POST = do_GET

        def log_message(self, format: str, *args: Any) -> None:
            pass

    other = http.server.HTTPServer(("127.0.0.1", 0), Elsewhere)

    class Api(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.send_response(code)
            self.send_header("Location", f"http://127.0.0.1:{other.server_port}/v1/chat/completions")
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:
            pass

    api = http.server.HTTPServer(("127.0.0.1", 0), Api)
    for server in (other, api):
        threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        llm = SolarLlm(
            "test-key",
            budget_usd=None,
            prompt_hmac=lambda b: b"",
            base_url=f"http://127.0.0.1:{api.server_port}/v1",
            timeout=5.0,
        )
        with pytest.raises(LlmUnavailableError) as e:
            llm.compare_claim(CANDIDATE, EXISTING, scope=SCOPE)
        assert e.value.reason == "llm_error"
        assert seen == []
    finally:
        for server in (other, api):
            server.shutdown()
            server.server_close()



class Gate:
    """Transport that holds every call until released and tracks calls in flight per org.

    The org rides in the candidate text, the only part of the request the transport sees that the test controls.
    """

    def __init__(self) -> None:
        self.release = threading.Event()
        self.arrived = threading.Semaphore(0)
        self.lock = threading.Lock()
        self.in_flight: dict[str, int] = {}
        self.peak: dict[str, int] = {}

    def __call__(self, url: str, headers: Any, body: bytes, timeout: float) -> HttpResponse:
        org = json.loads(json.loads(body)["messages"][1]["content"])["candidate"]["claim_text"]
        with self.lock:
            self.in_flight[org] = self.in_flight.get(org, 0) + 1
            self.peak[org] = max(self.peak.get(org, 0), self.in_flight[org])
        self.arrived.release()
        _ = self.release.wait(5)
        with self.lock:
            self.in_flight[org] -= 1
        return ok(judge())


def start_calls(
    llm: SolarLlm, orgs: list[str]
) -> tuple[list[threading.Thread], list[LlmUnavailableError | None]]:
    errors: list[LlmUnavailableError | None] = [None] * len(orgs)

    def one(i: int, org: str) -> None:
        try:
            _ = llm.compare_claim(ExtractedClaimDraft(org, org, ()), EXISTING, scope=ScopeRef(org, "team", "t"))
        except LlmUnavailableError as e:
            errors[i] = e

    threads = [threading.Thread(target=one, args=(i, org)) for i, org in enumerate(orgs)]
    for t in threads:
        t.start()
    return threads, errors


def test_calls_per_org_are_limited_and_other_orgs_are_not_held_up():
    gate = Gate()
    llm = SolarLlm("k", budget_usd=None, prompt_hmac=lambda b: b"", transport=gate, max_concurrent_per_org=2)
    threads, errors = start_calls(llm, ["org-a"] * 5 + ["org-b"] * 2)
    for _ in range(4):  # two org-a and two org-b calls get in
        assert gate.arrived.acquire(timeout=5)
    assert not gate.arrived.acquire(timeout=0.2)  # the other three org-a calls wait for a slot
    assert gate.in_flight == {"org-a": 2, "org-b": 2}
    gate.release.set()
    for t in threads:
        t.join(10)
    assert errors == [None] * 7
    assert gate.peak == {"org-a": 2, "org-b": 2}


def test_budget_counts_calls_still_in_flight():
    """Two concurrent calls that fit the budget one at a time but not together: the second is refused unsent."""
    script = Script(ok(judge()))
    probe, _, _ = client(script)
    _ = probe.compare_claim(ExtractedClaimDraft("org-1", "org-1", ()), EXISTING, scope=SCOPE)
    payload = json.dumps(script.sent[0][2], ensure_ascii=False)
    ceiling = cost_usd(price_at(NOW), len(payload), 2048, 0)

    gate = Gate()
    llm = SolarLlm("k", budget_usd=ceiling * 1.5, prompt_hmac=lambda b: b"", transport=gate, clock=lambda: NOW)
    threads, errors = start_calls(llm, ["org-1", "org-2"])
    assert gate.arrived.acquire(timeout=5)
    for t in threads:  # the refused call returns without waiting for the gate
        t.join(0.5)
    assert not gate.arrived.acquire(timeout=0.2)
    gate.release.set()
    for t in threads:
        t.join(10)
    refused = [e for e in errors if e is not None]
    assert len(refused) == 1
    assert refused[0].reason == "budget_exceeded"
    assert llm.spent_usd > 0 and llm._reserved_usd == 0  # pyright: ignore[reportPrivateUsage]
