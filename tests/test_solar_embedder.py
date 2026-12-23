"""The Solar embedding adapter and the hash fake, with a scripted transport (no network, no waiting)."""

import dataclasses
import json
import logging
import math
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import cast

import anyio
import httpx2
import pytest

from dure_mem.config import EMBED_MIN_SECONDS_LEFT, EmbedSettings, LlmSettings, UpstageEndpoint
from dure_mem.domain.models import ScopeRef
from dure_mem.domain.text_norm import SurrogateError, embed_text_hmac
from dure_mem.errors import LlmUnavailableError, NoTimeForCallError
from dure_mem.infra.hash_embedder import HashEmbedder, hash_vector
from dure_mem.infra.upstage.embedder import EMBED_MAX_REQUEST_TOKENS, SolarEmbedder
from dure_mem.infra.upstage.llm_client import SolarLlm
from dure_mem.infra.upstage.pricing import EMBED_PRICES, PriceBand
from dure_mem.infra.upstage.transport import HttpResponse, HttpTransport, Transport
from dure_mem.ports.deadline import REQUEST_DEADLINE
from dure_mem.ports.embedder import EMBEDDING_DIM, EmbedCallMeta, EmbeddedPassages, EmbeddedQuery, EmbedderPort, Vector
from dure_mem.ports.ledger import LedgerRow, LedgerSink, TokenUsage
from tests.db import SQL_DIR
from tests.redirect_servers import RedirectServers, serving_redirects
from tests.solar_doubles import (
    API_KEY,
    PROMPT_HMAC,
    SCOPE,
    Gate,
    Hang,
    Request,
    Rig,
    Script,
    cancel_when_blocked,
    rig,
)

pytestmark = pytest.mark.anyio

NOW = datetime(2026, 12, 17, 3, 0, tzinfo=UTC)
PASSAGE = "solar-embedding-2-passage"
QUERY = "solar-embedding-2-query"
# The non-zero slots of hash_vector("deploys freeze on fridays"), rounded: four terms, each in its own slot.
HASH_GOLDEN = {44: -0.5, 390: 0.5, 645: 0.5, 884: -0.5}


def unit(slot: int) -> list[float]:
    """A vector of EMBEDDING_DIM values with 1.0 at slot, so each input's vector is easy to tell apart."""
    values = [0.0] * EMBEDDING_DIM
    values[slot] = 1.0
    return values


def ok(
    vectors: Sequence[object],
    *,
    indexes: Sequence[int] | None = None,
    model: object = PASSAGE,
    usage: object = None,
    raw: Mapping[str, object] | None = None,
) -> HttpResponse:
    """A 200 answer. indexes default to the vectors' places; usage=None leaves the usage block out."""
    if raw is None:
        order = range(len(vectors)) if indexes is None else indexes
        out: dict[str, object] = {
            "object": "list",
            "data": [{"object": "embedding", "index": i, "embedding": v} for i, v in zip(order, vectors, strict=True)],
        }
        if model is not None:
            out["model"] = model
        if usage is not None:
            out["usage"] = usage
    else:
        out = dict(raw)
    return HttpResponse(200, {}, json.dumps(out).encode())


def echo(request: Request) -> HttpResponse:
    """Answers every input with unit(n), where n is the input's number in its text."""
    texts = inputs(request)
    return ok([unit(int(t.split()[-1])) for t in texts], model=request["model"], usage={"prompt_tokens": len(texts)})


def inputs(request: Request) -> list[str]:
    return cast("list[str]", request["input"])


def embedder(  # noqa: PLR0913 - each is a setting or a collaborator a test may set
    script: Transport,
    *,
    cap: float | None = 1.0,
    base_url: str = "https://api.upstage.ai/v1",
    batch_size: int = 100,
    per_org: int = 4,
    per_key: int = 8,
    clock: Callable[[], datetime] | None = None,
    ledger: LedgerSink | None = None,
    prices: tuple[PriceBand, ...] = EMBED_PRICES,
) -> tuple[SolarEmbedder, Rig]:
    """A SolarEmbedder on script, and the rig whose ledger rows, sleeps and budget a test reads."""
    r = rig(script, now=NOW, cap=cap, per_org=per_org, per_key=per_key, clock=clock, ledger=ledger)
    settings = EmbedSettings(UpstageEndpoint(API_KEY, base_url=base_url))
    solar = SolarEmbedder(settings, calls=r.calls, prompt_hmac=PROMPT_HMAC, prices=prices, batch_size=batch_size)
    return solar, r


# The port's promises, for both implementations


def solar_for_contract() -> EmbedderPort:
    return embedder(Script(*[echo] * 10))[0]


@pytest.fixture(params=[HashEmbedder, solar_for_contract], ids=["hash", "solar"])
def port(request: pytest.FixtureRequest) -> EmbedderPort:
    make: Callable[[], EmbedderPort] = request.param
    return make()


@dataclass
class Failing:
    """A port whose every call fails, and how many calls it has made."""

    port: EmbedderPort
    calls: Callable[[], int]


def failing_hash() -> Failing:
    fake = HashEmbedder(fail_with="llm_error")
    return Failing(fake, lambda: len(fake.calls))


def failing_solar() -> Failing:
    script = Script(*[HttpResponse(500, {}, b"")] * 10)
    return Failing(embedder(script)[0], lambda: len(script.sent))


@pytest.fixture(params=[failing_hash, failing_solar], ids=["hash", "solar"])
def failing(request: pytest.FixtureRequest) -> Failing:
    make: Callable[[], Failing] = request.param
    return make()


def is_valid(vector: Vector) -> bool:
    return len(vector) == EMBEDDING_DIM and all(math.isfinite(v) for v in vector)


async def test_passages_come_back_one_valid_vector_per_text_in_order(port: EmbedderPort):
    texts = ["claim 3", "claim 1", "claim 2"]
    vectors = (await port.embed_passages(texts, scope=SCOPE)).vectors
    assert len(vectors) == 3
    assert all(is_valid(v) for v in vectors)
    assert vectors == tuple([(await port.embed_passages([t], scope=SCOPE)).vectors[0] for t in texts])


async def test_an_empty_list_gives_no_vectors(port: EmbedderPort):
    embedded = await port.embed_passages([], scope=SCOPE)
    vectors, meta = embedded.vectors, embedded.meta
    assert vectors == ()
    assert (meta.usage.input_tokens, meta.estimated_usd) == (0, 0.0)


async def test_a_query_gives_one_valid_vector(port: EmbedderPort):
    vector = (await port.embed_query("query 5", scope=SCOPE)).vector
    assert is_valid(vector)


async def test_a_bare_string_as_passages_is_refused(port: EmbedderPort):
    with pytest.raises(TypeError, match="not one string"):
        await port.embed_passages("hello", scope=SCOPE)


async def test_a_text_with_an_unpaired_surrogate_raises_surrogate_error(port: EmbedderPort):
    with pytest.raises(SurrogateError):
        await port.embed_query("private note \ud83d", scope=SCOPE)
    with pytest.raises(SurrogateError):
        await port.embed_passages(["text 0", "private note \ud83d"], scope=SCOPE)


async def test_a_failing_port_still_answers_an_empty_list_without_a_call(failing: Failing):
    vectors = (await failing.port.embed_passages([], scope=SCOPE)).vectors
    assert vectors == ()
    assert failing.calls() == 0


async def test_a_failing_port_still_refuses_the_callers_mistakes_before_any_call(failing: Failing):
    with pytest.raises(TypeError, match="not one string"):
        await failing.port.embed_passages("hello", scope=SCOPE)
    with pytest.raises(SurrogateError):
        await failing.port.embed_passages(["text 0", "private note \ud83d"], scope=SCOPE)
    with pytest.raises(SurrogateError):
        await failing.port.embed_query("private note \ud83d", scope=SCOPE)
    assert failing.calls() == 0


async def test_a_failing_port_raises_llm_unavailable_for_a_call(failing: Failing):
    with pytest.raises(LlmUnavailableError):
        await failing.port.embed_passages(["text 0"], scope=SCOPE)
    with pytest.raises(LlmUnavailableError):
        await failing.port.embed_query("query 0", scope=SCOPE)
    assert failing.calls() == 2


async def test_every_vector_column_in_the_schema_has_the_port_width():
    widths = {
        int(n)
        for path in sorted(SQL_DIR.glob("*.sql"))
        for n in re.findall(r"\bvector\((\d+)\)", path.read_text(encoding="utf-8"))
    }
    assert widths == {EMBEDDING_DIM}


# HashEmbedder


async def test_hash_vector_is_the_same_for_the_same_text_and_has_length_one():
    first = hash_vector("배포는 금요일에 하지 않는다")
    assert first == hash_vector("배포는 금요일에 하지 않는다")
    assert math.isclose(math.sqrt(sum(v * v for v in first)), 1.0)


async def test_hash_vector_is_pinned_so_it_is_the_same_in_every_process():
    """hash() is salted per process; SHA-256 is not. A golden value catches a switch to anything that varies."""
    vector = hash_vector("deploys freeze on fridays")
    assert {slot: round(v, 6) for slot, v in enumerate(vector) if v} == HASH_GOLDEN


async def test_hash_vectors_of_texts_sharing_terms_are_closer_than_of_texts_sharing_none():
    def cosine(a: str, b: str) -> float:
        return sum(x * y for x, y in zip(hash_vector(a), hash_vector(b), strict=True))

    assert cosine("deploys freeze on fridays", "deploys freeze on thursdays") > cosine(
        "deploys freeze on fridays", "lunch menu for tuesday"
    )


async def test_hash_vector_of_a_text_without_terms_is_a_fixed_unit_vector():
    assert hash_vector("") == hash_vector(" !? ") == tuple(unit(0))


async def test_hash_embedder_names_its_model_for_both_kinds():
    fake = HashEmbedder()
    assert (fake.passage_model, fake.query_model) == ("hash-1024", "hash-1024")


async def test_hash_embedder_fails_like_the_real_port_when_told_to():
    fake = HashEmbedder(fail_with="llm_rate_limited")
    with pytest.raises(LlmUnavailableError) as e:
        await fake.embed_passages(["a"], scope=SCOPE)
    assert e.value.reason == "llm_rate_limited"
    assert fake.calls == [("passages", 1)]


# Solar: requests


async def test_passages_and_queries_go_to_their_own_model_at_the_embeddings_endpoint():
    script = Script(ok([unit(0)]), ok([unit(1)], model=QUERY))
    solar, _ = embedder(script, base_url="https://api.example.test/v1/")
    await solar.embed_passages(["a passage"], scope=SCOPE)
    await solar.embed_query("a query", scope=SCOPE)
    assert [s.url for s in script.sent] == ["https://api.example.test/v1/embeddings"] * 2
    assert [s.body for s in script.sent] == [
        {"model": PASSAGE, "input": ["a passage"]},
        {"model": QUERY, "input": ["a query"]},
    ]
    assert script.sent[0].headers["Authorization"] == "Bearer test-key"


async def test_more_inputs_than_a_batch_are_sent_in_batches_with_one_ledger_row_each():
    script = Script(echo, echo)
    solar, r = embedder(script)
    texts = [f"text {i}" for i in range(101)]
    embedded = await solar.embed_passages(texts, scope=SCOPE, record_id=42)
    vectors, meta = embedded.vectors, embedded.meta
    assert [len(inputs(s.body)) for s in script.sent] == [100, 1]
    assert vectors == tuple(tuple(unit(i)) for i in range(101))
    assert [(row.purpose, row.record_id, row.usage.input_tokens, row.usage.output_tokens) for row in r.rows] == [
        ("embed", 42, 100, 0),
        ("embed", 42, 1, 0),
    ]
    assert meta.usage == TokenUsage(101, 0)
    assert meta.estimated_usd == r.rows[0].estimated_usd + r.rows[1].estimated_usd


async def test_the_batch_size_is_followed():
    script = Script(echo, echo, echo)
    solar, _ = embedder(script, batch_size=2)
    await solar.embed_passages([f"text {i}" for i in range(5)], scope=SCOPE)
    assert [len(inputs(s.body)) for s in script.sent] == [2, 2, 1]


@pytest.mark.parametrize("size", [0, 101], ids=["below-one", "above-the-provider-limit"])
def test_a_batch_size_outside_what_the_provider_takes_is_refused(size: int):
    with pytest.raises(ValueError, match=f"batch_size must be within 1..100, got {size}"):
        embedder(Script(), batch_size=size)


async def test_the_batch_size_defaults_to_the_most_the_provider_takes():
    script = Script(echo, echo)
    solar = SolarEmbedder(
        EmbedSettings(UpstageEndpoint(API_KEY)), calls=rig(script, now=NOW).calls, prompt_hmac=PROMPT_HMAC
    )
    await solar.embed_passages([f"text {i}" for i in range(101)], scope=SCOPE)
    assert [len(inputs(s.body)) for s in script.sent] == [100, 1]


def test_the_embedding_models_are_solar_embedding_2():
    solar, _ = embedder(Script())
    assert (solar.passage_model, solar.query_model) == ("solar-embedding-2-passage", "solar-embedding-2-query")


async def test_more_tokens_than_one_request_allows_are_sent_in_batches():
    def text(i: int, length: int) -> str:
        return f"{'x' * (length - 2)} {i}"

    script = Script(echo, echo, echo, echo)
    solar, _ = embedder(script)
    half = EMBED_MAX_REQUEST_TOKENS // 2
    vectors = (await solar.embed_passages([text(0, half), text(1, half), text(2, half + 1), text(3, half)], scope=SCOPE)).vectors
    # One token per character: two halves fill a request exactly, and one more character starts the next.
    assert [len(inputs(s.body)) for s in script.sent] == [2, 1, 1]
    assert vectors == tuple(tuple(unit(i)) for i in range(4))


async def test_texts_are_sent_in_nfc_so_the_text_sent_is_the_text_the_cache_key_hashes():
    composed, decomposed = "배포 0", "\u1107\u1162\u1111\u1169 0"
    assert embed_text_hmac(b"k", composed) == embed_text_hmac(b"k", decomposed)
    script = Script(echo, echo, echo)
    solar, _ = embedder(script)
    await solar.embed_passages([composed], scope=SCOPE)
    await solar.embed_passages([decomposed], scope=SCOPE)
    await solar.embed_query(decomposed, scope=SCOPE)
    assert [inputs(s.body) for s in script.sent] == [[composed]] * 3
    assert script.sent[0].raw == script.sent[1].raw


async def test_korean_text_is_sent_as_utf_8_not_as_escapes():
    """An escaped Hangul syllable is six characters, so ensure_ascii would also grow the reservation six-fold."""
    script = Script(echo)
    solar, _ = embedder(script)
    await solar.embed_query("배포 0", scope=SCOPE)
    assert "배포 0".encode() in script.sent[0].raw
    assert b"\\u" not in script.sent[0].raw


async def test_a_surrogate_in_a_later_text_fails_before_any_batch_is_sent():
    script = Script(echo)
    solar, r = embedder(script, batch_size=1)
    with pytest.raises(SurrogateError) as e:
        await solar.embed_passages(["text 0", "text 1", "private note \ud83d"], scope=SCOPE)
    assert "private" not in repr(e.value.args)
    assert (script.sent, r.rows) == ([], [])


# Solar: answers


async def test_vectors_are_put_in_input_order_by_their_index():
    solar, _ = embedder(Script(ok([unit(2), unit(0), unit(1)], indexes=[2, 0, 1])))
    vectors = (await solar.embed_passages(["a", "b", "c"], scope=SCOPE)).vectors
    assert vectors == (tuple(unit(0)), tuple(unit(1)), tuple(unit(2)))


async def test_the_ledger_row_records_the_reported_tokens_and_their_cost():
    solar, r = embedder(Script(ok([unit(0)], usage={"prompt_tokens": 1000, "total_tokens": 1000})))
    meta = (await solar.embed_passages(["a passage"], scope=SCOPE, record_id=7)).meta
    (row,) = r.rows
    assert row == LedgerRow(
        scope=ScopeRef("org-1", "team", "team-a"),
        record_id=7,
        model=PASSAGE,
        purpose="embed",
        usage=TokenUsage(input_tokens=1000, output_tokens=0),
        estimated_usd=0.00002,
        price_table_id="solar-embedding-2/list",
        prompt_hmac=PROMPT_HMAC(b'{"model": "solar-embedding-2-passage", "input": ["a passage"]}'),
    )
    assert (meta.model, meta.usage, meta.estimated_usd) == (PASSAGE, TokenUsage(1000, 0), 0.00002)


async def test_without_a_usage_block_the_cost_is_estimated_from_the_request_length():
    solar, r = embedder(Script(ok([unit(0)])))
    await solar.embed_passages(["a passage"], scope=SCOPE)
    (row,) = r.rows
    # One token per character of '{"model": "solar-embedding-2-passage", "input": ["a passage"]}'.
    assert (row.usage.input_tokens, row.usage.is_estimate) == (62, True)


@pytest.mark.parametrize(
    "prompt_tokens",
    [True, -1, "12", EMBED_MAX_REQUEST_TOKENS + 1, 2**31, 10**15, 10**400],
    ids=["bool", "negative", "string", "past-request-limit", "past-int4", "huge", "past-float"],
)
async def test_unusable_prompt_tokens_are_charged_as_the_estimate(prompt_tokens: object):
    solar, r = embedder(Script(ok([unit(0)], usage={"prompt_tokens": prompt_tokens})))
    vectors = (await solar.embed_passages(["a passage"], scope=SCOPE)).vectors
    assert vectors == (tuple(unit(0)),)
    (row,) = r.rows
    assert (row.usage.input_tokens, row.usage.is_estimate) == (62, True)
    assert r.budget.spent_usd == row.estimated_usd > 0


async def test_prompt_tokens_at_the_request_limit_are_taken_as_reported():
    usage = {"prompt_tokens": EMBED_MAX_REQUEST_TOKENS}
    solar, r = embedder(Script(ok([unit(0)], usage=usage)))
    await solar.embed_passages(["a passage"], scope=SCOPE)
    assert (r.rows[0].usage.input_tokens, r.rows[0].usage.is_estimate) == (EMBED_MAX_REQUEST_TOKENS, False)


async def test_an_empty_model_id_is_recorded_as_the_configured_model():
    solar, r = embedder(Script(ok([unit(0)], model="")))
    meta = (await solar.embed_passages(["a"], scope=SCOPE)).meta
    assert r.rows[0].model == meta.model == PASSAGE


async def test_batches_answered_by_different_models_are_refused_after_each_is_paid():
    script = Script(ok([unit(0)]), ok([unit(1)], model="solar-embedding-2-passage-251201"))
    solar, r = embedder(script, batch_size=1)
    with pytest.raises(LlmUnavailableError) as e:
        await solar.embed_passages(["text 0", "text 1"], scope=SCOPE)
    assert e.value.reason == "invalid_response"
    assert "different models" in str(e.value)
    assert len(r.rows) == 2


async def test_a_middle_batch_answered_by_another_model_is_refused():
    other = "solar-embedding-2-passage-251201"
    script = Script(ok([unit(0)]), ok([unit(1)], model=other), ok([unit(2)]))
    solar, r = embedder(script, batch_size=1)
    with pytest.raises(LlmUnavailableError) as e:
        await solar.embed_passages(["text 0", "text 1", "text 2"], scope=SCOPE)
    assert e.value.reason == "invalid_response"
    assert other in str(e.value)
    assert len(r.rows) == 3


async def test_an_answer_from_another_model_is_recorded_under_that_model_and_warned_once(caplog: pytest.LogCaptureFixture):
    other = "solar-embedding-2-passage-251201"
    script = Script(ok([unit(0)], model=other), ok([unit(0)], model=other))
    solar, r = embedder(script)
    with caplog.at_level(logging.WARNING):
        await solar.embed_passages(["a"], scope=SCOPE)
        meta = (await solar.embed_passages(["b"], scope=SCOPE)).meta
    assert [row.model for row in r.rows] == [other] * 2
    assert meta.model == other
    assert [r.getMessage() for r in caplog.records if other in r.getMessage()] == [
        f"Embedding answered with model {other!r}, not the pinned {PASSAGE!r}"
    ]


@pytest.mark.parametrize(
    ("response", "problem"),
    [
        (HttpResponse(200, {}, b"not json"), "envelope:"),
        (ok([], raw={"object": "list"}), "envelope: no data list"),
        (ok([unit(0)]), "1 embeddings for 2 inputs"),
        (ok([unit(0), unit(1)], indexes=[0, 0]), "an embedding without its own index within the inputs"),
        (ok([unit(0), unit(1)], indexes=[0, 2]), "an embedding without its own index within the inputs"),
        (ok([unit(0), unit(1)], indexes=[0, True]), "an embedding without its own index within the inputs"),
        (ok([unit(0), [1.0] * (EMBEDDING_DIM - 1)]), "embedding 1 has 1023 values, not 1024"),
        (ok([unit(0), [1.0] * (EMBEDDING_DIM + 1)]), "embedding 1 has 1025 values, not 1024"),
        (ok([unit(0), [*unit(0)[:-1], "0.5"]]), "embedding 1 value 1023 is not a number float32 can hold"),
        (ok([unit(0), [*unit(0)[:-1], True]]), "embedding 1 value 1023 is not a number float32 can hold"),
        (ok([unit(0), [*unit(0)[:-1], 10**400]]), "embedding 1 value 1023 is not a number float32 can hold"),
        (ok([unit(0), [*unit(0)[:-1], 1e39]]), "embedding 1 value 1023 is not a number float32 can hold"),
        (ok([unit(0), [*unit(0)[:-1], -1e39]]), "embedding 1 value 1023 is not a number float32 can hold"),
        (ok([unit(0), [0.0] * EMBEDDING_DIM]), "embedding 1 is all zeros once stored as float32"),
        (ok([unit(0), [1e-50] * EMBEDDING_DIM]), "embedding 1 is all zeros once stored as float32"),
        (ok([unit(0), [1e-30] * EMBEDDING_DIM]), "embedding 1 has a squared length outside float32's normal range"),
        (ok([unit(0), [1e18] * EMBEDDING_DIM]), "embedding 1 has a squared length outside float32's normal range"),
        (HttpResponse(200, {}, b"[" * 200_000), "envelope: RecursionError"),
    ],
    ids=[
        "not-json",
        "no-data",
        "count",
        "repeated-index",
        "index-out-of-range",
        "bool-index",
        "short",
        "long",
        "string",
        "bool",
        "int-past-float",
        "past-float32",
        "past-float32-negative",
        "zero",
        "zero-as-float32",
        "too-short-to-compare",
        "too-long-to-compare",
        "too-deep",
    ],
)
async def test_an_unreadable_answer_fails_as_invalid_response_and_is_still_charged(response: HttpResponse, problem: str):
    solar, r = embedder(Script(response))
    with pytest.raises(LlmUnavailableError) as e:
        await solar.embed_passages(["a", "b"], scope=SCOPE)
    assert e.value.reason == "invalid_response"
    assert problem in str(e.value)
    (row,) = r.rows
    assert row.usage.is_estimate
    assert r.budget.spent_usd == row.estimated_usd > 0


async def test_a_nan_in_a_vector_is_unreadable():
    body = b'{"data": [{"index": 0, "embedding": [NaN' + b", 0.0" * (EMBEDDING_DIM - 1) + b"]}]}"
    solar, _ = embedder(Script(HttpResponse(200, {}, body)))
    with pytest.raises(LlmUnavailableError) as e:
        await solar.embed_query("q", scope=SCOPE)
    assert e.value.reason == "invalid_response"


# Solar: failures


async def test_a_429_is_retried_and_then_answered():
    script = Script(HttpResponse(429, {}, b""), ok([unit(0)], model=QUERY))
    solar, r = embedder(script)
    vector = (await solar.embed_query("q", scope=SCOPE)).vector
    assert vector == tuple(unit(0))
    assert r.sleeps == [1.0]
    assert len(r.rows) == 1


async def test_429s_past_the_retries_fail_as_rate_limited_and_cost_nothing():
    solar, r = embedder(Script(*[HttpResponse(429, {}, b"")] * 4))
    with pytest.raises(LlmUnavailableError) as e:
        await solar.embed_query("q", scope=SCOPE)
    assert e.value.reason == "llm_rate_limited"
    assert r.sleeps == [1.0, 2.0, 4.0]
    assert r.rows == []


async def test_an_error_status_fails_as_llm_error_and_costs_nothing():
    solar, r = embedder(Script(HttpResponse(401, {}, b'{"error": "bad key"}')))
    with pytest.raises(LlmUnavailableError) as e:
        await solar.embed_query("q", scope=SCOPE)
    assert (e.value.reason, str(e.value)) == ("llm_error", "llm_error: HTTP 401")
    assert r.rows == []


async def test_an_error_body_that_quotes_the_input_is_not_logged(caplog: pytest.LogCaptureFixture):
    body = b'{"error": {"message": "input too long: private note"}}'
    solar, _ = embedder(Script(HttpResponse(400, {}, body)))
    with caplog.at_level(logging.WARNING), pytest.raises(LlmUnavailableError):
        await solar.embed_query("private note", scope=SCOPE)
    assert [r.getMessage() for r in caplog.records] == [f"Embedding HTTP 400 ({len(body)}-byte body); not charged"]


async def test_a_redirect_status_fails_as_llm_error():
    """urllib_transport turns a 3xx into this response instead of following it; see the LLM's redirect test."""
    solar, r = embedder(Script(HttpResponse(302, {"Location": "https://elsewhere.test/"}, b"")))
    with pytest.raises(LlmUnavailableError) as e:
        await solar.embed_query("q", scope=SCOPE)
    assert e.value.reason == "llm_error"
    assert r.rows == []


@pytest.fixture(params=[301, 302, 303, 307, 308])
def redirecting_api(request: pytest.FixtureRequest) -> Iterator[RedirectServers]:
    with serving_redirects(request.param) as servers:
        yield servers


async def test_a_real_redirect_is_not_followed_so_the_key_stays_on_base_url(redirecting_api: RedirectServers):
    """The real transport, against local servers: a 3xx fails the call and the other host gets nothing."""
    transport = HttpTransport(max_connections=4)
    try:
        solar, _ = embedder(transport, base_url=f"http://127.0.0.1:{redirecting_api.api_port}/v1")
        with pytest.raises(LlmUnavailableError) as e:
            await solar.embed_query("q", scope=SCOPE)
    finally:
        await transport.aclose()
    assert e.value.reason == "llm_error"
    assert redirecting_api.seen_elsewhere == []


async def test_a_query_lost_after_sending_is_charged_the_estimate_of_its_own_payload():
    solar, r = embedder(Script(httpx2.ReadError("reset")))
    with pytest.raises(LlmUnavailableError) as e:
        await solar.embed_query("q", scope=SCOPE)
    assert e.value.reason == "llm_error"
    (row,) = r.rows
    # One token per character of '{"model": "solar-embedding-2-query", "input": ["q"]}'.
    assert (row.model, row.usage.input_tokens, row.usage.is_estimate) == (QUERY, 52, True)
    assert r.budget.spent_usd == row.estimated_usd > 0


async def test_a_later_batch_failing_keeps_the_earlier_batch_paid_and_raises():
    solar, r = embedder(Script(echo, HttpResponse(500, {}, b"")), batch_size=1)
    with pytest.raises(LlmUnavailableError):
        await solar.embed_passages(["text 0", "text 1"], scope=SCOPE)
    assert len(r.rows) == 1


async def test_a_failing_ledger_keeps_the_vectors_and_logs_the_row_without_the_hmac(caplog: pytest.LogCaptureFixture):
    async def failing_ledger(row: LedgerRow) -> None:
        raise ConnectionError(row)

    solar, _ = embedder(Script(ok([unit(0)], model=QUERY)), ledger=failing_ledger)
    with caplog.at_level(logging.ERROR):
        vector = (await solar.embed_query("q", scope=SCOPE)).vector
    assert vector == tuple(unit(0))
    (record,) = [r for r in caplog.records if r.levelno == logging.ERROR]
    logged = record.getMessage()
    assert logged.startswith("Embedding ledger write failed: LedgerRow(scope=ScopeRef(org_id='org-1'")
    assert "prompt_hmac" not in logged
    assert logged.endswith("(ConnectionError)")


# Solar: budget


async def test_the_budget_blocks_before_sending():
    script = Script()
    solar, r = embedder(script, cap=0.0)
    with pytest.raises(LlmUnavailableError) as e:
        await solar.embed_query("q", scope=SCOPE)
    assert e.value.reason == "budget_exceeded"
    assert script.sent == []
    assert r.rows == []


async def test_one_budget_counts_the_llm_and_the_embedder_together():
    """Both clients on one API key take one PaidCalls, so the embedder's cost leaves less room for the LLM."""
    solar, r = embedder(Script(ok([unit(0)], model=QUERY, usage={"prompt_tokens": 1000})), cap=0.00002)
    llm = SolarLlm(LlmSettings(UpstageEndpoint("test-key"), budget_usd=0.00002), calls=r.calls, prompt_hmac=PROMPT_HMAC)
    await solar.embed_query("q", scope=SCOPE)
    assert r.budget.spent_usd == 0.00002
    with pytest.raises(LlmUnavailableError) as e:
        await llm.extract_claims("text", previous_text=None, scope=SCOPE)
    assert e.value.reason == "budget_exceeded"


async def test_a_price_table_without_a_band_for_now_fails_at_startup():
    ended = PriceBand("ended", None, NOW, 0.02, 0.0, 0.0)
    with pytest.raises(LookupError, match="no price band covers"):
        embedder(Script(), prices=(ended,))


# Solar: slots


def org_in_input(request: Request) -> str:
    """The org a query was started for: start_queries sends it as the query's text."""
    (org,) = inputs(request)
    return org


def query_gate() -> Gate:
    # A reported count far below the estimate, so a finished request leaves room for the next reservation.
    return Gate(org_in_input, lambda request: ok([unit(0)], model=QUERY, usage={"prompt_tokens": 1}))


async def query_for(solar: SolarEmbedder, org: str) -> object:
    """A query embedding for org, or the LlmUnavailableError or NoTimeForCallError it failed with."""
    try:
        return await solar.embed_query(org, scope=ScopeRef(org, "team", "t"))
    except (LlmUnavailableError, NoTimeForCallError) as e:
        return e


async def start_queries(tg: anyio.abc.TaskGroup, solar: SolarEmbedder, orgs: list[str], results: list[object]) -> None:
    """Starts one query per org in tg, each appending its result, and returns once every task is waiting."""

    async def one(org: str) -> None:
        results.append(await query_for(solar, org))

    for org in orgs:
        tg.start_soon(one, org)
    await anyio.wait_all_tasks_blocked()


def no_errors(results: list[object]) -> bool:
    return not any(isinstance(result, Exception) for result in results)


async def test_an_embedding_waits_for_a_free_key_slot():
    gate = query_gate()
    solar, _ = embedder(gate, cap=None, per_key=1)
    results: list[object] = []
    async with anyio.create_task_group() as tg:
        await start_queries(tg, solar, ["org-a", "org-b"], results)
        assert gate.total == 1  # org-b waits for the one key slot
        gate.blocker.release()
    assert no_errors(results)
    assert len(results) == 2


async def test_an_embedding_waits_for_a_free_slot_of_its_own_org_only():
    gate = query_gate()
    solar, _ = embedder(gate, cap=None, per_org=1)
    results: list[object] = []
    async with anyio.create_task_group() as tg:
        await start_queries(tg, solar, ["org-a", "org-a"], results)
        assert gate.total == 1  # the second org-a request waits for org-a's one slot
        await start_queries(tg, solar, ["org-b"], results)
        assert gate.in_flight == {"org-a": 1, "org-b": 1}  # org-b has a slot of its own
        gate.blocker.release()
    assert no_errors(results)
    assert len(results) == 3


async def test_an_embedding_waiting_for_a_key_slot_holds_no_reservation():
    """With one key slot and a cap that fits one request at a time, the waiting request reserves nothing, so it is
    not refused and runs once the first is done."""
    reserved: list[float] = []
    probe: Rig

    def measuring(request: Request) -> HttpResponse:
        reserved.append(probe.budget.reserved_usd)
        return ok([unit(0)], model=QUERY)

    measured, probe = embedder(Script(measuring), cap=None)
    _ = await query_for(measured, "org-1")
    (one_request,) = reserved

    gate = query_gate()
    solar, r = embedder(gate, cap=one_request * 1.5, per_key=1)
    results: list[object] = []
    async with anyio.create_task_group() as tg:
        await start_queries(tg, solar, ["org-1", "org-2"], results)
        assert gate.total == 1
        assert r.budget.reserved_usd == pytest.approx(one_request)
        gate.blocker.release()
    assert no_errors(results)


async def test_a_request_that_waits_for_its_slot_across_a_price_change_is_priced_at_the_later_band():
    """The band is read once the request holds its slots, not when it is built: a request queued before a price change
    and sent after it is reserved, charged and logged at the later band."""
    change = NOW + timedelta(hours=1)
    prices = (PriceBand("early", None, change, 0.02, 0.0, 0.0), PriceBand("late", change, None, 0.20, 0.0, 0.0))
    now = [change - timedelta(seconds=1)]
    gate = Gate(org_in_input, lambda request: ok([unit(0)], model=QUERY, usage={"prompt_tokens": 1000}))
    solar, r = embedder(gate, cap=None, per_org=1, clock=lambda: now[0], prices=prices)
    results: list[object] = []
    async with anyio.create_task_group() as tg:
        await start_queries(tg, solar, ["org-a"], results)  # holds org-a's slot until the gate opens
        await start_queries(tg, solar, ["org-a"], results)  # has asked for org-a's slot, and waits
        now[0] = change  # the price changes while it waits
        gate.blocker.release()
    assert no_errors(results)
    assert [(row.price_table_id, row.estimated_usd) for row in r.rows] == [
        ("early", pytest.approx(1000 * 0.02 / 1e6)),
        ("late", pytest.approx(1000 * 0.20 / 1e6)),
    ]


async def test_an_llm_call_waits_for_the_key_slot_an_embedding_holds():
    """The LLM and the embedder on one API key share one PaidCalls, so they share its per-key limit."""
    llm_sent = anyio.Event()

    def answer(request: Request) -> HttpResponse:
        if "messages" in request:
            llm_sent.set()
            return HttpResponse(500, {}, b"")
        return ok([unit(0)], model=QUERY)

    gate = Gate(lambda request: "any", answer)
    solar, r = embedder(gate, cap=None, per_key=1)
    llm = SolarLlm(LlmSettings(UpstageEndpoint("test-key"), budget_usd=None), calls=r.calls, prompt_hmac=PROMPT_HMAC)
    results: list[object] = []

    async def extract() -> None:
        try:
            await llm.extract_claims("text", previous_text=None, scope=ScopeRef("org-b", "team", "t"))
        except LlmUnavailableError as e:
            results.append(e)

    async with anyio.create_task_group() as tg:
        await start_queries(tg, solar, ["org-a"], results)
        tg.start_soon(extract)
        await anyio.wait_all_tasks_blocked()
        assert gate.total == 1  # the LLM call waits for the key slot the embedding holds
        gate.blocker.release()
    assert llm_sent.is_set()
    assert [type(result) for result in results] == [EmbeddedQuery, LlmUnavailableError]


# The minimum time an embedding needs, and a cancel through the client


async def test_an_embedding_needs_two_seconds_before_its_requests_time_limit():
    assert EMBED_MIN_SECONDS_LEFT == 2.0


@pytest.mark.parametrize(("left", "sent"), [(1.5, False), (2.5, True)], ids=["short", "enough"])
async def test_an_embedding_is_sent_only_with_its_minimum_time_left(left: float, sent: bool):
    script = Script(ok([unit(0)], model=QUERY))
    solar, r = embedder(script)
    token = REQUEST_DEADLINE.set(anyio.current_time() + left)
    try:
        result = await query_for(solar, "org-1")
    finally:
        REQUEST_DEADLINE.reset(token)
    assert (len(script.sent), isinstance(result, NoTimeForCallError)) == (int(sent), not sent)
    assert len(r.rows) == int(sent)


@pytest.mark.parametrize(("written", "rows"), [(False, 0), (True, 1)], ids=["not-sent", "request-out"])
async def test_a_cancelled_query_goes_on_as_a_cancel_and_is_charged_only_with_its_request_out(written: bool, rows: int):
    solar, r = embedder(Hang(written=written))

    await cancel_when_blocked(lambda: solar.embed_query("q", scope=SCOPE))

    assert len(r.rows) == rows
    assert r.budget.reserved_usd == 0


class AnswerThenHang:
    """Answers the first request with echo and hangs on the next, once its body is written whole."""

    def __init__(self) -> None:
        self._answered = False

    async def __call__(
        self, url: str, headers: Mapping[str, str], body: bytes, timeout: float, *, on_sent: Callable[[], None]
    ) -> HttpResponse:
        on_sent()
        if not self._answered:
            self._answered = True
            return echo(json.loads(body))
        await anyio.sleep_forever()
        raise AssertionError("sleep_forever returned")


async def test_a_cancel_during_a_later_batch_keeps_the_earlier_rows_and_charges_the_batch_that_was_out():
    """Batch 1 was answered and is in the ledger; batch 2 was out when the cancel came, so it is charged its estimate;
    batch 3 was never sent."""
    solar, r = embedder(AnswerThenHang(), batch_size=1)

    await cancel_when_blocked(lambda: solar.embed_passages(["text 0", "text 1", "text 2"], scope=SCOPE))

    assert [row.usage.is_estimate for row in r.rows] == [False, True]
    assert r.budget.reserved_usd == 0


@pytest.mark.parametrize(
    ("value", "field"),
    [
        (EmbeddedPassages((), EmbedCallMeta("m", TokenUsage(0, 0), 0.0)), "vectors"),
        (EmbeddedQuery((1.0,), EmbedCallMeta("m", TokenUsage(0, 0), 0.0)), "vector"),
        (EmbedCallMeta("m", TokenUsage(0, 0), 0.0), "usage"),
    ],
    ids=["passages", "query", "meta"],
)
async def test_the_port_values_are_frozen(value: object, field: str):
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(value, field, None)
