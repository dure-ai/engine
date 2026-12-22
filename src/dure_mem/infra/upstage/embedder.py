"""Solar Embedding 2 behind EmbedderPort.

SolarEmbedder sends the texts in NFC, the form embed_text_hmac hashes, to the embeddings endpoint, inside a JSON
request body. It cuts them into requests of at most settings.batch_size inputs and at most EMBED_MAX_REQUEST_TOKENS
characters of text, one character counted as one token; a single text longer than that is sent alone, for the
provider to refuse. Each request is one paid call through PaidCalls, the same step as a SolarLlm call, and writes one
ledger row with purpose "embed". Passing SolarLlm's PaidCalls makes both clients on one API key count against one
cap and one per-key limit.

When a later batch fails, the earlier batches are paid and in the ledger, and the call still raises: the port returns
all the vectors or none.
"""

import json
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import cast

from dure_mem.config import EMBED_MAX_REQUEST_TOKENS, EMBED_PASSAGE_MODEL, EMBED_QUERY_MODEL, EmbedSettings
from dure_mem.domain.models import ScopeRef
from dure_mem.domain.text_norm import nfc
from dure_mem.domain.vectors import vector_problem
from dure_mem.errors import LlmUnavailableError
from dure_mem.infra.upstage.model_ids import ModelIdWarnings
from dure_mem.infra.upstage.paid_call import Endpoint, Paid, PaidCalls, paid_request
from dure_mem.infra.upstage.pricing import EMBED_PRICES, reported_count
from dure_mem.infra.upstage.transport import Unreadable
from dure_mem.ports.embedder import EMBEDDING_DIM, EmbedCallMeta, EmbeddedPassages, EmbeddedQuery, Vector
from dure_mem.ports.ledger import TokenUsage

# An embedding request with less time than this left before its request's time limit is not sent. An embedding
# answers well within it.
MIN_SECONDS_LEFT = 2.0


@dataclass(frozen=True)
class Embedded:
    """A 200 with one valid vector for each input, in input order."""

    vectors: tuple[Vector, ...] = field(repr=False)
    model_id: str | None
    usage: TokenUsage  # as reported, or the request's estimate when the response has no usable prompt_tokens


def _vector(value: object) -> Vector | str:
    """value as a Vector, or why it is not one by vector_problem, the rule the store applies too."""
    problem = vector_problem(value, EMBEDDING_DIM)
    if problem is not None:
        return problem
    return tuple(float(item) for item in cast("Sequence[int | float]", value))


def _one_model(models: Sequence[str]) -> str:
    """The one model every batch of a call was answered by.

    A call answered by one model other than the pinned one is only warned about (ModelIdWarnings): its vectors are
    still comparable with each other, and the meta names the model they came from. Batches that name different models
    are refused, because one call's vectors would then belong to two models. Every batch is paid and in the ledger by
    the time this runs.
    """
    distinct = sorted(set(models))
    if len(distinct) > 1:
        raise LlmUnavailableError("invalid_response", f"batches answered by different models: {', '.join(distinct)}")
    return distinct[0]


def _input_tokens(value: object) -> int | None:
    """Input tokens from the response's usage block. An embedding has no output tokens, so only prompt_tokens counts.

    The count is read by reported_count, the chat reader's rule, bounded by the most one request can hold.
    """
    match value:
        case {"prompt_tokens": object() as raw}:
            return reported_count(raw, EMBED_MAX_REQUEST_TOKENS)
        case _:
            return None


def read_embeddings_200(body: bytes, *, count: int, estimate: TokenUsage) -> Embedded | Unreadable:
    """The reader for an embeddings 200 body sent with count inputs, charged at estimate when it reports no usable
    count.

    Each item names the input it belongs to by its index, so the vectors are put in input order by index, not by
    their place in the list.
    """
    try:
        out = json.loads(body)
    except ValueError as e:
        return Unreadable(f"envelope: {e}")
    envelope = cast("dict[str, object]", out) if isinstance(out, dict) else {}
    data = envelope.get("data")
    if not isinstance(data, list):
        return Unreadable("envelope: no data list")
    items = cast("list[object]", data)
    if len(items) != count:
        return Unreadable(f"{len(items)} embeddings for {count} inputs")
    by_index: dict[int, Vector] = {}
    for item in items:
        entry = cast("dict[str, object]", item) if isinstance(item, dict) else {}
        index = entry.get("index")
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < count or index in by_index:
            return Unreadable("an embedding without its own index within the inputs")
        vector = _vector(entry.get("embedding"))
        if isinstance(vector, str):
            return Unreadable(f"embedding {index} {vector}")
        by_index[index] = vector
    model_id = envelope.get("model")
    tokens = _input_tokens(envelope.get("usage"))
    return Embedded(
        vectors=tuple(by_index[i] for i in range(count)),
        model_id=model_id if isinstance(model_id, str) and model_id else None,
        usage=estimate if tokens is None else TokenUsage(tokens, 0),
    )


class SolarEmbedder:
    """EmbedderPort on Upstage Solar Embedding 2."""

    def __init__(self, settings: EmbedSettings, *, calls: PaidCalls, prompt_hmac: Callable[[bytes], bytes]) -> None:
        """calls is the PaidCalls that SolarLlm uses on the same API key, so both clients count against one cap and
        one per-key limit. prompt_hmac is the keyed hash of a request body, so the texts themselves are never
        stored."""
        self._endpoint = Endpoint(
            name="Embedding",
            url=settings.base_url.rstrip("/") + "/embeddings",
            headers={"Authorization": f"Bearer {settings.api_key}", "Content-Type": "application/json"},
            timeout=settings.timeout,
            prices=EMBED_PRICES,
            min_seconds_left=MIN_SECONDS_LEFT,
        )
        _ = calls.band_now(self._endpoint.prices)
        self._settings = settings
        self._calls = calls
        self._prompt_hmac = prompt_hmac
        self._model_id_warnings = {
            model: ModelIdWarnings(model, "Embedder") for model in (EMBED_PASSAGE_MODEL, EMBED_QUERY_MODEL)
        }

    @property
    def passage_model(self) -> str:
        return EMBED_PASSAGE_MODEL

    @property
    def query_model(self) -> str:
        return EMBED_QUERY_MODEL

    async def embed_passages(
        self, texts: Sequence[str], *, scope: ScopeRef, record_id: int | None = None
    ) -> EmbeddedPassages:
        if isinstance(texts, str):
            # A str is a sequence of its characters, and each one would be sent and paid for as an input.
            raise TypeError("texts must be a sequence of texts, not one string")
        # Every text is normalized before the first request, so a bad one raises before any batch is paid for.
        sent = [nfc(text) for text in texts]
        batches = [await self._call(self.passage_model, batch, scope, record_id) for batch in self._batches(sent)]
        if not batches:
            return EmbeddedPassages((), EmbedCallMeta(self.passage_model, TokenUsage(0, 0), 0.0))
        usage = TokenUsage(
            sum(b.usage.input_tokens for b in batches), 0, is_estimate=any(b.usage.is_estimate for b in batches)
        )
        return EmbeddedPassages(
            tuple(vector for b in batches for vector in b.answer.vectors),
            EmbedCallMeta(_one_model([b.model for b in batches]), usage, sum(b.estimated_usd for b in batches)),
        )

    async def embed_query(self, text: str, *, scope: ScopeRef) -> EmbeddedQuery:
        paid = await self._call(self.query_model, [nfc(text)], scope, None)
        (vector,) = paid.answer.vectors
        return EmbeddedQuery(vector, EmbedCallMeta(paid.model, paid.usage, paid.estimated_usd))

    def _batches(self, texts: list[str]) -> Iterator[list[str]]:
        """texts in order, cut into requests within both of the provider's limits.

        Tokens are counted as one per character of the texts. The budget reserves one token per character of the
        whole JSON payload, so it holds a little more than this count. Neither is a bound, so a request close to the
        limit can still be refused, and a single text over the limit is sent alone for the provider to refuse.
        """
        batch: list[str] = []
        tokens = 0
        for text in texts:
            if batch and (len(batch) == self._settings.batch_size or tokens + len(text) > EMBED_MAX_REQUEST_TOKENS):
                yield batch
                batch, tokens = [], 0
            batch.append(text)
            tokens += len(text)
        if batch:
            yield batch

    async def _call(self, model: str, texts: Sequence[str], scope: ScopeRef, record_id: int | None) -> Paid[Embedded]:
        request = paid_request(
            self._endpoint,
            json.dumps({"model": model, "input": list(texts)}, ensure_ascii=False),
            scope=scope,
            record_id=record_id,
            purpose="embed",
            model=model,
            max_output_tokens=0,
            prompt_hmac=self._prompt_hmac,
        )
        paid = await self._calls.run(
            request, partial(read_embeddings_200, count=len(texts), estimate=request.estimate)
        )
        self._model_id_warnings[model].note(paid.model)
        return paid
