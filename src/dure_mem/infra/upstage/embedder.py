"""Solar Embedding 2 behind EmbedderPort.

SolarEmbedder sends the texts in NFC, the form embed_text_hmac hashes, to the embeddings endpoint, inside a JSON
request body. It cuts them into requests of at most batch_size inputs and at most EMBED_MAX_REQUEST_TOKENS
characters of text, one character counted as one token; a single text longer than that is sent alone, for the
provider to refuse. Each request is one paid call through PaidCalls, the same step as a SolarLlm call, and writes one
ledger row with purpose "embed". Passing SolarLlm's PaidCalls makes both clients on one API key count against one
cap and one per-key limit.

When a later batch fails, the earlier batches are paid and in the ledger, and the call still raises: the port returns
all the vectors or none.

The reader runs on the event loop: about 28 ms for a full batch (100 texts of 1024 values), 10 ms of it json.loads.
It is pure and bounded by the batch size, and a worker thread would add a point where a cancel can land between a paid
200 and its charge.
"""

import json
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import cast

from dure_mem.config import EMBED_MIN_SECONDS_LEFT, EmbedSettings
from dure_mem.domain.models import ScopeRef
from dure_mem.domain.text_norm import nfc, nfc_texts
from dure_mem.domain.vectors import vector_problem
from dure_mem.errors import LlmUnavailableError
from dure_mem.infra.upstage.model_ids import ModelIdWarnings
from dure_mem.infra.upstage.paid_call import Endpoint, Paid, PaidCalls, paid_request
from dure_mem.infra.upstage.pricing import EMBED_PRICES, PriceBand, reported_count
from dure_mem.infra.upstage.transport import Unreadable, json_envelope, reported_model_id
from dure_mem.ports.embedder import EMBEDDING_DIM, EmbedCallMeta, EmbeddedPassages, EmbeddedQuery, Vector
from dure_mem.ports.ledger import TokenUsage

CLIENT_NAME = "Embedding"  # in log lines

# The provider takes at most this many inputs in one embeddings request.
EMBED_MAX_BATCH = 100
# The provider takes at most this many tokens, summed over the inputs, in one embeddings request.
EMBED_MAX_REQUEST_TOKENS = 204_800
# The two embedding models. They are not settings: the stored vectors belong to the passage model, so moving to
# another model needs a migration.
EMBED_PASSAGE_MODEL = "solar-embedding-2-passage"
EMBED_QUERY_MODEL = "solar-embedding-2-query"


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
    count."""
    fields = json_envelope(body)
    if isinstance(fields, Unreadable):
        return fields
    vectors = _vectors_in_order(fields.get("data"), count)
    if isinstance(vectors, Unreadable):
        return vectors
    tokens = _input_tokens(fields.get("usage"))
    return Embedded(
        vectors=vectors,
        model_id=reported_model_id(fields.get("model")),
        usage=estimate if tokens is None else TokenUsage(tokens, 0),
    )


def _vectors_in_order(data: object, count: int) -> tuple[Vector, ...] | Unreadable:
    """One valid vector per input, from the response's data list. Each item names the input it belongs to by its
    index, so the vectors are put in input order by index, not by their place in the list."""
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
    return tuple(by_index[i] for i in range(count))


class SolarEmbedder:
    """EmbedderPort on Upstage Solar Embedding 2."""

    def __init__(
        self,
        settings: EmbedSettings,
        *,
        calls: PaidCalls,
        prompt_hmac: Callable[[bytes], bytes],
        prices: tuple[PriceBand, ...] = EMBED_PRICES,
        batch_size: int = EMBED_MAX_BATCH,
    ) -> None:
        """calls is the PaidCalls that SolarLlm uses on the same API key, so both clients count against one cap and
        one per-key limit; another key's is refused. prompt_hmac is the keyed hash of a request body, so the texts
        themselves are never stored. batch_size is how many inputs go in one request, at most what the provider
        takes."""
        if not 1 <= batch_size <= EMBED_MAX_BATCH:
            raise ValueError(f"batch_size must be within 1..{EMBED_MAX_BATCH}, got {batch_size}")
        calls.check_key(settings.endpoint.api_key)
        calls.check_prices_cover_now(prices)
        self._endpoint = Endpoint.under(
            settings.endpoint.base_url,
            "/embeddings",
            name=CLIENT_NAME,
            timeout=settings.timeout,
            prices=prices,
            min_seconds_left=EMBED_MIN_SECONDS_LEFT,
        )
        self._batch_size = batch_size
        self._calls = calls
        self._prompt_hmac = prompt_hmac
        self._model_id_warnings = {
            model: ModelIdWarnings(model, CLIENT_NAME) for model in (EMBED_PASSAGE_MODEL, EMBED_QUERY_MODEL)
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
        # Every text is checked before the first request, so a bad one raises before any batch is paid for.
        sent = nfc_texts(texts)
        batches = [await self._call(self.passage_model, batch, scope, record_id) for batch in self._batches(sent)]
        if not batches:
            return EmbeddedPassages((), EmbedCallMeta(self.passage_model, TokenUsage(0, 0), 0.0))
        rows = [b.row for b in batches]
        usage = TokenUsage(
            sum(r.usage.input_tokens for r in rows), 0, is_estimate=any(r.usage.is_estimate for r in rows)
        )
        return EmbeddedPassages(
            tuple(vector for b in batches for vector in b.answer.vectors),
            EmbedCallMeta(_one_model([r.model for r in rows]), usage, sum(r.estimated_usd for r in rows)),
        )

    async def embed_query(self, text: str, *, scope: ScopeRef) -> EmbeddedQuery:
        paid = await self._call(self.query_model, [nfc(text)], scope, None)
        (vector,) = paid.answer.vectors  # the reader checked one vector per input
        return EmbeddedQuery(vector, EmbedCallMeta(paid.row.model, paid.row.usage, paid.row.estimated_usd))

    def _batches(self, texts: list[str]) -> Iterator[list[str]]:
        """texts in order, cut into requests within both of the provider's limits.

        Tokens are counted as one per character of the texts. The budget reserves one token per character of the
        whole JSON payload, so it holds a little more than this count. Neither is a bound, so a request close to the
        limit can still be refused, and a single text over the limit is sent alone for the provider to refuse.
        """
        batch: list[str] = []
        tokens = 0
        for text in texts:
            if batch and (len(batch) == self._batch_size or tokens + len(text) > EMBED_MAX_REQUEST_TOKENS):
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
        paid = await self._calls.run(request, partial(read_embeddings_200, count=len(texts), estimate=request.estimate))
        self._model_id_warnings[model].note(paid.row.model)
        return paid
