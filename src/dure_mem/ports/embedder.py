"""Embedder port: turns text into the vectors that knowledge_revisions.emb and embed_cache store."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from dure_mem.domain.models import ScopeRef
from dure_mem.ports.ledger import TokenUsage

# The width of every stored vector: vector(1024) on knowledge_revisions.emb and embed_cache.emb. A different width
# needs a migration as well as a different model.
EMBEDDING_DIM = 1024

type Vector = tuple[float, ...]


@dataclass(frozen=True)
class EmbedCallMeta:
    """What the embedding of one input list cost, summed over the requests it took. usage.is_estimate is true when any
    request's count was estimated."""

    model: str  # the model id the provider answered with, or the configured one when it named none
    usage: TokenUsage
    estimated_usd: float


@dataclass(frozen=True)
class EmbeddedPassages:
    """One vector per passage, in the order of the passages, and what embedding them cost."""

    vectors: tuple[Vector, ...] = field(repr=False)
    meta: EmbedCallMeta


@dataclass(frozen=True)
class EmbeddedQuery:
    """The vector of a search query and what embedding it cost."""

    vector: Vector = field(repr=False)
    meta: EmbedCallMeta


class EmbedderPort(Protocol):
    """Embeds stored passages and search queries with two models that share one vector space.

    Every vector has EMBEDDING_DIM finite values that float32 can hold, the precision they are stored at, and a length
    pgvector can compare (domain.vectors.vector_problem). A text is embedded in its NFC form, the form embed_text_hmac
    hashes. Two mistakes of the caller raise before any call: SurrogateError for a text with an unpaired surrogate, and
    TypeError for one str passed as texts. Bad settings are refused when the implementation is built. Every other
    failure of a call, whatever the provider answers, raises LlmUnavailableError, the same error as the LLM port, so
    the pipeline sends the record to judging_pending in one place; a call refused for too little time before the
    request's limit raises NoTimeForCallError, as on the LLM port. Call it outside any database write transaction: a
    call can wait on the network for a long time.
    """

    @property
    def passage_model(self) -> str:
        """The model of embed_passages. Stored with each vector, so a vector is only compared with its own model's."""
        ...

    @property
    def query_model(self) -> str:
        """The model of embed_query, whose vectors are compared with passage_model vectors."""
        ...

    async def embed_passages(
        self, texts: Sequence[str], *, scope: ScopeRef, record_id: int | None = None
    ) -> EmbeddedPassages:
        """One vector per text, in the order of texts. An empty list makes no call."""
        ...

    async def embed_query(self, text: str, *, scope: ScopeRef) -> EmbeddedQuery:
        """The vector of a search query."""
        ...
