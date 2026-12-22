"""EmbedderPort without network: a vector made from the text's index terms, for tests and offline runs."""

import hashlib
import math
from collections.abc import Sequence

from dure_mem.domain.models import ScopeRef
from dure_mem.domain.terms import index_terms
from dure_mem.domain.text_norm import nfc
from dure_mem.errors import LlmFailureReason, LlmUnavailableError
from dure_mem.ports.embedder import EMBEDDING_DIM, EmbedCallMeta, EmbeddedPassages, EmbeddedQuery, Vector
from dure_mem.ports.ledger import TokenUsage

HASH_MODEL = "hash-1024"
_FREE = EmbedCallMeta(HASH_MODEL, TokenUsage(0, 0), 0.0)

# A text with no terms still needs a vector of length 1: a zero vector has no cosine distance to anything.
_NO_TERMS: Vector = (1.0,) + (0.0,) * (EMBEDDING_DIM - 1)


def hash_vector(text: str) -> Vector:
    """The unit vector of text's index terms by feature hashing: each term adds its count, with a sign, to one of
    EMBEDDING_DIM slots. Texts that share terms point the same way, so a nearest-neighbour test can tell them apart
    from texts that share none.

    The slot and sign come from SHA-256, not hash(), so the vector is the same in every process.
    """
    values = [0.0] * EMBEDDING_DIM
    for term, count in index_terms(text).items():
        digest = hashlib.sha256(term.encode()).digest()
        slot = int.from_bytes(digest[:4], "big") % EMBEDDING_DIM
        values[slot] += count if digest[4] & 1 else -count
    norm = math.sqrt(sum(v * v for v in values))
    # Terms can cancel out in one slot, so a text with terms can still sum to zero.
    return _NO_TERMS if norm == 0 else tuple(v / norm for v in values)


class HashEmbedder:
    """Embeds with hash_vector for both passages and queries. Set `fail_with` to make every call fail like the real
    port.

    It checks its input in the real adapter's order, so a pipeline tested on it sees the same errors: a bare str
    raises TypeError and a surrogate raises SurrogateError, both before any call, and an empty list makes no call.
    Only a call is recorded in `calls`, and only a call fails with `fail_with`.
    """

    passage_model = HASH_MODEL
    query_model = HASH_MODEL

    def __init__(self, *, fail_with: LlmFailureReason | None = None) -> None:
        self._fail_with: LlmFailureReason | None = fail_with
        self.calls: list[tuple[str, int]] = []  # (method, number of texts)

    def _call(self, method: str, texts: list[str]) -> tuple[Vector, ...]:
        self.calls.append((method, len(texts)))
        if self._fail_with is not None:
            # A new exception each time: re-raising one object grows its traceback with every raise.
            raise LlmUnavailableError(self._fail_with, "fake")
        return tuple(hash_vector(t) for t in texts)

    async def embed_passages(
        self, texts: Sequence[str], *, scope: ScopeRef, record_id: int | None = None
    ) -> EmbeddedPassages:
        if isinstance(texts, str):
            # The same refusal as SolarEmbedder, so a test on the fake finds the mistake too.
            raise TypeError("texts must be a sequence of texts, not one string")
        sent = [nfc(text) for text in texts]
        if not sent:
            return EmbeddedPassages((), _FREE)
        return EmbeddedPassages(self._call("passages", sent), _FREE)

    async def embed_query(self, text: str, *, scope: ScopeRef) -> EmbeddedQuery:
        (vector,) = self._call("query", [nfc(text)])
        return EmbeddedQuery(vector, _FREE)
