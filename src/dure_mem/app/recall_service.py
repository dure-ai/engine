"""memory_recall: search the knowledge a caller may see, as it stands at one release.

One recall embeds the query first, with no connection held while the provider answers. Then one read transaction
pins the caller's current release and passes it to every statement: the keyword candidates, the vector candidates,
and the final read that the answer is built from. A release published meanwhile adds nothing the request can see, and
a revision it retracts, holds or deletes is left out by the final read, which runs last. Each item's scope is checked
once more against the caller before the answer leaves.
"""

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from types import MappingProxyType

from dure_mem.domain.access import can_see_scope, own_scope
from dure_mem.domain.models import CallerPrincipal, ScopeType
from dure_mem.domain.ranking import fuse
from dure_mem.domain.terms import index_terms
from dure_mem.domain.text_norm import SurrogateError, fold_whitespace, nfc
from dure_mem.errors import (
    DureError,
    LlmFailureReason,
    LlmUnavailableError,
    NoTimeForCallError,
    StoreAccessError,
)
from dure_mem.ports.embedder import EmbedderPort, Vector
from dure_mem.ports.store import RecalledRevision, StorePort, UnitOfWork

logger = logging.getLogger(__name__)

TOOL = "memory_recall"
MAX_QUERY_CHARS = 2000  # the query is embedded and paid for, so its length is bounded
MAX_K = 50
DEFAULT_K = 6
# How deep each candidate list goes: the largest k, so the answer for a smaller k is a prefix of the answer for a
# larger one.
CANDIDATE_DEPTH = MAX_K

# Whether a caller may send a recall again after its query embedding failed for this reason. A rate limit or a
# provider error may pass on a later try; the cost cap and an unusable answer fail the same way again.
_EMBEDDING_RETRYABLE: Mapping[LlmFailureReason, bool] = MappingProxyType(
    {"llm_rate_limited": True, "llm_error": True, "budget_exceeded": False, "invalid_response": False}
)


@dataclass(frozen=True)
class Recall:
    """The answer: the release the request read and the items, best first. abstained is derived from the items, so
    the two cannot disagree."""

    release_id: int
    items: tuple[RecalledRevision, ...]

    @property
    def abstained(self) -> bool:
        return not self.items

    def to_json(self) -> dict[str, object]:
        return {
            "release_id": self.release_id,
            "abstained": self.abstained,
            "items": [_item_json(item) for item in self.items],
        }


def _item_json(item: RecalledRevision) -> dict[str, object]:
    return {
        "knowledge_id": item.knowledge_id,
        "revision_id": item.revision_id,
        "claim_text": item.claim_text,
        "quote_text": item.quote_text,
        # The type only: the owner of a visible scope is the caller, the caller's team or the whole org.
        "scope": item.scope.scope_type,
        "conditions": [{"key": c.key, "value": c.value, "quote_text": c.quote_text} for c in item.conditions],
        "source_record_ids": list(item.source_record_ids),
        "external_source_ids": list(item.external_source_ids),
        "decision_mode": item.decision_mode,
        "canon_ahead": None,  # set only by the canon path, which the engine does not run yet
    }


async def _search(  # noqa: PLR0913 - each is a different part of one search
    uow: UnitOfWork,
    *,
    terms: tuple[str, ...],
    vector: Vector,
    model: str,
    scope_type: ScopeType | None,
    k: int,
) -> Recall:
    """One read at one release. It writes nothing, so the store may run it again on a new connection; a second run
    pins the release again and keeps nothing from the first."""
    release = await uow.releases.current_id()
    keyword = await uow.revision_search.by_terms(terms, release, scope_type=scope_type, limit=CANDIDATE_DEPTH)
    nearest = await uow.revision_search.nearest(vector, release, model=model, k=CANDIDATE_DEPTH, scope_type=scope_type)
    order = fuse([hit.revision_id for hit in keyword], [hit.revision_id for hit in nearest])
    # The final read covers every candidate, so one dropped since the searches leaves its place to the next.
    found = {row.revision_id: row for row in await uow.knowledge.recalled(order, release)}
    return Recall(release, tuple(found[i] for i in order if i in found)[:k])


class RecallService:
    def __init__(self, store: StorePort, embedder: EmbedderPort) -> None:
        self._store = store
        self._embedder = embedder

    async def recall(
        self, caller: CallerPrincipal, query: str, *, scope_type: ScopeType | None = None, k: int = DEFAULT_K
    ) -> Recall:
        """The items caller may see that best match query, at most k, from caller's own scope of scope_type when it
        is given. Raises DureError: INVALID_ARGUMENT for a blank query, NOT_ENOUGH_TIME when the request's time limit
        leaves the query embedding too little time, EMBEDDING_UNAVAILABLE when the embedding fails."""
        text = _checked_query(query)
        vector = await self._embed(caller, text)
        search = partial(
            _search,
            terms=tuple(sorted(index_terms(text))),
            vector=vector,
            model=self._embedder.passage_model,
            scope_type=scope_type,
            k=k,
        )
        return _exported(caller, await self._store.read(caller, search))

    async def _embed(self, caller: CallerPrincipal, text: str) -> Vector:
        # A query belongs to no scope; its cost is recorded against the scope of the caller who asked.
        try:
            embedded = await self._embedder.embed_query(text, scope=own_scope(caller, "personal"))
        except NoTimeForCallError as e:
            raise DureError("NOT_ENOUGH_TIME", "too little time is left to embed the query") from e
        except LlmUnavailableError as e:
            raise DureError(
                "EMBEDDING_UNAVAILABLE",
                f"the query could not be embedded ({e.reason})",
                retryable=_EMBEDDING_RETRYABLE[e.reason],
            ) from e
        return embedded.vector


def _checked_query(query: str) -> str:
    """The query in NFC, or INVALID_ARGUMENT when it cannot be encoded or has nothing but white space."""
    try:
        text = nfc(query)
    except SurrogateError:
        raise DureError("INVALID_ARGUMENT", "the query is not valid Unicode text", field="query") from None
    if fold_whitespace(text).strip() == "":
        raise DureError("INVALID_ARGUMENT", "the query is blank", field="query")
    return text


def _exported(caller: CallerPrincipal, recall: Recall) -> Recall:
    """recall, once every item is checked against caller with the domain's own scope rule. The store's SQL already
    filtered them, so an item that fails here is a bug in that filter: the call fails rather than answer with the
    rest."""
    leaked = [item.revision_id for item in recall.items if not can_see_scope(caller, item.scope)]
    if leaked:
        logger.error("recall: the store returned revisions %s outside the caller's scopes", leaked)
        raise StoreAccessError("the store returned a revision outside the caller's scopes")
    return recall
