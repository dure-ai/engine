"""Search over the indexed revisions the caller may see: keyword candidates by BM25 over revision_terms, vector
candidates by exact cosine distance over knowledge_revisions.emb, and the nearest revisions in one scope that judging
compares a claim with.

Both put the caller's own scopes, the optional scope type and the pinned release in the WHERE clause of the rows they
rank, so a row the caller may not see takes no place in a list and adds nothing to a statistic. Admin review does not
widen a search: it opens other scopes only to the tools that review them.

A revision is searched once it is indexed, which keyword search tells by emb_model being set (indexing writes the
vector and the terms together) and vector search by emb_model being the query's model, since vectors of two models
cannot be compared."""

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import get_args

from psycopg import sql

from dure_mem.domain.access import Admission
from dure_mem.domain.models import Condition, ScopeRef, ScopeType
from dure_mem.errors import StoreError
from dure_mem.infra.postgres.scope_sql import LIVE_AT, SAME_SCOPE, check_visible, own_scope_filter, scope_params
from dure_mem.infra.postgres.session import Session
from dure_mem.infra.postgres.vector_ops import check_model, vector_literal
from dure_mem.ports.embedder import Vector
from dure_mem.ports.llm import ExistingKnowledgeBrief
from dure_mem.ports.store import KeywordHit, Neighbour

# BM25's usual parameters: k1 sets how fast a repeated term stops adding, b how much a long passage is discounted.
BM25_K1 = 1.2
BM25_B = 0.75

# One statement, so the statistics and the scores are read from one snapshot. corpus is every revision this search
# covers; N, the average length and each term's document frequency are counted over it alone. hits repeats the scope
# filters on revision_terms, whose own scope columns let the lookup stay within the caller's rows. The idf is the
# form that is never negative, ln(1 + (N - df + 0.5) / (df + 0.5)). Each revision's sum runs in term order, so the
# same rows always add up to the same float. A row in hits has a term, so its doc_len is at least 1 and the average
# over the corpus that holds it is above 0: the length division needs no guard.
_BM25 = sql.SQL(
    """WITH corpus AS (
         SELECT revision_id, doc_len FROM knowledge_revisions
         WHERE {scope} AND {narrow} AND {live} AND emb_model IS NOT NULL
       ),
       stats AS (SELECT count(*)::float8 AS n, avg(doc_len)::float8 AS avgdl FROM corpus),
       hits AS (
         SELECT revision_id, term, tf FROM revision_terms
         WHERE {scope} AND {narrow} AND term = ANY(%(terms)s::text[])
           AND revision_id IN (SELECT revision_id FROM corpus)
       ),
       df AS (SELECT term, count(*)::float8 AS df FROM hits GROUP BY term)
       SELECT h.revision_id,
              sum(ln(1 + (s.n - df.df + 0.5) / (df.df + 0.5)) * h.tf * (%(k1)s + 1)
                  / (h.tf + %(k1)s * (1 - %(b)s + %(b)s * c.doc_len / s.avgdl))
                  ORDER BY h.term) AS score
       FROM hits AS h JOIN df USING (term) JOIN corpus AS c USING (revision_id) CROSS JOIN stats AS s
       GROUP BY h.revision_id
       ORDER BY score DESC, h.revision_id
       LIMIT %(k)s"""
)

# Ordering on the plain column keeps the search exact: the optional HNSW index in 001 is on a halfvec expression,
# which this ORDER BY does not use. revision_id breaks ties so the result is repeatable.
_NEAREST = sql.SQL(
    "SELECT revision_id, emb <=> %(query)s::vector AS cosine_distance FROM knowledge_revisions"
    + " WHERE {scope} AND {narrow} AND {live} AND emb_model = %(model)s"
    + " ORDER BY cosine_distance, revision_id LIMIT %(k)s"
)


def _narrowed(scope_type: ScopeType | None) -> tuple[sql.SQL, dict[str, str]]:
    """The condition for an optional scope type. Combined with the caller's scope filter, a type selects the caller's
    own scope of that type and nothing else."""
    if scope_type is None:
        return sql.SQL("TRUE"), {}
    if scope_type not in get_args(ScopeType):
        raise ValueError(f"scope_type must be one of {get_args(ScopeType)}, got {scope_type!r}")
    return sql.SQL("scope_type = %(narrow)s"), {"narrow": scope_type}


def _check_count(name: str, value: int) -> None:
    if value < 1:
        raise ValueError(f"{name} must be at least 1, got {value}")


def _distinct_terms(terms: Collection[str]) -> list[str]:
    """terms once each, in the order given. A str is a Collection[str] of its letters, so one is refused."""
    if isinstance(terms, str):
        raise TypeError("terms must be a collection of terms, not one string")
    wanted = list(dict.fromkeys(terms))
    if any(not isinstance(term, str) or not term for term in wanted):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise ValueError("every term must be a non-empty string")
    return wanted


def _conditions(stored: object) -> tuple[Condition, ...]:
    """The conditions column of a revision as values. The column is a JSON array of objects with a key, a value and
    a quote_text; anything else is damaged data, and a judge shown part of a revision's conditions would compare a
    candidate with something the revision does not say."""
    damaged = StoreError("a revision's stored conditions are not a list of key, value and quote_text")
    if not isinstance(stored, list):
        raise damaged
    items: list[object] = stored  # pyright: ignore[reportUnknownVariableType]
    conditions: list[Condition] = []
    for item in items:
        match item:
            case {"key": str() as key, "value": str() as value, "quote_text": str() as quote}:
                conditions.append(Condition(key, value, quote))
            case _:
                raise damaged
    return tuple(conditions)


@dataclass(frozen=True)
class _ScopeNeighbourRow:
    query_no: int  # the query's place in the list given, from 1
    revision_id: int
    claim_text: str
    quote_text: str
    conditions: object  # the decoded JSON of the conditions column

    def to_brief(self) -> ExistingKnowledgeBrief:
        return ExistingKnowledgeBrief(self.revision_id, self.claim_text, self.quote_text, _conditions(self.conditions))


@dataclass(frozen=True)
class PgRevisionSearch:
    """Search over the indexed revisions in the caller's own scopes."""

    _session: Session
    _admission: Admission

    async def by_terms(
        self, terms: Collection[str], release_id: int, *, scope_type: ScopeType | None = None, k: int
    ) -> list[KeywordHit]:
        with self._session.guarded():
            # Every argument is checked before the empty-terms answer, so a bad call fails the same way with or
            # without terms.
            _check_count("k", k)
            wanted = _distinct_terms(terms)
            narrow, narrow_params = _narrowed(scope_type)
            if not wanted:
                return []
            scope, params = own_scope_filter(self._admission)
            query = _BM25.format(scope=scope, narrow=narrow, live=LIVE_AT)
            params = {**params, **narrow_params, "release_id": release_id, "terms": wanted, "k1": BM25_K1, "b": BM25_B}
            return await self._session.rows(query, {**params, "k": k}, KeywordHit)

    async def nearest(
        self, emb: Vector, release_id: int, *, model: str, k: int, scope_type: ScopeType | None = None
    ) -> list[Neighbour]:
        with self._session.guarded():
            _check_count("k", k)
            check_model(model)
            literal = vector_literal(emb)
            narrow, narrow_params = _narrowed(scope_type)
            scope, params = own_scope_filter(self._admission)
            query = _NEAREST.format(scope=scope, narrow=narrow, live=LIVE_AT)
            params = {**params, **narrow_params, "release_id": release_id, "model": model, "query": literal, "k": k}
            return await self._session.rows(query, params, Neighbour)


    async def nearest_in_scope(
        self, scope: ScopeRef, queries: Sequence[Vector], release_id: int, *, model: str, k: int
    ) -> list[list[ExistingKnowledgeBrief]]:
        with self._session.guarded():
            check_visible(self._admission, scope)
            _check_count("k", k)
            check_model(model)
            literals = [vector_literal(emb) for emb in queries]
            # One statement for every query: each one's k nearest come from the subquery, which orders on the plain
            # column as nearest does, so the search is exact here too.
            query = sql.SQL(
                "SELECT q.query_no, n.revision_id, n.claim_text, n.quote_text, n.conditions"
                + " FROM unnest(%(queries)s::vector[]) WITH ORDINALITY AS q (query, query_no)"
                + " CROSS JOIN LATERAL ("
                + "SELECT revision_id, claim_text, quote_text, conditions, emb <=> q.query AS cosine_distance"
                + " FROM knowledge_revisions WHERE {scope} AND {live} AND emb_model = %(model)s"
                + " ORDER BY cosine_distance, revision_id LIMIT %(k)s) AS n"
                + " ORDER BY q.query_no, n.cosine_distance, n.revision_id"
            ).format(scope=SAME_SCOPE, live=LIVE_AT)
            params = {**scope_params(scope), "release_id": release_id, "model": model, "queries": literals, "k": k}
            found: list[list[ExistingKnowledgeBrief]] = [[] for _ in literals]
            for row in await self._session.rows(query, params, _ScopeNeighbourRow):
                found[row.query_no - 1].append(row.to_brief())
            return found
