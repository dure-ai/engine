"""Repositories. Every read applies the caller's scope filter and takes the request's pinned release id, both
as bind parameters. Every write names the caller's own org and principal, taken from the session."""

from collections.abc import Mapping, Sequence
from typing import get_args

from psycopg import sql

from dure_mem.domain.access import can_see_scope
from dure_mem.domain.models import KnowledgeRevision, ScopeRef
from dure_mem.domain.terms import doc_len
from dure_mem.domain.vectors import vector_problem
from dure_mem.errors import (
    ErrorCode,
    IndexInputMissingError,
    IndexReason,
    RevisionNotIndexableError,
    StoreAccessError,
    StoreError,
)
from dure_mem.infra.postgres.session import Query, Row, Session
from dure_mem.ports.audit import ENTRY_TARGET_ID, ENTRY_TARGET_KIND, EntryRejection
from dure_mem.ports.embedder import EMBEDDING_DIM, Vector
from dure_mem.ports.store import LineageInput, LineageInputType, Neighbour

# The SQL form of domain.access.can_see_scope. It is written apart from that function on purpose:
# tests/test_access_contract.py compares the two for every caller and scope.
_CALLER_SCOPES = sql.SQL(
    """org_id = %(scope_org)s AND (
         (scope_type = 'org' AND owner_id = '*')
      OR (scope_type = 'team' AND owner_id = %(scope_team)s)
      OR (scope_type = 'personal' AND owner_id = %(scope_principal)s))"""
)
# Admin review opens every scope of the caller's own org, never another org.
_WHOLE_ORG = sql.SQL("org_id = %(scope_org)s")


def _scope_filter(session: Session) -> tuple[sql.SQL, dict[str, str]]:
    caller = session.caller
    params = {"scope_org": caller.org_id, "scope_team": caller.team_id, "scope_principal": caller.principal_id}
    return (_WHOLE_ORG if session.admin_review is True else _CALLER_SCOPES), params


# Each method guards its whole body, not only fetch (which guards itself), so that a failure in its own checks
# or row mapping also refuses the commit.

_CURRENT_RELEASE = sql.SQL("SELECT current_release_id FROM release_pointers WHERE org_id = %(org)s")


class PgReleases:
    """The caller's org release pointer; the only code that reads release_pointers."""

    def __init__(self, session: Session) -> None:
        self._session: Session = session

    def current_id(self) -> int:
        return self._pointer(_CURRENT_RELEASE)

    def lock_current(self) -> int:
        """Lock the pointer with FOR UPDATE until the transaction ends, and return the release it names once
        the lock is granted."""
        return self._pointer(sql.SQL("{} FOR UPDATE").format(_CURRENT_RELEASE))

    def _pointer(self, query: Query) -> int:
        with self._session.guarded():
            rows = self._session.fetch(query, {"org": self._session.caller.org_id})
            match rows:
                case [row]:
                    return row["current_release_id"]
                case _:
                    raise StoreError("the caller's org has no release pointer; it has not been seeded")


# Active and live at the pinned release: added at or before it, and not closed at or before it.
_LIVE_AT = sql.SQL(
    """status = 'active' AND from_release_id <= %(release_id)s
       AND (to_release_id IS NULL OR to_release_id > %(release_id)s)"""
)
_REVISION_COLUMNS = sql.SQL("revision_id, knowledge_id, org_id, scope_type, owner_id, claim_text, quote_text")


def _revision(row: Row) -> KnowledgeRevision:
    return KnowledgeRevision(
        revision_id=row["revision_id"],
        knowledge_id=row["knowledge_id"],
        scope=ScopeRef(row["org_id"], row["scope_type"], row["owner_id"]),
        claim_text=row["claim_text"],
        quote_text=row["quote_text"],
    )


class PgKnowledge:
    def __init__(self, session: Session) -> None:
        self._session: Session = session

    def list_visible(self, release_id: int, *, limit: int) -> list[KnowledgeRevision]:
        with self._session.guarded():
            if limit < 1:
                raise ValueError(f"limit must be at least 1, got {limit}")
            scope, params = _scope_filter(self._session)
            query = sql.SQL(
                "SELECT {columns} FROM knowledge_revisions WHERE {scope} AND {live}"
                + " ORDER BY revision_id LIMIT %(limit)s"
            ).format(columns=_REVISION_COLUMNS, scope=scope, live=_LIVE_AT)
            rows = self._session.fetch(query, {**params, "release_id": release_id, "limit": limit})
            return [_revision(row) for row in rows]

    def get(self, revision_id: int, release_id: int) -> KnowledgeRevision | None:
        with self._session.guarded():
            scope, params = _scope_filter(self._session)
            query = sql.SQL(
                "SELECT {columns} FROM knowledge_revisions"
                + " WHERE revision_id = %(revision_id)s AND {scope} AND {live}"
            ).format(columns=_REVISION_COLUMNS, scope=scope, live=_LIVE_AT)
            rows = self._session.fetch(query, {**params, "release_id": release_id, "revision_id": revision_id})
            match rows:
                case [row]:
                    return _revision(row)
                case _:
                    return None


_AUDIT_INSERT = sql.SQL(
    """INSERT INTO decision_audit_log
         (org_id, actor_principal_id, actor_role, tool, target_kind, target_id, result, error_code)
       VALUES (%(org)s, %(principal)s, %(role)s, %(tool)s, %(target_kind)s, %(target_id)s, %(result)s, %(error_code)s)"""
)


class PgAuditLog:
    """Appends to decision_audit_log as the session's caller; the only code that writes it."""

    def __init__(self, session: Session) -> None:
        self._session: Session = session

    def add_entry_rejection(self, tool: str, result: EntryRejection, error_code: ErrorCode) -> None:
        with self._session.guarded():
            caller = self._session.caller
            params = {
                "org": caller.org_id,
                "principal": caller.principal_id,
                "role": caller.role,
                "tool": tool,
                "target_kind": ENTRY_TARGET_KIND,
                "target_id": ENTRY_TARGET_ID,
                "result": result,
                "error_code": error_code,
            }
            _ = self._session.fetch(_AUDIT_INSERT, params)


# The length of an HMAC-SHA256, the only digest embed_cache keys on.
_HMAC_BYTES = 32


def _check_visible(session: Session, scope: ScopeRef) -> None:
    if not can_see_scope(session.caller, scope, admin_review=session.admin_review):
        raise StoreAccessError("the caller may not see this scope")


def _check_model(model: object) -> None:
    if not isinstance(model, str) or not model:
        raise ValueError("model must be a non-empty string")


def _check_hmac(text_hmac: object) -> None:
    if not isinstance(text_hmac, bytes) or len(text_hmac) != _HMAC_BYTES:
        raise ValueError(f"text_hmac must be {_HMAC_BYTES} bytes")


def _vector_literal(emb: Vector) -> str:
    """The text form pgvector parses, '[x,y,...]', for a vector vector_problem takes, the rule the embedder applies
    to each answer too. Each value is written with repr, which reads back exactly."""
    problem = vector_problem(emb, EMBEDDING_DIM)
    if problem is not None:
        raise ValueError(f"the vector {problem}")
    return "[" + ",".join(repr(float(value)) for value in emb) + "]"


def _parse_vector(text: str) -> Vector:
    return tuple(float(value) for value in text.strip("[]").split(","))


def _cache_artifact_id(scope: ScopeRef, model: str, text_hmac: bytes) -> str:
    """The artifact_id of a cache row in lineage_edges. The edge's key has the org but no scope, so the scope is
    in the id. Owner ids cannot hold ':' and the digest has a fixed length, so the model, which may, goes last."""
    return f"{scope.scope_type}:{scope.owner_id}:{text_hmac.hex()}:{model}"


def _cache_key(table: str) -> sql.Composed:
    """The embed_cache key: the scope triple, the model and the text HMAC, as columns of table (the table's name or
    its alias in the query), so a query that joins embed_cache to another table names them unambiguously."""
    column = {name: sql.Identifier(table, name) for name in ("org_id", "scope_type", "owner_id", "model", "text_hmac")}
    return sql.SQL(
        "{org_id} = %(org)s AND {scope_type} = %(scope_type)s AND {owner_id} = %(owner)s"
        + " AND {model} = %(model)s AND {text_hmac} = %(text_hmac)s"
    ).format(**column)


def _scope_params(scope: ScopeRef) -> dict[str, object]:
    return {"org": scope.org_id, "scope_type": scope.scope_type, "owner": scope.owner_id}


def _cache_params(scope: ScopeRef, model: str, text_hmac: bytes) -> dict[str, object]:
    return {**_scope_params(scope), "model": model, "text_hmac": text_hmac}


class PgEmbedCache:
    """embed_cache. Its rows hold no text: a vector is found by the HMAC of the text it was made from."""

    def __init__(self, session: Session) -> None:
        self._session: Session = session

    def get(self, scope: ScopeRef, model: str, text_hmac: bytes) -> Vector | None:
        with self._session.guarded():
            _check_visible(self._session, scope)
            _check_model(model)
            _check_hmac(text_hmac)
            query = sql.SQL("SELECT emb::text AS emb FROM embed_cache WHERE {key}").format(
                key=_cache_key("embed_cache")
            )
            match self._session.fetch(query, _cache_params(scope, model, text_hmac)):
                case [row]:
                    return _parse_vector(row["emb"])
                case _:
                    return None

    def put(
        self, scope: ScopeRef, model: str, text_hmac: bytes, emb: Vector, *, lineage: Sequence[LineageInput]
    ) -> bool:
        with self._session.guarded():
            _check_visible(self._session, scope)
            _check_model(model)
            _check_hmac(text_hmac)
            literal = _vector_literal(emb)
            if not lineage:
                raise ValueError("a cache row needs at least one lineage input")
            for i, item in enumerate(lineage):
                if item.input_type not in get_args(LineageInputType) or not item.input_id:
                    raise ValueError(f"lineage input {i} is not a known input type with an id")
            params = _cache_params(scope, model, text_hmac)
            # One vector per key, the first stored: a judge that read it must find the same one at confirm, whatever
            # the provider would answer for the same text another time.
            stored = self._session.fetch(
                sql.SQL(
                    "INSERT INTO embed_cache (org_id, scope_type, owner_id, model, text_hmac, emb)"
                    + " VALUES (%(org)s, %(scope_type)s, %(owner)s, %(model)s, %(text_hmac)s, %(emb)s::vector)"
                    + " ON CONFLICT DO NOTHING RETURNING 1 AS stored"
                ),
                {**params, "emb": literal},
            )
            _ = self._session.fetch(
                sql.SQL(
                    "INSERT INTO lineage_edges"
                    + " (org_id, scope_type, owner_id, artifact_type, artifact_id, input_type, input_id)"
                    + " SELECT %(org)s, %(scope_type)s, %(owner)s, 'embed_cache', %(artifact)s, input_type, input_id"
                    + " FROM unnest(%(types)s::text[], %(ids)s::text[]) AS inputs (input_type, input_id)"
                    + " ON CONFLICT DO NOTHING"
                ),
                {
                    **params,
                    "artifact": _cache_artifact_id(scope, model, text_hmac),
                    "types": [item.input_type for item in lineage],
                    "ids": [item.input_id for item in lineage],
                },
            )
            return bool(stored)


def _check_terms(terms: Mapping[str, int]) -> None:
    # Read as objects: a caller outside the type checker may pass anything. A term is a word of the passage, so an
    # error names its position, never the term.
    items: Sequence[tuple[object, object]] = list(terms.items())
    for i, (term, tf) in enumerate(items):
        if not isinstance(term, str) or not term:
            raise ValueError(f"term {i} must be a non-empty string")
        if isinstance(tf, bool) or not isinstance(tf, int) or tf < 1:
            raise ValueError(f"the count of term {i} must be a positive int")


def _not_indexable(status: object, indexed: object) -> IndexReason | None:
    """Why a visible revision cannot be indexed at confirm, or None: only an active revision with no vector yet."""
    if status != "active":
        return "not_active"
    if indexed:
        return "already_indexed"
    return None


class PgRevisionIndex:
    """The index columns of knowledge_revisions (emb, emb_model, doc_len) and revision_terms, written at confirm."""

    def __init__(self, session: Session) -> None:
        self._session: Session = session

    def write_at_confirm(self, revision_id: int, *, model: str, text_hmac: bytes, terms: Mapping[str, int]) -> None:
        with self._session.guarded():
            _check_model(model)
            _check_hmac(text_hmac)
            _check_terms(terms)
            own = self._lock_revision(revision_id)
            # The vector comes from the revision's own scope: a cache row of another org or scope is never copied in.
            updated = self._session.fetch(
                sql.SQL(
                    "UPDATE knowledge_revisions SET emb = cache.emb, emb_model = cache.model, doc_len = %(doc_len)s"
                    + " FROM embed_cache AS cache"
                    + " WHERE knowledge_revisions.revision_id = %(revision_id)s AND {key}"
                    + " RETURNING knowledge_revisions.revision_id"
                ).format(key=_cache_key("cache")),
                {**_cache_params(own, model, text_hmac), "revision_id": revision_id, "doc_len": doc_len(terms)},
            )
            if not updated:
                raise IndexInputMissingError("embed_cache has no vector for this revision's passage under this model")
            # unnest of empty arrays inserts no rows, so a passage without terms needs no branch.
            _ = self._session.fetch(
                sql.SQL(
                    "INSERT INTO revision_terms (org_id, scope_type, owner_id, term, revision_id, tf)"
                    + " SELECT %(org)s, %(scope_type)s, %(owner)s, term, %(revision_id)s, tf"
                    + " FROM unnest(%(terms)s::text[], %(counts)s::integer[]) AS t (term, tf)"
                ),
                {
                    **_scope_params(own),
                    "revision_id": revision_id,
                    "terms": list(terms),
                    "counts": list(terms.values()),
                },
            )

    def _lock_revision(self, revision_id: int) -> ScopeRef:
        """Locks the revision through the caller's scope filter and returns its scope, or raises
        RevisionNotIndexableError. FOR UPDATE makes a racing confirm wait and then see it as already indexed."""
        scope, params = _scope_filter(self._session)
        target = self._session.fetch(
            sql.SQL(
                "SELECT org_id, scope_type, owner_id, status, emb_model IS NOT NULL AS indexed"
                + " FROM knowledge_revisions WHERE revision_id = %(revision_id)s AND {scope} FOR UPDATE"
            ).format(scope=scope),
            {**params, "revision_id": revision_id},
        )
        match target:
            case [row]:
                pass
            case _:
                raise RevisionNotIndexableError("missing")
        reason = _not_indexable(row["status"], row["indexed"])
        if reason is not None:
            raise RevisionNotIndexableError(reason)
        return ScopeRef(row["org_id"], row["scope_type"], row["owner_id"])


class PgRevisionSearch:
    """Search over the indexed revisions the caller may see."""

    def __init__(self, session: Session) -> None:
        self._session: Session = session

    def nearest(self, emb: Vector, release_id: int, *, model: str, k: int) -> list[Neighbour]:
        with self._session.guarded():
            if k < 1:
                raise ValueError(f"k must be at least 1, got {k}")
            _check_model(model)
            literal = _vector_literal(emb)
            scope, params = _scope_filter(self._session)
            # Ordering on the plain column keeps the search exact: the optional HNSW index in 001 is on a halfvec
            # expression, which this ORDER BY does not use. revision_id breaks ties so the result is repeatable.
            query = sql.SQL(
                "SELECT revision_id, emb <=> %(query)s::vector AS distance FROM knowledge_revisions"
                + " WHERE {scope} AND {live} AND emb_model = %(model)s"
                + " ORDER BY distance, revision_id LIMIT %(k)s"
            ).format(scope=scope, live=_LIVE_AT)
            rows = self._session.fetch(
                query, {**params, "release_id": release_id, "model": model, "query": literal, "k": k}
            )
            return [Neighbour(row["revision_id"], row["distance"]) for row in rows]
