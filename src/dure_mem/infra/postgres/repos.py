"""Repositories. Every read applies the caller's scope filter and takes the request's pinned release id, both
as bind parameters. Every write names the caller's own org and principal, taken from the transaction's admission.

Each query reads its rows into a row type by column name, so a column the type does not take fails at once. A
query whose columns are exactly a domain value's fields reads into that value; the others read into a private row
type here, which turns itself into the domain value. Field types, such as scope_type: ScopeType, are not checked at
runtime: they say what the query returns, and the store tests check each read.

Admin review widens what a transaction reads and what a confirm indexes (_check_visible, scope_filter). The records a
request stores and changes, and the suppressions it checks them against, stay in the caller's own scopes, whether the
method takes a scope (_require_own_scope) or a record id (own_scope_filter)."""

import json
from collections import Counter
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import get_args

from psycopg import sql

from dure_mem.domain.access import Admission
from dure_mem.domain.models import Condition, HmacKey, KnowledgeRevision, ScopeRef, ScopeType
from dure_mem.domain.terms import doc_len, passage_terms
from dure_mem.domain.text_norm import embed_text_hmac
from dure_mem.errors import (
    IndexInputMissingError,
    IndexReason,
    LlmFailureReason,
    RevisionNotIndexableError,
    StoreAccessError,
    StoreError,
)
from dure_mem.infra.postgres.scope_sql import (
    LIVE_AT,
    SAME_SCOPE,
    check_visible,
    own_scope_filter,
    scope_filter,
    scope_params,
)
from dure_mem.infra.postgres.session import Query, Session
from dure_mem.infra.postgres.vector_ops import check_model, parse_vector, vector_literal
from dure_mem.ports.audit import ENTRY_TARGET_ID, ENTRY_TARGET_KIND, EntryRefusal
from dure_mem.ports.embedder import Vector
from dure_mem.ports.retry import TIMED_WAITS
from dure_mem.ports.store import (
    LEASE_LENGTH,
    DecisionMode,
    DiscardReason,
    Lease,
    LineageInput,
    LineageInputType,
    LiveRecord,
    LiveStatus,
    NewRecord,
    Opened,
    RecalledRevision,
    WaitingRecord,
)

# Each method guards its whole body, not only rows and run (which guard themselves), so that a failure in its own
# checks or row mapping also refuses the commit.

_CURRENT_RELEASE = sql.SQL("SELECT current_release_id FROM release_pointers WHERE org_id = %(org)s")


@dataclass(frozen=True)
class _Pointer:
    current_release_id: int


@dataclass(frozen=True)
class PgReleases:
    """The caller's org release pointer; the only code that reads release_pointers."""

    _session: Session
    _admission: Admission

    async def current_id(self) -> int:
        return await self._pointer(_CURRENT_RELEASE)

    async def lock_current(self) -> int:
        """Lock the pointer with FOR UPDATE until the transaction ends, and return the release it names once
        the lock is granted."""
        return await self._pointer(sql.SQL("{} FOR UPDATE").format(_CURRENT_RELEASE))

    async def _pointer(self, query: Query) -> int:
        with self._session.guarded():
            rows = await self._session.rows(query, {"org": self._admission.caller.org_id}, _Pointer)
            match rows:
                case [row]:
                    return row.current_release_id
                case _:
                    raise StoreError("the caller's org has no release pointer; it has not been seeded")


_REVISION_COLUMNS = sql.SQL("revision_id, knowledge_id, org_id, scope_type, owner_id, claim_text, quote_text")


@dataclass(frozen=True)
class _RevisionRow:
    revision_id: int
    knowledge_id: int
    org_id: str
    scope_type: ScopeType
    owner_id: str
    claim_text: str
    quote_text: str

    def to_revision(self) -> KnowledgeRevision:
        return KnowledgeRevision(
            revision_id=self.revision_id,
            knowledge_id=self.knowledge_id,
            scope=ScopeRef(self.org_id, self.scope_type, self.owner_id),
            claim_text=self.claim_text,
            quote_text=self.quote_text,
        )


@dataclass(frozen=True)
class _RecalledRow:
    revision_id: int
    knowledge_id: int
    org_id: str
    scope_type: ScopeType
    owner_id: str
    claim_text: str
    quote_text: str
    conditions: object  # the decoded jsonb array of {key, value, quote_text}
    source_record_ids: list[int]
    external_source_ids: list[str]
    decision_mode: DecisionMode | None  # None when the release that added it has no decision record

    def to_recalled(self) -> RecalledRevision:
        if self.decision_mode is None:
            raise StoreError(f"live revision {self.revision_id} has no decision record for the release that added it")
        return RecalledRevision(
            revision_id=self.revision_id,
            knowledge_id=self.knowledge_id,
            scope=ScopeRef(self.org_id, self.scope_type, self.owner_id),
            claim_text=self.claim_text,
            quote_text=self.quote_text,
            conditions=self._conditions(),
            source_record_ids=tuple(self.source_record_ids),
            external_source_ids=tuple(self.external_source_ids),
            decision_mode=self.decision_mode,
        )

    def _conditions(self) -> tuple[Condition, ...]:
        if not isinstance(self.conditions, list):
            raise StoreError(f"the conditions of revision {self.revision_id} are not a list")
        items: list[object] = self.conditions  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]
        return tuple(_condition(self.revision_id, item) for item in items)


def _condition(revision_id: int, item: object) -> Condition:
    try:
        return Condition.from_json(item)
    except ValueError as e:
        raise StoreError(f"revision {revision_id}: {e}") from e


# The final read of a recall: the revision columns every read returns, the ones only recall answers with, and the
# decision mode of the release that added the revision. The decision record is read in a subquery, so the filters and
# the columns of the outer query name knowledge_revisions alone, though decision_records has an org and scope too.
_RECALLED = sql.SQL(
    "SELECT {columns}, conditions, source_record_ids, external_source_ids,"
    " (SELECT d.decision_mode FROM decision_records AS d"
    "   WHERE d.release_id = k.from_release_id AND d.org_id = k.org_id) AS decision_mode"
    " FROM knowledge_revisions AS k WHERE revision_id = ANY(%(ids)s::bigint[]) AND {scope} AND {live}"
)


@dataclass(frozen=True)
class PgKnowledge:
    _session: Session
    _admission: Admission

    async def recalled(self, revision_ids: Collection[int], release_id: int) -> list[RecalledRevision]:
        with self._session.guarded():
            wanted = list(revision_ids)
            if not wanted:
                return []
            # The caller's own scopes, as for the searches: admin review does not widen a recall.
            scope, params = own_scope_filter(self._admission)
            query = _RECALLED.format(columns=_REVISION_COLUMNS, scope=scope, live=LIVE_AT)
            rows = await self._session.rows(query, {**params, "release_id": release_id, "ids": wanted}, _RecalledRow)
            return [row.to_recalled() for row in rows]

    async def list_visible(self, release_id: int, *, limit: int) -> list[KnowledgeRevision]:
        with self._session.guarded():
            if limit < 1:
                raise ValueError(f"limit must be at least 1, got {limit}")
            scope, params = scope_filter(self._admission)
            query = sql.SQL(
                "SELECT {columns} FROM knowledge_revisions WHERE {scope} AND {live}"
                " ORDER BY revision_id LIMIT %(limit)s"
            ).format(columns=_REVISION_COLUMNS, scope=scope, live=LIVE_AT)
            rows = await self._session.rows(query, {**params, "release_id": release_id, "limit": limit}, _RevisionRow)
            return [row.to_revision() for row in rows]

    async def get(self, revision_id: int, release_id: int) -> KnowledgeRevision | None:
        with self._session.guarded():
            scope, params = scope_filter(self._admission)
            query = sql.SQL(
                "SELECT {columns} FROM knowledge_revisions WHERE revision_id = %(revision_id)s AND {scope} AND {live}"
            ).format(columns=_REVISION_COLUMNS, scope=scope, live=LIVE_AT)
            params = {**params, "release_id": release_id, "revision_id": revision_id}
            match await self._session.rows(query, params, _RevisionRow):
                case [row]:
                    return row.to_revision()
                case _:
                    return None


_AUDIT_INSERT = sql.SQL(
    """INSERT INTO decision_audit_log
         (org_id, actor_principal_id, actor_role, tool, target_kind, target_id, result, error_code)
       VALUES (%(org)s, %(principal)s, %(role)s, %(tool)s, %(target_kind)s, %(target_id)s, %(result)s, %(error_code)s)"""
)


@dataclass(frozen=True)
class PgAuditLog:
    """Appends to decision_audit_log as the transaction's caller; the only code that writes it."""

    _session: Session
    _admission: Admission

    async def add_entry_rejection(self, tool: str, refusal: EntryRefusal) -> None:
        with self._session.guarded():
            caller = self._admission.caller
            params = {
                "org": caller.org_id,
                "principal": caller.principal_id,
                "role": caller.role,
                "tool": tool,
                "target_kind": ENTRY_TARGET_KIND,
                "target_id": ENTRY_TARGET_ID,
                "result": refusal.result,
                "error_code": refusal.error_code,
            }
            await self._session.run(_AUDIT_INSERT, params)

    async def add_admin_review(self, tool: str, opened: Sequence[Opened]) -> None:
        with self._session.guarded():
            if not self._admission.admin_review:
                raise StoreAccessError("only a transaction with admin review records what admin review opened")
            if not opened:
                return
            caller = self._admission.caller
            # No error went with a call that succeeded, and the column takes no NULL.
            query = sql.SQL(
                "INSERT INTO decision_audit_log"
                " (org_id, actor_principal_id, actor_role, tool, target_kind, target_id, result, error_code)"
                " SELECT %(org)s, %(principal)s, %(role)s, %(tool)s, kind, target_id, 'admin_review_used', 'NONE'"
                " FROM unnest(%(kinds)s::text[], %(ids)s::text[]) WITH ORDINALITY AS opened (kind, target_id, place)"
                " ORDER BY place"
            )
            params = {
                "org": caller.org_id,
                "principal": caller.principal_id,
                "role": caller.role,
                "tool": tool,
                "kinds": [one.kind for one in opened],
                "ids": [str(one.target_id) for one in opened],
            }
            await self._session.run(query, params)


# The length of an HMAC-SHA256, the only digest embed_cache keys on.
_HMAC_BYTES = 32


def _check_hmac(text_hmac: object) -> None:
    if not isinstance(text_hmac, bytes) or len(text_hmac) != _HMAC_BYTES:
        raise ValueError(f"text_hmac must be {_HMAC_BYTES} bytes")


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
        " AND {model} = %(model)s AND {text_hmac} = %(text_hmac)s"
    ).format(**column)


def _cache_params(scope: ScopeRef, model: str, text_hmac: bytes) -> dict[str, object]:
    return {**scope_params(scope), "model": model, "text_hmac": text_hmac}


@dataclass(frozen=True)
class _CachedVector:
    emb: str  # pgvector's text form, '[x,y,...]'


@dataclass(frozen=True)
class PgEmbedCache:
    """embed_cache. Its rows hold no text: a vector is found by the HMAC of the text it was made from."""

    _session: Session
    _admission: Admission

    async def get(self, scope: ScopeRef, model: str, text_hmac: bytes) -> Vector | None:
        with self._session.guarded():
            check_visible(self._admission, scope)
            check_model(model)
            _check_hmac(text_hmac)
            query = sql.SQL("SELECT emb::text AS emb FROM embed_cache WHERE {key}").format(
                key=_cache_key("embed_cache")
            )
            match await self._session.rows(query, _cache_params(scope, model, text_hmac), _CachedVector):
                case [row]:
                    return parse_vector(row.emb)
                case _:
                    return None

    async def put(
        self, scope: ScopeRef, model: str, text_hmac: bytes, emb: Vector, *, lineage: Sequence[LineageInput]
    ) -> bool:
        with self._session.guarded():
            check_visible(self._admission, scope)
            check_model(model)
            _check_hmac(text_hmac)
            literal = vector_literal(emb)
            if not lineage:
                raise ValueError("a cache row needs at least one lineage input")
            for i, item in enumerate(lineage):
                if item.input_type not in get_args(LineageInputType) or not item.input_id:
                    raise ValueError(f"lineage input {i} is not a known input type with an id")
            params = _cache_params(scope, model, text_hmac)
            # One vector per key, the first stored: a judge that read it must find the same one at confirm, whatever
            # the provider would answer for the same text another time.
            stored = await self._session.run(
                sql.SQL(
                    "INSERT INTO embed_cache (org_id, scope_type, owner_id, model, text_hmac, emb)"
                    " VALUES (%(org)s, %(scope_type)s, %(owner)s, %(model)s, %(text_hmac)s, %(emb)s::vector)"
                    " ON CONFLICT DO NOTHING"
                ),
                {**params, "emb": literal},
            )
            await self._session.run(
                sql.SQL(
                    "INSERT INTO lineage_edges"
                    " (org_id, scope_type, owner_id, artifact_type, artifact_id, input_type, input_id)"
                    " SELECT %(org)s, %(scope_type)s, %(owner)s, 'embed_cache', %(artifact)s, input_type, input_id"
                    " FROM unnest(%(types)s::text[], %(ids)s::text[]) AS inputs (input_type, input_id)"
                    " ON CONFLICT DO NOTHING"
                ),
                {
                    **params,
                    "artifact": _cache_artifact_id(scope, model, text_hmac),
                    "types": [item.input_type for item in lineage],
                    "ids": [item.input_id for item in lineage],
                },
            )
            return stored == 1


def _index_inputs(passage: object, key: object) -> tuple[bytes, Counter[str]]:
    """The cache key and the terms of a passage, both from the one text, so they cannot belong to different texts.
    Read as objects: a caller outside the type checker may pass anything."""
    if not isinstance(passage, str):
        raise TypeError("passage must be the passage text")
    if not isinstance(key, HmacKey):
        raise TypeError("key must be an HmacKey")
    return embed_text_hmac(key.secret, passage), passage_terms(passage)


@dataclass(frozen=True)
class _IndexTarget:
    """A revision about to be indexed at confirm: its scope, its status and whether it already has a vector."""

    org_id: str
    scope_type: ScopeType
    owner_id: str
    status: str
    indexed: bool

    def to_scope(self) -> ScopeRef:
        return ScopeRef(self.org_id, self.scope_type, self.owner_id)

    def not_indexable(self) -> IndexReason | None:
        """Why it cannot be indexed, or None: only an active revision with no vector yet can."""
        if self.status != "active":
            return "not_active"
        if self.indexed:
            return "already_indexed"
        return None


@dataclass(frozen=True)
class PgRevisionIndex:
    """The index columns of knowledge_revisions (emb, emb_model, doc_len) and revision_terms, written at confirm."""

    _session: Session
    _admission: Admission

    async def write_at_confirm(self, revision_id: int, *, model: str, passage: str, key: HmacKey) -> None:
        with self._session.guarded():
            check_model(model)
            text_hmac, terms = _index_inputs(passage, key)
            own = await self._lock_revision(revision_id)
            # The vector comes from the revision's own scope: a cache row of another org or scope is never copied in.
            updated = await self._session.run(
                sql.SQL(
                    "UPDATE knowledge_revisions SET emb = cache.emb, emb_model = cache.model, doc_len = %(doc_len)s"
                    " FROM embed_cache AS cache"
                    " WHERE knowledge_revisions.revision_id = %(revision_id)s AND {key}"
                ).format(key=_cache_key("cache")),
                {**_cache_params(own, model, text_hmac), "revision_id": revision_id, "doc_len": doc_len(terms)},
            )
            if updated == 0:
                raise IndexInputMissingError("embed_cache has no vector for this revision's passage under this model")
            # unnest of empty arrays inserts no rows, so a passage without terms needs no branch.
            await self._session.run(
                sql.SQL(
                    "INSERT INTO revision_terms (org_id, scope_type, owner_id, term, revision_id, tf)"
                    " SELECT %(org)s, %(scope_type)s, %(owner)s, term, %(revision_id)s, tf"
                    " FROM unnest(%(terms)s::text[], %(counts)s::integer[]) AS t (term, tf)"
                ),
                {
                    **scope_params(own),
                    "revision_id": revision_id,
                    "terms": list(terms),
                    "counts": list(terms.values()),
                },
            )

    async def _lock_revision(self, revision_id: int) -> ScopeRef:
        """Locks the revision through the caller's scope filter and returns its scope, or raises
        RevisionNotIndexableError. FOR UPDATE makes a racing confirm wait and then see it as already indexed."""
        scope, params = scope_filter(self._admission)
        target = await self._session.rows(
            sql.SQL(
                "SELECT org_id, scope_type, owner_id, status, emb_model IS NOT NULL AS indexed"
                " FROM knowledge_revisions WHERE revision_id = %(revision_id)s AND {scope} FOR UPDATE"
            ).format(scope=scope),
            {**params, "revision_id": revision_id},
            _IndexTarget,
        )
        match target:
            case [row]:
                pass
            case _:
                raise RevisionNotIndexableError("missing")
        reason = row.not_indexable()
        if reason is not None:
            raise RevisionNotIndexableError(reason)
        return row.to_scope()


def _require_own_scope(admission: Admission, scope: ScopeRef) -> None:
    """Refuse a scope that is not one of the caller's own, whatever admin review allows: raw_records, record_blobs and
    the suppressions a record is checked against."""
    if not admission.sees_without_review(scope):
        raise StoreAccessError("the scope is not one of the caller's own scopes")


_SAME_CONTENT = sql.SQL("{} AND content_hmac = %(content_hmac)s").format(SAME_SCOPE)

# hashtextextended maps the key to the bigint the lock takes. Two keys that collide only wait for each other.
_LOCK_CONTENT = sql.SQL("SELECT pg_advisory_xact_lock(hashtextextended(%(key)s, 0)) IS NULL AS locked")


def _content_lock_key(scope: ScopeRef, content_hmac: bytes) -> str:
    # A JSON array cannot be read two ways, whatever characters the ids hold. The first item keeps these keys apart
    # from any other advisory lock the engine takes.
    return json.dumps(["raw_records.content", scope.org_id, scope.scope_type, scope.owner_id, content_hmac.hex()])


# While a request works on a collected record, next_retry_at holds the end of its lease. A cancelled request ends its
# lease itself (release), but one that crashed, or whose last write failed, leaves it running, and nothing ends a
# request's work when its lease runs out. So a record whose lease has run out was left by a request that either
# stopped or is still running slowly. The next request for the same text takes it over, or the judging retry job moves
# it to wait, whichever comes first. Every state write compares the lease, so from then on the slow request writes
# nothing; the length only sets how long an abandoned record waits for one of the two.
LEASE_END = sql.SQL("now() + {}").format(LEASE_LENGTH)
# A record with no lease, or one that has run out. Requests and the judging retry job both go by this one condition, so
# they agree on which records are free.
LEASE_RAN_OUT = sql.SQL("ingest_status = 'collected' AND (next_retry_at IS NULL OR next_retry_at <= now())")

# When a record whose model call failed is due again, by the timed retries made so far (retry_count): after the wait of
# ports.retry.TIMED_WAITS in that place, and for an admin (NULL) once they are spent. The judging retry job counts a
# retry when it claims the record, so a failed first attempt takes the first wait, and a failed last retry waits for an
# admin.
NEXT_RETRY = sql.SQL("CASE retry_count {} END").format(
    sql.SQL(" ").join(sql.SQL("WHEN {} THEN now() + {}").format(made, wait) for made, wait in enumerate(TIMED_WAITS))
)


def _strings(value: object) -> tuple[str, ...]:
    """A JSON array of strings as a tuple; anything else, such as a missing key, as no strings."""
    if not isinstance(value, list):
        return ()
    items: list[object] = value  # pyright: ignore[reportUnknownVariableType]
    return tuple(item for item in items if isinstance(item, str))


@dataclass(frozen=True)
class _Hit:
    hit: bool


@dataclass(frozen=True)
class _LiveRow:
    record_id: int
    ingest_status: LiveStatus
    last_error_code: str | None
    expired: bool
    no_change_reasons: object  # the decoded JSON of provenance -> 'no_change_reasons', or None
    dedup_attached: bool

    def to_live_record(self) -> LiveRecord:
        return LiveRecord(
            self.record_id,
            self.ingest_status,
            self.last_error_code,
            lease_expired=self.expired,
            no_change_reasons=_strings(self.no_change_reasons),
            dedup_attached=self.dedup_attached,
        )


# The columns a statement that leases a record returns, read into Lease.
_LEASE_COLUMNS = sql.SQL("record_id, next_retry_at AS until")

# What a record that ended with every candidate attached keeps in its provenance.
_ATTACHED = sql.SQL("""'{"dedup_attached": true}'::jsonb""")


def _held(admission: Admission, lease: Lease) -> tuple[sql.Composed, dict[str, object]]:
    """The raw_records rows that lease still holds, as a condition and its parameters: the record, in one of the
    caller's own scopes, collected, with this lease. An expired lease that nobody has taken over still matches: its
    request may finish, as long as no other request has started on the record."""
    scope, params = own_scope_filter(admission)
    condition = sql.SQL(
        "record_id = %(record_id)s AND {} AND ingest_status = 'collected' AND next_retry_at = %(until)s"
    ).format(scope)
    return condition, {**params, "record_id": lease.record_id, "until": lease.until}


@dataclass(frozen=True)
class PgRecords:
    """raw_records and record_blobs for records sent through memory_record."""

    _session: Session
    _admission: Admission

    async def lock_content(self, scope: ScopeRef, content_hmac: bytes) -> None:
        with self._session.guarded():
            _require_own_scope(self._admission, scope)
            await self._session.run(_LOCK_CONTENT, {"key": _content_lock_key(scope, content_hmac)})

    async def is_tombstoned(self, scope: ScopeRef, content_hmac: bytes) -> bool:
        with self._session.guarded():
            _require_own_scope(self._admission, scope)
            query = sql.SQL(
                "SELECT EXISTS (SELECT 1 FROM raw_records WHERE {} AND ingest_status = 'tombstoned') AS hit"
            ).format(_SAME_CONTENT)
            [row] = await self._session.rows(query, {**scope_params(scope), "content_hmac": content_hmac}, _Hit)
            return row.hit

    async def find_live(self, scope: ScopeRef, content_hmac: bytes) -> LiveRecord | None:
        return await self._live(scope, content_hmac, locking=False)

    async def lock_live(self, scope: ScopeRef, content_hmac: bytes) -> LiveRecord | None:
        return await self._live(scope, content_hmac, locking=True)

    async def _live(self, scope: ScopeRef, content_hmac: bytes, *, locking: bool) -> LiveRecord | None:
        with self._session.guarded():
            _require_own_scope(self._admission, scope)
            query = sql.SQL(
                "SELECT record_id, ingest_status, last_error_code,"
                " ({ran_out}) AS expired,"
                " provenance -> 'no_change_reasons' AS no_change_reasons,"
                " provenance @> {attached} AS dedup_attached"
                " FROM raw_records WHERE {scope}"
                " AND ingest_status IN ('collected', 'judging_pending', 'judged') ORDER BY record_id LIMIT 1{lock}"
            ).format(
                ran_out=LEASE_RAN_OUT,
                attached=_ATTACHED,
                scope=_SAME_CONTENT,
                lock=sql.SQL(" FOR NO KEY UPDATE" if locking else ""),
            )
            match await self._session.rows(query, {**scope_params(scope), "content_hmac": content_hmac}, _LiveRow):
                case [row]:
                    return row.to_live_record()
                case _:
                    return None

    async def add(self, record: NewRecord) -> Lease:
        with self._session.guarded():
            _require_own_scope(self._admission, record.scope)
            if record.author_principal_id != self._admission.caller.principal_id:
                raise StoreAccessError("a record's author is the caller who sends it")
            params = {
                **scope_params(record.scope),
                "author": record.author_principal_id,
                "content_hmac": record.content_hmac,
                "key_id": record.hmac_key_id,
                "external_doc_id": record.external_doc_id,
            }
            [lease] = await self._session.rows(
                sql.SQL(
                    "INSERT INTO raw_records (org_id, scope_type, owner_id, source_kind, external_doc_id,"
                    " author_principal_id, content_hmac, hmac_key_id, next_retry_at)"
                    " VALUES (%(org)s, %(scope_type)s, %(owner)s, 'mcp_record', %(external_doc_id)s,"
                    " %(author)s, %(content_hmac)s, %(key_id)s, {lease}) RETURNING {columns}"
                ).format(lease=LEASE_END, columns=_LEASE_COLUMNS),
                params,
                Lease,
            )
            await self._session.run(
                sql.SQL(
                    "INSERT INTO record_blobs (record_id, org_id, scope_type, owner_id, raw_text)"
                    " VALUES (%(record_id)s, %(org)s, %(scope_type)s, %(owner)s, %(text)s)"
                ),
                {**scope_params(record.scope), "record_id": lease.record_id, "text": record.text},
            )
            return lease

    async def take_over(self, record_id: int) -> Lease:
        with self._session.guarded():
            scope, params = own_scope_filter(self._admission)
            query = sql.SQL(
                "UPDATE raw_records SET next_retry_at = {lease} WHERE record_id = %(record_id)s AND {scope}"
                " AND {ran_out} RETURNING {columns}"
            ).format(lease=LEASE_END, scope=scope, ran_out=LEASE_RAN_OUT, columns=_LEASE_COLUMNS)
            match await self._session.rows(query, {**params, "record_id": record_id}, Lease):
                case [lease]:
                    return lease
                case _:
                    raise StoreError("no collected record with an expired lease and this id is visible to the caller")

    async def renew(self, lease: Lease) -> Lease | None:
        match await self._update_leased(lease, sql.SQL("next_retry_at = {}").format(LEASE_END), {}):
            case [renewed]:
                return renewed
            case _:
                return None

    async def mark_judging_pending(self, lease: Lease, reason: LlmFailureReason) -> bool:
        retry_at = sql.SQL("NULL") if reason == "invalid_response" else NEXT_RETRY
        assignments = sql.SQL(
            "ingest_status = 'judging_pending', last_error_code = %(reason)s, next_retry_at = {}"
        ).format(retry_at)
        return bool(await self._update_leased(lease, assignments, {"reason": reason}))

    async def release(self, lease: Lease) -> bool:
        return bool(await self._update_leased(lease, sql.SQL("next_retry_at = now()"), {}))

    async def mark_judged(self, lease: Lease, *, no_change_reasons: Sequence[str] = ()) -> bool:
        assignments = sql.SQL(
            "ingest_status = 'judged', next_retry_at = NULL,"
            " provenance = provenance || jsonb_build_object('no_change_reasons', %(reasons)s::jsonb)"
        )
        return bool(await self._update_leased(lease, assignments, {"reasons": json.dumps(list(no_change_reasons))}))

    async def mark_attached(self, lease: Lease) -> bool:
        assignments = sql.SQL("ingest_status = 'judged', next_retry_at = NULL, provenance = provenance || {}").format(
            _ATTACHED
        )
        return bool(await self._update_leased(lease, assignments, {}))

    async def _update_leased(self, lease: Lease, assignments: Query, extra: dict[str, object]) -> list[Lease]:
        """Update the record only while lease is the one it holds, and return the lease it holds afterwards."""
        with self._session.guarded():
            held, params = _held(self._admission, lease)
            query = sql.SQL("UPDATE raw_records SET {assignments} WHERE {held} RETURNING {columns}").format(
                assignments=assignments, held=held, columns=_LEASE_COLUMNS
            )
            return await self._session.rows(query, {**params, **extra}, Lease)


@dataclass(frozen=True)
class _RecordScope:
    org_id: str
    scope_type: ScopeType
    owner_id: str

    def to_scope(self) -> ScopeRef:
        return ScopeRef(self.org_id, self.scope_type, self.owner_id)


@dataclass(frozen=True)
class _AttachedRevision:
    revision_id: int


@dataclass(frozen=True)
class PgRevisionSources:
    """knowledge_revisions.source_record_ids."""

    _session: Session
    _admission: Admission

    async def attach(self, lease: Lease, revision_ids: Collection[int]) -> frozenset[int]:
        with self._session.guarded():
            capability = self._admission.internal_capability
            if capability is None or capability.kind != "dedup_attach":
                raise StoreAccessError("adding a record to a revision's sources needs the dedup_attach capability")
            if not revision_ids:
                return frozenset()
            held, params = _held(self._admission, lease)
            # The row lock is taken first and kept. A delete of the record must lock the same row before it looks
            # for the revisions that rest on the record, so that it waits for this transaction and finds them.
            lock = sql.SQL("SELECT org_id, scope_type, owner_id FROM raw_records WHERE {} FOR NO KEY UPDATE")
            match await self._session.rows(lock.format(held), params, _RecordScope):
                case [record]:
                    scope = record.to_scope()
                case _:
                    return frozenset()
            query = sql.SQL(
                "UPDATE knowledge_revisions SET source_record_ids = CASE"
                " WHEN %(record_id)s::bigint = ANY (source_record_ids) THEN source_record_ids"
                " ELSE array_append(source_record_ids, %(record_id)s::bigint) END"
                " WHERE revision_id = ANY (%(revision_ids)s::bigint[]) AND {scope}"
                " AND status = 'active' AND to_release_id IS NULL RETURNING revision_id"
            ).format(scope=SAME_SCOPE)
            params = {**scope_params(scope), "record_id": lease.record_id, "revision_ids": list(revision_ids)}
            return frozenset(row.revision_id for row in await self._session.rows(query, params, _AttachedRevision))


@dataclass(frozen=True)
class _QuoteHmac:
    quote_norm_hmac: bytes


@dataclass(frozen=True)
class PgSuppressions:
    """suppressed_hmacs, read by quote."""

    _session: Session
    _admission: Admission

    async def suppressed_quotes(self, scope: ScopeRef, quote_hmacs: Collection[bytes]) -> frozenset[bytes]:
        with self._session.guarded():
            _require_own_scope(self._admission, scope)
            wanted = list(quote_hmacs)
            if not wanted:
                return frozenset()
            query = sql.SQL(
                "SELECT quote_norm_hmac FROM suppressed_hmacs WHERE {} AND quote_norm_hmac = ANY(%(hmacs)s)"
            ).format(SAME_SCOPE)
            rows = await self._session.rows(query, {**scope_params(scope), "hmacs": wanted}, _QuoteHmac)
            return frozenset(row.quote_norm_hmac for row in rows)


# The rows WaitingRecords reaches: memory_record records that wait for judging. A record a request or the retry job
# holds is collected, so an admin's write never races a lease.
_WAITING = sql.SQL("source_kind = 'mcp_record' AND ingest_status = 'judging_pending'")


@dataclass(frozen=True)
class _WaitingRow:
    record_id: int
    scope_type: ScopeType
    owner_id: str
    org_id: str
    code: str | None
    retry_count: int
    due_at: datetime | None

    def to_waiting_record(self) -> WaitingRecord:
        scope = ScopeRef(self.org_id, self.scope_type, self.owner_id)
        return WaitingRecord(self.record_id, scope, self.code, self.retry_count, self.due_at)


@dataclass(frozen=True)
class PgWaitingRecords:
    """raw_records in judging_pending, for an admin under admin review: the whole org, never another one."""

    _session: Session
    _admission: Admission

    def _visible(self) -> tuple[sql.SQL, dict[str, str]]:
        if not self._admission.admin_review:
            raise StoreAccessError("records that wait for judging are reviewed under admin review only")
        return scope_filter(self._admission)

    async def waiting(self, *, limit: int) -> list[WaitingRecord]:
        with self._session.guarded():
            scope, params = self._visible()
            query = sql.SQL(
                "SELECT record_id, scope_type, owner_id, org_id, last_error_code AS code, retry_count,"
                " next_retry_at AS due_at FROM raw_records WHERE {scope} AND {waiting}"
                " ORDER BY next_retry_at IS NOT NULL, next_retry_at, record_id LIMIT %(limit)s"
            ).format(scope=scope, waiting=_WAITING)
            rows = await self._session.rows(query, {**params, "limit": limit}, _WaitingRow)
            return [row.to_waiting_record() for row in rows]

    async def retry_now(self, record_id: int) -> ScopeRef | None:
        return await self._update(
            record_id,
            sql.SQL("next_retry_at = now(), retry_count = 0, provenance = provenance - 'admin_notified_at'"),
            {},
        )

    async def discard(self, record_id: int, reason: DiscardReason) -> ScopeRef | None:
        assignments = sql.SQL(
            "ingest_status = 'discarded', next_retry_at = NULL, provenance = provenance || jsonb_build_object("
            "'discard_reason', %(reason)s::text, 'discarded_by', %(admin)s::text, 'discarded_at', now())"
        )
        return await self._update(
            record_id, assignments, {"reason": reason, "admin": self._admission.caller.principal_id}
        )

    async def _update(self, record_id: int, assignments: Query, extra: dict[str, object]) -> ScopeRef | None:
        with self._session.guarded():
            scope, params = self._visible()
            query = sql.SQL(
                "UPDATE raw_records SET {assignments} WHERE record_id = %(record_id)s AND {scope} AND {waiting}"
                " RETURNING org_id, scope_type, owner_id"
            ).format(assignments=assignments, scope=scope, waiting=_WAITING)
            match await self._session.rows(query, {**params, **extra, "record_id": record_id}, _RecordScope):
                case [record]:
                    return record.to_scope()
                case _:
                    return None
