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
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import TypeIs, get_args

from psycopg import sql

from dure_mem.domain.access import Admission
from dure_mem.domain.models import Condition, HmacKey, KnowledgeRevision, ScopeRef, ScopeType
from dure_mem.domain.proposals import (
    CONFIDENCE_FORMULA_VERSION,
    REVIEW_ORDER,
    PendingReason,
    Verdict,
)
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
from dure_mem.ports.llm import Inconsistency
from dure_mem.ports.retry import TIMED_WAITS
from dure_mem.ports.store import (
    LEASE_LENGTH,
    DecisionMode,
    DiscardReason,
    HeldRevision,
    HoldReason,
    Lease,
    LineageInput,
    LineageInputType,
    LiveRecord,
    LiveStatus,
    NewClaim,
    NewProposal,
    NewRecord,
    Opened,
    Proposal,
    ProposalItem,
    RecalledRevision,
    ReviewQueue,
    Waiting,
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


_AUDIT_COLUMNS = sql.SQL("(org_id, actor_principal_id, actor_role, tool, target_kind, target_id, result, error_code)")

_AUDIT_INSERT = sql.SQL(
    "INSERT INTO decision_audit_log {columns}"
    " VALUES (%(org)s, %(principal)s, %(role)s, %(tool)s, %(target_kind)s, %(target_id)s, %(result)s, %(error_code)s)"
).format(columns=_AUDIT_COLUMNS)

# One row for each thing opened, in the order given.
_ADMIN_REVIEW_INSERT = sql.SQL(
    "INSERT INTO decision_audit_log {columns}"
    " SELECT %(org)s, %(principal)s, %(role)s, %(tool)s, kind, target_id, %(result)s, %(error_code)s"
    " FROM unnest(%(kinds)s::text[], %(ids)s::text[]) WITH ORDINALITY AS opened (kind, target_id, place)"
    " ORDER BY place"
).format(columns=_AUDIT_COLUMNS)

_ADMIN_REVIEW_RESULT = "admin_review_used"
# No error goes with a call that succeeded, and the column takes no NULL.
_NO_ERROR_CODE = "NONE"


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
            params = {
                "org": caller.org_id,
                "principal": caller.principal_id,
                "role": caller.role,
                "tool": tool,
                "kinds": [one.kind for one in opened],
                "ids": [str(one.target_id) for one in opened],
                "result": _ADMIN_REVIEW_RESULT,
                "error_code": _NO_ERROR_CODE,
            }
            await self._session.run(_ADMIN_REVIEW_INSERT, params)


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
    proposed: bool

    def to_live_record(self) -> LiveRecord:
        return LiveRecord(
            self.record_id,
            self.ingest_status,
            self.last_error_code,
            lease_expired=self.expired,
            no_change_reasons=_strings(self.no_change_reasons),
            dedup_attached=self.dedup_attached,
            proposed=self.proposed,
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
        # A sub-select of the locking statement keeps the snapshot the statement began with, so it would not see a
        # change set committed while the statement waited for the row. The record is read again once its row is locked.
        if await self._live(scope, content_hmac, locking=True) is None:
            return None
        return await self._live(scope, content_hmac, locking=False)

    async def _live(self, scope: ScopeRef, content_hmac: bytes, *, locking: bool) -> LiveRecord | None:
        with self._session.guarded():
            _require_own_scope(self._admission, scope)
            query = sql.SQL(
                "SELECT record_id, ingest_status, last_error_code,"
                " ({ran_out}) AS expired,"
                " provenance -> 'no_change_reasons' AS no_change_reasons,"
                " provenance @> {attached} AS dedup_attached,"
                " EXISTS (SELECT 1 FROM change_sets"
                " WHERE change_sets.record_id = raw_records.record_id AND {judged}) AS proposed"
                " FROM raw_records WHERE {scope}"
                " AND ingest_status IN ('collected', 'judging_pending', 'judged') ORDER BY record_id LIMIT 1{lock}"
            ).format(
                ran_out=LEASE_RAN_OUT,
                attached=_ATTACHED,
                judged=_JUDGED,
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


async def _lock_held(session: Session, admission: Admission, lease: Lease) -> ScopeRef | None:
    """Lock the record's row until the transaction ends, if lease still holds it, and return the record's scope; None
    when it does not. The lock is taken before anything is written for the record and kept: a takeover of the record
    waits for it. A delete of the record must lock the same row before it looks for what rests on the record, so that
    it waits for this transaction and finds it."""
    held, params = _held(admission, lease)
    lock = sql.SQL("SELECT org_id, scope_type, owner_id FROM raw_records WHERE {} FOR NO KEY UPDATE")
    match await session.rows(lock.format(held), params, _RecordScope):
        case [record]:
            return record.to_scope()
        case _:
            return None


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
            scope = await _lock_held(self._session, self._admission, lease)
            if scope is None:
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


def _is_verdict(word: object) -> TypeIs[Verdict]:
    return word in get_args(Verdict)


def _is_inconsistency(word: object) -> TypeIs[Inconsistency | None]:
    return word is None or word in get_args(Inconsistency)


def _is_id(value: object) -> TypeIs[int]:
    """An id as a row has one. A JSON true or false is an int to Python and is none."""
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_confidence(value: object) -> TypeIs[int | float]:
    return isinstance(value, int | float) and not isinstance(value, bool) and 0 <= value <= 1


def _items_json(items: Sequence[ProposalItem]) -> str:
    """items as change_sets.items keeps them, and as _items reads them back."""
    return json.dumps(
        [
            {
                "claim_id": item.claim_id,
                "claim_text": item.claim_text,
                "quote_text": item.quote_text,
                "conditions": [c.to_json() for c in item.conditions],
                "verdict": item.verdict,
                "confidence": item.confidence,
                "inconsistency": item.inconsistency,
                "target_revision_id": item.target_revision_id,
                "conditions_quoted": item.conditions_quoted,
                "value_changed": item.value_changed,
            }
            for item in items
        ]
    )


def _item_conditions(stored: object) -> tuple[Condition, ...]:
    """The conditions of a candidate in a change set as values. They are a JSON array of objects with a key, a value
    and a quote_text; anything else is damaged data, and a reviewer shown part of them would read something the row
    does not say."""
    damaged = StoreError("a change set's stored conditions are not a list of key, value and quote_text")
    if not isinstance(stored, list):
        raise damaged
    conditions: list[object] = stored  # pyright: ignore[reportUnknownVariableType]
    try:
        return tuple(Condition.from_json(item) for item in conditions)
    except ValueError:
        raise damaged from None


def _items(stored: object) -> tuple[ProposalItem, ...]:
    """The items column of a change set as values. Anything but the candidates a proposal was stored with is damaged
    data: a reviewer shown part of a proposal would decide on something other than what a decision applies."""
    damaged = StoreError("a change set's stored items are not the candidates of a proposal")
    if not isinstance(stored, list):
        raise damaged
    elements: list[object] = stored  # pyright: ignore[reportUnknownVariableType]
    items: list[ProposalItem] = []
    for element in elements:
        match element:
            case {
                "claim_id": object() as claim_id,
                "claim_text": str() as claim_text,
                "quote_text": str() as quote_text,
                "conditions": object() as conditions,
                "verdict": object() as verdict,
                "confidence": object() as confidence,
                "inconsistency": object() as inconsistency,
                "target_revision_id": object() as target,
                "conditions_quoted": bool() as conditions_quoted,
                "value_changed": bool() as value_changed,
            } if (
                _is_id(claim_id)
                and _is_verdict(verdict)
                and _is_confidence(confidence)
                and _is_inconsistency(inconsistency)
                and (target is None or _is_id(target))
            ):
                items.append(
                    ProposalItem(
                        claim_id=claim_id,
                        claim_text=claim_text,
                        quote_text=quote_text,
                        conditions=_item_conditions(conditions),
                        verdict=verdict,
                        confidence=float(confidence),
                        inconsistency=inconsistency,
                        target_revision_id=target,
                        conditions_quoted=conditions_quoted,
                        value_changed=value_changed,
                    )
                )
            case _:
                raise damaged
    return tuple(items)


def _is_pending_reason(word: object) -> TypeIs[PendingReason]:
    return word in get_args(PendingReason)


def _reasons(listed_under: PendingReason, stored: Sequence[object]) -> tuple[PendingReason, ...]:
    """The reasons column of a change set as values: reasons a proposal waits for, the one it is listed under first.
    The table's check holds that, so anything else is damaged data."""
    reasons: tuple[PendingReason, ...] = tuple(word for word in stored if _is_pending_reason(word))
    if len(reasons) != len(stored) or reasons[:1] != (listed_under,):
        raise StoreError("a change set's stored reasons are not those of the one it is listed under")
    return reasons


@dataclass(frozen=True)
class _ClaimId:
    claim_id: int


@dataclass(frozen=True)
class _ChangeSetId:
    change_set_id: int


@dataclass(frozen=True)
class _TargetQuote:
    revision_id: int
    quote_text: str


@dataclass(frozen=True)
class _ProposalRow:
    change_set_id: int
    record_id: int
    org_id: str
    scope_type: ScopeType
    owner_id: str
    base_release_id: int
    previous_change_set_id: int | None
    items: object  # the decoded JSON of the items column
    primary_verdict: Verdict
    effective_confidence: Decimal
    pending_reason: PendingReason
    reasons: list[object]  # the words of the reasons column
    diff_hmac: bytes
    created_at: datetime

    def to_proposal(self) -> Proposal:
        return Proposal(
            change_set_id=self.change_set_id,
            record_id=self.record_id,
            scope=ScopeRef(self.org_id, self.scope_type, self.owner_id),
            base_release_id=self.base_release_id,
            previous_change_set_id=self.previous_change_set_id,
            items=_items(self.items),
            primary_verdict=self.primary_verdict,
            effective_confidence=float(self.effective_confidence),
            reason=self.pending_reason,
            reasons=_reasons(self.pending_reason, self.reasons),
            diff_hmac=self.diff_hmac,
            created_at=self.created_at,
        )


# The columns of a change set that _ProposalRow reads.
_PROPOSAL_COLUMNS = sql.SQL(
    "change_set_id, record_id, org_id, scope_type, owner_id, base_release_id, previous_change_set_id, items,"
    " primary_verdict, effective_confidence, pending_reason, reasons, diff_hmac, created_at"
)

# A revision whose quote an answer may show as the target of a proposal: one written twice could let a retracted
# quote out on one path.
_SHOWS_QUOTE = sql.SQL("status <> 'retracted' AND quote_text IS NOT NULL")

# The change sets made by judging a record. A reconfirm proposal carries its own judge_version and is none of them.
_JUDGED = sql.SQL("judge_version <> 'reconfirm-v0'")


@dataclass(frozen=True)
class PgProposals:
    """candidate_claims and the change sets made by judging a record."""

    _session: Session
    _admission: Admission

    async def add_claims(self, lease: Lease, claims: Sequence[NewClaim]) -> tuple[int, ...] | None:
        with self._session.guarded():
            scope = await _lock_held(self._session, self._admission, lease)
            if scope is None:
                return None
            # One statement for each claim: the ids are matched to the claims by the order they come back in, which
            # one statement for all of them would not promise.
            query = sql.SQL(
                "INSERT INTO candidate_claims (record_id, org_id, scope_type, owner_id, claim_text, quote_text,"
                " quote_norm_hmac, hmac_key_id, quote_start, quote_end, conditions, extractor_version)"
                " VALUES (%(record_id)s, %(org)s, %(scope_type)s, %(owner)s, %(claim_text)s, %(quote_text)s,"
                " %(quote_norm_hmac)s, %(key_id)s, %(quote_start)s, %(quote_end)s, %(conditions)s::jsonb,"
                " %(extractor_version)s) RETURNING claim_id"
            )
            ids: list[int] = []
            for claim in claims:
                params = {
                    **scope_params(scope),
                    "record_id": lease.record_id,
                    "claim_text": claim.claim_text,
                    "quote_text": claim.quote_text,
                    "quote_norm_hmac": claim.quote_norm_hmac,
                    "key_id": claim.hmac_key_id,
                    "quote_start": claim.quote_start,
                    "quote_end": claim.quote_end,
                    "conditions": json.dumps([c.to_json() for c in claim.conditions]),
                    "extractor_version": claim.extractor_version,
                }
                [stored] = await self._session.rows(query, params, _ClaimId)
                ids.append(stored.claim_id)
            return tuple(ids)

    async def last_closed(self, record_id: int) -> int | None:
        with self._session.guarded():
            scope, params = own_scope_filter(self._admission)
            query = sql.SQL(
                "SELECT change_set_id FROM change_sets WHERE record_id = %(record_id)s AND {scope}"
                " AND status IN ('rejected', 'edit_requested', 'stale', 'conflict') AND {judged}"
                " ORDER BY change_set_id DESC LIMIT 1"
            ).format(scope=scope, judged=_JUDGED)
            match await self._session.rows(query, {**params, "record_id": record_id}, _ChangeSetId):
                case [row]:
                    return row.change_set_id
                case _:
                    return None

    async def add(self, lease: Lease, proposal: NewProposal) -> Proposal | None:
        with self._session.guarded():
            scope = await _lock_held(self._session, self._admission, lease)
            if scope is None:
                return None
            # The conflict is on change_sets_one_open_judged_per_record, named by its columns and predicate.
            query = sql.SQL(
                "INSERT INTO change_sets (record_id, org_id, scope_type, owner_id, base_release_id,"
                " read_revision_ids, touched_revision_ids, items, unclaimed_sentences, primary_verdict,"
                " verbalized_confidence, effective_confidence, confidence_formula_version, judge_version,"
                " diff_hmac, pending_reason, reasons, previous_change_set_id)"
                " VALUES (%(record_id)s, %(org)s, %(scope_type)s, %(owner)s, %(base)s, %(read)s::bigint[],"
                " %(touched)s::bigint[], %(items)s::jsonb, %(unclaimed)s::jsonb, %(verdict)s, %(confidence)s,"
                " %(confidence)s, %(formula)s, %(judge_version)s, %(diff_hmac)s, %(reason)s, %(reasons)s::text[],"
                " %(previous)s)"
                " ON CONFLICT (record_id) WHERE status = 'pending' AND {judged} DO NOTHING RETURNING {columns}"
            ).format(judged=_JUDGED, columns=_PROPOSAL_COLUMNS)
            params = {
                **scope_params(scope),
                "record_id": lease.record_id,
                "base": proposal.base_release_id,
                "read": sorted(set(proposal.read_revision_ids)),
                "touched": list(proposal.touched_revision_ids),
                "items": _items_json(sorted(proposal.items, key=lambda item: item.claim_id)),
                "unclaimed": json.dumps(list(proposal.unclaimed_sentences)),
                "verdict": proposal.primary_verdict,
                "confidence": proposal.effective_confidence,
                "formula": CONFIDENCE_FORMULA_VERSION,
                "judge_version": proposal.judge_version,
                "diff_hmac": proposal.diff_hmac,
                "reason": proposal.reasons[0],
                "reasons": list(proposal.reasons),
                "previous": proposal.previous_change_set_id,
            }
            match await self._session.rows(query, params, _ProposalRow):
                case [row]:
                    stored = row.to_proposal()
                case _:
                    return None
            held, held_params = _held(self._admission, lease)
            ended = await self._session.run(
                sql.SQL("UPDATE raw_records SET ingest_status = 'judged', next_retry_at = NULL WHERE {}").format(held),
                held_params,
            )
            if ended != 1:
                raise StoreError("a record whose row is locked for its lease could not be ended with its proposal")
            return stored

    async def waiting_of(self, record_id: int) -> Waiting | None:
        with self._session.guarded():
            scope, params = own_scope_filter(self._admission)
            query = sql.SQL(
                "SELECT {columns} FROM change_sets"
                " WHERE record_id = %(record_id)s AND {scope} AND status = 'pending' AND {judged}"
            ).format(columns=_PROPOSAL_COLUMNS, scope=scope, judged=_JUDGED)
            match await self._session.rows(query, {**params, "record_id": record_id}, _ProposalRow):
                case [row]:
                    proposal = row.to_proposal()
                case _:
                    return None
            targets = [item.target_revision_id for item in proposal.items if item.target_revision_id is not None]
            return Waiting(proposal, await self._quotes(proposal.scope, targets))

    async def target_quotes(self, scope: ScopeRef, revision_ids: Collection[int]) -> Mapping[int, str]:
        with self._session.guarded():
            _require_own_scope(self._admission, scope)
            return await self._quotes(scope, revision_ids)

    async def _quotes(self, scope: ScopeRef, revision_ids: Collection[int]) -> Mapping[int, str]:
        """The quotes target_quotes gives, for a scope already found to be one of the caller's own."""
        if not revision_ids:
            return {}
        query = sql.SQL(
            "SELECT revision_id, quote_text FROM knowledge_revisions"
            " WHERE revision_id = ANY (%(revision_ids)s::bigint[]) AND {scope} AND {shown}"
        ).format(scope=SAME_SCOPE, shown=_SHOWS_QUOTE)
        params = {**scope_params(scope), "revision_ids": list(revision_ids)}
        return {row.revision_id: row.quote_text for row in await self._session.rows(query, params, _TargetQuote)}


@dataclass(frozen=True)
class _HeldRow:
    revision_id: int
    knowledge_id: int
    org_id: str
    scope_type: ScopeType
    owner_id: str
    hold_reason: HoldReason
    claim_text: str | None
    quote_text: str | None

    def to_held(self) -> HeldRevision:
        return HeldRevision(
            revision_id=self.revision_id,
            knowledge_id=self.knowledge_id,
            scope=ScopeRef(self.org_id, self.scope_type, self.owner_id),
            hold_reason=self.hold_reason,
            claim_text=self.claim_text,
            quote_text=self.quote_text,
        )


@dataclass(frozen=True)
class _ScopedQuote:
    revision_id: int
    org_id: str
    scope_type: ScopeType
    owner_id: str
    quote_text: str


@dataclass(frozen=True)
class _ReadAt:
    read_at: datetime


@dataclass(frozen=True)
class PgReview:
    """The review queue: held revisions and waiting change sets, read in the scopes the transaction may see."""

    _session: Session
    _admission: Admission

    async def queue(self, scope_types: Collection[ScopeType], limit: int) -> ReviewQueue:
        with self._session.guarded():
            if limit < 1:
                raise ValueError(f"limit must be at least 1, got {limit}")
            scope, scope_params = scope_filter(self._admission)
            params = {**scope_params, "kinds": list(scope_types)}
            [clock] = await self._session.rows(sql.SQL("SELECT now() AS read_at"), {}, _ReadAt)
            held = await self._session.rows(
                sql.SQL(
                    "SELECT revision_id, knowledge_id, org_id, scope_type, owner_id, hold_reason, claim_text,"
                    " quote_text FROM knowledge_revisions WHERE {scope} AND scope_type = ANY (%(kinds)s::text[])"
                    " AND status = 'held' AND to_release_id IS NULL ORDER BY created_at, revision_id LIMIT %(limit)s"
                ).format(scope=scope),
                {**params, "limit": limit},
                _HeldRow,
            )
            left = limit - len(held)
            proposals = await self._proposals(scope, params, left) if left else []
            quotes = await self._quotes(scope, scope_params, proposals)
            waiting = tuple(Waiting(proposal, quotes[proposal.change_set_id]) for proposal in proposals)
            return ReviewQueue(tuple(row.to_held() for row in held), waiting, clock.read_at)

    async def _proposals(self, scope: sql.SQL, params: Mapping[str, object], limit: int) -> list[Proposal]:
        # The proposals a retract or a delete made come before the judged ones, then the verdict decides.
        query = sql.SQL(
            "SELECT {columns} FROM change_sets"
            " WHERE {scope} AND scope_type = ANY (%(kinds)s::text[]) AND status = 'pending'"
            " ORDER BY (pending_reason = 'reconfirm_superseded') DESC,"
            " array_position(%(order)s::text[], primary_verdict), created_at, change_set_id LIMIT %(limit)s"
        ).format(columns=_PROPOSAL_COLUMNS, scope=scope)
        rows = await self._session.rows(query, {**params, "order": list(REVIEW_ORDER), "limit": limit}, _ProposalRow)
        return [row.to_proposal() for row in rows]

    async def _quotes(
        self, scope: sql.SQL, scope_params: Mapping[str, object], proposals: Sequence[Proposal]
    ) -> Mapping[int, Mapping[int, str]]:
        """For each proposal, by its change set id, the quotes of its targets in the proposal's own scope, among the
        scopes the transaction may see: read for all of them at once, and each kept only for a proposal of the scope
        its revision is in. Every proposal has a key, one with no quote to show an empty mapping."""
        wanted = {
            item.target_revision_id
            for proposal in proposals
            for item in proposal.items
            if item.target_revision_id is not None
        }
        if not wanted:
            return {proposal.change_set_id: {} for proposal in proposals}
        query = sql.SQL(
            "SELECT revision_id, org_id, scope_type, owner_id, quote_text FROM knowledge_revisions"
            " WHERE revision_id = ANY (%(revision_ids)s::bigint[]) AND {scope} AND {shown}"
        ).format(scope=scope, shown=_SHOWS_QUOTE)
        rows = await self._session.rows(query, {**scope_params, "revision_ids": sorted(wanted)}, _ScopedQuote)
        found = {row.revision_id: (ScopeRef(row.org_id, row.scope_type, row.owner_id), row.quote_text) for row in rows}
        return {
            proposal.change_set_id: {
                target: found[target][1]
                for item in proposal.items
                if (target := item.target_revision_id) in found and found[target][0] == proposal.scope
            }
            for proposal in proposals
        }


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
