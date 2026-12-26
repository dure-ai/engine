"""The store port: every query on knowledge runs in a unit of work bound to an authenticated caller. The ledger sink
and the startup model check are the exceptions, each a registered module that reads no caller's rows.

The port is async: every method that reaches the database is awaited, so a request waiting on the database does not
hold the event loop that every other request runs on."""

from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal, Protocol

from dure_mem.domain.access import Admission
from dure_mem.domain.models import (
    CallerPrincipal,
    Condition,
    HmacKey,
    InternalCapability,
    KnowledgeRevision,
    ScopeRef,
    ScopeType,
)
from dure_mem.domain.proposals import PendingReason, Verdict, ordered_reasons, primary_verdict, proposal_confidence
from dure_mem.domain.text_norm import diff_hash_text
from dure_mem.errors import LlmFailureReason
from dure_mem.ports.embedder import Vector
from dure_mem.ports.llm import ExistingKnowledgeBrief, Inconsistency

# The raw_records.ingest_status values of a record that a new submission of the same text answers with, rather
# than storing the text again. A discarded record is judged again when its text comes back, and a tombstoned one
# refuses the text.
LiveStatus = Literal["collected", "judging_pending", "judged"]


# What a derived row can be made from: the input_type values of lineage_edges.
LineageInputType = Literal["record", "claim", "change_set", "revision"]


@dataclass(frozen=True)
class LineageInput:
    """One row an artifact was derived from, for lineage_edges. Deletion follows these edges to find what to
    remove with the row."""

    input_type: LineageInputType
    input_id: str


@dataclass(frozen=True)
class Neighbour:
    revision_id: int
    cosine_distance: float  # 0 for the same direction, up to 2 for the opposite one


@dataclass(frozen=True)
class KeywordHit:
    revision_id: int
    score: float  # BM25 over the rows the search covered; only comparable within one search


# decision_records.decision_mode: who confirmed a revision, the engine or a person.
DecisionMode = Literal["auto", "human"]


@dataclass(frozen=True)
class RecalledRevision:
    """A revision as memory_recall answers with it. The scope travels with it, so the check before the answer leaves
    can compare each item with the caller."""

    revision_id: int
    knowledge_id: int
    scope: ScopeRef
    claim_text: str
    quote_text: str
    conditions: tuple[Condition, ...]
    source_record_ids: tuple[int, ...]
    external_source_ids: tuple[str, ...]
    decision_mode: DecisionMode  # of the decision that confirmed it


class ReleaseReader(Protocol):
    async def current_id(self) -> int:
        """The caller's org release that the request pins. Read it once per request, as the first statement of the
        transaction the request reads in, and pass it to every query of that request. A request may do work that
        reads nothing before it, such as embedding a query."""
        ...


class KnowledgeReader(Protocol):
    """Reads only active revisions that are live at the given release and visible to the caller."""

    async def list_visible(self, release_id: int, *, limit: int) -> list[KnowledgeRevision]: ...

    async def get(self, revision_id: int, release_id: int) -> KnowledgeRevision | None:
        """None both when the revision does not exist and when the caller may not see it."""
        ...

    async def recalled(self, revision_ids: Collection[int], release_id: int) -> list[RecalledRevision]:
        """Those of revision_ids that are still active, live at release_id and in the caller's own scopes, in no
        particular order; an id that is not is left out. Admin review does not widen it. memory_recall builds its answer from this read only, and makes it last,
        so a revision retracted, held or deleted after its search is not answered.

        Raises StoreError for a returned revision whose adding release has no decision record. The schema requires
        one for every confirm release, so such a revision was added by some other release, which is a data error. It
        fails the whole read, even when the revision is a candidate the answer would not have kept."""
        ...


@dataclass(frozen=True)
class NewRecord:
    """A record to store. text is the NFC form the quote offsets index; content_hmac is computed from it."""

    scope: ScopeRef
    author_principal_id: str
    content_hmac: bytes
    hmac_key_id: str
    text: str
    external_doc_id: str | None


@dataclass(frozen=True)
class LiveRecord:
    """lease_expired: a collected record whose lease has run out, because its request stopped (a crash, or a database
    error after the record committed) or is still running slowly; the next request for the same text takes it over, or
    the judging retry job moves it to judging_pending, whichever comes first.
    no_change_reasons: what mark_judged stored for a record that ended with no candidate left.
    dedup_attached: a record that mark_attached ended, every candidate of which a revision already said.
    proposed: a record that a change set was made of by judging it, read from its change sets."""

    record_id: int
    status: LiveStatus
    last_error_code: str | None
    lease_expired: bool
    no_change_reasons: tuple[str, ...]
    dedup_attached: bool
    proposed: bool


# How long a lease holds a collected record. Work under one lease has to end within it.
LEASE_LENGTH = timedelta(minutes=10)


@dataclass(frozen=True)
class Lease:
    """A request's hold on a collected record. until is both when the hold runs out and the hold's identity: every
    lease is taken in its own transaction at its own now(), so a request whose lease was taken over no longer
    matches the record and its writes change nothing. A slow request can outlive its lease, so this is what keeps a
    late request from overwriting the one that took over."""

    record_id: int
    until: datetime


class RecordWriter(Protocol):
    """raw_records and record_blobs, always in the caller's own scopes: admin review does not widen them. A method that
    takes a scope refuses another one with StoreAccessError. take_over raises StoreError for a record in another
    scope; renew and the methods that mark a record change nothing and answer None or False, as for a lease that is
    no longer held."""

    async def lock_content(self, scope: ScopeRef, content_hmac: bytes) -> None:
        """Take the transaction-scoped advisory lock for this text in this scope, so that two requests carrying the
        same text check for each other and store one record. A wait longer than lock_timeout raises
        LockTimeoutError."""
        ...

    async def is_tombstoned(self, scope: ScopeRef, content_hmac: bytes) -> bool: ...

    async def find_live(self, scope: ScopeRef, content_hmac: bytes) -> LiveRecord | None:
        """The oldest record of this text in this scope that is neither discarded nor tombstoned."""
        ...

    async def lock_live(self, scope: ScopeRef, content_hmac: bytes) -> LiveRecord | None:
        """find_live, holding the record's row lock until the transaction ends, for a write transaction that decides
        on it. A request still working on the record cannot change its state between this read and the decision:
        its write waits, and then finds the lease taken over. The record is read as it is once the lock is held, with
        what a transaction that held the row before committed. Read-only transactions use find_live."""
        ...

    async def add(self, record: NewRecord) -> Lease:
        """Store the metadata in raw_records and the text in record_blobs, as source_kind mcp_record and status
        collected, leased to this request."""
        ...

    async def take_over(self, record_id: int) -> Lease:
        """Lease a collected record whose lease has expired to this request. Raises StoreError when the record is
        not collected, its lease is still held, or the caller may not see it."""
        ...

    async def renew(self, lease: Lease) -> Lease | None:
        """A fresh lease on the same record, or None when the lease is no longer held: another request took the
        record over, or it is no longer collected. Taken where one step on the record ends and the next starts,
        before judging and before the proposal, so that only the holder goes on."""
        ...

    async def mark_judging_pending(self, lease: Lease, reason: LlmFailureReason) -> bool:
        """A leased record whose LLM call failed. Every reason but invalid_response is due for a retry in a minute;
        invalid_response gives the same answer again, so it waits for an admin. False, changing nothing, when the lease
        is no longer held."""
        ...

    async def release(self, lease: Lease) -> bool:
        """End a leased record's lease now and leave it collected, for a request that stopped before its judging
        ended: the next request for the same text, or the judging retry job, takes the record at once, rather than
        once the lease has run out. False, changing nothing, when the lease is no longer held."""
        ...

    async def mark_judged(self, lease: Lease, *, no_change_reasons: Sequence[str] = ()) -> bool:
        """A leased record whose judging has ended. no_change_reasons are the gate's drop reasons of a record that
        ended with no candidate left, kept so that the same text sent again gets the same answer. False, changing
        nothing, when the lease is no longer held."""
        ...

    async def mark_attached(self, lease: Lease) -> bool:
        """A leased record whose judging has ended with every candidate attached to a revision that already says
        the same. The record is judged, and remembers how it ended so that the same text sent again gets the same
        answer. False, changing nothing, when the lease is no longer held."""
        ...


# Why an admin discards a record that waits for judging. not_knowledge: the text holds nothing to keep. duplicate: the
# same knowledge came in another record. unprocessable: the model cannot answer for this text, as when it gives an
# invalid response every time. other: none of these; the admin keeps the details elsewhere.
DiscardReason = Literal["not_knowledge", "duplicate", "unprocessable", "other"]


@dataclass(frozen=True)
class WaitingRecord:
    """A memory_record record in judging_pending, as an admin reviews it: never its text. code is its last_error_code,
    retry_count the timed retries it has had, and due_at when the judging retry job takes it next, or None when it
    waits for an admin."""

    record_id: int
    scope: ScopeRef
    code: str | None
    retry_count: int
    due_at: datetime | None


class WaitingRecords(Protocol):
    """The memory_record records that wait for judging, for an admin under admin review: only rows the transaction may
    see, and only in judging_pending. A record a request or the retry job is working on is collected, so none of these
    methods reaches it. Each method refuses a transaction without admin review with StoreAccessError."""

    async def waiting(self, *, limit: int) -> list[WaitingRecord]:
        """Those waiting for an admin first, then the rest by when they are due, each group by record id."""
        ...

    async def retry_now(self, record_id: int) -> ScopeRef | None:
        """Make the record due now with its timed retries reset, so the judging retry job takes it at its next visit
        and an admin is told again if it comes back. Returns the record's scope, or None, changing nothing, when no
        such record waits."""
        ...

    async def discard(self, record_id: int, reason: DiscardReason) -> ScopeRef | None:
        """Set the record discarded and keep reason, the admin and the time in its provenance. The text is kept, and
        the same text sent again makes a new record. Returns the record's scope, or None, changing nothing, when no
        such record waits."""
        ...


class SuppressionReader(Protocol):
    async def suppressed_quotes(self, scope: ScopeRef, quote_hmacs: Collection[bytes]) -> frozenset[bytes]:
        """Those of quote_hmacs that suppressed_hmacs holds for this scope. Refuses a scope the caller may not see
        with StoreAccessError."""
        ...


class EmbedCache(Protocol):
    """Passage vectors found by the HMAC of the passage text, so the cache never holds the text. A row belongs to one
    scope and one model: the same text in another scope, or under another model, is another row.

    model is always the embedder's passage model (EmbedderPort.passage_model), not the model id a call answered with
    (EmbedCallMeta.model): search and the startup check filter on the configured one, so a vector cached under
    another id would never be found.

    Both methods raise StoreAccessError, refusing the commit, when the caller may not see scope.
    """

    async def get(self, scope: ScopeRef, model: str, text_hmac: bytes) -> Vector | None:
        """The vector stored for the key, or None. pgvector stores each value as a float32, so the values come back
        rounded to float32, not as the doubles given to put."""
        ...

    async def put(
        self, scope: ScopeRef, model: str, text_hmac: bytes, emb: Vector, *, lineage: Sequence[LineageInput]
    ) -> bool:
        """Store emb unless a vector is already there for the same key, and record each lineage input either way.
        Returns whether emb was stored. lineage must name at least one input, so deletion can find every cache row.
        Raises ValueError for a vector the store cannot compare (domain.vectors.vector_problem)."""
        ...


class RevisionIndex(Protocol):
    """The index columns of a revision, written at confirm: its vector and model, its term counts and its length in
    terms."""

    async def write_at_confirm(self, revision_id: int, *, model: str, passage: str, key: HmacKey) -> None:
        """Index an active revision the caller may see, in the confirming transaction. passage is the revision's
        passage, domain.terms.passage_text of its claim and conditions, as it was embedded. Everything stored is
        derived from it here, so a caller cannot pair the vector of one text with the terms of another, nor store terms
        a query would not meet:

        - the vector is copied from embed_cache, in the revision's own scope, under model and the cache key
          domain.text_norm.embed_text_hmac(key.secret, passage);
        - revision_terms gets domain.terms.passage_terms(passage), and doc_len its length.

        It makes no network call. model is the configured passage model, as for EmbedCache. Raises
        IndexInputMissingError when the cache has no such vector, RevisionNotIndexableError, whose reason says which,
        when the revision is missing or hidden, not active, or already indexed, and ValueError or TypeError for a
        passage that is not text or a key that is not an HmacKey."""
        ...


class RevisionSearch(Protocol):
    """Search over the indexed revisions in the caller's own scopes: its personal scope, its team's and its org's.
    Admin review does not widen a search. scope_type narrows a search to the caller's own scope of that type; it never
    names a scope, so it cannot widen one. Both searches apply the caller's scopes, scope_type and the release before
    they rank or limit, so a row the caller may not see neither takes a place nor moves a score."""

    async def by_terms(
        self, terms: Collection[str], release_id: int, *, scope_type: ScopeType | None = None, k: int
    ) -> list[KeywordHit]:
        """The k revisions with the best BM25 score for terms, best first, by revision_id on a tie: active, live
        at release_id, in the caller's own scopes, indexed, and of scope_type when it is given. The document count, the
        average length and each term's document frequency are counted over exactly those revisions, at the same
        moment, so adding or removing a row outside them changes no score. Each distinct term counts once. No terms
        give no hits. Raises TypeError for a single str, which would otherwise be read as its letters."""
        ...

    async def nearest(
        self, emb: Vector, release_id: int, *, model: str, k: int, scope_type: ScopeType | None = None
    ) -> list[Neighbour]:
        """The k active revisions live at release_id, in the caller's own scopes, embedded by model and of scope_type
        when it is given, closest to emb by cosine distance, closest first, and by revision_id on a tie. The search is
        exact.

        Raises ValueError for a query vector the store cannot compare, a zero vector included: its distance to
        anything is undefined. The embedder never answers one (it fails the call instead), so a zero query here is
        a bug in the caller, not a query that should score 0.
        """
        ...

    async def nearest_in_scope(
        self, scope: ScopeRef, queries: Sequence[Vector], release_id: int, *, model: str, k: int
    ) -> list[list[ExistingKnowledgeBrief]]:
        """For each query vector, in the order given, the k active revisions of scope that are live at release_id
        and embedded by model, in the order of nearest, each as what a judge compares a candidate with.

        Only scope is searched, not the caller's other scopes: a candidate is judged against the knowledge of the
        scope it was recorded in, and one judgement reads one scope. Raises StoreAccessError for a scope the caller
        may not see, ValueError as nearest does, and StoreError for a revision whose stored conditions are not a
        list of key, value and quote_text.
        """
        ...


class RevisionSources(Protocol):
    """The source records of revisions: the records whose text says what a revision says. A delete of a record
    must find the revisions that rest on it here."""

    async def attach(self, lease: Lease, revision_ids: Collection[int]) -> frozenset[int]:
        """Add the leased record to the sources of each of revision_ids that is still current (active, and closed
        by no release) and in the record's own scope, and return the ids of those revisions; one that already named
        the record is returned too. A revision that is not returned was replaced, held, retracted or deleted since
        it was read, or is in another scope.

        The record's row stays locked until the transaction ends. A delete of the record must lock that row before
        it looks for the revisions that rest on the record: it then waits, and finds these. Nothing is added, and no
        id is returned, when the lease is no longer held or the record is not in one of the caller's own scopes.
        Raises StoreAccessError when the transaction does not hold the dedup_attach capability.
        """
        ...


@dataclass(frozen=True, kw_only=True)
class NewClaim:
    """A judged candidate to keep in candidate_claims: what it says, where its quote is in the record's text, and
    the key and the extractor it came from."""

    claim_text: str
    quote_text: str
    quote_norm_hmac: bytes
    hmac_key_id: str
    quote_start: int
    quote_end: int
    conditions: tuple[Condition, ...]
    extractor_version: str


@dataclass(frozen=True, kw_only=True)
class ProposalItem:
    """One candidate of a proposal, as change_sets.items keeps it. It holds no text of another revision: the quote of
    target_revision_id is read when an answer is built, so deleting what that revision rests on leaves no copy here.

    conditions_quoted and value_changed are what the gates found when the candidate was judged: whether each of its
    conditions is quoted from the record's text, and whether it would change a number, a date, a negation or an
    exception marker of its target. They are kept because the target may have changed by the time a decision is
    recorded with them."""

    claim_id: int
    claim_text: str
    quote_text: str
    conditions: tuple[Condition, ...]
    verdict: Verdict
    confidence: float
    inconsistency: Inconsistency | None
    target_revision_id: int | None
    conditions_quoted: bool
    value_changed: bool


@dataclass(frozen=True)
class NewProposal:
    """The change set to store for a judged record. read_revision_ids are the revisions the judge was shown; the
    revisions it touches, its primary verdict and its confidence follow from items. reasons are why a person decides
    it, each once, in the order ordered_reasons gives, so that the first is the one it is listed under.
    previous_change_set_id is the closed change set of the record that this one follows, as last_closed gives it,
    and diff_hmac was taken over it."""

    base_release_id: int
    read_revision_ids: tuple[int, ...]
    items: tuple[ProposalItem, ...]
    unclaimed_sentences: tuple[str, ...]
    judge_version: str
    diff_hmac: bytes
    reasons: tuple[PendingReason, ...]
    previous_change_set_id: int | None

    def __post_init__(self) -> None:
        if not self.items or not self.reasons:
            raise ValueError("a proposal has at least one candidate and one reason a person decides it for")
        if self.reasons != ordered_reasons(self.reasons):
            raise ValueError("a proposal's reasons are each given once, in the order they are listed in")
        if "reconfirm_superseded" in self.reasons:
            raise ValueError("reconfirm_superseded is the reason of a reconfirm proposal, not of one judging made")
        # Refused here, where the hash is made, as it would be where it is shown.
        _ = diff_hash_text(self.diff_hmac)

    @property
    def primary_verdict(self) -> Verdict:
        return primary_verdict(item.verdict for item in self.items)

    @property
    def effective_confidence(self) -> float:
        return proposal_confidence(item.confidence for item in self.items)

    @property
    def touched_revision_ids(self) -> tuple[int, ...]:
        """The revisions its items name, each once, in the order of their ids."""
        return tuple(sorted({item.target_revision_id for item in self.items if item.target_revision_id is not None}))


@dataclass(frozen=True)
class Proposal:
    """A stored change set that waits for a decision. items are in the order of claim_id. effective_confidence is the
    value the row holds, which keeps three decimals. reason is the one it is listed under; reasons are all of them,
    reason first, as the row keeps them, so that the same text sent again gets the same answer."""

    change_set_id: int
    record_id: int
    scope: ScopeRef
    base_release_id: int
    previous_change_set_id: int | None
    items: tuple[ProposalItem, ...]
    primary_verdict: Verdict
    effective_confidence: float
    reason: PendingReason
    reasons: tuple[PendingReason, ...]
    diff_hmac: bytes
    created_at: datetime


@dataclass(frozen=True)
class Waiting:
    """A proposal that waits for a decision, as an answer shows it: the stored change set and, for each of its targets
    that still has a quote to show, that quote as the store held it in the transaction that read both."""

    proposal: Proposal
    target_quotes: Mapping[int, str]


class ProposalStore(Protocol):
    """candidate_claims and the change sets made by judging a record, always in the caller's own scopes: admin review
    does not widen what a request writes or answers its own record with. A reconfirm proposal, which a retract or a
    delete makes, is not one of these change sets."""

    async def add_claims(self, lease: Lease, claims: Sequence[NewClaim]) -> tuple[int, ...] | None:
        """Store claims as candidates of the leased record, in its scope, and return their claim ids in the order
        given. The record's row stays locked until the transaction ends, so nothing takes the record over before the
        proposal made of these claims is stored with it. None, storing nothing, when the lease is no longer held."""
        ...

    async def last_closed(self, record_id: int) -> int | None:
        """The newest change set of the record that was rejected, sent back for an edit, or closed as stale or in
        conflict: the one a new proposal of the record follows. None when there is none; an approved change set is
        not followed."""
        ...

    async def add(self, lease: Lease, proposal: NewProposal) -> Proposal | None:
        """Store proposal as the pending change set of the leased record, end the record's judging with it, and
        return it as stored: the record is judged from here on. None, storing nothing and leaving the record as it
        is, when the lease is no longer held or the record already has a change set that waits for a decision: a
        record has one at a time."""
        ...

    async def waiting_of(self, record_id: int) -> Waiting | None:
        """The change set of the record that waits for a decision, with the quotes of its targets as target_quotes
        gives them, or None when none waits."""
        ...

    async def target_quotes(self, scope: ScopeRef, revision_ids: Collection[int]) -> Mapping[int, str]:
        """The quote of each of revision_ids that is in scope and still has one to show: a retracted revision is
        shown on no path, and a deleted one holds no text. Read when an answer is built and when a diff_hash is taken,
        never kept with the proposal. Raises StoreAccessError for a scope that is not one of the caller's own."""
        ...


HoldReason = Literal["source_deleted", "quote_lost"]


@dataclass(frozen=True)
class HeldRevision:
    """A revision that answers leave out until a person has looked at it. One held because what it rested on was
    deleted holds no text; one held because its quote is no longer in its source keeps its own."""

    revision_id: int
    knowledge_id: int
    scope: ScopeRef
    hold_reason: HoldReason
    claim_text: str | None
    quote_text: str | None


@dataclass(frozen=True)
class ReviewQueue:
    """The start of the review queue, in the order a reviewer takes it. read_at is the database's time of the
    read, by which the days a proposal has waited are counted."""

    held: tuple[HeldRevision, ...]
    proposals: tuple[Waiting, ...]
    read_at: datetime


class ReviewReader(Protocol):
    """What waits for a person: held revisions and change sets, those a retract or a delete made included."""

    async def queue(self, scope_types: Collection[ScopeType], limit: int) -> ReviewQueue:
        """What waits in the scopes of scope_types that the transaction may see, which admin review widens to the
        caller's whole org. Held revisions come first, in the order they were made: the store keeps no time of a
        hold. Then the proposals a retract or a delete made, then the others by the verdict each is listed under, in
        the order of domain.proposals.REVIEW_ORDER, the oldest first within each. At most limit entries in all,
        counted from the top, so held revisions alone can fill it.

        Every pending change set, a reconfirm proposal included, must hold its items in the shape a judged one
        does: one that does not fails the whole read with a StoreError, for every caller whose queue it is in.
        Raises ValueError for a limit below 1."""
        ...


@dataclass(frozen=True)
class Opened:
    """A change set, a revision or a record that admin review showed a caller, or let them change, outside their own
    scopes."""

    kind: Literal["change_set", "revision", "record"]
    target_id: int


class AuditWriter(Protocol):
    async def add_admin_review(self, tool: str, opened: Sequence[Opened]) -> None:
        """Record, as the transaction's caller, that tool opened each of opened through admin review: one
        admin_review_used row for each, none of which holds any text. Raises StoreAccessError in a transaction
        without admin review."""
        ...


class UnitOfWork(Protocol):
    """One transaction for one caller. Repositories reached through it apply the caller's scope filter
    and take the request's pinned release id as a bind parameter.

    When the block raises or is cancelled, the transaction rolls back and the original error propagates, even if the
    rollback fails too; the connection goes back to the pool idle, or is closed. When a failure inside the block was
    caught and the block still ended normally, the transaction rolls back and CommitRefusedError is raised.
    """

    @property
    def admission(self) -> Admission:
        """The caller and what this transaction may see. admin_review is True only when the entry granted admin
        review for this request; it widens visibility to the caller's whole org. It is a checked call argument,
        never a database setting."""
        ...

    @property
    def releases(self) -> ReleaseReader: ...

    @property
    def knowledge(self) -> KnowledgeReader: ...

    @property
    def records(self) -> RecordWriter: ...

    @property
    def suppressions(self) -> SuppressionReader: ...

    @property
    def waiting_records(self) -> WaitingRecords: ...

    @property
    def embed_cache(self) -> EmbedCache: ...

    @property
    def revision_index(self) -> RevisionIndex: ...

    @property
    def revision_search(self) -> RevisionSearch: ...

    @property
    def revision_sources(self) -> RevisionSources: ...

    @property
    def proposals(self) -> ProposalStore: ...

    @property
    def review(self) -> ReviewReader: ...

    @property
    def audit(self) -> AuditWriter: ...

    async def commit_release_lock(self) -> int:
        """Lock the caller's org release pointer with SELECT ... FOR UPDATE until the transaction ends, and
        return the release it names, read once the lock is granted. Confirm, retract, hold and delete all take
        this lock first and use the returned release, never one read before the lock. A wait longer than
        lock_timeout rolls back with LockTimeoutError."""
        ...


# Told that a write transaction has committed. The MCP entry passes one in, so that it does not invite a caller to
# send a call again after the call has written: the write would be applied twice.
type WriteCommitted = Callable[[], None]


class StorePort(Protocol):
    """Opens units of work. Each one holds a database connection only while its block runs; the unit of
    work cannot be used after the block ends.

    Both methods raise StoreAccessError before touching the database when caller is not a
    CallerPrincipal, when admin_review is not a bool or is asked for by a caller whose role is not admin, or
    (write_tx) when internal_capability names another org. Every database failure leaves as a StoreError.
    A connection lost before the block starts raises a retryable ConnectionLostError, since nothing has run. One
    lost inside the block of write_tx, or at its commit, raises one that is not retryable, and the block is never
    run again. A session the server ends because its block sat idle in the transaction is not retryable either,
    in a read too. Reads go through read, the one place that runs a read again.

    The store calls its WriteCommitted once a write_tx has committed. Only writes made through write_tx count: a
    ledger row written on its own connection does not. A call whose read is lost after a paid model call is still
    told it may be sent again; when the client resends the whole tool call, that call makes the model call again
    and gets its own ledger row. The store's own second run of a read repeats no model call, and no row is written
    twice.
    """

    def write_tx(
        self,
        caller: CallerPrincipal,
        *,
        admin_review: bool = False,
        internal_capability: InternalCapability | None = None,
    ) -> AbstractAsyncContextManager[UnitOfWork]:
        """A write transaction for caller, entered with async with. It runs in READ COMMITTED whatever the server's
        default, so a statement that waited for a lock (the content lock, a record's row lock, the release pointer)
        sees what the lock's previous holder committed. It commits when the block ends and rolls back when the block
        raises or is cancelled; a cancel that arrives during COMMIT is delivered once the outcome is known."""
        ...

    async def read[T](
        self, caller: CallerPrincipal, block: Callable[[UnitOfWork], Awaitable[T]], *, admin_review: bool = False
    ) -> T:
        """Run block in a read-only transaction and return what it returns; a write through the unit of work fails
        with a StoreError. The transaction runs in READ COMMITTED whatever the server's default, so each statement
        sees what committed before it started. When the connection is lost, block runs once more on a new
        connection, so it must have no effect outside the transaction. A second loss in a row raises a
        retryable ConnectionLostError. A session the server ended because the block sat idle is not run again, and
        its ConnectionLostError is not retryable. A cancelled block is not run again."""
        ...

