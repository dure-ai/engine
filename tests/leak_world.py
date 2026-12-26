"""The world the leak scenarios run in: the engine served over MCP on Postgres, one caller per principal with a token of
their own, and in each of the 14 buckets something only that bucket may show.

Every answer goes through LeakWorld.call, which fails the scenario when the answer, or what the model was shown on the
way to it, holds anything of a scope the caller may not see: the word planted there, the id of a row stored there, or
the name of its owner. So a scenario states what its caller should get, and cannot forget to look for what they should
not.
"""

import json
import re
from collections.abc import AsyncGenerator, Iterable, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import count
from typing import cast, override

import psycopg
from httpx2 import AsyncClient
from psycopg import sql

from dure_mem.adapters.mcp.entry import DureMCPServer
from dure_mem.adapters.mcp.pending_tool import add_pending_tool
from dure_mem.adapters.mcp.recall_tool import add_recall_tool
from dure_mem.adapters.mcp.record_tool import add_record_tool
from dure_mem.adapters.mcp.server import build_app
from dure_mem.app.decision_service import DecisionService
from dure_mem.app.ingest_service import IngestService
from dure_mem.app.proposal_service import propose
from dure_mem.app.recall_service import RecallService
from dure_mem.config import ServerSettings
from dure_mem.domain.models import CallerPrincipal, Condition, HmacKey, ScopeRef
from dure_mem.domain.text_norm import content_hmac, quote_norm_hmac
from dure_mem.domain.tokens import IssuedToken, Scope, allowed_scopes
from dure_mem.errors import LlmFailureReason
from dure_mem.infra.hash_embedder import HashEmbedder
from dure_mem.infra.postgres.connection_type import Connection
from dure_mem.infra.postgres.pool import AsyncPool
from dure_mem.infra.postgres.uow import PgStore
from dure_mem.infra.upstage.fake import FakeLlm
from dure_mem.ports.audit import AuditPort
from dure_mem.ports.embedder import EmbedderPort
from dure_mem.ports.ledger import TokenUsage
from dure_mem.ports.llm import (
    Comparison,
    ExistingKnowledgeBrief,
    ExtractedClaimDraft,
    Extraction,
    LlmCallMeta,
    LlmComparisonResult,
)
from tests.db import DbUnderTest
from tests.mcp_http_client import apost, rpc, serving
from tests.proposal_db import waiting
from tests.recall_db import RecallSeed, confirm, hold, open_seed, publish
from tests.record_world import KEY
from tests.store_db import ORGS, TEAMS, TEST_SETTINGS, Seeded, add_release, buckets, callers, first_int, open_store
from tests.untyped import JsonObject, json_list, json_object

PLAN = "rollout plan"  # in the passage every bucket holds from the start
# One word for each bucket, in no message, field name or other text of the engine.
WORDS = (
    *("albatross", "barracuda", "chinchilla", "dragonfly", "echidna", "flamingo", "grasshopper"),
    *("hedgehog", "jackrabbit", "kingfisher", "mongoose", "nightingale", "porcupine", "wolverine"),
)
# Ids start far apart, so a six-digit number in an answer names one row of one table.
FIRST_REVISION, FIRST_KNOWLEDGE, FIRST_RECORD, FIRST_CHANGE_SET = 310_001, 520_001, 730_001, 910_001
# The key of the hash each proposal carries. The hash is in no mark: it says nothing without the key.
DIFF_KEY = HmacKey("leak-diff-key", b"d" * 32)


# ---- Who asks, and who may see what.


def leak_callers() -> list[CallerPrincipal]:
    """The principals of the 14-bucket seed, with one change: globex-org's bob is a reviewer in team-b, while acme-org's
    is a member in team-a. With the same team and role under a name in both orgs, a principal read from the wrong org
    would look right."""
    return [
        replace(who, team_id="team-b", role="reviewer")
        if (who.org_id, who.principal_id) == ("globex-org", "bob")
        else who
        for who in callers()
    ]


def seen_by(who: CallerPrincipal) -> list[ScopeRef]:
    """The three scopes who may see. Written out, not asked of can_see_scope, which the engine uses too."""
    return [
        ScopeRef(who.org_id, "personal", who.principal_id),
        ScopeRef(who.org_id, "team", who.team_id),
        ScopeRef(who.org_id, "org", "*"),
    ]


def hidden_from(who: CallerPrincipal) -> list[ScopeRef]:
    return [scope for scope in buckets() if scope not in seen_by(who)]


def other_org(who: CallerPrincipal) -> str:
    [org] = [org for org in ORGS if org != who.org_id]
    return org


def hidden_of_each_kind(who: CallerPrincipal) -> list[ScopeRef]:
    """One hidden scope for each way to be hidden: another member's and the other team's in who's org, and in the other
    org the three with the owners of who's own scopes, which only the org tells apart."""
    colleague = next(c for c in leak_callers() if c.org_id == who.org_id and c.principal_id != who.principal_id)
    [team] = [team for team in TEAMS if team != who.team_id]
    return [
        ScopeRef(who.org_id, "personal", colleague.principal_id),
        ScopeRef(who.org_id, "team", team),
        *(replace(scope, org_id=other_org(who)) for scope in seen_by(who)),
    ]


def reviewed_by(who: CallerPrincipal) -> list[ScopeRef]:
    """The scopes whose review queue who reads: a member none, a reviewer their own team's, an admin every scope of the
    org."""
    match who.role:
        case "member":
            return []
        case "reviewer":
            return [ScopeRef(who.org_id, "team", who.team_id)]
        case "admin":
            return [scope for scope in buckets() if scope.org_id == who.org_id]


def queues_closed_to(who: CallerPrincipal) -> list[ScopeRef]:
    """One scope of each kind whose queue who does not read: who's own scopes and the hidden ones of each kind, less
    what who reviews."""
    return [scope for scope in (*seen_by(who), *hidden_of_each_kind(who)) if scope not in reviewed_by(who)]


# ---- What gives a scope away.


def strings_in(value: object) -> Iterator[str]:
    """Every string and number in a decoded JSON value, keys included. A string that is itself JSON, as a tool's text
    content is, also gives what is in it."""
    match value:
        case dict():
            for key, item in json_object(cast(object, value)).items():
                yield key
                yield from strings_in(item)
        case list():
            for item in json_list(cast(object, value)):
                yield from strings_in(item)
        case str():
            yield value
            if value.startswith(("{", "[")):
                try:
                    inner: object = json.loads(value)
                except ValueError:
                    return
                yield from strings_in(inner)
        case _:
            yield str(value)


def leaked(value: object, marks: Iterable[str]) -> list[str]:
    """The marks that value holds as whole words, in any case. A line break or an underscore ends a word."""
    text = "\n".join(strings_in(value))
    return sorted(
        mark
        for mark in marks
        if re.search(rf"(?<![0-9A-Za-z]){re.escape(mark)}(?![0-9A-Za-z])", text, re.IGNORECASE) is not None
    )


@dataclass(frozen=True)
class Passage:
    scope: ScopeRef
    revision_id: int
    knowledge_id: int
    record_id: int
    document_id: str
    claim: str


class WholeTextLlm(FakeLlm):
    """Extracts one claim from any text: the text itself, quoted whole. It keeps every text it was shown, so a hidden
    text given to the model is found even when the answer does not repeat it, and for each comparison the scope the
    record goes to and the revisions it was shown.

    With names, it answers every comparison that the claim is the same as that revision, shown or not, as a model that
    was talked into it would."""

    def __init__(self, *, fail_with: LlmFailureReason | None = None, names: int | None = None) -> None:
        super().__init__(fail_with=fail_with)
        self._names: int | None = names
        self.shown: list[object] = []
        self.compared: list[tuple[ScopeRef, list[int]]] = []

    @override
    async def extract_claims(
        self, raw_text: str, *, previous_text: str | None, scope: ScopeRef, record_id: int | None = None
    ) -> Extraction:
        self.shown += [raw_text, previous_text]
        _ = await super().extract_claims(raw_text, previous_text=previous_text, scope=scope, record_id=record_id)
        return Extraction(
            (ExtractedClaimDraft(raw_text, raw_text, ()),), (), LlmCallMeta("fake", TokenUsage(0, 0), 0.0)
        )

    @override
    async def compare_claim(
        self,
        candidate: ExtractedClaimDraft,
        existing: Sequence[ExistingKnowledgeBrief],
        *,
        scope: ScopeRef,
        record_id: int | None = None,
    ) -> Comparison:
        for known in existing:
            self.shown += [known.revision_id, known.claim_text, known.quote_text]
            self.shown += [c.to_json() for c in known.conditions]
        self.compared.append((scope, [known.revision_id for known in existing]))
        answered = await super().compare_claim(candidate, existing, scope=scope, record_id=record_id)
        if self._names is None:
            return answered
        return replace(answered, result=LlmComparisonResult("same", self._names, 0.9, None, True, "exact_match"))


@dataclass
class LeakWorld:
    """Mutable on purpose: a scenario plants more rows while it runs."""

    db: DbUnderTest
    conn: Connection  # the migration role, in autocommit
    seed: RecallSeed
    pool: AsyncPool
    client: AsyncClient
    llm: WholeTextLlm
    words: Mapping[ScopeRef, str]
    tokens: Mapping[tuple[str, str], str]
    base: dict[ScopeRef, Passage] = field(default_factory=dict[ScopeRef, Passage])  # what each bucket starts with
    marks: dict[ScopeRef, set[str]] = field(default_factory=lambda: {scope: set() for scope in buckets()})
    numbers: count[int] = field(default_factory=lambda: count(1))

    # ---- Planting.

    async def plant(self, text: str, *scopes: ScopeRef) -> list[Passage]:
        """In each of scopes, a confirmed, indexed passage of text and the scope's word, from a record of its own. A
        scope given twice gets two. Both orgs' pointers then stand on releases after all of them, so only the scope
        filter keeps another org's rows out."""
        made = [await self._passage(scope, text) for scope in scopes]
        for org in ORGS:
            self.publish_again(org)
        return made

    async def _passage(self, scope: ScopeRef, text: str) -> Passage:
        word = self.words[scope]
        claim = f"{text} {word}"
        document = f"doc-{word}-{next(self.numbers)}"
        record = self.plant_record(scope, claim, status="judged", external_doc_id=document)
        revision = await self.seed.add_passage(
            scope,
            claim,
            release=confirm(self.conn, scope),
            conditions=(Condition("where", word, f"at {word}"),),
            records=[record],
            external=[document],
        )
        knowledge = first_int(
            self.conn.execute(
                "SELECT knowledge_id FROM knowledge_revisions WHERE revision_id = %s", (revision,)
            ).fetchone()
        )
        self.marks[scope] |= {word, str(revision), str(knowledge)}
        return Passage(scope, revision, knowledge, record, document, claim)

    def publish_again(self, org: str) -> None:
        """Move org's pointer to a release that changes no knowledge."""
        publish(self.conn, org, add_release(self.conn, org, "hold"))

    def plant_record(
        self,
        scope: ScopeRef,
        text: str,
        *,
        status: str,
        error: str | None = None,
        external_doc_id: str | None = None,
    ) -> int:
        """A raw record of text in scope, in the given state. A collected one is leased for ten minutes, as while a
        request works on it. A tombstoned one keeps no text."""
        record = first_int(
            self.conn.execute(
                "INSERT INTO raw_records (org_id, scope_type, owner_id, source_kind, external_doc_id, content_hmac,"
                " hmac_key_id, ingest_status, last_error_code, next_retry_at)"
                " VALUES (%s, %s, %s, 'mcp_record', %s, %s, %s, %s, %s, now() + interval '10 minutes')"
                " RETURNING record_id",
                (
                    *(scope.org_id, scope.scope_type, scope.owner_id, external_doc_id),
                    *(content_hmac(KEY.secret, text), KEY.key_id, status, error),
                ),
            ).fetchone()
        )
        if status != "tombstoned":
            _ = self.conn.execute(
                "INSERT INTO record_blobs (record_id, org_id, scope_type, owner_id, raw_text) VALUES (%s, %s, %s, %s, %s)",
                (record, scope.org_id, scope.scope_type, scope.owner_id, text),
            )
        self.marks[scope].add(str(record))
        return record

    def suppress_quote(self, scope: ScopeRef, quote: str) -> None:
        """quote was retracted in scope, so a new claim there that quotes it is dropped."""
        _ = self.conn.execute(
            "INSERT INTO suppressed_hmacs (org_id, scope_type, owner_id, quote_norm_hmac, hmac_key_id, reason)"
            " VALUES (%s, %s, %s, %s, %s, 'retracted')",
            (scope.org_id, scope.scope_type, scope.owner_id, quote_norm_hmac(KEY.secret, quote), KEY.key_id),
        )

    def make_unreadable(self, passage: Passage) -> None:
        """Damage the stored row of passage, so that the engine fails when it reads it."""
        _ = self.conn.execute(
            "UPDATE knowledge_revisions SET conditions = '[{\"unreadable\": true}]' WHERE revision_id = %s",
            (passage.revision_id,),
        )

    def reword(self, passage: Passage, text: str) -> None:
        """Make text the claim and the quote of passage, with no conditions, so that a claim of text repeats it."""
        _ = self.conn.execute(
            "UPDATE knowledge_revisions SET claim_text = %s, quote_text = %s, conditions = '[]' WHERE revision_id = %s",
            (text, text, passage.revision_id),
        )

    def plant_proposal(self, scope: ScopeRef, verdict: str, *, target: int | None = None) -> int:
        """A proposal that waits for a decision in scope, with the scope's word in its claim and its quote. target is
        the revision its item names. Returns its change set id."""
        word = self.words[scope]
        change_set = waiting(Seeded(self.db, {}), scope, verdict, target=target)
        record = first_int(
            self.conn.execute(
                "UPDATE change_sets SET items = jsonb_set(jsonb_set(items, '{0,claim_text}', to_jsonb(%s::text)),"
                " '{0,quote_text}', to_jsonb(%s::text)) WHERE change_set_id = %s RETURNING record_id",
                (f"claim {word}", f"quote {word}", change_set),
            ).fetchone()
        )
        self.marks[scope] |= {word, str(change_set), str(record)}
        return change_set

    def hold(self, passage: Passage) -> None:
        """Put passage on hold: it leaves every answer but the review queue."""
        hold(self.conn, passage.revision_id)

    # ---- Calls.

    def marks_hidden_from(self, who: CallerPrincipal, sees: Sequence[ScopeRef]) -> set[str]:
        """Every string an answer to who may not hold. Both orgs use the same owner names, so a name counts only when
        no scope who sees has it."""
        named = {name for scope in sees for name in (scope.org_id, scope.owner_id)} | {who.org_id, "*"}
        names = {name for scope in buckets() for name in (scope.org_id, scope.owner_id)} - named
        return names.union(*(marks for scope, marks in self.marks.items() if scope not in sees))

    async def call(  # noqa: PLR0913 - each is a part of the request, or whose answer it is
        self,
        who: CallerPrincipal,
        tool: str,
        arguments: dict[str, object],
        *,
        headers: Mapping[str, str] | None = None,
        token: str | None = None,
        sees: Sequence[ScopeRef] | None = None,
    ) -> JsonObject:
        """One tools/call by who, checked: nothing in the response, and nothing the model was shown for it except the
        text who sent, comes from a scope outside sees, which is who's own scopes unless a tool shows a role more."""
        shown_before = len(self.llm.shown)
        body = rpc("tools/call", {"name": tool, "arguments": arguments}, 3)
        bearer = self.tokens[who.org_id, who.principal_id] if token is None else token
        response = await apost(self.client, body, bearer, **({} if headers is None else headers))
        assert response.status_code == 200, response.text

        payload = json_object(response.json())
        shown = [text for text in self.llm.shown[shown_before:] if text != arguments.get("text")]
        hidden = self.marks_hidden_from(who, seen_by(who) if sees is None else sees)
        told = leaked([payload, dict(response.headers)], hidden)
        assert told == [], f"{tool} told {who.principal_id} of {who.org_id} about {told}"
        read = leaked(shown, hidden)
        assert read == [], f"{tool} for {who.principal_id} of {who.org_id} showed the model {read}"
        return json_object(payload["result"])

    @asynccontextmanager
    async def with_ports(
        self, *, embedder: EmbedderPort | None = None, llm: WholeTextLlm | None = None
    ) -> AsyncGenerator[LeakWorld]:
        """The same world served with another embedder or model."""
        model = WholeTextLlm() if llm is None else llm
        async with _engine(self.pool, HashEmbedder() if embedder is None else embedder, model) as client:
            yield replace(self, client=client, llm=model)


@asynccontextmanager
async def _engine(pool: AsyncPool, embedder: EmbedderPort, llm: WholeTextLlm) -> AsyncGenerator[AsyncClient]:
    """server.build_app as dure-serve builds it, with the tools under test. Every judged record that repeats nothing
    ends as a proposal, so a record that another scope's rows turned away or answered for shows."""

    def register_tools(mcp: DureMCPServer, store: PgStore, audit: AuditPort) -> None:
        add_recall_tool(mcp, RecallService(store, embedder))
        add_record_tool(mcp, IngestService(store, llm, embedder, audit, KEY), partial(propose, store, DIFF_KEY))
        add_pending_tool(mcp, DecisionService(store, audit))

    async with serving(build_app(pool, TEST_SETTINGS, ServerSettings(), register_tools)) as client:
        yield client


def issue_token(conn: Connection, who: CallerPrincipal, scopes: frozenset[Scope]) -> str:
    token = IssuedToken.new()
    _ = conn.execute(
        "INSERT INTO api_tokens (token_id, token_hash, org_id, principal_id, kind, scopes, created_by)"
        " VALUES (%s, %s, %s, %s, 'human', %s, 'dure_migrator')",
        (token.digest.hex()[:16], token.digest, who.org_id, who.principal_id, sorted(scopes)),
    )
    return token.plaintext


def _start_ids_apart(conn: Connection) -> None:
    for table, column, first in (
        ("knowledge_revisions", "revision_id", FIRST_REVISION),
        ("raw_records", "record_id", FIRST_RECORD),
        ("change_sets", "change_set_id", FIRST_CHANGE_SET),
    ):
        _ = conn.execute(
            sql.SQL("ALTER TABLE {} ALTER COLUMN {} RESTART WITH {}").format(
                sql.Identifier(table), sql.Identifier(column), sql.Literal(first)
            )
        )
    _ = conn.execute(sql.SQL("ALTER SEQUENCE knowledge_id_seq RESTART WITH {}").format(sql.Literal(FIRST_KNOWLEDGE)))


def _enroll(conn: Connection, who: CallerPrincipal) -> str:
    """Give who's seeded principal the team and role of who, and a token with every scope the role may hold."""
    _ = conn.execute(
        "UPDATE principals SET team_id = %s, role = %s WHERE org_id = %s AND principal_id = %s",
        (who.team_id, who.role, who.org_id, who.principal_id),
    )
    return issue_token(conn, who, allowed_scopes("human", who.role))


@asynccontextmanager
async def open_leak_world(db: DbUnderTest) -> AsyncGenerator[LeakWorld]:
    """db must hold the 14-bucket seed of tests/store_db.py: its principals, releases and pointers are used here. Its own
    revisions are not indexed, so no search finds them."""
    async with open_seed(db) as recall_seed, open_store(db.app_url) as (_, pool):
        with psycopg.connect(db.migrator_url, autocommit=True) as conn:
            _start_ids_apart(conn)
            tokens = {(who.org_id, who.principal_id): _enroll(conn, who) for who in leak_callers()}
            llm = WholeTextLlm()
            async with _engine(pool, HashEmbedder(), llm) as client:
                words = dict(zip(buckets(), WORDS, strict=True))
                world = LeakWorld(db, conn, recall_seed, pool, client, llm, words, tokens)
                world.base |= {passage.scope: passage for passage in await world.plant(PLAN, *buckets())}
                yield world
