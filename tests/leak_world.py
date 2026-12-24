"""The world the leak scenarios run in: the engine served over MCP on Postgres, one caller per principal of the
14-bucket seed with a token of their own, and in every bucket something only that bucket may show.

Every answer goes through LeakWorld.call, which fails the scenario when the answer holds anything of a scope the caller
may not see: the word planted there, the id of a row stored there, or the name of its owner. So a scenario states what
its caller should get, and cannot forget to look for what they should not.
"""

import json
import re
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from itertools import count
from typing import override

import psycopg
from httpx2 import AsyncClient
from psycopg import sql

from dure_mem.adapters.mcp.entry import DureMCPServer
from dure_mem.adapters.mcp.recall_tool import add_recall_tool
from dure_mem.adapters.mcp.record_tool import add_record_tool
from dure_mem.adapters.mcp.server import build_app
from dure_mem.app.ingest_service import IngestService
from dure_mem.app.recall_service import RecallService
from dure_mem.config import ServerSettings
from dure_mem.domain.access import can_see_scope
from dure_mem.domain.models import CallerPrincipal, Condition, ScopeRef
from dure_mem.domain.text_norm import content_hmac
from dure_mem.domain.tokens import IssuedToken, Scope, allowed_scopes
from dure_mem.infra.hash_embedder import HashEmbedder
from dure_mem.infra.postgres.connection_type import Connection
from dure_mem.infra.postgres.pool import AsyncPool
from dure_mem.infra.postgres.uow import PgStore
from dure_mem.infra.upstage.fake import FakeLlm
from dure_mem.ports.audit import AuditPort
from dure_mem.ports.embedder import EmbedderPort
from dure_mem.ports.ledger import TokenUsage
from dure_mem.ports.llm import ExtractedClaimDraft, Extraction, LlmCallMeta, LlmPort
from tests.db import DbUnderTest
from tests.mcp_http_client import apost, rpc, serving
from tests.recall_db import RecallSeed, confirm, open_seed
from tests.record_world import KEY, Proposing
from tests.store_db import ORGS, TEST_SETTINGS, add_release, buckets, callers, first_int, open_store
from tests.untyped import JsonObject, json_object

# One word for each bucket, in no message, field name or other text of the engine.
WORDS = (
    *("albatross", "barracuda", "chinchilla", "dragonfly", "echidna", "flamingo", "grasshopper"),
    *("hedgehog", "jackrabbit", "kingfisher", "mongoose", "nightingale", "porcupine", "wolverine"),
)
# Ids start far apart, so a six-digit number in an answer names one row of one table.
FIRST_REVISION, FIRST_KNOWLEDGE, FIRST_RECORD = 310_001, 520_001, 730_001


@dataclass(frozen=True)
class Planted:
    """What a scenario put in one scope, and the strings that give it away."""

    scope: ScopeRef
    marks: tuple[str, ...]


@dataclass(frozen=True)
class Passage(Planted):
    revision_id: int
    knowledge_id: int
    record_id: int
    claim: str


class WholeTextLlm(FakeLlm):
    """Extracts one claim from any text: the text itself, quoted whole."""

    @override
    async def extract_claims(
        self, raw_text: str, *, previous_text: str | None, scope: ScopeRef, record_id: int | None = None
    ) -> Extraction:
        _ = await super().extract_claims(raw_text, previous_text=previous_text, scope=scope, record_id=record_id)
        return Extraction(
            (ExtractedClaimDraft(raw_text, raw_text, ()),), (), LlmCallMeta("fake", TokenUsage(0, 0), 0.0)
        )


@dataclass
class LeakWorld:
    """Mutable on purpose: a scenario plants more rows while it runs."""

    db: DbUnderTest
    conn: Connection  # the migration role, in autocommit
    seed: RecallSeed
    pool: AsyncPool
    client: AsyncClient
    words: Mapping[ScopeRef, str]
    tokens: dict[tuple[str, str], str]
    planted: list[Planted] = field(default_factory=list[Planted])
    numbers: count[int] = field(default_factory=lambda: count(1))

    # ---- What each scope holds.

    def base(self, scope: ScopeRef) -> Passage:
        """The passage every bucket holds from the start."""
        return next(p for p in self.planted if isinstance(p, Passage) and p.scope == scope)

    async def confirmed(self, scope: ScopeRef, text: str) -> Passage:
        """A confirmed, indexed passage of text and the scope's word, from a record of its own, published."""
        release = confirm(self.conn, scope)
        passage = await self._passage(scope, text, release)
        self._publish_all()
        return passage

    async def in_every_bucket(self, text: str) -> dict[ScopeRef, Passage]:
        """confirmed in each of the 14 buckets. Both orgs' pointers then stand on releases after all of them, so
        only the scope filter keeps another org's rows out."""
        made = {b: await self._passage(b, text, confirm(self.conn, b)) for b in buckets()}
        self._publish_all()
        return made

    async def _passage(self, scope: ScopeRef, text: str, release: int) -> Passage:
        word = self.words[scope]
        claim = f"{text} {word}"
        document = f"doc-{word}-{next(self.numbers)}"
        record = self.record(scope, claim, status="judged", external_doc_id=document)
        revision = await self.seed.add_passage(
            scope,
            claim,
            release=release,
            conditions=(Condition("where", word, f"at {word}"),),
            records=[record],
            external=[document],
        )
        knowledge = self._one_int("SELECT knowledge_id FROM knowledge_revisions WHERE revision_id = %s", revision)
        passage = Passage(scope, (word, str(revision), str(knowledge)), revision, knowledge, record, claim)
        self.planted.append(passage)
        return passage

    def _publish_all(self) -> None:
        for org in ORGS:
            _ = self.conn.execute(
                "UPDATE release_pointers SET current_release_id = %s WHERE org_id = %s",
                (add_release(self.conn, org, "hold"), org),
            )

    def record(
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
        self.planted.append(Planted(scope, (str(record),)))
        return record

    def _one_int(self, query: str, *params: object) -> int:
        [(value,)] = self.rows(query, *params)
        assert isinstance(value, int)
        return value

    def rows(self, query: str, *params: object) -> list[tuple[object, ...]]:
        return self.conn.execute(query, params).fetchall()  # pyright: ignore[reportArgumentType]

    # ---- Who may see what.

    def hidden_from(self, who: CallerPrincipal) -> list[ScopeRef]:
        return [b for b in buckets() if not can_see_scope(who, b)]

    def seen_by(self, who: CallerPrincipal) -> list[ScopeRef]:
        return [b for b in buckets() if can_see_scope(who, b)]

    def marks_hidden_from(self, who: CallerPrincipal, sees: Sequence[ScopeRef]) -> set[str]:
        """Every string an answer to who may not hold. Both orgs use the same owner names, so a name counts only when
        no scope who sees has it."""
        named = {name for scope in sees for name in (scope.org_id, scope.owner_id)} | {who.org_id, "*"}
        names = {name for scope in buckets() for name in (scope.org_id, scope.owner_id)} - named
        return names | {mark for p in self.planted if p.scope not in sees for mark in p.marks}

    # ---- Calls.

    def token(self, who: CallerPrincipal) -> str:
        return self.tokens[who.org_id, who.principal_id]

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
        """One tools/call by who, checked: nothing in the response comes from a scope outside sees, which is who's own
        scopes unless a tool shows a role more."""
        body = rpc("tools/call", {"name": tool, "arguments": arguments}, 3)
        response = await apost(self.client, body, token or self.token(who), **(headers or {}))
        assert response.status_code == 200, response.text
        payload = json_object(response.json())
        text = json.dumps(payload, ensure_ascii=False) + json.dumps(dict(response.headers))
        hidden = self.marks_hidden_from(who, self.seen_by(who) if sees is None else sees)
        leaked = sorted(mark for mark in hidden if re.search(rf"\b{re.escape(mark)}\b", text, re.IGNORECASE))
        assert leaked == [], f"{tool} told {who.principal_id} of {who.org_id} about {leaked}"
        return json_object(payload["result"])

    @asynccontextmanager
    async def with_ports(
        self, *, embedder: EmbedderPort | None = None, llm: LlmPort | None = None
    ) -> AsyncGenerator[LeakWorld]:
        """The same world served with another embedder or model, for a scenario in which one fails."""
        async with _engine(self.pool, embedder or HashEmbedder(), llm or WholeTextLlm()) as client:
            yield replace(self, client=client)


@asynccontextmanager
async def _engine(pool: AsyncPool, embedder: EmbedderPort, llm: LlmPort) -> AsyncGenerator[AsyncClient]:
    """server.build_app as dure-serve builds it, with the tools under test. The step that makes the proposal is a
    stand-in that asks for a decision on every judged record, so a record that another scope's rows turned away or
    answered for shows."""

    def register_tools(mcp: DureMCPServer, store: PgStore, audit: AuditPort) -> None:
        add_recall_tool(mcp, RecallService(store, embedder))
        add_record_tool(mcp, IngestService(store, llm, embedder, audit, KEY), Proposing())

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
    ):
        _ = conn.execute(
            sql.SQL("ALTER TABLE {} ALTER COLUMN {} RESTART WITH {}").format(
                sql.Identifier(table), sql.Identifier(column), sql.Literal(first)
            )
        )
    _ = conn.execute(sql.SQL("ALTER SEQUENCE knowledge_id_seq RESTART WITH {}").format(sql.Literal(FIRST_KNOWLEDGE)))


@asynccontextmanager
async def open_leak_world(db: DbUnderTest) -> AsyncGenerator[LeakWorld]:
    """db must hold the 14-bucket seed of tests/store_db.py: its principals, releases and pointers are used here. Its own
    revisions are not indexed, so no search finds them."""
    async with open_seed(db) as recall_seed, open_store(db.app_url) as (_, pool):
        with psycopg.connect(db.migrator_url, autocommit=True) as conn:
            _start_ids_apart(conn)
            tokens = {
                (who.org_id, who.principal_id): issue_token(conn, who, allowed_scopes("human", who.role))
                for who in callers()
            }
            async with _engine(pool, HashEmbedder(), WholeTextLlm()) as client:
                words = dict(zip(buckets(), WORDS, strict=True))
                world = LeakWorld(db, conn, recall_seed, pool, client, words, tokens)
                _ = await world.in_every_bucket("rollout plan")
                yield world
