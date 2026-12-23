"""The recall reads of the store: keyword candidates by BM25, vector candidates by exact cosine distance, and the final
read the answer is built from. Each applies the caller's scopes and the pinned release before it ranks or limits."""

import math
from collections.abc import Callable, Mapping

import psycopg
import pytest
from psycopg import sql

from dure_mem.domain.access import can_see_scope
from dure_mem.domain.models import CallerPrincipal, ScopeRef, ScopeType
from dure_mem.domain.terms import index_terms
from dure_mem.errors import StoreError
from dure_mem.infra.hash_embedder import HASH_MODEL, hash_vector
from dure_mem.infra.postgres.connection_type import Connection
from dure_mem.infra.postgres.session import Query, Session
from dure_mem.infra.postgres.uow import PgStore
from dure_mem.ports.embedder import Vector
from dure_mem.ports.llm import Condition
from dure_mem.ports.store import KeywordHit, RecalledRevision
from tests.recall_db import add_passage, confirm, confirmed, delete, hold, new_release, publish, retract
from tests.store_db import ONE_CONNECTION, Seeded, buckets, caller, callers, open_store

pytestmark = pytest.mark.anyio

BOB = caller()  # acme-org, team-a, member
BOB_PERSONAL = ScopeRef("acme-org", "personal", "bob")
TEAM_A = ScopeRef("acme-org", "team", "team-a")
TEAM_B = ScopeRef("acme-org", "team", "team-b")
ACME = ScopeRef("acme-org", "org", "*")
GLOBEX_ORG = ScopeRef("globex-org", "org", "*")
CAROL_PERSONAL = ScopeRef("acme-org", "personal", "carol")
DEPTH = 50


async def keyword(
    store: PgStore, who: CallerPrincipal, query: str, *, scope_type: ScopeType | None = None
) -> list[KeywordHit]:
    async with store.read_tx(who) as uow:
        release = await uow.releases.current_id()
        return await uow.revision_search.by_terms(
            sorted(index_terms(query)), release, scope_type=scope_type, limit=DEPTH
        )


async def nearest(store: PgStore, who: CallerPrincipal, query: str) -> list[int]:
    async with store.read_tx(who) as uow:
        release = await uow.releases.current_id()
        found = await uow.revision_search.nearest(hash_vector(query), release, model=HASH_MODEL, k=DEPTH)
        return [n.revision_id for n in found]


async def recalled(store: PgStore, who: CallerPrincipal, ids: list[int]) -> list[RecalledRevision]:
    async with store.read_tx(who) as uow:
        return await uow.knowledge.recalled(ids, await uow.releases.current_id())


def scores(hits: list[KeywordHit]) -> dict[int, float]:
    return {hit.revision_id: hit.score for hit in hits}


# BM25


@pytest.fixture
def corpus(seeded: Seeded) -> dict[str, int]:
    """Three passages in bob's scopes; the seed's own revisions have no index and are not searched."""
    with psycopg.connect(seeded.db.migrator_url) as conn:
        return {
            "a": confirmed(conn, TEAM_A, "deploy freeze friday"),
            "b": confirmed(conn, BOB_PERSONAL, "deploy window"),
            "c": confirmed(conn, ACME, "lunch menu friday friday"),
        }


async def test_keyword_scores_match_hand_computed_bm25(store: PgStore, corpus: dict[str, int]) -> None:
    # N = 3, avgdl = 3, df = 2 for both terms, k1 = 1.2, b = 0.75, idf = ln(1 + (N - df + 0.5) / (df + 0.5)).
    hits = await keyword(store, BOB, "deploy friday")

    assert [hit.revision_id for hit in hits] == [corpus["a"], corpus["c"], corpus["b"]]
    assert scores(hits) == {
        corpus["a"]: pytest.approx(0.9400072584914713, rel=1e-12),
        corpus["c"]: pytest.approx(0.5908617053374963, rel=1e-12),
        corpus["b"]: pytest.approx(0.5442147286003255, rel=1e-12),
    }


async def test_a_query_without_terms_has_no_keyword_candidates(store: PgStore, corpus: dict[str, int]) -> None:
    assert await keyword(store, BOB, "?!") == []


async def test_a_term_found_nowhere_has_no_keyword_candidates(store: PgStore, corpus: dict[str, int]) -> None:
    assert await keyword(store, BOB, "kubernetes") == []


def _other_team(conn: Connection) -> None:
    _ = confirmed(conn, TEAM_B, "deploy deploy friday and a much longer passage than any of bob's")


def _other_org(conn: Connection) -> None:
    _ = confirmed(conn, GLOBEX_ORG, "deploy friday")
    # Release ids are global: acme's pointer moves past the other org's release, so only the org condition keeps the
    # row out.
    publish(conn, "acme-org", new_release(conn, "acme-org", "hold"))


def _other_personal(conn: Connection) -> None:
    _ = confirmed(conn, CAROL_PERSONAL, "friday friday friday")


def _newer_release(conn: Connection) -> None:
    """Visible scope, but added by a release the pointer has not reached."""
    _ = add_passage(conn, TEAM_A, "deploy deploy deploy friday", release=confirm(conn, TEAM_A))


def _retracted(conn: Connection) -> None:
    retract(conn, confirmed(conn, TEAM_A, "deploy friday tuesday"))


def _held(conn: Connection) -> None:
    hold(conn, confirmed(conn, ACME, "deploy freeze"))


def _deleted(conn: Connection) -> None:
    delete(conn, confirmed(conn, BOB_PERSONAL, "deploy friday"))


INVISIBLE: list[Callable[[Connection], None]] = [_other_team, _other_org, _other_personal, _newer_release, _retracted, _held, _deleted]


@pytest.mark.parametrize("add", INVISIBLE, ids=[f.__name__.lstrip("_") for f in INVISIBLE])
async def test_invisible_rows_do_not_change_visible_scores(
    store: PgStore, seeded: Seeded, corpus: dict[str, int], add: Callable[[Connection], None]
) -> None:
    before = await keyword(store, BOB, "deploy friday")
    with psycopg.connect(seeded.db.migrator_url) as conn:
        add(conn)
    after = await keyword(store, BOB, "deploy friday")

    assert after == before


async def test_a_visible_row_does_change_the_scores(store: PgStore, seeded: Seeded, corpus: dict[str, int]) -> None:
    """So the test above would see a change if the statistics took in more rows than the caller's."""
    before = await keyword(store, BOB, "deploy friday")
    with psycopg.connect(seeded.db.migrator_url) as conn:
        _ = confirmed(conn, TEAM_A, "something else entirely")
    after = await keyword(store, BOB, "deploy friday")

    assert scores(after)[corpus["a"]] != scores(before)[corpus["a"]]


async def test_scores_with_a_scope_type_use_only_that_scope(store: PgStore, corpus: dict[str, int]) -> None:
    # Only "a" is in bob's team scope: N = 1, avgdl = 3, df = 1, idf = ln(1 + 0.5 / 1.5) = ln(4 / 3).
    hits = await keyword(store, BOB, "deploy friday", scope_type="team")

    assert [hit.revision_id for hit in hits] == [corpus["a"]]
    assert hits[0].score == pytest.approx(2 * math.log(4 / 3), rel=1e-12)


# Exact vector search


def _cosine(a: Vector, b: Vector) -> float:
    return 1 - sum(x * y for x, y in zip(a, b, strict=True)) / (math.hypot(*a) * math.hypot(*b))


async def test_vector_candidates_match_brute_force_cosine(store: PgStore, seeded: Seeded) -> None:
    texts = ["deploy freeze friday", "deploy window", "lunch menu", "friday release train", "on call rota"]
    with psycopg.connect(seeded.db.migrator_url) as conn:
        ids = {confirmed(conn, TEAM_A, text): text for text in texts}
    query = hash_vector("deploy on friday")
    expected = sorted(ids, key=lambda i: (_cosine(query, hash_vector(ids[i])), i))

    assert await nearest(store, BOB, "deploy on friday") == expected


async def test_the_vector_query_does_not_use_the_optional_hnsw_index(
    store: PgStore, seeded: Seeded, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The index sql/001 offers for later is on a halfvec expression; the exact search orders by the column."""
    with psycopg.connect(seeded.db.migrator_url) as conn:
        _ = confirmed(conn, TEAM_A, "deploy freeze friday")
        _ = conn.execute(
            "CREATE INDEX knowledge_revisions_emb_hnsw_idx ON knowledge_revisions"
            " USING hnsw ((emb::halfvec(1024)) halfvec_cosine_ops)"
        )
    seen: list[tuple[Query, Mapping[str, object]]] = []
    original = Session.rows

    async def spy[R](self: Session, query: Query, params: Mapping[str, object], row_type: type[R]) -> list[R]:
        seen.append((query, params))
        return await original(self, query, params, row_type)

    monkeypatch.setattr(Session, "rows", spy)
    _ = await nearest(store, BOB, "deploy")
    monkeypatch.undo()
    query, params = seen[-1]
    with psycopg.connect(seeded.db.migrator_url) as conn:
        _ = conn.execute("SET enable_seqscan = off")
        plan = "\n".join(str(row[0]) for row in conn.execute(sql.SQL("EXPLAIN {}").format(query), params))

    assert "knowledge_revisions_emb_hnsw_idx" not in plan


# Scope before ranking


SHARED = "shared rollout checklist"


@pytest.fixture
def everywhere(seeded: Seeded) -> dict[int, ScopeRef]:
    """One indexed passage with the same text in each of the 14 buckets; each org's pointer ends after all of them."""
    with psycopg.connect(seeded.db.migrator_url) as conn:
        made = {add_passage(conn, scope, SHARED, release=confirm(conn, scope)): scope for scope in buckets()}
        for org in ("acme-org", "globex-org"):
            publish(conn, org, new_release(conn, org, "hold"))
    return made


CALLERS = callers()
CALLER_IDS = [f"{c.org_id}-{c.principal_id}-{c.role}" for c in CALLERS]


@pytest.mark.parametrize("who", CALLERS, ids=CALLER_IDS)
async def test_keyword_candidates_of_every_caller_match_the_oracle(
    store: PgStore, everywhere: dict[int, ScopeRef], who: CallerPrincipal
) -> None:
    found = {everywhere[hit.revision_id] for hit in await keyword(store, who, SHARED)}

    assert found == {scope for scope in buckets() if can_see_scope(who, scope)}


@pytest.mark.parametrize("who", CALLERS, ids=CALLER_IDS)
async def test_vector_candidates_of_every_caller_match_the_oracle(
    store: PgStore, everywhere: dict[int, ScopeRef], who: CallerPrincipal
) -> None:
    found = {everywhere[i] for i in await nearest(store, who, SHARED)}

    assert found == {scope for scope in buckets() if can_see_scope(who, scope)}


@pytest.mark.parametrize("who", CALLERS, ids=CALLER_IDS)
async def test_the_final_read_of_every_caller_matches_the_oracle(
    store: PgStore, everywhere: dict[int, ScopeRef], who: CallerPrincipal
) -> None:
    found = {row.scope for row in await recalled(store, who, list(everywhere))}

    assert found == {scope for scope in buckets() if can_see_scope(who, scope)}


@pytest.fixture
def crowded(seeded: Seeded) -> list[int]:
    """Bob's three passages, and more closer and better-scoring passages in another team than either list holds."""
    with psycopg.connect(seeded.db.migrator_url) as conn:
        release = confirm(conn, TEAM_B)
        for _ in range(DEPTH + 10):
            _ = add_passage(conn, TEAM_B, "deploy deploy friday", release=release)
        publish(conn, "acme-org", release)
        return [confirmed(conn, scope, "deploy on a friday afternoon") for scope in (TEAM_A, BOB_PERSONAL, ACME)]


async def test_out_of_scope_rows_take_no_keyword_slot(store: PgStore, crowded: list[int]) -> None:
    assert sorted(hit.revision_id for hit in await keyword(store, BOB, "deploy friday")) == sorted(crowded)


async def test_out_of_scope_rows_take_no_vector_slot(store: PgStore, crowded: list[int]) -> None:
    assert sorted(await nearest(store, BOB, "deploy deploy friday")) == sorted(crowded)


# Release and status at the final read


async def test_a_revision_appears_only_from_its_confirm_release(store: PgStore, seeded: Seeded) -> None:
    with psycopg.connect(seeded.db.migrator_url) as conn:
        release = confirm(conn, TEAM_A)
        revision = add_passage(conn, TEAM_A, "deploy freeze friday", release=release)
    before = (await keyword(store, BOB, "deploy"), await nearest(store, BOB, "deploy"), await recalled(store, BOB, [revision]))
    with psycopg.connect(seeded.db.migrator_url) as conn:
        publish(conn, "acme-org", release)
    after = [row.revision_id for row in await recalled(store, BOB, [revision])]

    assert before == ([], [], [])
    assert after == [revision]


@pytest.mark.parametrize("drop", [retract, hold, delete], ids=["retracted", "held", "deleted"])
async def test_the_final_read_drops_a_revision_taken_out_after_the_pin(
    store: PgStore, seeded: Seeded, drop: Callable[[Connection, int], None]
) -> None:
    with psycopg.connect(seeded.db.migrator_url) as conn:
        kept = confirmed(conn, TEAM_A, "deploy freeze friday")
        gone = confirmed(conn, TEAM_A, "deploy window friday")
    async with store.read_tx(BOB) as uow:
        release = await uow.releases.current_id()
        with psycopg.connect(seeded.db.migrator_url) as conn:
            drop(conn, gone)
        rows = await uow.knowledge.recalled([kept, gone], release)

    assert [row.revision_id for row in rows] == [kept]


async def test_the_final_read_returns_every_field_of_the_answer(store: PgStore, seeded: Seeded) -> None:
    conditions = (Condition("env", "prod", "in prod"),)
    with psycopg.connect(seeded.db.migrator_url) as conn:
        release = confirm(conn, TEAM_A, mode="auto")
        revision = add_passage(
            conn, TEAM_A, "deploy freeze", release=release, conditions=conditions, records=[7, 9], external=["doc-1"]
        )
        publish(conn, "acme-org", release)
    [row] = await recalled(store, BOB, [revision])

    assert row == RecalledRevision(
        revision_id=revision,
        knowledge_id=row.knowledge_id,
        scope=TEAM_A,
        claim_text="deploy freeze",
        quote_text="deploy freeze",
        conditions=conditions,
        source_record_ids=(7, 9),
        external_source_ids=("doc-1",),
        decision_mode="auto",
    )


async def test_a_human_decision_is_read_as_human(store: PgStore, seeded: Seeded) -> None:
    with psycopg.connect(seeded.db.migrator_url) as conn:
        revision = confirmed(conn, TEAM_A, "deploy freeze", mode="human")

    assert [row.decision_mode for row in await recalled(store, BOB, [revision])] == ["human"]


async def test_a_live_revision_without_a_decision_record_fails_the_read(store: PgStore, seeded: Seeded) -> None:
    """Only a confirm release adds a revision, and it cannot commit without its decision record."""
    revision = seeded.revisions[TEAM_A]  # the seed adds it at a release that is not a confirm

    with pytest.raises(StoreError, match="no decision record"):
        _ = await recalled(store, BOB, [revision])


async def test_the_final_read_of_no_ids_is_empty(store: PgStore) -> None:
    assert await recalled(store, BOB, []) == []


# Per-request settings


async def test_a_recall_leaves_no_session_setting_on_the_connection(seeded: Seeded) -> None:
    with psycopg.connect(seeded.db.migrator_url) as conn:
        revision = confirmed(conn, TEAM_A, "deploy freeze friday")
    # transaction_* settings belong to one transaction, which sets them each time it starts (SET TRANSACTION READ ONLY).
    query = (
        "SELECT name, setting FROM pg_settings WHERE source = 'session' AND name NOT LIKE 'transaction\\_%' ORDER BY name"
    )
    async with open_store(seeded.db.app_url, ONE_CONNECTION) as (store, pool):
        async with pool.connection() as conn:
            before = await (await conn.execute(query)).fetchall()
        _ = await keyword(store, BOB, "deploy friday")
        _ = await nearest(store, BOB, "deploy friday")
        _ = await recalled(store, BOB, [revision])
        async with pool.connection() as conn:
            after = await (await conn.execute(query)).fetchall()

    assert after == before
