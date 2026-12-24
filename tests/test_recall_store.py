"""The recall reads of the store: keyword candidates by BM25, vector candidates by exact cosine distance, and the final
read the answer is built from. Each applies the caller's scopes and the pinned release before it ranks or limits."""

import math
from collections.abc import Awaitable, Callable, Mapping
from typing import get_args

import psycopg
import pytest
from psycopg import sql

from dure_mem.domain.access import can_see_scope
from dure_mem.domain.models import CallerPrincipal, Condition, ScopeRef, ScopeType
from dure_mem.domain.terms import index_terms
from dure_mem.errors import StoreError
from dure_mem.infra.hash_embedder import HASH_MODEL, hash_vector
from dure_mem.infra.postgres.connection_type import Connection
from dure_mem.infra.postgres.session import Query, Session
from dure_mem.infra.postgres.uow import PgStore
from dure_mem.ports.embedder import Vector
from dure_mem.ports.store import DecisionMode, KeywordHit, RecalledRevision
from tests.migration_sql import sql_check_values
from tests.recall_db import (
    ACME,
    BOB_PERSONAL,
    CAROL_PERSONAL,
    GLOBEX_ORG,
    TEAM_A,
    TEAM_B,
    RecallSeed,
    confirm,
    delete,
    hold,
    publish,
    retract,
)
from tests.store_db import ONE_CONNECTION, Seeded, add_release, buckets, caller, caller_id, callers, open_store

pytestmark = pytest.mark.anyio

BOB = caller()  # acme-org, team-a, member
ADMIN = next(c for c in callers() if c.org_id == "acme-org" and c.role == "admin")
DEPTH = 50


async def keyword(  # noqa: PLR0913 - the search's own arguments, and who runs it how
    store: PgStore,
    who: CallerPrincipal,
    query: str,
    *,
    scope_type: ScopeType | None = None,
    k: int = DEPTH,
    admin_review: bool = False,
) -> list[KeywordHit]:
    async with store.read_tx(who, admin_review=admin_review) as uow:
        release = await uow.releases.current_id()
        return await uow.revision_search.by_terms(list(index_terms(query)), release, scope_type=scope_type, k=k)


async def nearest(
    store: PgStore, who: CallerPrincipal, query: str, *, scope_type: ScopeType | None = None, admin_review: bool = False
) -> list[int]:
    async with store.read_tx(who, admin_review=admin_review) as uow:
        release = await uow.releases.current_id()
        found = await uow.revision_search.nearest(
            hash_vector(query), release, model=HASH_MODEL, k=DEPTH, scope_type=scope_type
        )
        return [n.revision_id for n in found]


async def recalled(
    store: PgStore, who: CallerPrincipal, ids: list[int], *, admin_review: bool = False
) -> list[RecalledRevision]:
    async with store.read_tx(who, admin_review=admin_review) as uow:
        return await uow.knowledge.recalled(ids, await uow.releases.current_id())


def scores(hits: list[KeywordHit]) -> dict[int, float]:
    return {hit.revision_id: hit.score for hit in hits}


# BM25


@pytest.fixture
async def corpus(recall_seed: RecallSeed) -> dict[str, int]:
    """Three passages in bob's scopes; the seed's own revisions have no index and are not searched."""
    return {
        "a": await recall_seed.confirmed(TEAM_A, "deploy freeze friday"),
        "b": await recall_seed.confirmed(BOB_PERSONAL, "deploy window"),
        "c": await recall_seed.confirmed(ACME, "lunch menu friday friday"),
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


async def test_a_one_syllable_word_scores_the_passage_it_starts(store: PgStore, recall_seed: RecallSeed) -> None:
    """Confirm stores passage_terms, so "집" of "집에" is a term of the passage as well as a query term."""
    revision = await recall_seed.confirmed(TEAM_A, "집에 책상이 있다")

    hits = await keyword(store, BOB, "집")

    assert [hit.revision_id for hit in hits] == [revision]
    assert hits[0].score > 0


async def _other_team(seed: RecallSeed) -> None:
    _ = await seed.confirmed(TEAM_B, "deploy deploy friday and a much longer passage than any of bob's")


async def _other_org(seed: RecallSeed) -> None:
    _ = await seed.confirmed(GLOBEX_ORG, "deploy friday")
    # Release ids are global: acme's pointer moves past the other org's release, so only the org condition keeps the
    # row out.
    publish(seed.conn, "acme-org", add_release(seed.conn, "acme-org", "hold"))


async def _other_personal(seed: RecallSeed) -> None:
    _ = await seed.confirmed(CAROL_PERSONAL, "friday friday friday")


async def _newer_release(seed: RecallSeed) -> None:
    """Visible scope, but added by a release the pointer has not reached."""
    _ = await seed.add_passage(TEAM_A, "deploy deploy deploy friday", release=confirm(seed.conn, TEAM_A))


async def _superseded(seed: RecallSeed) -> None:
    """Visible scope, but closed by a release the pointer has reached."""
    revision = await seed.confirmed(TEAM_A, "deploy deploy friday")
    release = confirm(seed.conn, TEAM_A)
    _ = seed.conn.execute(
        "UPDATE knowledge_revisions SET to_release_id = %s WHERE revision_id = %s", (release, revision)
    )
    publish(seed.conn, "acme-org", release)


async def _retracted(seed: RecallSeed) -> None:
    retract(seed.conn, await seed.confirmed(TEAM_A, "deploy friday tuesday"))


async def _held(seed: RecallSeed) -> None:
    hold(seed.conn, await seed.confirmed(ACME, "deploy freeze"))


async def _deleted(seed: RecallSeed) -> None:
    delete(seed.conn, await seed.confirmed(BOB_PERSONAL, "deploy friday"))


INVISIBLE: list[Callable[[RecallSeed], Awaitable[None]]] = [
    _other_team,
    _other_org,
    _other_personal,
    _newer_release,
    _superseded,
    _retracted,
    _held,
    _deleted,
]


@pytest.mark.parametrize("add", INVISIBLE, ids=[f.__name__.lstrip("_") for f in INVISIBLE])
async def test_invisible_rows_do_not_change_visible_scores(
    store: PgStore, recall_seed: RecallSeed, corpus: dict[str, int], add: Callable[[RecallSeed], Awaitable[None]]
) -> None:
    before = await keyword(store, BOB, "deploy friday")
    await add(recall_seed)
    after = await keyword(store, BOB, "deploy friday")

    assert after == before


async def test_a_visible_row_does_change_the_scores(
    store: PgStore, recall_seed: RecallSeed, corpus: dict[str, int]
) -> None:
    """So the test above would see a change if the statistics took in more rows than the caller's."""
    before = await keyword(store, BOB, "deploy friday")
    _ = await recall_seed.confirmed(TEAM_A, "something else entirely")
    after = await keyword(store, BOB, "deploy friday")

    assert scores(after)[corpus["a"]] != scores(before)[corpus["a"]]


async def test_scores_with_a_scope_type_use_only_that_scope(store: PgStore, corpus: dict[str, int]) -> None:
    # Only "a" is in bob's team scope: N = 1, avgdl = 3, df = 1, idf = ln(1 + 0.5 / 1.5) = ln(4 / 3).
    hits = await keyword(store, BOB, "deploy friday", scope_type="team")

    assert [hit.revision_id for hit in hits] == [corpus["a"]]
    assert hits[0].score == pytest.approx(2 * math.log(4 / 3), rel=1e-12)


async def test_k_keeps_the_best_keyword_hits(store: PgStore, corpus: dict[str, int]) -> None:
    assert [hit.revision_id for hit in await keyword(store, BOB, "deploy friday", k=2)] == [corpus["a"], corpus["c"]]


async def test_equal_keyword_scores_are_ordered_by_revision_id(store: PgStore, recall_seed: RecallSeed) -> None:
    first = await recall_seed.confirmed(TEAM_A, "deploy freeze")
    second = await recall_seed.confirmed(TEAM_A, "deploy freeze")
    hits = await keyword(store, BOB, "deploy")

    assert hits[0].score == hits[1].score
    assert [hit.revision_id for hit in hits] == [first, second]
    assert [hit.revision_id for hit in await keyword(store, BOB, "deploy", k=1)] == [first]


@pytest.mark.parametrize(
    ("terms", "arguments", "error"),
    [
        ("deploy", {}, TypeError),
        ([""], {}, ValueError),
        (["deploy"], {"k": 0}, ValueError),
        (["deploy"], {"scope_type": "all"}, ValueError),
        ([], {"k": 0}, ValueError),
    ],
    ids=["one-string", "empty-term", "k-0", "unknown-scope-type", "no-terms-k-0"],
)
async def test_keyword_search_refuses_bad_arguments(
    store: PgStore, terms: object, arguments: dict[str, object], error: type[Exception]
) -> None:
    with pytest.raises(error):
        async with store.read_tx(BOB) as uow:
            release = await uow.releases.current_id()
            _ = await uow.revision_search.by_terms(terms, release, **{"k": DEPTH, **arguments})  # pyright: ignore[reportArgumentType]


# Exact vector search


def _cosine(a: Vector, b: Vector) -> float:
    return 1 - sum(x * y for x, y in zip(a, b, strict=True)) / (math.hypot(*a) * math.hypot(*b))


async def test_vector_candidates_match_brute_force_cosine(store: PgStore, recall_seed: RecallSeed) -> None:
    texts = ["deploy freeze friday", "deploy window", "lunch menu", "friday release train", "on call rota"]
    ids = {await recall_seed.confirmed(TEAM_A, text): text for text in texts}
    query = hash_vector("deploy on friday")
    expected = sorted(ids, key=lambda i: (_cosine(query, hash_vector(ids[i])), i))

    assert await nearest(store, BOB, "deploy on friday") == expected


async def test_vector_candidates_with_a_scope_type_come_from_that_scope_only(
    store: PgStore, recall_seed: RecallSeed
) -> None:
    mine = await recall_seed.confirmed(BOB_PERSONAL, "deploy window")
    _ = [await recall_seed.confirmed(scope, "deploy window") for scope in (TEAM_A, ACME)]

    assert await nearest(store, BOB, "deploy window", scope_type="personal") == [mine]


async def test_the_vector_query_does_not_use_the_optional_hnsw_index(
    store: PgStore, seeded: Seeded, recall_seed: RecallSeed, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The index sql/001 offers for later is on a halfvec expression; the exact search orders by the column."""
    _ = await recall_seed.confirmed(TEAM_A, "deploy freeze friday")
    with psycopg.connect(seeded.db.migrator_url) as conn:
        _ = conn.execute(
            "CREATE INDEX knowledge_revisions_emb_hnsw_idx ON knowledge_revisions"
            " USING hnsw ((emb::halfvec(1024)) halfvec_cosine_ops)"
        )
    seen: list[tuple[Query, Mapping[str, object]]] = []
    original = Session.rows

    async def spy[R](self: Session, query: Query, params: Mapping[str, object], row_type: type[R]) -> list[R]:
        seen.append((query, params))
        return await original(self, query, params, row_type)

    with monkeypatch.context() as patched:
        patched.setattr(Session, "rows", spy)
        _ = await nearest(store, BOB, "deploy")
    query, params = seen[-1]
    with psycopg.connect(seeded.db.migrator_url) as conn:
        # With both off, the planner takes the index whenever the query can use it, rather than a scan and a sort.
        _ = conn.execute("SET enable_seqscan = off")
        _ = conn.execute("SET enable_sort = off")
        plan = "\n".join(str(row[0]) for row in conn.execute(sql.SQL("EXPLAIN {}").format(query), params))

    assert "knowledge_revisions_emb_hnsw_idx" not in plan


# Scope before ranking


SHARED = "shared rollout checklist"


@pytest.fixture
async def everywhere(recall_seed: RecallSeed) -> dict[int, ScopeRef]:
    return await recall_seed.in_every_bucket(SHARED)


CALLERS = callers()
CALLER_IDS = [caller_id(c) for c in CALLERS]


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
async def crowded(recall_seed: RecallSeed) -> list[int]:
    """Bob's three passages, and more closer and better-scoring passages in another team than either list holds."""
    release = confirm(recall_seed.conn, TEAM_B)
    for _ in range(DEPTH + 10):
        _ = await recall_seed.add_passage(TEAM_B, "deploy deploy friday", release=release)
    publish(recall_seed.conn, "acme-org", release)
    return [await recall_seed.confirmed(scope, "deploy on a friday afternoon") for scope in (TEAM_A, BOB_PERSONAL, ACME)]


async def test_out_of_scope_rows_take_no_keyword_slot(store: PgStore, crowded: list[int]) -> None:
    assert sorted(hit.revision_id for hit in await keyword(store, BOB, "deploy friday")) == sorted(crowded)


async def test_out_of_scope_rows_take_no_vector_slot(store: PgStore, crowded: list[int]) -> None:
    assert sorted(await nearest(store, BOB, "deploy deploy friday")) == sorted(crowded)


async def test_admin_review_does_not_widen_the_recall_reads(store: PgStore, everywhere: dict[int, ScopeRef]) -> None:
    """Recall never opens admin review; if a caller did, its reads would still stay in its own scopes."""
    own = {scope for scope in buckets() if can_see_scope(ADMIN, scope)}

    assert {everywhere[hit.revision_id] for hit in await keyword(store, ADMIN, SHARED, admin_review=True)} == own
    assert {everywhere[i] for i in await nearest(store, ADMIN, SHARED, admin_review=True)} == own
    assert {row.scope for row in await recalled(store, ADMIN, list(everywhere), admin_review=True)} == own
    assert len(own) == 3


# Release and status at the final read


async def test_a_revision_appears_only_from_its_confirm_release(store: PgStore, recall_seed: RecallSeed) -> None:
    release = confirm(recall_seed.conn, TEAM_A)
    revision = await recall_seed.add_passage(TEAM_A, "deploy freeze friday", release=release)
    before = (await keyword(store, BOB, "deploy"), await nearest(store, BOB, "deploy"), await recalled(store, BOB, [revision]))
    publish(recall_seed.conn, "acme-org", release)
    after = [row.revision_id for row in await recalled(store, BOB, [revision])]

    assert before == ([], [], [])
    assert after == [revision]


@pytest.mark.parametrize("drop", [retract, hold, delete], ids=["retracted", "held", "deleted"])
async def test_the_final_read_drops_a_revision_taken_out_after_the_pin(
    store: PgStore, recall_seed: RecallSeed, drop: Callable[[Connection, int], None]
) -> None:
    kept = await recall_seed.confirmed(TEAM_A, "deploy freeze friday")
    gone = await recall_seed.confirmed(TEAM_A, "deploy window friday")
    async with store.read_tx(BOB) as uow:
        release = await uow.releases.current_id()
        drop(recall_seed.conn, gone)
        rows = await uow.knowledge.recalled([kept, gone], release)

    assert [row.revision_id for row in rows] == [kept]


async def test_the_final_read_returns_every_field_of_the_answer(store: PgStore, recall_seed: RecallSeed) -> None:
    conditions = (Condition("env", "prod", "in prod"),)
    release = confirm(recall_seed.conn, TEAM_A, mode="auto")
    revision = await recall_seed.add_passage(
        TEAM_A, "deploy freeze", release=release, conditions=conditions, records=[7, 9], external=["doc-1"]
    )
    publish(recall_seed.conn, "acme-org", release)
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


async def test_a_human_decision_is_read_as_human(store: PgStore, recall_seed: RecallSeed) -> None:
    revision = await recall_seed.confirmed(TEAM_A, "deploy freeze", mode="human")

    assert [row.decision_mode for row in await recalled(store, BOB, [revision])] == ["human"]


def test_the_decision_modes_are_the_ones_the_schema_allows() -> None:
    assert set(get_args(DecisionMode)) == sql_check_values("decision_records", "decision_mode")


async def test_a_live_revision_without_a_decision_record_fails_the_read(store: PgStore, seeded: Seeded) -> None:
    """A confirm release cannot commit without its decision record, so a revision without one was added by another
    release: a data error, not an answer."""
    revision = seeded.revisions[TEAM_A]  # the seed adds it at a release that is not a confirm

    with pytest.raises(StoreError, match="no decision record"):
        _ = await recalled(store, BOB, [revision])


async def test_the_final_read_of_no_ids_is_empty(store: PgStore) -> None:
    assert await recalled(store, BOB, []) == []


# Per-request settings


async def test_a_recall_leaves_no_session_setting_on_the_connection(seeded: Seeded, recall_seed: RecallSeed) -> None:
    revision = await recall_seed.confirmed(TEAM_A, "deploy freeze friday")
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
