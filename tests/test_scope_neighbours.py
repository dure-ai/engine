"""nearest_in_scope: the revisions of one scope that a candidate is judged against, on the database."""

from typing import LiteralString

import psycopg
import pytest

from dure_mem.domain.access import can_see_scope
from dure_mem.domain.models import CallerPrincipal, Condition, ScopeRef
from dure_mem.errors import StoreAccessError, StoreError
from dure_mem.infra.hash_embedder import HASH_MODEL
from dure_mem.infra.postgres.uow import PgStore
from dure_mem.ports.embedder import EMBEDDING_DIM, Vector
from dure_mem.ports.llm import ExistingKnowledgeBrief
from tests.knowledge_db import add_knowledge, index_seeded, vector_of
from tests.store_db import Seeded, add_release, buckets, caller, callers, current_release

pytestmark = pytest.mark.anyio

BOB = ScopeRef("acme-org", "personal", "bob")
TEAM_A = ScopeRef("acme-org", "team", "team-a")
ORG = ScopeRef("acme-org", "org", "*")
CAROL = ScopeRef("acme-org", "personal", "carol")  # bob's org, not visible to bob
GLOBEX_BOB = ScopeRef("globex-org", "personal", "bob")

FREEZE = "Deploys freeze on Fridays"
LUNCH = "Lunch is served at noon"
STANDUP = "Standup starts at ten"


async def neighbours(  # noqa: PLR0913 - the arguments of the call under test
    store: PgStore,
    scope: ScopeRef,
    queries: list[Vector],
    *,
    k: int = 5,
    model: str = HASH_MODEL,
    by: CallerPrincipal | None = None,
    admin_review: bool = False,
    release_id: int | None = None,
) -> list[list[ExistingKnowledgeBrief]]:
    async with store.read_tx(by or caller(), admin_review=admin_review) as uow:
        release = await uow.releases.current_id() if release_id is None else release_id
        return await uow.revision_search.nearest_in_scope(scope, queries, release, model=model, k=k)


def ids(found: list[list[ExistingKnowledgeBrief]]) -> list[list[int]]:
    return [[brief.revision_id for brief in per_query] for per_query in found]


async def test_each_query_gets_the_revisions_of_the_scope_closest_first(store: PgStore, seeded: Seeded) -> None:
    freeze = add_knowledge(seeded.db, BOB, FREEZE)
    lunch = add_knowledge(seeded.db, BOB, LUNCH)

    found = await neighbours(store, BOB, [vector_of(FREEZE), vector_of(LUNCH)])

    assert ids(found) == [[freeze, lunch], [lunch, freeze]]


async def test_a_neighbour_carries_what_a_judge_compares_a_candidate_with(store: PgStore, seeded: Seeded) -> None:
    conditions = (Condition("env", "prod", "in production"), Condition("except", "hotfix", "hotfixes are exempt"))
    revision = add_knowledge(seeded.db, BOB, FREEZE, quote="No deploys on a Friday.", conditions=conditions)

    found = await neighbours(store, BOB, [vector_of(FREEZE, conditions)])

    assert found == [[ExistingKnowledgeBrief(revision, FREEZE, "No deploys on a Friday.", conditions)]]


async def test_the_callers_other_scopes_are_left_out(store: PgStore, seeded: Seeded) -> None:
    # The same claim in three scopes bob may see: only the scope that is asked for is searched.
    own = add_knowledge(seeded.db, BOB, FREEZE)
    _ = add_knowledge(seeded.db, TEAM_A, FREEZE)
    _ = add_knowledge(seeded.db, ORG, FREEZE)

    found = await neighbours(store, BOB, [vector_of(FREEZE)])

    assert ids(found) == [[own]]


async def test_each_query_gets_at_most_k(store: PgStore, seeded: Seeded) -> None:
    freeze = add_knowledge(seeded.db, BOB, FREEZE)
    lunch = add_knowledge(seeded.db, BOB, LUNCH)
    _ = add_knowledge(seeded.db, BOB, STANDUP)

    found = await neighbours(store, BOB, [vector_of(FREEZE), vector_of(LUNCH)], k=1)

    assert ids(found) == [[freeze], [lunch]]


async def test_a_scope_with_nothing_indexed_gives_each_query_an_empty_list(store: PgStore) -> None:
    # The seed's revision of the scope has no vector, so there is nothing to be near.
    assert await neighbours(store, BOB, [vector_of(FREEZE), vector_of(LUNCH)]) == [[], []]


async def test_no_queries_give_no_lists(store: PgStore, seeded: Seeded) -> None:
    _ = add_knowledge(seeded.db, BOB, FREEZE)

    assert await neighbours(store, BOB, []) == []


@pytest.mark.parametrize(
    "change",
    [
        "UPDATE knowledge_revisions SET status = 'held', hold_reason = 'quote_lost' WHERE revision_id = %s",
        "UPDATE knowledge_revisions SET status = 'retracted' WHERE revision_id = %s",
    ],
    ids=["held", "retracted"],
)
async def test_held_and_retracted_revisions_are_left_out(store: PgStore, seeded: Seeded, change: LiteralString) -> None:
    kept = add_knowledge(seeded.db, BOB, LUNCH)
    gone = add_knowledge(seeded.db, BOB, FREEZE)
    with psycopg.connect(seeded.db.migrator_url) as conn:
        _ = conn.execute(change, (gone,))

    assert ids(await neighbours(store, BOB, [vector_of(FREEZE)])) == [[kept]]


async def test_a_revision_of_another_model_is_left_out(store: PgStore, seeded: Seeded) -> None:
    kept = add_knowledge(seeded.db, BOB, LUNCH)
    _ = add_knowledge(seeded.db, BOB, FREEZE, model="other-embedding-1024")

    assert ids(await neighbours(store, BOB, [vector_of(FREEZE)])) == [[kept]]


async def test_the_search_reads_the_release_it_is_given(store: PgStore, seeded: Seeded) -> None:
    with psycopg.connect(seeded.db.migrator_url) as conn:
        pinned = current_release(conn, "acme-org")
        later = add_release(conn, "acme-org")
    replaced = add_knowledge(seeded.db, BOB, FREEZE, from_release=pinned, to_release=later)
    _ = add_knowledge(seeded.db, BOB, LUNCH, from_release=later)

    found = await neighbours(store, BOB, [vector_of(FREEZE)], release_id=pinned)

    # Live at the pinned release: the revision a later release closed is, the one it added is not.
    assert ids(found) == [[replaced]]


async def test_equal_distances_come_in_revision_order(store: PgStore, seeded: Seeded) -> None:
    first = add_knowledge(seeded.db, BOB, FREEZE)
    second = add_knowledge(seeded.db, BOB, FREEZE)
    third = add_knowledge(seeded.db, BOB, FREEZE)

    assert ids(await neighbours(store, BOB, [vector_of(FREEZE)], k=2)) == [[first, second]]
    assert ids(await neighbours(store, BOB, [vector_of(FREEZE)], k=3)) == [[first, second, third]]


@pytest.mark.parametrize("scope", [CAROL, GLOBEX_BOB], ids=["other-member", "other-org"])
async def test_a_scope_the_caller_may_not_see_is_refused(store: PgStore, seeded: Seeded, scope: ScopeRef) -> None:
    _ = add_knowledge(seeded.db, scope, FREEZE)

    with pytest.raises(StoreAccessError):
        _ = await neighbours(store, scope, [vector_of(FREEZE)])


async def test_admin_review_opens_another_members_scope(store: PgStore, seeded: Seeded) -> None:
    theirs = add_knowledge(seeded.db, CAROL, FREEZE)

    found = await neighbours(store, CAROL, [vector_of(FREEZE)], by=caller(principal="alice"), admin_review=True)

    assert ids(found) == [[theirs]]


CASES: list[tuple[CallerPrincipal, bool]] = [
    *((c, False) for c in callers()),
    *((c, True) for c in callers() if c.role == "admin"),
]
IDS = [f"{c.org_id}-{c.principal_id}-{c.role}{'-admin-review' if review else ''}" for c, review in CASES]


@pytest.mark.parametrize(("by", "admin_review"), CASES, ids=IDS)
async def test_every_bucket_is_searched_alone_or_refused_as_the_oracle_says(
    store: PgStore, seeded: Seeded, by: CallerPrincipal, admin_review: bool
) -> None:
    """Every revision of the seed has a vector, so a search that left its scope would return a neighbour from
    another bucket."""
    index_seeded(seeded.db)
    query = vector_of("acme-org/team/team-a")
    wrong: list[str] = []

    for bucket in buckets():
        name = f"{bucket.org_id}/{bucket.scope_type}/{bucket.owner_id}"
        try:
            found = ids(await neighbours(store, bucket, [query], by=by, admin_review=admin_review))
        except StoreAccessError:
            found = None
        expected = [[seeded.revisions[bucket]]] if can_see_scope(by, bucket, admin_review=admin_review) else None
        if found != expected:
            wrong.append(f"{name}: {found}")

    assert wrong == []


@pytest.mark.parametrize("k", [0, -1])
async def test_k_must_be_positive(store: PgStore, k: int) -> None:
    with pytest.raises(ValueError, match="k must be at least 1"):
        _ = await neighbours(store, BOB, [vector_of(FREEZE)], k=k)


@pytest.mark.parametrize(
    "query",
    [(0.0,) * EMBEDDING_DIM, (1.0,) * (EMBEDDING_DIM - 1)],
    ids=["zero-vector", "short-vector"],
)
async def test_a_query_the_store_cannot_compare_is_refused(store: PgStore, query: Vector) -> None:
    with pytest.raises(ValueError, match="the vector"):
        _ = await neighbours(store, BOB, [vector_of(FREEZE), query])


@pytest.mark.parametrize(
    "stored",
    [
        '{"key": "env"}',
        '[["env", "prod", "in production"]]',
        '[{"key": "env", "value": "prod"}]',
        '[{"key": "env", "value": "prod", "quote_text": 1}]',
    ],
    ids=["not-a-list", "item-not-an-object", "a-key-missing", "a-value-not-text"],
)
async def test_conditions_stored_in_another_shape_fail_the_search(store: PgStore, seeded: Seeded, stored: str) -> None:
    revision = add_knowledge(seeded.db, BOB, FREEZE)
    with psycopg.connect(seeded.db.migrator_url) as conn:
        # Without the table's CHECK, to store what only damaged data could hold.
        _ = conn.execute("ALTER TABLE knowledge_revisions DROP CONSTRAINT knowledge_revisions_conditions_check")
        _ = conn.execute(
            "UPDATE knowledge_revisions SET conditions = %s::jsonb WHERE revision_id = %s", (stored, revision)
        )

    with pytest.raises(StoreError, match="conditions"):
        _ = await neighbours(store, BOB, [vector_of(FREEZE)])
