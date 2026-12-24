"""Migration 002, embed_cache, the revision index written at confirm, nearest-neighbour search and the startup check
that stored vectors belong to the configured model."""

from dataclasses import replace
from typing import LiteralString

import anyio
import psycopg
import pytest

from dure_mem.domain.models import HmacKey, ScopeRef
from dure_mem.domain.terms import index_terms, passage_terms, passage_text
from dure_mem.domain.text_norm import embed_text_hmac
from dure_mem.errors import (
    CommitRefusedError,
    EmbeddingModelError,
    IndexInputMissingError,
    RevisionNotIndexableError,
    StoreAccessError,
)
from dure_mem.infra.hash_embedder import HASH_MODEL, hash_vector
from dure_mem.infra.postgres.embedding_check import verify_embedding_model
from dure_mem.infra.postgres.uow import PgStore
from dure_mem.ports.embedder import EMBEDDING_DIM, Vector
from dure_mem.ports.store import LineageInput
from tests.db import DbUnderTest
from tests.store_db import TEST_SETTINGS, Seeded, add_release, add_revision, caller, current_release, open_store

pytestmark = pytest.mark.anyio

KEY = HmacKey("test-key", b"k" * 32)
OTHER_MODEL = "other-embedding-1024"
BOB = ScopeRef("acme-org", "personal", "bob")
TEAM_A = ScopeRef("acme-org", "team", "team-a")
ORG = ScopeRef("acme-org", "org", "*")
CAROL = ScopeRef("acme-org", "personal", "carol")  # bob's org, not visible to bob
GLOBEX_BOB = ScopeRef("globex-org", "personal", "bob")
FROM_RECORD = (LineageInput("record", "1"),)

FREEZE = passage_text("Deploys freeze on Fridays", [("env", "prod")])
LUNCH = passage_text("Lunch is served at noon", [])
# Values float32 holds exactly, so a stored vector reads back equal.
EXACT: Vector = tuple(((i % 7) - 3) * 0.25 + 0.125 for i in range(EMBEDDING_DIM))


def hmac_of(text: str) -> bytes:
    return embed_text_hmac(KEY.secret, text)


def migrator_rows(db: DbUnderTest, query: LiteralString, *params: object) -> list[tuple[object, ...]]:
    with psycopg.connect(db.migrator_url) as conn:
        return conn.execute(query, params).fetchall()


async def cache(store: PgStore, scope: ScopeRef, text: str, *, model: str = HASH_MODEL) -> None:
    async with store.write_tx(caller()) as uow:
        await uow.embed_cache.put(scope, model, hmac_of(text), hash_vector(text), lineage=FROM_RECORD)


async def confirm(store: PgStore, revision_id: int, text: str, *, model: str = HASH_MODEL) -> None:
    async with store.write_tx(caller()) as uow:
        _ = await uow.commit_release_lock()
        await uow.revision_index.write_at_confirm(revision_id, model=model, passage=text, key=KEY)


def index_fields(db: DbUnderTest, revision_id: int) -> tuple[object, ...]:
    (row,) = migrator_rows(
        db, "SELECT emb IS NOT NULL, emb_model, doc_len FROM knowledge_revisions WHERE revision_id = %s", revision_id
    )
    return row


def stored_terms(db: DbUnderTest, revision_id: int) -> dict[object, object]:
    rows = migrator_rows(db, "SELECT term, tf FROM revision_terms WHERE revision_id = %s", revision_id)
    return {term: tf for term, tf in rows}


# Schema


async def test_the_stored_width_is_the_embedding_width(fresh_db: DbUnderTest) -> None:
    rows = migrator_rows(
        fresh_db,
        "SELECT c.relname::text, format_type(a.atttypid, a.atttypmod) FROM pg_attribute a"
        " JOIN pg_class c ON c.oid = a.attrelid"
        " WHERE c.relname IN ('knowledge_revisions', 'embed_cache') AND a.attname = 'emb' ORDER BY 1",
    )
    assert EMBEDDING_DIM == 1024
    assert rows == [("embed_cache", "vector(1024)"), ("knowledge_revisions", "vector(1024)")]


async def test_embed_cache_holds_no_text(fresh_db: DbUnderTest) -> None:
    rows = migrator_rows(
        fresh_db,
        "SELECT column_name::text FROM information_schema.columns"
        " WHERE table_schema = 'public' AND table_name = 'embed_cache' ORDER BY ordinal_position",
    )
    assert [name for (name,) in rows] == ["org_id", "scope_type", "owner_id", "model", "text_hmac", "emb", "created_at"]


@pytest.mark.parametrize(
    "update",
    [
        "UPDATE knowledge_revisions SET emb_model = 'm' WHERE revision_id = %s",
        "UPDATE knowledge_revisions SET emb = array_fill(0.5, ARRAY[1024])::vector WHERE revision_id = %s",
    ],
    ids=["model-without-vector", "vector-without-model"],
)
async def test_a_vector_and_its_model_are_set_together(seeded: Seeded, update: LiteralString) -> None:
    revision = seeded.revisions[BOB]
    with psycopg.connect(seeded.db.migrator_url) as conn, pytest.raises(psycopg.errors.CheckViolation):
        _ = conn.execute(update, (revision,))


# embed_cache


async def test_a_cached_vector_reads_back(store: PgStore) -> None:
    async with store.write_tx(caller()) as uow:
        await uow.embed_cache.put(BOB, HASH_MODEL, hmac_of(FREEZE), EXACT, lineage=FROM_RECORD)
    async with store.read_tx(caller()) as uow:
        assert await uow.embed_cache.get(BOB, HASH_MODEL, hmac_of(FREEZE)) == EXACT
        assert await uow.embed_cache.get(BOB, OTHER_MODEL, hmac_of(FREEZE)) is None
        assert await uow.embed_cache.get(TEAM_A, HASH_MODEL, hmac_of(FREEZE)) is None
        assert await uow.embed_cache.get(BOB, HASH_MODEL, hmac_of(LUNCH)) is None


async def test_a_second_put_keeps_the_first_vector(store: PgStore) -> None:
    other: Vector = tuple(-value for value in EXACT)
    async with store.write_tx(caller()) as uow:
        assert await uow.embed_cache.put(BOB, HASH_MODEL, hmac_of(FREEZE), EXACT, lineage=FROM_RECORD) is True
    async with store.write_tx(caller()) as uow:
        assert (
            await uow.embed_cache.put(BOB, HASH_MODEL, hmac_of(FREEZE), other, lineage=(LineageInput("record", "2"),))
            is False
        )
    async with store.read_tx(caller()) as uow:
        assert await uow.embed_cache.get(BOB, HASH_MODEL, hmac_of(FREEZE)) == EXACT


async def test_the_same_text_in_another_scope_is_another_row(store: PgStore, seeded: Seeded) -> None:
    for scope in (BOB, TEAM_A, ORG):
        await cache(store, scope, FREEZE)
    rows = migrator_rows(seeded.db, "SELECT scope_type, owner_id FROM embed_cache ORDER BY 1, 2")
    assert rows == [("org", "*"), ("personal", "bob"), ("team", "team-a")]


async def test_every_cache_row_has_its_lineage(store: PgStore, seeded: Seeded) -> None:
    async with store.write_tx(caller()) as uow:
        await uow.embed_cache.put(
            BOB, HASH_MODEL, hmac_of(FREEZE), EXACT, lineage=(LineageInput("record", "1"), LineageInput("claim", "7"))
        )
    await cache(store, TEAM_A, FREEZE)
    edges = migrator_rows(
        seeded.db,
        "SELECT scope_type, owner_id, artifact_id, input_type, input_id FROM lineage_edges"
        " WHERE artifact_type = 'embed_cache' ORDER BY 1, 2, 4",
    )
    digest = hmac_of(FREEZE).hex()
    assert edges == [
        ("personal", "bob", f"personal:bob:{digest}:{HASH_MODEL}", "claim", "7"),
        ("personal", "bob", f"personal:bob:{digest}:{HASH_MODEL}", "record", "1"),
        ("team", "team-a", f"team:team-a:{digest}:{HASH_MODEL}", "record", "1"),
    ]


@pytest.mark.parametrize("scope", [CAROL, GLOBEX_BOB], ids=["other-member", "other-org"])
async def test_a_hidden_scope_is_neither_written_nor_read(store: PgStore, seeded: Seeded, scope: ScopeRef) -> None:
    with pytest.raises(StoreAccessError):
        async with store.write_tx(caller()) as uow:
            await uow.embed_cache.put(scope, HASH_MODEL, hmac_of(FREEZE), EXACT, lineage=FROM_RECORD)
    with pytest.raises(StoreAccessError):
        async with store.read_tx(caller()) as uow:
            _ = await uow.embed_cache.get(scope, HASH_MODEL, hmac_of(FREEZE))
    assert migrator_rows(seeded.db, "SELECT count(*) FROM embed_cache") == [(0,)]


async def test_a_caught_refusal_still_refuses_the_commit(store: PgStore, seeded: Seeded) -> None:
    with pytest.raises(CommitRefusedError):
        async with store.write_tx(caller()) as uow:
            await uow.embed_cache.put(BOB, HASH_MODEL, hmac_of(LUNCH), EXACT, lineage=FROM_RECORD)
            with pytest.raises(StoreAccessError):
                await uow.embed_cache.put(CAROL, HASH_MODEL, hmac_of(FREEZE), EXACT, lineage=FROM_RECORD)
    assert migrator_rows(seeded.db, "SELECT count(*) FROM embed_cache") == [(0,)]


@pytest.mark.parametrize(
    "bad",
    [
        (EXACT[:-1], FROM_RECORD, hmac_of(FREEZE), HASH_MODEL),
        ((0.0,) * EMBEDDING_DIM, FROM_RECORD, hmac_of(FREEZE), HASH_MODEL),
        ((1e-50,) * EMBEDDING_DIM, FROM_RECORD, hmac_of(FREEZE), HASH_MODEL),
        ((float("nan"), *EXACT[1:]), FROM_RECORD, hmac_of(FREEZE), HASH_MODEL),
        ((float("inf"), *EXACT[1:]), FROM_RECORD, hmac_of(FREEZE), HASH_MODEL),
        ((1e39, *EXACT[1:]), FROM_RECORD, hmac_of(FREEZE), HASH_MODEL),
        ((10**400, *EXACT[1:]), FROM_RECORD, hmac_of(FREEZE), HASH_MODEL),
        (EXACT, (), hmac_of(FREEZE), HASH_MODEL),
        (EXACT, (LineageInput("note", "1"),), hmac_of(FREEZE), HASH_MODEL),  # pyright: ignore[reportArgumentType]
        (EXACT, FROM_RECORD, b"short", HASH_MODEL),
        (EXACT, FROM_RECORD, hmac_of(FREEZE).hex(), HASH_MODEL),
        (EXACT, FROM_RECORD, hmac_of(FREEZE), ""),
    ],
    ids=[
        "short-vector",
        "zero-vector",
        "zero-as-float32",
        "nan",
        "inf",
        "past-float32",
        "int-past-float",
        "no-lineage",
        "unknown-lineage-type",
        "short-hmac",
        "str-hmac",
        "empty-model",
    ],
)
async def test_a_bad_put_is_refused_before_it_writes(
    store: PgStore, seeded: Seeded, bad: tuple[Vector, tuple[LineageInput, ...], bytes, str]
) -> None:
    vector, lineage, text_hmac, model = bad
    with pytest.raises(ValueError):
        async with store.write_tx(caller()) as uow:
            _ = await uow.embed_cache.put(BOB, model, text_hmac, vector, lineage=lineage)
    assert migrator_rows(seeded.db, "SELECT count(*) FROM embed_cache") == [(0,)]


# The index written at confirm


async def test_confirm_writes_the_vector_model_length_and_terms(store: PgStore, seeded: Seeded) -> None:
    revision = seeded.revisions[BOB]
    await cache(store, BOB, FREEZE)
    await confirm(store, revision, FREEZE)
    terms = passage_terms(FREEZE)
    assert index_fields(seeded.db, revision) == (True, HASH_MODEL, terms.total())
    assert stored_terms(seeded.db, revision) == dict(terms)


async def test_confirm_stores_the_passage_terms_so_a_one_syllable_word_is_found(store: PgStore, seeded: Seeded) -> None:
    """The stored terms are passage_terms, not index_terms: "집에" also stores "집", the term of the query "집"."""
    text = passage_text("집에 책상이 있다", [])
    revision = seeded.revisions[BOB]
    await cache(store, BOB, text)
    await confirm(store, revision, text)

    stored = stored_terms(seeded.db, revision)
    assert stored == dict(passage_terms(text))
    assert "집" in stored
    assert set(index_terms("집")) <= set(stored)


async def test_a_missing_vector_rolls_back_the_whole_transaction(store: PgStore, seeded: Seeded) -> None:
    revision = seeded.revisions[BOB]
    with pytest.raises(IndexInputMissingError):
        async with store.write_tx(caller()) as uow:
            _ = await uow.commit_release_lock()
            # An earlier write of the same transaction, which must not commit either.
            await uow.embed_cache.put(BOB, HASH_MODEL, hmac_of(LUNCH), hash_vector(LUNCH), lineage=FROM_RECORD)
            await uow.revision_index.write_at_confirm(
                revision, model=HASH_MODEL, passage=FREEZE, key=KEY
            )
    assert index_fields(seeded.db, revision) == (False, None, 0)
    assert stored_terms(seeded.db, revision) == {}
    assert migrator_rows(seeded.db, "SELECT count(*) FROM embed_cache") == [(0,)]


async def test_a_retry_after_caching_succeeds(store: PgStore, seeded: Seeded) -> None:
    revision = seeded.revisions[BOB]
    with pytest.raises(IndexInputMissingError):
        await confirm(store, revision, FREEZE)
    await cache(store, BOB, FREEZE)
    await confirm(store, revision, FREEZE)
    assert index_fields(seeded.db, revision)[:2] == (True, HASH_MODEL)


async def test_confirm_never_copies_a_vector_from_another_scope_or_model(store: PgStore, seeded: Seeded) -> None:
    revision = seeded.revisions[BOB]
    await cache(store, TEAM_A, FREEZE)
    await cache(store, BOB, FREEZE, model=OTHER_MODEL)
    with pytest.raises(IndexInputMissingError):
        await confirm(store, revision, FREEZE)
    assert index_fields(seeded.db, revision) == (False, None, 0)


async def test_a_revision_is_indexed_once(store: PgStore, seeded: Seeded) -> None:
    revision = seeded.revisions[BOB]
    await cache(store, BOB, FREEZE)
    await confirm(store, revision, FREEZE)
    with pytest.raises(RevisionNotIndexableError) as caught:
        await confirm(store, revision, FREEZE)
    assert caught.value.reason == "already_indexed"


async def wait_until_an_app_session_waits_for_a_lock(db: DbUnderTest) -> None:
    for _ in range(200):
        (waiting,) = migrator_rows(
            db,
            "SELECT count(*) FROM pg_stat_activity"
            " WHERE usename = 'dure_app' AND datname = current_database() AND wait_event_type = 'Lock'",
        )
        if waiting[0]:
            return
        await anyio.sleep(0.05)
    pytest.fail("no app session waited for a lock")


async def index_in_its_own_transaction(store: PgStore, revision_id: int, text: str) -> None:
    async with store.write_tx(caller()) as uow:
        await uow.revision_index.write_at_confirm(
            revision_id, model=HASH_MODEL, passage=text, key=KEY
        )


async def test_a_confirm_that_races_another_waits_and_sees_the_revision_indexed(seeded: Seeded) -> None:
    """Confirms of one org also queue on the release pointer; both writes here skip it, so only write_at_confirm's
    own row lock keeps the second from passing the already_indexed check and failing later on revision_terms."""
    revision = seeded.revisions[BOB]
    async with open_store(seeded.db.app_url, replace(TEST_SETTINGS, lock_timeout_s=10.0)) as (store, _):
        await cache(store, BOB, FREEZE)
        failures: list[BaseException] = []

        async def racing() -> None:
            try:
                await index_in_its_own_transaction(store, revision, FREEZE)
            except RevisionNotIndexableError as e:
                failures.append(e)

        with anyio.fail_after(10):
            async with anyio.create_task_group() as tasks, store.write_tx(caller()) as uow:
                await uow.revision_index.write_at_confirm(
                    revision, model=HASH_MODEL, passage=FREEZE, key=KEY
                )
                tasks.start_soon(racing)
                await wait_until_an_app_session_waits_for_a_lock(seeded.db)
    match failures:
        case [RevisionNotIndexableError() as caught]:
            assert caught.reason == "already_indexed"
        case _:
            pytest.fail(f"the racing confirm ended with {failures}")


@pytest.mark.parametrize("scope", [CAROL, GLOBEX_BOB], ids=["other-member", "other-org"])
async def test_a_hidden_revision_is_not_indexed(store: PgStore, seeded: Seeded, scope: ScopeRef) -> None:
    with pytest.raises(RevisionNotIndexableError) as caught:
        await confirm(store, seeded.revisions[scope], FREEZE)
    assert caught.value.reason == "missing"
    assert index_fields(seeded.db, seeded.revisions[scope]) == (False, None, 0)


@pytest.mark.parametrize(("status", "hold_reason"), [("retracted", None), ("held", "quote_lost")])
async def test_a_revision_that_is_not_active_is_not_indexed(
    store: PgStore, seeded: Seeded, status: str, hold_reason: str | None
) -> None:
    with psycopg.connect(seeded.db.migrator_url) as conn:
        revision = add_revision(conn, BOB, from_release=current_release(conn, "acme-org"))
        # One statement: a held revision needs its hold reason, which the CHECK reads with the status.
        _ = conn.execute(
            "UPDATE knowledge_revisions SET status = %s, hold_reason = %s WHERE revision_id = %s",
            (status, hold_reason, revision),
        )
    await cache(store, BOB, FREEZE)
    with pytest.raises(RevisionNotIndexableError) as caught:
        await confirm(store, revision, FREEZE)
    assert caught.value.reason == "not_active"


async def test_confirm_never_copies_a_vector_from_another_org(store: PgStore, seeded: Seeded) -> None:
    """GLOBEX_BOB has bob's scope type and owner id in another org, and the same text HMAC under the same key."""
    owner = caller(GLOBEX_BOB.org_id, GLOBEX_BOB.owner_id)
    async with store.write_tx(owner) as uow:
        _ = await uow.embed_cache.put(GLOBEX_BOB, HASH_MODEL, hmac_of(FREEZE), EXACT, lineage=FROM_RECORD)
    with pytest.raises(IndexInputMissingError):
        await confirm(store, seeded.revisions[BOB], FREEZE)
    assert index_fields(seeded.db, seeded.revisions[BOB]) == (False, None, 0)


async def test_confirm_stores_each_term_with_its_count_and_the_length(store: PgStore, seeded: Seeded) -> None:
    text = passage_text("Freeze freeze Friday", [])
    revision = seeded.revisions[BOB]
    await cache(store, BOB, text)
    await confirm(store, revision, text)
    assert stored_terms(seeded.db, revision) == {"freeze": 2, "friday": 1}
    assert index_fields(seeded.db, revision)[2] == 3


@pytest.mark.parametrize(
    ("passage", "key", "error"),
    [
        (b"Deploys freeze", KEY, TypeError),
        (FREEZE, KEY.secret, TypeError),
        ("Deploys \ud800 freeze", KEY, ValueError),
    ],
    ids=["bytes-passage", "raw-key", "lone-surrogate"],
)
async def test_a_bad_passage_or_key_is_refused_before_it_writes(
    store: PgStore, seeded: Seeded, passage: object, key: object, error: type[Exception]
) -> None:
    await cache(store, BOB, FREEZE)
    with pytest.raises(error):
        async with store.write_tx(caller()) as uow:
            await uow.revision_index.write_at_confirm(
                seeded.revisions[BOB], model=HASH_MODEL, passage=passage, key=key  # pyright: ignore[reportArgumentType]
            )
    assert index_fields(seeded.db, seeded.revisions[BOB]) == (False, None, 0)


# nearest


async def test_nearest_is_closest_first_and_only_among_the_callers_live_revisions(store: PgStore, seeded: Seeded) -> None:
    near, far = seeded.revisions[BOB], seeded.revisions[TEAM_A]
    for scope, revision, text in ((BOB, near, FREEZE), (TEAM_A, far, LUNCH)):
        await cache(store, scope, text)
        await confirm(store, revision, text)
    async with store.read_tx(caller()) as uow:
        found = await uow.revision_search.nearest(hash_vector(FREEZE), await uow.releases.current_id(), model=HASH_MODEL, k=10)
    assert [n.revision_id for n in found] == [near, far]
    assert found[0].cosine_distance == pytest.approx(0.0, abs=1e-6)
    assert found[0].cosine_distance < found[1].cosine_distance


async def test_nearest_honors_k(store: PgStore, seeded: Seeded) -> None:
    for scope, text in ((BOB, FREEZE), (TEAM_A, LUNCH)):
        await cache(store, scope, text)
        await confirm(store, seeded.revisions[scope], text)
    async with store.read_tx(caller()) as uow:
        found = await uow.revision_search.nearest(hash_vector(FREEZE), await uow.releases.current_id(), model=HASH_MODEL, k=1)
    assert [n.revision_id for n in found] == [seeded.revisions[BOB]]


@pytest.mark.parametrize(
    "change",
    [
        "UPDATE knowledge_revisions SET status = 'held', hold_reason = 'quote_lost' WHERE revision_id = %s",
        "UPDATE knowledge_revisions SET status = 'retracted' WHERE revision_id = %s",
    ],
    ids=["held", "retracted"],
)
async def test_nearest_leaves_out_held_and_retracted_revisions(store: PgStore, seeded: Seeded, change: LiteralString) -> None:
    revision = seeded.revisions[BOB]
    await cache(store, BOB, FREEZE)
    await confirm(store, revision, FREEZE)
    with psycopg.connect(seeded.db.migrator_url) as conn:
        _ = conn.execute(change, (revision,))
    async with store.read_tx(caller()) as uow:
        assert await uow.revision_search.nearest(hash_vector(FREEZE), await uow.releases.current_id(), model=HASH_MODEL, k=10) == []


async def test_nearest_leaves_out_hidden_scopes_and_other_models(store: PgStore, seeded: Seeded) -> None:
    # Indexed as the callers who own them; bob's caller then sees neither.
    for scope in (CAROL, GLOBEX_BOB):
        owner = caller(scope.org_id, scope.owner_id)
        async with store.write_tx(owner) as uow:
            await uow.embed_cache.put(scope, HASH_MODEL, hmac_of(FREEZE), hash_vector(FREEZE), lineage=FROM_RECORD)
            await uow.revision_index.write_at_confirm(
                seeded.revisions[scope], model=HASH_MODEL, passage=FREEZE, key=KEY
            )
    await cache(store, BOB, FREEZE, model=OTHER_MODEL)
    await confirm(store, seeded.revisions[BOB], FREEZE, model=OTHER_MODEL)
    async with store.read_tx(caller()) as uow:
        release = await uow.releases.current_id()
        assert await uow.revision_search.nearest(hash_vector(FREEZE), release, model=HASH_MODEL, k=10) == []
        assert [
            n.revision_id for n in await uow.revision_search.nearest(hash_vector(FREEZE), release, model=OTHER_MODEL, k=10)
        ] == [seeded.revisions[BOB]]


@pytest.mark.parametrize("k", [0, -1])
async def test_nearest_needs_a_positive_k(store: PgStore, k: int) -> None:
    with pytest.raises(ValueError):
        async with store.read_tx(caller()) as uow:
            _ = await uow.revision_search.nearest(EXACT, await uow.releases.current_id(), model=HASH_MODEL, k=k)


@pytest.mark.parametrize(
    "query",
    [EXACT[:-1], (0.0,) * EMBEDDING_DIM, (1e-50,) * EMBEDDING_DIM, (float("nan"), *EXACT[1:])],
    ids=["short", "zero", "zero-as-float32", "nan"],
)
async def test_nearest_refuses_a_query_the_store_cannot_compare(store: PgStore, query: Vector) -> None:
    with pytest.raises(ValueError):
        async with store.read_tx(caller()) as uow:
            _ = await uow.revision_search.nearest(query, await uow.releases.current_id(), model=HASH_MODEL, k=1)


async def test_nearest_breaks_a_tie_by_revision_id(store: PgStore, seeded: Seeded) -> None:
    """Eight revisions with the same vector come back in id order for every k.

    With a LIMIT below the number of rows, Postgres sorts with a top-N heapsort, which does not keep tied rows in the
    order they arrive; without the tie-break k=2 and k=3 come back out of order here.
    """
    with psycopg.connect(seeded.db.migrator_url) as conn:
        release = current_release(conn, "acme-org")
        tied = [seeded.revisions[BOB], *(add_revision(conn, BOB, from_release=release) for _ in range(7))]
    await cache(store, BOB, FREEZE)
    for revision in tied:
        await confirm(store, revision, FREEZE)
    for k in range(1, len(tied) + 1):
        async with store.read_tx(caller()) as uow:
            found = await uow.revision_search.nearest(hash_vector(FREEZE), await uow.releases.current_id(), model=HASH_MODEL, k=k)
        assert [n.revision_id for n in found] == sorted(tied)[:k], f"k={k}"


async def test_nearest_searches_the_release_it_is_given(store: PgStore, seeded: Seeded) -> None:
    """A revision live only at an older release is found at that release and not at the current one."""
    with psycopg.connect(seeded.db.migrator_url) as conn:
        older = current_release(conn, "acme-org")
        newer = add_release(conn, "acme-org")
        _ = conn.execute("UPDATE release_pointers SET current_release_id = %s WHERE org_id = 'acme-org'", (newer,))
        ended = add_revision(conn, BOB, from_release=older, to_release=newer)
    await cache(store, BOB, LUNCH)
    async with store.write_tx(caller()) as uow:
        _ = await uow.commit_release_lock()
        # Indexed as a whole, like any revision; liveness is read at search time.
        await uow.revision_index.write_at_confirm(ended, model=HASH_MODEL, passage=LUNCH, key=KEY)
    async with store.read_tx(caller()) as uow:
        at_older = await uow.revision_search.nearest(hash_vector(LUNCH), older, model=HASH_MODEL, k=10)
        at_newer = await uow.revision_search.nearest(hash_vector(LUNCH), newer, model=HASH_MODEL, k=10)
    assert ended in [n.revision_id for n in at_older]
    assert ended not in [n.revision_id for n in at_newer]


# The startup check


async def test_the_model_check_passes_with_no_vectors_or_only_the_configured_model(store: PgStore, seeded: Seeded) -> None:
    with psycopg.connect(seeded.db.app_url) as conn:
        verify_embedding_model(conn, HASH_MODEL)
    await cache(store, BOB, FREEZE)
    await confirm(store, seeded.revisions[BOB], FREEZE)
    with psycopg.connect(seeded.db.app_url) as conn:
        verify_embedding_model(conn, HASH_MODEL)


async def test_the_model_check_names_each_other_model_and_its_count(store: PgStore, seeded: Seeded) -> None:
    for scope, text in ((BOB, FREEZE), (TEAM_A, LUNCH)):
        await cache(store, scope, text, model=OTHER_MODEL)
        await confirm(store, seeded.revisions[scope], text, model=OTHER_MODEL)
    await cache(store, ORG, FREEZE)
    await confirm(store, seeded.revisions[ORG], FREEZE)
    with psycopg.connect(seeded.db.app_url) as conn, pytest.raises(EmbeddingModelError) as caught:
        verify_embedding_model(conn, HASH_MODEL)
    assert dict(caught.value.counts) == {OTHER_MODEL: 2}
    assert OTHER_MODEL in str(caught.value)
    assert HASH_MODEL in str(caught.value)
