"""RecallService: one recall embeds the query, pins one release, searches both lists at it, fuses them, keeps what the
final read returns and checks every item's scope before it leaves."""

import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import get_args, override

import psycopg
import pytest

from dure_mem.app.recall_service import MAX_K, MAX_QUERY_CHARS, Recall, RecallService
from dure_mem.domain.models import ScopeRef
from dure_mem.domain.terms import index_terms
from dure_mem.errors import (
    DureError,
    LlmFailureReason,
    LlmUnavailableError,
    NoTimeForCallError,
    StoreError,
    StoreUnavailableError,
)
from dure_mem.infra.hash_embedder import HashEmbedder
from dure_mem.infra.postgres.repos import PgKnowledge, PgReleases
from dure_mem.infra.postgres.search_repo import PgRevisionSearch
from dure_mem.infra.postgres.uow import PgStore
from dure_mem.ports.embedder import EmbeddedPassages, EmbeddedQuery
from dure_mem.ports.store import KeywordHit, RecalledRevision
from tests.recall_db import ACME, BOB_PERSONAL, TEAM_A, RecallSeed, retract
from tests.store_db import (
    Seeded,
    caller,
    current_release,
    default_to_repeatable_read,
    open_store,
    terminate_app_connections,
)

pytestmark = pytest.mark.anyio

BOB = caller()


def acme_release(seeded: Seeded) -> int:
    with psycopg.connect(seeded.db.migrator_url) as conn:
        return current_release(conn, "acme-org")


def ids(recall: Recall) -> list[int]:
    return [item.revision_id for item in recall.items]


@pytest.fixture
async def passages(recall_seed: RecallSeed) -> dict[str, int]:
    return {
        "freeze": await recall_seed.confirmed(TEAM_A, "deploy freeze on friday"),
        "window": await recall_seed.confirmed(BOB_PERSONAL, "deploy window is tuesday"),
        "lunch": await recall_seed.confirmed(ACME, "lunch menu"),
    }


@pytest.fixture
def service(store: PgStore) -> RecallService:
    return RecallService(store, HashEmbedder())


async def test_the_answer_carries_the_release_it_read(
    service: RecallService, seeded: Seeded, passages: dict[str, int]
) -> None:
    recall = await service.recall(BOB, "deploy friday", k=6)

    assert recall.release_id == acme_release(seeded)


async def test_the_best_match_comes_first_and_k_limits_the_items(
    service: RecallService, passages: dict[str, int]
) -> None:
    recall = await service.recall(BOB, "deploy freeze friday", k=2)

    assert ids(recall) == [passages["freeze"], passages["window"]]
    assert recall.abstained is False


async def test_a_scope_type_narrows_to_the_callers_scope_of_that_type(
    service: RecallService, passages: dict[str, int]
) -> None:
    recall = await service.recall(BOB, "deploy", scope_type="personal", k=6)

    assert ids(recall) == [passages["window"]]


async def test_no_visible_revision_abstains_with_no_items(service: RecallService) -> None:
    recall = await service.recall(BOB, "deploy friday", k=6)

    assert (recall.abstained, recall.items) == (True, ())


async def test_a_query_without_terms_is_answered_from_the_vector_list(
    service: RecallService, passages: dict[str, int]
) -> None:
    recall = await service.recall(BOB, "?!", k=6)

    assert sorted(ids(recall)) == sorted(passages.values())


async def test_an_nfd_query_is_searched_by_its_nfc_terms(
    service: RecallService, recall_seed: RecallSeed, monkeypatch: pytest.MonkeyPatch
) -> None:
    revision = await recall_seed.confirmed(TEAM_A, "배포 일정")
    seen: list[Sequence[str]] = []
    original = PgRevisionSearch.by_terms

    async def spy(self: PgRevisionSearch, terms: Sequence[str], release_id: int, **kw: object) -> list[KeywordHit]:
        seen.append(terms)
        return await original(self, terms, release_id, **kw)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(PgRevisionSearch, "by_terms", spy)
    recall = await service.recall(BOB, unicodedata.normalize("NFD", "배포 일정"), k=6)

    assert [sorted(terms) for terms in seen] == [sorted(index_terms("배포 일정"))]
    assert ids(recall) == [revision]


async def test_a_one_syllable_query_finds_the_passage_whose_word_it_starts(
    service: RecallService, recall_seed: RecallSeed
) -> None:
    """"집" is not a word of "집에 책상이 있다", but confirm indexes the first syllable of "집에" as a term. The query
    vector shares no word with either passage, so the vector list alone puts the older one first."""
    _ = await recall_seed.confirmed(TEAM_A, "회의실에 의자가 있다")
    revision = await recall_seed.confirmed(TEAM_A, "집에 책상이 있다")

    recall = await service.recall(BOB, "집", k=6)

    assert ids(recall)[0] == revision


# A release published or a revision retracted while the request runs


async def test_a_release_published_between_the_searches_is_not_seen(
    service: RecallService,
    seeded: Seeded,
    recall_seed: RecallSeed,
    passages: dict[str, int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pinned = acme_release(seeded)
    published: dict[str, int] = {}
    original = PgRevisionSearch.nearest

    async def publish_first(self: PgRevisionSearch, *args: object, **kw: object) -> object:
        # Between the keyword and the vector statement: a confirm replaces "freeze" with a closer passage.
        published["release"], published["revision"] = await recall_seed.supersede(
            passages["freeze"], TEAM_A, "deploy freeze on friday afternoons"
        )
        return await original(self, *args, **kw)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(PgRevisionSearch, "nearest", publish_first)
    recall = await service.recall(BOB, "deploy freeze on friday afternoons", k=6)

    assert recall.release_id == pinned
    assert passages["freeze"] in ids(recall)
    assert published["revision"] not in ids(recall)


@pytest.fixture
def freeze_retracted_before_the_final_read(
    recall_seed: RecallSeed, passages: dict[str, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Retract "freeze" after both searches have run, just before the final read."""
    original = PgKnowledge.recalled

    async def retract_first(self: PgKnowledge, *args: object, **kw: object) -> object:
        retract(recall_seed.conn, passages["freeze"])
        return await original(self, *args, **kw)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(PgKnowledge, "recalled", retract_first)


@pytest.mark.usefixtures("freeze_retracted_before_the_final_read")
async def test_a_revision_retracted_after_the_searches_is_not_answered(
    service: RecallService, passages: dict[str, int]
) -> None:
    recall = await service.recall(BOB, "deploy freeze friday", k=6)

    assert passages["freeze"] not in ids(recall)
    assert passages["window"] in ids(recall)


@pytest.mark.usefixtures("freeze_retracted_before_the_final_read")
async def test_a_revision_retracted_after_the_searches_is_not_answered_under_a_repeatable_read_default(
    seeded: Seeded, passages: dict[str, int]
) -> None:
    """The final read takes a snapshot of its own, whatever isolation the server gives a transaction by default."""
    default_to_repeatable_read(seeded.db)
    async with open_store(seeded.db.app_url) as (store, pool):
        async with pool.connection() as conn:
            [(default,)] = await (await conn.execute("SHOW default_transaction_isolation")).fetchall()
        recall = await RecallService(store, HashEmbedder()).recall(BOB, "deploy freeze friday", k=6)

    assert default == "repeatable read"
    assert passages["freeze"] not in ids(recall)
    assert passages["window"] in ids(recall)


@pytest.mark.usefixtures("freeze_retracted_before_the_final_read")
async def test_items_dropped_by_the_final_read_leave_room_for_the_next_candidates(
    service: RecallService, passages: dict[str, int]
) -> None:
    recall = await service.recall(BOB, "deploy freeze friday", k=2)

    assert ids(recall) == [passages["window"], passages["lunch"]]


# The export filter


async def test_an_item_outside_the_callers_scopes_fails_the_call(
    service: RecallService, passages: dict[str, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    original = PgKnowledge.recalled

    async def leaking(self: PgKnowledge, *args: object, **kw: object) -> list[RecalledRevision]:
        """The store's filter gone wrong: one row comes back in another team's scope."""
        rows: list[RecalledRevision] = await original(self, *args, **kw)  # pyright: ignore[reportArgumentType]
        return [replace(rows[0], scope=ScopeRef("acme-org", "team", "team-b")), *rows[1:]]

    monkeypatch.setattr(PgKnowledge, "recalled", leaking)

    with pytest.raises(StoreError, match="outside the caller's scopes"):
        _ = await service.recall(BOB, "deploy friday", k=6)


# The query and its embedding


@pytest.mark.parametrize("query", ["   ", "\u3000\n", "\u200a"], ids=["spaces", "ideographic", "hair-space"])
async def test_a_blank_query_is_refused(service: RecallService, query: str) -> None:
    with pytest.raises(DureError) as e:
        _ = await service.recall(BOB, query, k=6)

    assert (e.value.error_code, e.value.field) == ("INVALID_ARGUMENT", "query")


async def test_a_query_with_a_lone_surrogate_is_refused(service: RecallService) -> None:
    with pytest.raises(DureError) as e:
        _ = await service.recall(BOB, "deploy \ud800", k=6)

    assert (e.value.error_code, e.value.field) == ("INVALID_ARGUMENT", "query")


class NoTime:
    """An embedder whose query call is refused for too little time before the request's limit."""

    passage_model = "hash-1024"
    query_model = "hash-1024"

    async def embed_passages(
        self, texts: Sequence[str], *, scope: ScopeRef, record_id: int | None = None
    ) -> EmbeddedPassages:
        raise AssertionError("recall embeds no passage")

    async def embed_query(self, text: str, *, scope: ScopeRef) -> EmbeddedQuery:
        raise NoTimeForCallError("embed", "0.5 s left before the request's time limit")


async def test_too_little_time_for_the_query_embedding_answers_not_enough_time(store: PgStore) -> None:
    with pytest.raises(DureError) as e:
        _ = await RecallService(store, NoTime()).recall(BOB, "deploy", k=6)

    assert (e.value.error_code, e.value.envelope()["retryable"]) == ("NOT_ENOUGH_TIME", True)
    assert isinstance(e.value.__cause__, NoTimeForCallError)


EMBED_RETRYABLE: dict[LlmFailureReason, bool] = {
    "llm_rate_limited": True,
    "llm_error": True,
    "budget_exceeded": False,
    "invalid_response": False,
}


def test_every_embedding_failure_reason_has_an_answer() -> None:
    assert set(EMBED_RETRYABLE) == set(get_args(LlmFailureReason))


@pytest.mark.parametrize(("reason", "retryable"), EMBED_RETRYABLE.items())
async def test_an_embedding_failure_answers_embedding_unavailable(
    store: PgStore, reason: LlmFailureReason, retryable: bool
) -> None:
    with pytest.raises(DureError) as e:
        _ = await RecallService(store, HashEmbedder(fail_with=reason)).recall(BOB, "deploy", k=6)

    assert (e.value.error_code, e.value.envelope()["retryable"], e.value.retry_after_s) == (
        "EMBEDDING_UNAVAILABLE",
        retryable,
        None,
    )
    assert isinstance(e.value.__cause__, LlmUnavailableError)
    assert e.value.message == f"the query could not be embedded ({reason})"


async def test_an_unusable_query_embedding_fails_before_the_search(
    store: PgStore, passages: dict[str, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The embedder refuses a zero or otherwise unusable vector as invalid_response, so no search runs with it."""
    searched: list[str] = []

    async def no_search(*_: object, **__: object) -> list[object]:
        searched.append("search")
        return []

    monkeypatch.setattr(PgRevisionSearch, "nearest", no_search)
    monkeypatch.setattr(PgRevisionSearch, "by_terms", no_search)

    with pytest.raises(DureError, match="EMBEDDING_UNAVAILABLE"):
        _ = await RecallService(store, HashEmbedder(fail_with="invalid_response")).recall(BOB, "deploy", k=6)

    assert searched == []


async def test_the_query_embedding_is_charged_to_the_callers_personal_scope(store: PgStore) -> None:
    scopes: list[ScopeRef] = []

    class Recording(HashEmbedder):
        @override
        async def embed_query(self, text: str, *, scope: ScopeRef) -> EmbeddedQuery:
            scopes.append(scope)
            return await super().embed_query(text, scope=scope)

    _ = await RecallService(store, Recording()).recall(BOB, "deploy", k=6)

    assert scopes == [BOB_PERSONAL]


# Arguments are checked before the query is paid for


INVALID: list[tuple[str, dict[str, object], str]] = [
    ("deploy \x00", {}, "query"),
    # U+FB2C has a canonical decomposition of three code points, so NFC makes this query three times as long.
    ("\ufb2c" * (MAX_QUERY_CHARS // 2), {}, "query"),
    ("deploy", {"k": 0}, "k"),
    ("deploy", {"k": -1}, "k"),
    ("deploy", {"k": MAX_K + 1}, "k"),
    ("deploy", {"k": True}, "k"),
    ("deploy", {"scope_type": "all"}, "scope"),
]


@pytest.mark.parametrize(
    ("query", "arguments", "field"), INVALID, ids=["nul", "longer-in-nfc", "k-0", "k-negative", "k-51", "k-true", "scope"]
)
async def test_an_invalid_argument_is_refused_before_the_query_is_embedded(
    store: PgStore, query: str, arguments: dict[str, object], field: str
) -> None:
    embedder = HashEmbedder()

    with pytest.raises(DureError) as e:
        _ = await RecallService(store, embedder).recall(BOB, query, **{"k": 6, **arguments})  # pyright: ignore[reportArgumentType]

    assert (e.value.error_code, e.value.field) == ("INVALID_ARGUMENT", field)
    assert embedder.calls == []


async def test_a_query_of_the_longest_length_in_nfc_is_taken(service: RecallService) -> None:
    recall = await service.recall(BOB, "a" * MAX_QUERY_CHARS, k=6)

    assert recall.abstained is True


@pytest.mark.parametrize("k", [1, 2, MAX_K])
async def test_k_is_the_most_items_and_fewer_matches_give_fewer(
    service: RecallService, passages: dict[str, int], k: int
) -> None:
    recall = await service.recall(BOB, "deploy freeze friday", k=k)

    assert len(recall.items) == min(k, len(passages))


# One release per request, read once; a lost read runs again without a second embedding


async def test_the_release_is_read_once_by_the_first_statement_of_the_only_read(
    service: RecallService, passages: dict[str, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    def recorded[**P, R](name: str, method: Callable[P, R]) -> Callable[P, R]:
        def wrapper(*args: P.args, **kw: P.kwargs) -> R:
            calls.append(name)
            return method(*args, **kw)

        return wrapper

    monkeypatch.setattr(PgStore, "read", recorded("read", PgStore.read))
    monkeypatch.setattr(PgReleases, "current_id", recorded("current_id", PgReleases.current_id))
    monkeypatch.setattr(PgRevisionSearch, "by_terms", recorded("by_terms", PgRevisionSearch.by_terms))
    monkeypatch.setattr(PgRevisionSearch, "nearest", recorded("nearest", PgRevisionSearch.nearest))
    monkeypatch.setattr(PgKnowledge, "recalled", recorded("recalled", PgKnowledge.recalled))

    _ = await service.recall(BOB, "deploy friday", k=6)

    assert calls == ["read", "current_id", "by_terms", "nearest", "recalled"]


async def test_a_lost_read_runs_again_at_the_release_current_then_without_a_second_embedding(
    store: PgStore,
    seeded: Seeded,
    recall_seed: RecallSeed,
    passages: dict[str, int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embedder = HashEmbedder()
    published: dict[str, int] = {}
    original = PgRevisionSearch.nearest

    async def lose_first(self: PgRevisionSearch, *args: object, **kw: object) -> object:
        if not published:
            published["release"], published["revision"] = await recall_seed.supersede(
                passages["freeze"], TEAM_A, "deploy freeze on friday afternoons"
            )
            terminate_app_connections(seeded.db.migrator_url, seeded.db.name)
        return await original(self, *args, **kw)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(PgRevisionSearch, "nearest", lose_first)
    recall = await RecallService(store, embedder).recall(BOB, "deploy freeze on friday afternoons", k=6)

    assert recall.release_id == published["release"]
    assert published["revision"] in ids(recall)
    assert passages["freeze"] not in ids(recall)
    assert embedder.calls == [("query", 1)]


async def test_a_read_lost_twice_is_store_unavailable_and_retryable(
    store: PgStore, seeded: Seeded, passages: dict[str, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    embedder = HashEmbedder()
    original = PgRevisionSearch.nearest

    async def lose_every_time(self: PgRevisionSearch, *args: object, **kw: object) -> object:
        terminate_app_connections(seeded.db.migrator_url, seeded.db.name)
        return await original(self, *args, **kw)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(PgRevisionSearch, "nearest", lose_every_time)

    with pytest.raises(StoreUnavailableError) as e:
        _ = await RecallService(store, embedder).recall(BOB, "deploy", k=6)

    assert e.value.retryable is True
    assert embedder.calls == [("query", 1)]
