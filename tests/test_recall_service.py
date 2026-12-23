"""RecallService: one recall embeds the query, pins one release, searches both lists at it, fuses them, keeps what the
final read returns and checks every item's scope before it leaves."""

import unicodedata
from collections.abc import Sequence
from dataclasses import replace
from typing import override

import psycopg
import pytest

from dure_mem.app.recall_service import Recall, RecallService
from dure_mem.domain.models import ScopeRef
from dure_mem.errors import (
    DureError,
    LlmFailureReason,
    LlmUnavailableError,
    NoTimeForCallError,
    StoreAccessError,
)
from dure_mem.infra.hash_embedder import HashEmbedder
from dure_mem.infra.postgres.repos import PgKnowledge
from dure_mem.infra.postgres.search_repo import PgRevisionSearch
from dure_mem.infra.postgres.uow import PgStore
from dure_mem.ports.embedder import EmbeddedPassages, EmbeddedQuery
from dure_mem.ports.store import KeywordHit, RecalledRevision
from tests.recall_db import confirmed, retract, supersede
from tests.store_db import Seeded, caller

pytestmark = pytest.mark.anyio

BOB = caller()
TEAM_A = ScopeRef("acme-org", "team", "team-a")
BOB_PERSONAL = ScopeRef("acme-org", "personal", "bob")
ACME = ScopeRef("acme-org", "org", "*")


def current_release(seeded: Seeded) -> int:
    with psycopg.connect(seeded.db.migrator_url) as conn:
        row = conn.execute("SELECT current_release_id FROM release_pointers WHERE org_id = 'acme-org'").fetchone()
    assert row is not None
    value = row[0]
    assert isinstance(value, int)
    return value


def ids(recall: Recall) -> list[int]:
    return [item.revision_id for item in recall.items]


@pytest.fixture
def passages(seeded: Seeded) -> dict[str, int]:
    with psycopg.connect(seeded.db.migrator_url) as conn:
        return {
            "freeze": confirmed(conn, TEAM_A, "deploy freeze on friday"),
            "window": confirmed(conn, BOB_PERSONAL, "deploy window is tuesday"),
            "lunch": confirmed(conn, ACME, "lunch menu"),
        }


@pytest.fixture
def service(store: PgStore) -> RecallService:
    return RecallService(store, HashEmbedder())


async def test_the_answer_carries_the_release_it_read(
    service: RecallService, seeded: Seeded, passages: dict[str, int]
) -> None:
    recall = await service.recall(BOB, "deploy friday", k=6)

    assert recall.release_id == current_release(seeded)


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
    service: RecallService, seeded: Seeded, monkeypatch: pytest.MonkeyPatch
) -> None:
    with psycopg.connect(seeded.db.migrator_url) as conn:
        revision = confirmed(conn, TEAM_A, "배포 일정")
    seen: list[Sequence[str]] = []
    original = PgRevisionSearch.by_terms

    async def spy(self: PgRevisionSearch, terms: Sequence[str], release_id: int, **kw: object) -> list[KeywordHit]:
        seen.append(terms)
        return await original(self, terms, release_id, **kw)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(PgRevisionSearch, "by_terms", spy)
    recall = await service.recall(BOB, unicodedata.normalize("NFD", "배포 일정"), k=6)

    assert [sorted(terms) for terms in seen] == [["배포", "일정"]]
    assert ids(recall) == [revision]


# A release published or a revision retracted while the request runs


async def test_a_release_published_between_the_searches_is_not_seen(
    service: RecallService, seeded: Seeded, passages: dict[str, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    pinned = current_release(seeded)
    published: dict[str, int] = {}
    original = PgRevisionSearch.nearest

    async def publish_first(self: PgRevisionSearch, *args: object, **kw: object) -> object:
        # Between the keyword and the vector statement: a confirm replaces "freeze" with a closer passage.
        with psycopg.connect(seeded.db.migrator_url) as conn:
            published["release"], published["revision"] = supersede(
                conn, passages["freeze"], TEAM_A, "deploy freeze on friday afternoons"
            )
        return await original(self, *args, **kw)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(PgRevisionSearch, "nearest", publish_first)
    recall = await service.recall(BOB, "deploy freeze on friday afternoons", k=6)

    assert recall.release_id == pinned
    assert passages["freeze"] in ids(recall)
    assert published["revision"] not in ids(recall)


async def test_a_revision_retracted_after_the_searches_is_not_answered(
    service: RecallService, seeded: Seeded, passages: dict[str, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    original = PgKnowledge.recalled

    async def retract_first(self: PgKnowledge, *args: object, **kw: object) -> object:
        with psycopg.connect(seeded.db.migrator_url) as conn:
            retract(conn, passages["freeze"])
        return await original(self, *args, **kw)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(PgKnowledge, "recalled", retract_first)
    recall = await service.recall(BOB, "deploy freeze friday", k=6)

    assert passages["freeze"] not in ids(recall)
    assert passages["window"] in ids(recall)


async def test_items_dropped_by_the_final_read_leave_room_for_the_next_candidates(
    service: RecallService, seeded: Seeded, passages: dict[str, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    original = PgKnowledge.recalled

    async def retract_first(self: PgKnowledge, *args: object, **kw: object) -> object:
        with psycopg.connect(seeded.db.migrator_url) as conn:
            retract(conn, passages["freeze"])
        return await original(self, *args, **kw)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(PgKnowledge, "recalled", retract_first)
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

    with pytest.raises(StoreAccessError, match="outside the caller's scopes"):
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
