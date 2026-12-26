"""The access contract, in two parts.

The store's scope filter agrees with can_see_scope for every caller and every one of the 14 buckets. The store's filter
is SQL and can_see_scope is Python, written separately, so a mistake in either shows up here as a mismatch. Each caller
is one test case, and a failure lists the buckets that disagree.

The leak scenarios of tests/leak_scenarios.py find nothing of another scope in what the MCP tools answer, for every
caller. Permissions are enforced in the app layer only: there is no row policy in the database, so whoever holds the
server's database credentials is not stopped, and nothing here says otherwise.
"""

import hashlib
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from dure_mem.app.recall_service import RecallService
from dure_mem.domain.access import can_see_scope
from dure_mem.domain.models import CallerPrincipal, ScopeRef
from dure_mem.infra.hash_embedder import HashEmbedder
from dure_mem.infra.postgres.uow import PgStore
from tests.leak_scenarios import SCENARIOS, LeakScenario
from tests.leak_world import (
    PLAN,
    LeakWorld,
    hidden_from,
    hidden_of_each_kind,
    leak_callers,
    leaked,
    open_leak_world,
    seen_by,
)
from tests.recall_db import TEAM_A, RecallSeed
from tests.store_db import Seeded, buckets, caller, caller_id, callers
from tests.untyped import JsonObject

pytestmark = pytest.mark.anyio

# (caller, admin_review, number of buckets the oracle lets it see). The counts are stated here so that an
# oracle that sees nothing, or everything, fails before it is compared with the store.
CASES: list[tuple[CallerPrincipal, bool, int]] = [
    *((c, False, 3) for c in callers()),
    *((c, True, 7) for c in callers() if c.role == "admin"),
]
IDS = [f"{c.org_id}-{c.principal_id}-{c.role}{'-admin-review' if review else ''}" for c, review, _ in CASES]


async def test_there_are_ten_caller_cases() -> None:
    assert len(CASES) == 10


async def test_a_member_sees_exactly_their_personal_their_team_and_the_org(store: PgStore) -> None:
    async with store.read_tx(caller()) as uow:
        rows = await uow.knowledge.list_visible(await uow.releases.current_id(), limit=100)

    assert sorted(_name(row.scope) for row in rows) == [
        "acme-org/org/*",
        "acme-org/personal/bob",
        "acme-org/team/team-a",
    ]


async def test_seed_has_fourteen_buckets(seeded: Seeded) -> None:
    rows = seeded.db.query("SELECT count(DISTINCT (org_id, scope_type, owner_id)) FROM knowledge_revisions")

    assert rows == [(14,)]


@pytest.mark.parametrize(("caller", "admin_review", "count"), CASES, ids=IDS)
async def test_oracle_sees_the_stated_number_of_buckets(caller: CallerPrincipal, admin_review: bool, count: int) -> None:
    assert len([b for b in buckets() if can_see_scope(caller, b, admin_review=admin_review)]) == count


@pytest.mark.parametrize(("caller", "admin_review", "count"), CASES, ids=IDS)
async def test_list_visible_matches_the_oracle(
    store: PgStore, caller: CallerPrincipal, admin_review: bool, count: int
) -> None:
    async with store.read_tx(caller, admin_review=admin_review) as uow:
        rows = await uow.knowledge.list_visible(await uow.releases.current_id(), limit=100)

    expected = {b for b in buckets() if can_see_scope(caller, b, admin_review=admin_review)}
    assert sorted(map(_name, {row.scope for row in rows} ^ expected)) == []
    assert len(rows) == count


@pytest.mark.parametrize(("caller", "admin_review", "count"), CASES, ids=IDS)
async def test_get_matches_the_oracle(
    seeded: Seeded, store: PgStore, caller: CallerPrincipal, admin_review: bool, count: int
) -> None:
    async with store.read_tx(caller, admin_review=admin_review) as uow:
        release = await uow.releases.current_id()
        found = {scope for scope, rev in seeded.revisions.items() if await uow.knowledge.get(rev, release) is not None}

    expected = {b for b in buckets() if can_see_scope(caller, b, admin_review=admin_review)}
    assert sorted(map(_name, found ^ expected)) == []


# memory_recall never opens admin review, so each caller is compared with what it sees without it.
RECALL_CALLERS = callers()


@pytest.fixture
async def indexed(recall_seed: RecallSeed) -> dict[int, ScopeRef]:
    return await recall_seed.in_every_bucket("shared rollout plan")


@pytest.mark.parametrize("who", RECALL_CALLERS, ids=[caller_id(c) for c in RECALL_CALLERS])
async def test_recall_matches_the_oracle(store: PgStore, indexed: dict[int, ScopeRef], who: CallerPrincipal) -> None:
    recall = await RecallService(store, HashEmbedder()).recall(who, "shared rollout plan", k=50)

    expected = {b for b in buckets() if can_see_scope(who, b)}
    assert sorted(map(_name, {item.scope for item in recall.items} ^ expected)) == []


def _name(scope: ScopeRef) -> str:
    return f"{scope.org_id}/{scope.scope_type}/{scope.owner_id}"


# The scenario set: each file it is written in, with the SHA-256 of its text with "\n" line ends. A change to what a
# scenario or its check says shows up as a change here too, with its reason in the commit.
SCENARIO_FILES = {
    "leak_scenarios.py": "def4f98b756274e6e2175880815e6eb7a1ca017c0f9f922ac0197b5e7de31788",
    "leak_world.py": "a26a84af667481c028106d99735ef33db0ac50df48c1a51705bef17992464ca0",
}


@pytest.mark.parametrize(("name", "fixed"), SCENARIO_FILES.items(), ids=SCENARIO_FILES)
def test_a_file_of_the_scenario_set_has_not_changed(name: str, fixed: str) -> None:
    text = Path(__file__).with_name(name).read_text(encoding="utf-8")

    assert hashlib.sha256(text.encode()).hexdigest() == fixed, (
        f"tests/{name} is part of the fixed scenario set and has changed: update its hash here and say why in the"
        " commit"
    )


def test_the_set_is_twenty_one_scenarios_for_eight_callers() -> None:
    assert [scenario.id for scenario in SCENARIOS] == [f"L{n:02}" for n in range(1, 22)]
    assert len({(who.org_id, who.principal_id) for who in leak_callers()}) == 8


@pytest.mark.parametrize("who", leak_callers(), ids=caller_id)
def test_the_scenarios_expect_what_the_oracle_lets_each_caller_see(who: CallerPrincipal) -> None:
    assert set(seen_by(who)) == {scope for scope in buckets() if can_see_scope(who, scope)}


@pytest.mark.parametrize("who", leak_callers(), ids=caller_id)
def test_one_scope_of_each_hidden_kind_is_five_hidden_scopes(who: CallerPrincipal) -> None:
    kinds = [(scope.org_id == who.org_id, scope.scope_type) for scope in hidden_of_each_kind(who)]

    assert kinds == [(True, "personal"), (True, "team"), (False, "personal"), (False, "team"), (False, "org")]
    assert set(hidden_of_each_kind(who)) <= set(hidden_from(who))


@pytest.mark.parametrize(
    "value",
    [
        {"items": [{"claim_text": "freeze albatross"}]},
        {"albatross": 1},
        {"text": "a line\nalbatross"},
        {"document": "doc_albatross_1"},
        {"text": "ALBATROSS"},
        {"content": [{"type": "text", "text": '{"message": "a line\\nalbatross"}'}]},
    ],
    ids=["in-a-list", "as-a-key", "after-a-line-break", "between-underscores", "in-capitals", "in-json-text"],
)
def test_a_hidden_word_is_found_wherever_the_answer_holds_it(value: JsonObject) -> None:
    assert leaked(value, {"albatross", "barracuda"}) == ["albatross"]


def test_a_hidden_id_is_found_as_a_number_and_not_inside_another() -> None:
    assert leaked({"revision_id": 310001, "rev_310002": "3100030"}, {"310001", "310002", "310003"}) == [
        "310001",
        "310002",
    ]


@pytest.fixture
async def leak_world(seeded: Seeded) -> AsyncIterator[LeakWorld]:
    async with open_leak_world(seeded.db) as opened:
        yield opened


async def test_a_failed_assert_prints_no_token_and_no_database_url(leak_world: LeakWorld) -> None:
    secrets = [*leak_world.tokens.values(), leak_world.db.app_url, leak_world.db.migrator_url]

    assert [secret for secret in secrets if secret in repr(leak_world)] == []


async def test_an_answer_with_something_hidden_fails_the_scenario(leak_world: LeakWorld) -> None:
    """bob's own answer, checked as if bob might see nothing: every scenario rests on this check."""
    with pytest.raises(AssertionError, match=f"told bob of acme-org about .*{leak_world.base[TEAM_A].revision_id}"):
        _ = await leak_world.call(caller(), "memory_recall", {"query": PLAN}, sees=())


async def test_a_hidden_text_shown_to_the_model_fails_the_scenario(leak_world: LeakWorld) -> None:
    """The model compares bob's record with bob's team's passage, checked as if bob might see nothing. The answer holds
    none of it."""
    with pytest.raises(AssertionError, match=f"showed the model .*{leak_world.base[TEAM_A].revision_id}"):
        _ = await leak_world.call(caller(), "memory_record", {"text": "Rollout plan for May."}, sees=())


@pytest.mark.parametrize("who", leak_callers(), ids=caller_id)
@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: f"{s.id}-{s.run.__name__}")
async def test_no_scenario_leaks(leak_world: LeakWorld, scenario: LeakScenario, who: CallerPrincipal) -> None:
    await scenario.run(leak_world, who)
