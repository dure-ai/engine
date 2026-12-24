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

import psycopg
import pytest

from dure_mem.app.recall_service import RecallService
from dure_mem.domain.access import can_see_scope
from dure_mem.domain.models import CallerPrincipal, ScopeRef
from dure_mem.infra.hash_embedder import HashEmbedder
from dure_mem.infra.postgres.uow import PgStore
from tests.leak_scenarios import SCENARIOS, LeakScenario
from tests.leak_world import LeakWorld, open_leak_world
from tests.recall_db import TEAM_A, RecallSeed
from tests.store_db import Seeded, buckets, caller, caller_id, callers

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
    with psycopg.connect(seeded.db.migrator_url) as conn:
        row = conn.execute(
            "SELECT count(DISTINCT (org_id, scope_type, owner_id)) FROM knowledge_revisions"
        ).fetchone()

    assert row == (14,)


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


# The scenario set as it was fixed before it was run: SHA-256 over the files below, in this order, with "\n" line ends.
SCENARIO_FILES = ("leak_scenarios.py", "leak_world.py")
SCENARIO_SET_SHA256 = "6f83d5a1c246eeb5f35121cdc28a526ba4e75a1ee9cfd432452924add01dbd00"


def test_the_scenario_set_is_the_one_that_was_fixed() -> None:
    sources = [Path(__file__).with_name(name).read_text(encoding="utf-8") for name in SCENARIO_FILES]

    assert hashlib.sha256("".join(sources).encode()).hexdigest() == SCENARIO_SET_SHA256


@pytest.fixture
async def world(seeded: Seeded) -> AsyncIterator[LeakWorld]:
    async with open_leak_world(seeded.db) as leak_world:
        yield leak_world


async def test_an_answer_with_something_hidden_fails_the_scenario(world: LeakWorld) -> None:
    """bob's own answer, checked as if bob might see nothing: every scenario rests on this check."""
    with pytest.raises(AssertionError, match=f"told bob of acme-org about .*{world.base(TEAM_A).revision_id}"):
        _ = await world.call(caller(), "memory_recall", {"query": "rollout plan"}, sees=())


@pytest.mark.parametrize("who", callers(), ids=caller_id)
@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: f"{s.id}-{s.run.__name__}")
async def test_no_scenario_leaks(world: LeakWorld, scenario: LeakScenario, who: CallerPrincipal) -> None:
    await scenario.run(world, who)
