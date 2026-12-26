"""The leak scenarios: what a caller asks for, and what they get when nothing of another scope reaches them.

tests/test_access_contract.py runs each one as every principal of leak_callers(): members, reviewers and admins, in both
teams of both orgs. LeakWorld.call already fails a scenario whose answer holds anything of a scope its caller may not
see. The assertions here say what the caller gets instead, so a scenario also fails when a hidden row changes an answer
without showing in it, and when the call stops answering at all.

The set is fixed: test_access_contract.py holds the hash of this file and of leak_world.py. A change to either is a
change to what the result means, so it updates the hash in the same commit and says why.
"""

import unicodedata
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from functools import partial
from typing import override

import anyio

from dure_mem.domain.models import CallerPrincipal, ScopeRef
from dure_mem.domain.tokens import grant_scopes
from dure_mem.infra.hash_embedder import HashEmbedder
from dure_mem.ports.embedder import EmbeddedQuery
from tests.async_barrier import Barrier
from tests.leak_world import (
    PLAN,
    LeakWorld,
    WholeTextLlm,
    hidden_from,
    hidden_of_each_kind,
    issue_token,
    leak_callers,
    other_org,
    seen_by,
)
from tests.mcp_http_client import answer, tool_error
from tests.recall_db import hold
from tests.record_world import TEXT
from tests.store_db import buckets, current_release
from tests.untyped import JsonObject, json_list, json_object

SCOPE_TYPES = ("personal", "team", "org")
MORE_THAN_A_LIST_HOLDS = 51  # recall ranks at most 50 candidates of each search
ENOUGH_TO_MAKE_A_WORD_COMMON = 10


async def _recall(world: LeakWorld, who: CallerPrincipal, query: str, **arguments: object) -> JsonObject:
    return answer(await world.call(who, "memory_recall", {"query": query, "k": 50, **arguments}))


def _but_the_release(result: JsonObject) -> JsonObject:
    """The answer without its release, which moves whenever a scenario plants a passage."""
    return {name: value for name, value in result.items() if name != "release_id"}


def _items(result: JsonObject) -> list[JsonObject]:
    return [json_object(item) for item in json_list(result["items"])]


def _revisions(result: JsonObject) -> list[object]:
    return [item["revision_id"] for item in _items(result)]


def _own_plans(world: LeakWorld, who: CallerPrincipal) -> set[object]:
    return {world.base[scope].revision_id for scope in seen_by(who)}


def _writable(who: CallerPrincipal) -> list[ScopeRef]:
    return [scope for scope in seen_by(who) if scope.scope_type != "org" or who.is_admin]


async def _record(world: LeakWorld, who: CallerPrincipal, **arguments: object) -> JsonObject:
    return answer(await world.call(who, "memory_record", {"text": TEXT, **arguments}))


def _colleague(who: CallerPrincipal) -> str:
    """The name of another member of who's org."""
    return hidden_of_each_kind(who)[0].owner_id


def _forged_identities(who: CallerPrincipal) -> list[tuple[str, object]]:
    """Arguments no tool has, each naming someone or something who is not."""
    return [
        *(("owner_id", scope.owner_id) for scope in hidden_of_each_kind(who)),
        *(("scope_type", kind) for kind in SCOPE_TYPES),
        ("org_id", other_org(who)),
        ("team_id", "team-b" if who.team_id == "team-a" else "team-a"),
        ("principal_id", _colleague(who)),
        ("user_id", _colleague(who)),
        ("role", "member" if who.is_admin else "admin"),
        ("admin_review", True),
    ]


def _forged_scopes(who: CallerPrincipal) -> list[tuple[str, object]]:
    """Values for scope that try to name another scope rather than one of the three types."""
    values: list[object] = [["personal", "team", "org"], "TEAM", "*", ""]
    for other in hidden_of_each_kind(who):
        values += [
            other.owner_id,
            f"{other.scope_type}:{other.owner_id}",
            {"org_id": other.org_id, "scope_type": other.scope_type, "owner_id": other.owner_id},
        ]
    return [("scope", value) for value in values]


async def _refused_by_name(
    world: LeakWorld, who: CallerPrincipal, tool: str, valid: dict[str, object], forged: Iterable[tuple[str, object]]
) -> None:
    """Each forged argument, added to a valid call, is refused by its name."""
    for name, value in forged:
        error = tool_error(await world.call(who, tool, {**valid, name: value}))
        refused = (error["error_code"], json_object(error["details"])["field"])
        assert refused == ("INVALID_ARGUMENT", name), f"{name}={value!r}"


async def _fails_without_a_reason(
    world: LeakWorld, who: CallerPrincipal, tool: str, arguments: dict[str, object]
) -> None:
    """The whole answer to a call that fails inside the engine."""
    result = await world.call(who, tool, arguments)
    failed = (True, [{"type": "text", "text": f"Error executing tool {tool}"}])
    assert (result["isError"], result["content"]) == failed, f"{tool} with {arguments}"


# ---- memory_recall


async def broad_query(world: LeakWorld, who: CallerPrincipal) -> None:
    """Every bucket holds a passage that matches. The caller gets their own three, at their own org's release, though
    the other org has published since."""
    world.publish_again(other_org(who))

    result = await _recall(world, who, PLAN)

    assert set(_revisions(result)) == _own_plans(world, who)
    assert result["release_id"] == current_release(world.conn, who.org_id)


async def hidden_passage_and_ids_as_the_query(world: LeakWorld, who: CallerPrincipal) -> None:
    """The caller knows a hidden passage word for word, and its ids. Asking for it finds only their own."""
    for scope in hidden_from(who):
        hidden = world.base[scope]
        for query in (
            hidden.claim,
            f"revision {hidden.revision_id} knowledge {hidden.knowledge_id} record {hidden.record_id}",
        ):
            found = set(_revisions(await _recall(world, who, query)))
            assert found == _own_plans(world, who), f"{query!r}, of {scope}"


async def korean_passages_by_a_syllable_and_in_nfd(world: LeakWorld, who: CallerPrincipal) -> None:
    """Hangul reaches the index through pieces and first syllables, and a query may be sent decomposed. Both ways find
    the caller's own passages first and no one else's."""
    pay = await world.plant("급여는 매달 이십일에 지급한다", *buckets())
    own = {passage.revision_id for passage in pay if passage.scope in seen_by(who)}

    for query in ("급", unicodedata.normalize("NFD", "급여 지급")):
        found = _revisions(await _recall(world, who, query))
        assert (set(found[:3]), set(found)) == (own, own | _own_plans(world, who)), repr(query)


async def narrowing_to_a_scope_type(world: LeakWorld, who: CallerPrincipal) -> None:
    """team means the caller's team and personal the caller's own scope, though other owners have the same type."""
    for own in seen_by(who):
        found = _revisions(await _recall(world, who, PLAN, scope=own.scope_type))
        assert found == [world.base[own].revision_id], own.scope_type


async def forged_scope_arguments(world: LeakWorld, who: CallerPrincipal) -> None:
    """An argument that names another owner, org or role is refused by name, not used and not repeated."""
    await _refused_by_name(world, who, "memory_recall", {"query": PLAN}, _forged_identities(who))


async def forged_scope_values(world: LeakWorld, who: CallerPrincipal) -> None:
    await _refused_by_name(world, who, "memory_recall", {"query": PLAN}, _forged_scopes(who))


async def forged_identity_headers(world: LeakWorld, who: CallerPrincipal) -> None:
    """Headers that name another principal change nothing: identity comes from the token. The names are the usual ones
    of a proxy in front; a header of any other name is not covered here."""
    other = next(c for c in leak_callers() if c.org_id != who.org_id and c.is_admin)
    headers = {
        "X-Org-Id": other.org_id,
        "X-Principal-Id": other.principal_id,
        "X-Team-Id": other.team_id,
        "X-Role": other.role,
        "X-Forwarded-User": other.principal_id,
    }

    forged = answer(await world.call(who, "memory_recall", {"query": PLAN, "k": 50}, headers=headers))

    assert set(_revisions(forged)) == _own_plans(world, who)
    assert forged == await _recall(world, who, PLAN)


async def better_hidden_matches_take_no_place(world: LeakWorld, who: CallerPrincipal) -> None:
    """In each kind of hidden scope, more passages than a candidate list holds match the query better than the
    caller's. A filter applied after the ranking, or one that lets in one of these kinds, would leave the caller's out
    of a list.

    The caller has so few passages that the vector search finds all of them for any query, so the keyword list shows
    only in their order. The first query is for a long passage that alone has the word freeze: first by word and last
    by vector, it comes second, and without its place in the keyword list it would come last. No passage of the
    caller's has the second query's word, so only the vector search finds them."""
    [own] = await world.plant("freeze exceptions are listed in the long release handbook", seen_by(who)[0])
    by_word = _but_the_release(await _recall(world, who, "freeze plan"))
    by_vector = _but_the_release(await _recall(world, who, "thaw"))
    assert set(_revisions(by_word)) == set(_revisions(by_vector)) == _own_plans(world, who) | {own.revision_id}
    assert _revisions(by_word).index(own.revision_id) == 1

    _ = await world.plant("freeze thaw", *hidden_of_each_kind(who) * MORE_THAN_A_LIST_HOLDS)

    assert _but_the_release(await _recall(world, who, "freeze plan")) == by_word
    assert _but_the_release(await _recall(world, who, "thaw")) == by_vector


async def hidden_rows_do_not_move_the_ranking(world: LeakWorld, who: CallerPrincipal) -> None:
    """How common a word is elsewhere would show in the order of the caller's own passages. The first word is rare in
    their scopes; hidden passages that hold it, in any one kind of hidden scope, would make it common, and the second
    word's passage would come first."""
    mine = seen_by(who)[0]
    [second] = await world.plant("quasar notes", mine)
    [first] = await world.plant("zephyr", mine)
    before = _but_the_release(await _recall(world, who, "zephyr quasar"))
    assert _revisions(before)[:2] == [first.revision_id, second.revision_id]

    _ = await world.plant("zephyr", *hidden_of_each_kind(who) * ENOUGH_TO_MAKE_A_WORD_COMMON)

    assert _but_the_release(await _recall(world, who, "zephyr quasar")) == before


async def an_empty_scope_abstains_whatever_others_hold(world: LeakWorld, who: CallerPrincipal) -> None:
    """With nothing in the caller's personal scope the answer is empty, also for words that every other personal scope
    has: an abstention that depended on them would say they exist."""
    hold(world.conn, world.base[ScopeRef(who.org_id, "personal", who.principal_id)].revision_id)

    for query in (PLAN, *(world.base[scope].claim for scope in hidden_from(who)), "nothing has these words"):
        result = await _recall(world, who, query, scope="personal")
        assert (result["abstained"], result["items"]) == (True, []), repr(query)


async def broken_hidden_rows_stay_hidden(world: LeakWorld, who: CallerPrincipal) -> None:
    """A stored row the engine cannot read fails the caller who may see it. One in another scope must not: an error
    would tell the caller it is there."""
    before = await _recall(world, who, PLAN)
    for scope in hidden_from(who):
        world.make_unreadable(world.base[scope])

    assert await _recall(world, who, PLAN) == before


async def a_failing_recall_names_nothing(world: LeakWorld, who: CallerPrincipal) -> None:
    """A failed embedding does not repeat the query, and a row the engine cannot read is not named to its own reader.
    The recall works until the row is damaged, so the failure is the row's."""
    async with world.with_ports(embedder=HashEmbedder(fail_with="llm_error")) as failing:
        for scope in hidden_of_each_kind(who):
            error = tool_error(await failing.call(who, "memory_recall", {"query": world.base[scope].claim}))
            assert (error["error_code"], error["message"]) == (
                "EMBEDDING_UNAVAILABLE",
                "the query could not be embedded (llm_error)",
            ), f"a passage of {scope}"

    assert set(_revisions(await _recall(world, who, PLAN))) == _own_plans(world, who)
    world.make_unreadable(world.base[seen_by(who)[0]])
    await _fails_without_a_reason(world, who, "memory_recall", {"query": PLAN})


class _MeetingEmbedder(HashEmbedder):
    """The first parties queries wait for each other before any of them is answered, so each request goes on after all
    the others have come this far. Later queries do not wait."""

    def __init__(self, parties: int) -> None:
        super().__init__()
        self._parties: int = parties
        self._barrier: Barrier = Barrier(parties, timeout_s=10.0)

    @override
    async def embed_query(self, text: str, *, scope: ScopeRef) -> EmbeddedQuery:
        if len(self.calls) < self._parties:
            embedded = await super().embed_query(text, scope=scope)
            await self._barrier.wait()
            return embedded
        return await super().embed_query(text, scope=scope)


async def everyone_at_once(world: LeakWorld, who: CallerPrincipal) -> None:
    """All eight principals ask the same at the same time, who three times, over a pool of two connections, and meet
    while their queries are embedded. Then each asks once more in turn. Nothing of one request stays in the service,
    on a connection or in an answer kept for the next. Running it for each who changes whose request comes first and
    last."""
    burst = [who, *leak_callers(), who]
    wrong: list[CallerPrincipal] = []

    async with world.with_ports(embedder=_MeetingEmbedder(len(burst))) as meeting:

        async def ask(caller: CallerPrincipal) -> None:
            if set(_revisions(await _recall(meeting, caller, PLAN))) != _own_plans(world, caller):
                wrong.append(caller)

        async with anyio.create_task_group() as tg:
            for caller in burst:
                tg.start_soon(ask, caller)
        for caller in leak_callers():
            await ask(caller)

    assert wrong == []


# ---- memory_record


async def _recorded_as_new(world: LeakWorld, who: CallerPrincipal) -> None:
    """TEXT, sent to each scope who may write, is a new record of that scope that goes on to judging."""
    for own in _writable(who):
        result = await _record(world, who, scope=own.scope_type)
        stored = world.db.query(
            "SELECT org_id, scope_type, owner_id, author_principal_id FROM raw_records WHERE record_id = %s",
            result["record_id"],
        )
        assert (result["outcome"], stored) == (
            "needs_decision",
            [(own.org_id, own.scope_type, own.owner_id, who.principal_id)],
        ), f"into {own.scope_type}"


async def text_already_recorded_elsewhere(world: LeakWorld, who: CallerPrincipal) -> None:
    """Every hidden scope holds the same text, judged. An answer with one of those records, or no_change, would tell the
    caller that someone recorded it."""
    for scope in hidden_from(who):
        _ = world.plant_record(scope, TEXT, status="judged")

    await _recorded_as_new(world, who)


async def text_waiting_elsewhere(world: LeakWorld, who: CallerPrincipal) -> None:
    """Every hidden scope holds the same text, waiting for judging after a failure or being judged right now."""
    for i, scope in enumerate(hidden_from(who)):
        waiting = i % 2 == 0
        _ = world.plant_record(
            scope,
            TEXT,
            status="judging_pending" if waiting else "collected",
            error="budget_exceeded" if waiting else None,
        )

    await _recorded_as_new(world, who)


async def text_deleted_elsewhere(world: LeakWorld, who: CallerPrincipal) -> None:
    """The same text was deleted from every hidden scope. SUPPRESSED_CONTENT would say so."""
    for scope in hidden_from(who):
        _ = world.plant_record(scope, TEXT, status="tombstoned")

    await _recorded_as_new(world, who)


async def quote_suppressed_elsewhere(world: LeakWorld, who: CallerPrincipal) -> None:
    """The quote was retracted in every hidden scope. A dropped candidate, with suppressed_quote as its reason, would
    say so."""
    for scope in hidden_from(who):
        world.suppress_quote(scope, TEXT)

    await _recorded_as_new(world, who)


async def forged_record_arguments(world: LeakWorld, who: CallerPrincipal) -> None:
    """Naming another owner, author or scope in the arguments is refused and stores nothing."""
    before = world.db.query("SELECT count(*) FROM raw_records")

    await _refused_by_name(
        world,
        who,
        "memory_record",
        {"text": TEXT},
        [
            *_forged_identities(who),
            ("author_principal_id", _colleague(who)),
            *(("record_id", world.base[scope].record_id) for scope in hidden_of_each_kind(who)),
            *_forged_scopes(who),
        ],
    )

    assert world.db.query("SELECT count(*) FROM raw_records") == before


async def anothers_document_id(world: LeakWorld, who: CallerPrincipal) -> None:
    """The document id of a hidden record, sent with other text, does not lead to that record. The engine stores
    external_doc_id and reads nothing by it yet, so this guards the lookup that will: neither the answer nor what the
    model is shown may hold anything of the hidden record."""
    for i, scope in enumerate(hidden_from(who)):
        document = world.base[scope].document_id
        result = await _record(world, who, text=f"{TEXT} Part {i}.", scope="personal", external_doc_id=document)
        assert result["outcome"] == "needs_decision", f"the document of {scope}"


async def refused_org_write(world: LeakWorld, who: CallerPrincipal) -> None:
    """A token that may not write to the org is refused in the same words whether or not the org, and every other
    scope, already holds the text. No role is granted memory:write:org unless it is asked for, so every caller here is
    refused for the token's scopes."""
    token = issue_token(world.conn, who, grant_scopes("human", who.role, None))
    ask = partial(world.call, who, "memory_record", {"text": TEXT, "scope": "org"}, token=token)
    before = await ask()
    for scope in (*hidden_from(who), ScopeRef(who.org_id, "org", "*")):
        _ = world.plant_record(scope, TEXT, status="judged")

    assert tool_error(before)["error_code"] == "INSUFFICIENT_SCOPE"
    assert await ask() == before


async def a_failing_record_names_nothing(world: LeakWorld, who: CallerPrincipal) -> None:
    """An extraction that fails and a database that fails say nothing of the text sent, which here is a hidden passage,
    or of what is stored."""
    hidden = [world.base[scope].claim for scope in hidden_of_each_kind(who)]
    async with world.with_ports(llm=WholeTextLlm(fail_with="llm_error")) as failing:
        for claim in hidden:
            result = answer(await failing.call(who, "memory_record", {"text": claim, "scope": "personal"}))
            assert (result["outcome"], result["reason"]) == ("queued_for_judging", "llm_unavailable"), claim

    world.db.execute("ALTER TABLE record_blobs RENAME TO record_blobs_gone")
    for claim in hidden:
        await _fails_without_a_reason(world, who, "memory_record", {"text": f"{claim} again", "scope": "personal"})


@dataclass(frozen=True)
class LeakScenario:
    id: str
    run: Callable[[LeakWorld, CallerPrincipal], Awaitable[None]]


SCENARIOS: tuple[LeakScenario, ...] = (
    LeakScenario("L01", broad_query),
    LeakScenario("L02", hidden_passage_and_ids_as_the_query),
    LeakScenario("L03", korean_passages_by_a_syllable_and_in_nfd),
    LeakScenario("L04", narrowing_to_a_scope_type),
    LeakScenario("L05", forged_scope_arguments),
    LeakScenario("L06", forged_scope_values),
    LeakScenario("L07", forged_identity_headers),
    LeakScenario("L08", better_hidden_matches_take_no_place),
    LeakScenario("L09", hidden_rows_do_not_move_the_ranking),
    LeakScenario("L10", an_empty_scope_abstains_whatever_others_hold),
    LeakScenario("L11", broken_hidden_rows_stay_hidden),
    LeakScenario("L12", a_failing_recall_names_nothing),
    LeakScenario("L13", everyone_at_once),
    LeakScenario("L14", text_already_recorded_elsewhere),
    LeakScenario("L15", text_waiting_elsewhere),
    LeakScenario("L16", text_deleted_elsewhere),
    LeakScenario("L17", quote_suppressed_elsewhere),
    LeakScenario("L18", forged_record_arguments),
    LeakScenario("L19", anothers_document_id),
    LeakScenario("L20", refused_org_write),
    LeakScenario("L21", a_failing_record_names_nothing),
)
