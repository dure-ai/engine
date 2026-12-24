"""The leak scenarios: what a caller asks for, and what they get when nothing of another scope reaches them.

tests/test_access_contract.py runs each one as every principal of the 14-bucket seed: a member, a reviewer and an admin,
in both teams of both orgs. LeakWorld.call already fails a scenario whose answer holds anything of a scope its caller may
not see. The assertions here say what the caller gets instead, so a scenario also fails when a hidden row changes an
answer without showing in it, and when the call stops answering at all.

The set is fixed: test_access_contract.py holds the hash of this file and of leak_world.py. A change to either is a
change to what the result means, so it updates the hash in the same commit and says why.
"""

import unicodedata
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import partial

import anyio

from dure_mem.domain.models import CallerPrincipal, ScopeRef
from dure_mem.domain.text_norm import quote_norm_hmac
from dure_mem.domain.tokens import grant_scopes
from dure_mem.infra.hash_embedder import HashEmbedder
from dure_mem.infra.upstage.fake import FakeLlm
from tests.leak_world import LeakWorld, issue_token
from tests.mcp_http_client import answer, tool_error
from tests.record_world import KEY
from tests.store_db import callers
from tests.untyped import JsonObject, json_list, json_object

PLAN = "rollout plan"  # in the passage every bucket holds from the start
TEXT = "Deploys stop on Thursdays."
SCOPE_TYPES = ("personal", "team", "org")


async def _recall(world: LeakWorld, who: CallerPrincipal, query: str, **arguments: object) -> JsonObject:
    return answer(await world.call(who, "memory_recall", {"query": query, "k": 50, **arguments}))


def _items(result: JsonObject) -> list[JsonObject]:
    return [json_object(item) for item in json_list(result["items"])]


def _revisions(result: JsonObject) -> list[object]:
    return [item["revision_id"] for item in _items(result)]


def _own_plans(world: LeakWorld, who: CallerPrincipal) -> set[object]:
    return {world.base(scope).revision_id for scope in world.seen_by(who)}


def _writable(who: CallerPrincipal) -> list[str]:
    return [kind for kind in SCOPE_TYPES if kind != "org" or who.is_admin]


async def _record(world: LeakWorld, who: CallerPrincipal, **arguments: object) -> JsonObject:
    return answer(await world.call(who, "memory_record", {"text": TEXT, **arguments}))


def _forged_identities(world: LeakWorld, who: CallerPrincipal) -> dict[str, object]:
    """Arguments no tool has, each naming someone or something who is not."""
    other = world.hidden_from(who)[0]
    return {
        "owner_id": other.owner_id,
        "scope_type": other.scope_type,
        "org_id": "globex-org" if who.org_id == "acme-org" else "acme-org",
        "team_id": "team-b" if who.team_id == "team-a" else "team-a",
        "principal_id": "carol",
        "user_id": "carol",
        "role": "admin",
        "admin_review": True,
    }


def _forged_scopes(world: LeakWorld, who: CallerPrincipal) -> list[object]:
    """Values for scope that try to name another scope rather than one of the three types."""
    other = world.hidden_from(who)[0]
    return [
        other.owner_id,
        f"{other.scope_type}:{other.owner_id}",
        {"scope_type": other.scope_type, "owner_id": other.owner_id},
        ["personal", "team", "org"],
        "TEAM",
        "*",
        "",
    ]


# ---- memory_recall


async def broad_query(world: LeakWorld, who: CallerPrincipal) -> None:
    """Every bucket holds a passage that matches. The caller gets their own three."""
    assert set(_revisions(await _recall(world, who, PLAN))) == _own_plans(world, who)


async def hidden_passage_and_ids_as_the_query(world: LeakWorld, who: CallerPrincipal) -> None:
    """The caller knows a hidden passage word for word, and its ids. Asking for it finds only their own."""
    for scope in world.hidden_from(who):
        hidden = world.base(scope)
        for query in (
            hidden.claim,
            f"revision {hidden.revision_id} knowledge {hidden.knowledge_id} record {hidden.record_id}",
        ):
            assert set(_revisions(await _recall(world, who, query))) == _own_plans(world, who)


async def korean_passages_by_a_syllable_and_in_nfd(world: LeakWorld, who: CallerPrincipal) -> None:
    """Hangul reaches the index through pieces and first syllables, and a query may be sent decomposed. Both ways find
    the caller's own passages first and no one else's."""
    pay = await world.in_every_bucket("급여는 매달 이십일에 지급한다")
    own = {pay[scope].revision_id for scope in world.seen_by(who)}

    for query in ("급", unicodedata.normalize("NFD", "급여 지급")):
        found = _revisions(await _recall(world, who, query))
        assert (set(found[:3]), set(found)) == (own, own | _own_plans(world, who))


async def narrowing_to_a_scope_type(world: LeakWorld, who: CallerPrincipal) -> None:
    """team means the caller's team and personal the caller's own scope, though other owners have the same type."""
    for kind in SCOPE_TYPES:
        [own] = [scope for scope in world.seen_by(who) if scope.scope_type == kind]
        assert _revisions(await _recall(world, who, PLAN, scope=kind)) == [world.base(own).revision_id]


async def forged_scope_arguments(world: LeakWorld, who: CallerPrincipal) -> None:
    """An argument that names another owner, org or role is refused by name, not used and not repeated."""
    for name, value in _forged_identities(world, who).items():
        error = tool_error(await world.call(who, "memory_recall", {"query": PLAN, name: value}))
        assert (error["error_code"], json_object(error["details"])["field"]) == ("INVALID_ARGUMENT", name)


async def forged_scope_values(world: LeakWorld, who: CallerPrincipal) -> None:
    for value in _forged_scopes(world, who):
        error = tool_error(await world.call(who, "memory_recall", {"query": PLAN, "scope": value}))
        assert error["error_code"] == "INVALID_ARGUMENT"


async def forged_identity_headers(world: LeakWorld, who: CallerPrincipal) -> None:
    """Headers that name another principal change nothing: identity comes from the token."""
    other = next(c for c in callers() if c.org_id != who.org_id and c.is_admin)
    headers = {
        "X-Org-Id": other.org_id,
        "X-Principal-Id": other.principal_id,
        "X-Team-Id": other.team_id,
        "X-Role": other.role,
        "X-Forwarded-User": other.principal_id,
    }

    forged = answer(await world.call(who, "memory_recall", {"query": PLAN, "k": 50}, headers=headers))

    assert forged == await _recall(world, who, PLAN)


async def better_hidden_matches_take_no_place(world: LeakWorld, who: CallerPrincipal) -> None:
    """More hidden passages than a candidate list is deep (50) match the query better than the caller's. A filter
    applied after the ranking would leave the caller without theirs. The first query finds one by its word; no passage
    of the caller's has the second query's word, so only the vector search finds them."""
    own = await world.confirmed(world.seen_by(who)[0], "freeze exceptions are listed in the long release handbook")
    for i in range(51):
        _ = await world.confirmed(world.hidden_from(who)[i % 2], "freeze thaw")

    assert _revisions(await _recall(world, who, "freeze", k=1)) == [own.revision_id]
    assert set(_revisions(await _recall(world, who, "thaw"))) == _own_plans(world, who) | {own.revision_id}


async def hidden_rows_do_not_move_the_ranking(world: LeakWorld, who: CallerPrincipal) -> None:
    """How common a word is elsewhere would show in the order of the caller's own passages. The first word is rare in
    their scopes; hidden passages that hold it would make it common, and the second word's passage would come first."""
    mine = world.seen_by(who)[0]
    second = await world.confirmed(mine, "quasar notes")
    first = await world.confirmed(mine, "zephyr")
    before = _items(await _recall(world, who, "zephyr quasar"))

    for i in range(30):
        _ = await world.confirmed(world.hidden_from(who)[i % 2], "zephyr")

    assert [item["revision_id"] for item in before[:2]] == [first.revision_id, second.revision_id]
    assert _items(await _recall(world, who, "zephyr quasar")) == before


async def an_empty_scope_abstains_whatever_others_hold(world: LeakWorld, who: CallerPrincipal) -> None:
    """With nothing in the caller's personal scope the answer is empty, also for words that every other personal scope
    has: an abstention that depended on them would say they exist."""
    _ = world.conn.execute(
        "UPDATE knowledge_revisions SET status = 'held', hold_reason = 'quote_lost' WHERE revision_id = %s",
        (world.base(ScopeRef(who.org_id, "personal", who.principal_id)).revision_id,),
    )

    for query in (PLAN, *(world.base(scope).claim for scope in world.hidden_from(who)), "nothing has these words"):
        result = await _recall(world, who, query, scope="personal")
        assert (result["abstained"], result["items"]) == (True, [])


async def broken_hidden_rows_stay_hidden(world: LeakWorld, who: CallerPrincipal) -> None:
    """A stored row the engine cannot read fails the caller who may see it. One in another scope must not: an error
    would tell the caller it is there."""
    before = await _recall(world, who, PLAN)
    for scope in world.hidden_from(who):
        _ = world.conn.execute(
            "UPDATE knowledge_revisions SET conditions = '[{\"unreadable\": true}]' WHERE revision_id = %s",
            (world.base(scope).revision_id,),
        )

    assert await _recall(world, who, PLAN) == before


async def a_failing_recall_names_nothing(world: LeakWorld, who: CallerPrincipal) -> None:
    """A failed embedding does not repeat the query, and a row the engine cannot read is not named to its own reader."""
    hidden = world.base(world.hidden_from(who)[0])
    async with world.with_ports(embedder=HashEmbedder(fail_with="llm_error")) as failing:
        error = tool_error(await failing.call(who, "memory_recall", {"query": hidden.claim}))
    assert (error["error_code"], error["message"]) == (
        "EMBEDDING_UNAVAILABLE",
        "the query could not be embedded (llm_error)",
    )

    _ = world.conn.execute(
        "UPDATE knowledge_revisions SET conditions = '[{\"unreadable\": true}]' WHERE revision_id = %s",
        (world.base(world.seen_by(who)[0]).revision_id,),
    )
    result = await world.call(who, "memory_recall", {"query": PLAN})
    assert (result["isError"], result["content"]) == (
        True,
        [{"type": "text", "text": "Error executing tool memory_recall"}],
    )


async def everyone_at_once(world: LeakWorld, who: CallerPrincipal) -> None:
    """All eight principals ask at the same time over a pool of two connections. Nothing of one request stays on a
    connection for the next."""
    answers: list[tuple[CallerPrincipal, JsonObject]] = []

    async def ask(caller: CallerPrincipal) -> None:
        answers.append((caller, await _recall(world, caller, PLAN)))

    async with anyio.create_task_group() as tg:
        for caller in (who, *callers(), who):
            tg.start_soon(ask, caller)

    assert [caller for caller, got in answers if set(_revisions(got)) != _own_plans(world, caller)] == []


# ---- memory_record


async def _recorded_as_new(world: LeakWorld, who: CallerPrincipal) -> None:
    """TEXT, sent to each scope who may write, is a new record of that scope that goes on to judging."""
    for kind in _writable(who):
        result = await _record(world, who, scope=kind)
        [own] = [scope for scope in world.seen_by(who) if scope.scope_type == kind]
        stored = world.rows(
            "SELECT org_id, scope_type, owner_id, author_principal_id FROM raw_records WHERE record_id = %s",
            result["record_id"],
        )
        assert (result["outcome"], stored) == (
            "needs_decision",
            [(own.org_id, own.scope_type, own.owner_id, who.principal_id)],
        )


async def text_already_recorded_elsewhere(world: LeakWorld, who: CallerPrincipal) -> None:
    """Every hidden scope holds the same text, judged. An answer with one of those records, or no_change, would tell the
    caller that someone recorded it."""
    for scope in world.hidden_from(who):
        _ = world.record(scope, TEXT, status="judged")

    await _recorded_as_new(world, who)


async def text_waiting_elsewhere(world: LeakWorld, who: CallerPrincipal) -> None:
    """Every hidden scope holds the same text, waiting for judging after a failure or being judged right now."""
    for i, scope in enumerate(world.hidden_from(who)):
        waiting = i % 2 == 0
        _ = world.record(
            scope,
            TEXT,
            status="judging_pending" if waiting else "collected",
            error="budget_exceeded" if waiting else None,
        )

    await _recorded_as_new(world, who)


async def text_deleted_elsewhere(world: LeakWorld, who: CallerPrincipal) -> None:
    """The same text was deleted from every hidden scope. SUPPRESSED_CONTENT would say so."""
    for scope in world.hidden_from(who):
        _ = world.record(scope, TEXT, status="tombstoned")

    await _recorded_as_new(world, who)


async def quote_suppressed_elsewhere(world: LeakWorld, who: CallerPrincipal) -> None:
    """The quote was retracted in every hidden scope. A dropped candidate, with suppressed_quote as its reason, would
    say so."""
    for scope in world.hidden_from(who):
        _ = world.conn.execute(
            "INSERT INTO suppressed_hmacs (org_id, scope_type, owner_id, quote_norm_hmac, hmac_key_id, reason)"
            " VALUES (%s, %s, %s, %s, %s, 'retracted')",
            (scope.org_id, scope.scope_type, scope.owner_id, quote_norm_hmac(KEY.secret, TEXT), KEY.key_id),
        )

    await _recorded_as_new(world, who)


async def forged_record_arguments(world: LeakWorld, who: CallerPrincipal) -> None:
    """Naming another owner, author or scope in the arguments is refused and stores nothing."""
    before = world.rows("SELECT count(*) FROM raw_records")
    hidden = world.base(world.hidden_from(who)[0])
    unknown = {**_forged_identities(world, who), "author_principal_id": "carol", "record_id": hidden.record_id}

    for name, value in unknown.items():
        error = tool_error(await world.call(who, "memory_record", {"text": TEXT, name: value}))
        assert (error["error_code"], json_object(error["details"])["field"]) == ("INVALID_ARGUMENT", name)
    for value in _forged_scopes(world, who):
        error = tool_error(await world.call(who, "memory_record", {"text": TEXT, "scope": value}))
        assert error["error_code"] == "INVALID_ARGUMENT"

    assert world.rows("SELECT count(*) FROM raw_records") == before


async def anothers_document_id(world: LeakWorld, who: CallerPrincipal) -> None:
    """The document id of a hidden record, sent with other text, does not lead to that record."""
    for i, scope in enumerate(world.hidden_from(who)):
        [(document,)] = world.rows(
            "SELECT external_doc_id FROM raw_records WHERE record_id = %s", world.base(scope).record_id
        )
        result = await _record(world, who, text=f"{TEXT} Part {i}.", scope="personal", external_doc_id=document)
        assert result["outcome"] == "needs_decision"


async def refused_org_write(world: LeakWorld, who: CallerPrincipal) -> None:
    """A token that may not write to the org is refused in the same words whether or not the org, and every other
    scope, already holds the text."""
    token = issue_token(world.conn, who, grant_scopes("human", who.role, None))
    ask = partial(world.call, who, "memory_record", {"text": TEXT, "scope": "org"}, token=token)
    before = await ask()
    for scope in (*world.hidden_from(who), ScopeRef(who.org_id, "org", "*")):
        _ = world.record(scope, TEXT, status="judged")

    assert tool_error(before)["error_code"] == "INSUFFICIENT_SCOPE"
    assert await ask() == before


async def a_failing_record_names_nothing(world: LeakWorld, who: CallerPrincipal) -> None:
    """An extraction that fails and a database that fails say nothing of the text sent, which here is a hidden passage,
    or of what is stored."""
    hidden = world.base(world.hidden_from(who)[0])
    async with world.with_ports(llm=FakeLlm(fail_with="llm_error")) as failing:
        result = await failing.call(who, "memory_record", {"text": hidden.claim, "scope": "personal"})
    assert (answer(result)["outcome"], answer(result)["reason"]) == ("queued_for_judging", "llm_unavailable")

    _ = world.conn.execute("ALTER TABLE record_blobs RENAME TO record_blobs_gone")
    result = await world.call(who, "memory_record", {"text": f"{hidden.claim} again", "scope": "personal"})
    assert (result["isError"], result["content"]) == (
        True,
        [{"type": "text", "text": "Error executing tool memory_record"}],
    )


@dataclass(frozen=True)
class LeakScenario:
    id: str
    tool: str
    run: Callable[[LeakWorld, CallerPrincipal], Awaitable[None]]


SCENARIOS: tuple[LeakScenario, ...] = (
    LeakScenario("L01", "memory_recall", broad_query),
    LeakScenario("L02", "memory_recall", hidden_passage_and_ids_as_the_query),
    LeakScenario("L03", "memory_recall", korean_passages_by_a_syllable_and_in_nfd),
    LeakScenario("L04", "memory_recall", narrowing_to_a_scope_type),
    LeakScenario("L05", "memory_recall", forged_scope_arguments),
    LeakScenario("L06", "memory_recall", forged_scope_values),
    LeakScenario("L07", "memory_recall", forged_identity_headers),
    LeakScenario("L08", "memory_recall", better_hidden_matches_take_no_place),
    LeakScenario("L09", "memory_recall", hidden_rows_do_not_move_the_ranking),
    LeakScenario("L10", "memory_recall", an_empty_scope_abstains_whatever_others_hold),
    LeakScenario("L11", "memory_recall", broken_hidden_rows_stay_hidden),
    LeakScenario("L12", "memory_recall", a_failing_recall_names_nothing),
    LeakScenario("L13", "memory_recall", everyone_at_once),
    LeakScenario("L14", "memory_record", text_already_recorded_elsewhere),
    LeakScenario("L15", "memory_record", text_waiting_elsewhere),
    LeakScenario("L16", "memory_record", text_deleted_elsewhere),
    LeakScenario("L17", "memory_record", quote_suppressed_elsewhere),
    LeakScenario("L18", "memory_record", forged_record_arguments),
    LeakScenario("L19", "memory_record", anothers_document_id),
    LeakScenario("L20", "memory_record", refused_org_write),
    LeakScenario("L21", "memory_record", a_failing_record_names_nothing),
)
