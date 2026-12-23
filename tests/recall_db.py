"""Helpers for the recall tests: indexed revisions, each confirmed by a release of its own with its decision record,
written with the migration role as the confirm path writes them.

A revision's vector is hash_vector of its passage and its terms are index_terms of it, so the keyword and the vector
search both find a passage that shares words with the query.
"""

import json
from collections.abc import Sequence
from typing import Literal

from psycopg.types.json import Jsonb

from dure_mem.domain.models import ScopeRef
from dure_mem.domain.terms import index_terms, passage_text
from dure_mem.infra.hash_embedder import HASH_MODEL, hash_vector
from dure_mem.infra.postgres.connection_type import Connection
from dure_mem.ports.llm import Condition

type DecisionMode = Literal["auto", "human"]
type ReleaseAction = Literal["init", "confirm", "retract", "hold", "delete"]

_POLICY: dict[str, object] = {
    "require_human_on_contradict": True,
    "require_human_on_shared_scope": False,
    "require_human_on_value_change": False,
    "allow_self_approve": False,
    "confidence_threshold": 0.5,
    "policy_version": 1,
}
_JUDGMENT: dict[str, object] = {
    "verdicts": [],
    "effective_confidence": 0.9,
    "confidence_formula_version": "v1",
    "model_id": "m",
    "prompt_id": "p",
}
_GATES: dict[str, object] = {"quote_match": True, "conditions_preserved": True, "scope_write_allowed": True, "values_unchanged": True}


def _one_int(row: tuple[object, ...] | None) -> int:
    assert row is not None
    value = row[0]
    assert isinstance(value, int)
    return value


def new_release(conn: Connection, org: str, action: ReleaseAction) -> int:
    """The org's next release, on top of its last one. The pointer is not moved."""
    last = conn.execute(
        "SELECT release_id, release_seq FROM releases WHERE org_id = %s ORDER BY release_seq DESC LIMIT 1", (org,)
    ).fetchone()
    parent, seq = (None, 0) if last is None else (_one_int(last), _one_int((last[1],)) + 1)
    return _one_int(
        conn.execute(
            "INSERT INTO releases (org_id, release_seq, parent_release_id, change_set_id, release_action, decided_by)"
            " VALUES (%s, %s, %s, %s, %s, 'engine') RETURNING release_id",
            (org, seq, parent, 0 if action == "confirm" else None, action),
        ).fetchone()
    )


def start_org(conn: Connection, org: str) -> int:
    """An org's init release and its pointer, for a database without the store seed."""
    init = new_release(conn, org, "init")
    _ = conn.execute("INSERT INTO release_pointers (org_id, current_release_id) VALUES (%s, %s)", (org, init))
    return init


def confirm(conn: Connection, scope: ScopeRef, *, mode: DecisionMode = "human") -> int:
    """A confirm release in scope's org with its decision record in scope, as one decision writes them. The pointer
    is not moved."""
    release = new_release(conn, scope.org_id, "confirm")
    auto = mode == "auto"
    _ = conn.execute(
        "INSERT INTO decision_records (release_id, org_id, scope_type, owner_id, change_set_id, decision_mode, method,"
        " decided_by, policy_version, policy_updated_by, policy_snapshot, judgment, gates, confidence_snapshot,"
        " threshold_snapshot, auto_mode_snapshot, confidence_formula_version, judge_version, diff_hmac)"
        " VALUES (%s, %s, %s, %s, 0, %s, %s, %s, 1, 'seed', %s, %s, %s, 0.9, 0.5, %s, 'v1', 'v1', %s)",
        (
            release,
            scope.org_id,
            scope.scope_type,
            scope.owner_id,
            mode,
            "auto" if auto else "decide",
            "engine" if auto else "carol",
            Jsonb({**_POLICY, "auto_approve_enabled": auto}),
            Jsonb(_JUDGMENT),
            Jsonb(_GATES),
            auto,
            b"\x00" * 32,
        ),
    )
    return release


def publish(conn: Connection, org: str, release: int) -> None:
    _ = conn.execute("UPDATE release_pointers SET current_release_id = %s WHERE org_id = %s", (release, org))


def add_passage(  # noqa: PLR0913 - each is a different column of the revision
    conn: Connection,
    scope: ScopeRef,
    claim: str,
    *,
    release: int,
    conditions: Sequence[Condition] = (),
    records: Sequence[int] = (),
    external: Sequence[str] = (),
    model: str = HASH_MODEL,
) -> int:
    """An active revision added at release, with its vector, its terms and its length, as confirm indexes it. model
    is the passage model the vector is stored under; the vector is hash_vector of the passage whatever it names."""
    text = passage_text(claim, [(c.key, c.value) for c in conditions])
    terms = index_terms(text)
    vector = "[" + ",".join(repr(v) for v in hash_vector(text)) + "]"
    revision = _one_int(
        conn.execute(
            "INSERT INTO knowledge_revisions (knowledge_id, rev_no, org_id, scope_type, owner_id, claim_text,"
            " quote_text, quote_norm_hmac, conditions, source_record_ids, external_source_ids, from_release_id,"
            " doc_len, emb, emb_model)"
            " VALUES (nextval('knowledge_id_seq'), 1, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector, %s)"
            " RETURNING revision_id",
            (
                scope.org_id,
                scope.scope_type,
                scope.owner_id,
                claim,
                claim,
                claim.encode(),
                json.dumps([{"key": c.key, "value": c.value, "quote_text": c.quote_text} for c in conditions]),
                list(records),
                list(external),
                release,
                terms.total(),
                vector,
                model,
            ),
        ).fetchone()
    )
    _ = conn.cursor().executemany(
        "INSERT INTO revision_terms (org_id, scope_type, owner_id, term, revision_id, tf) VALUES (%s, %s, %s, %s, %s, %s)",
        [(scope.org_id, scope.scope_type, scope.owner_id, term, revision, tf) for term, tf in terms.items()],
    )
    return revision


def confirmed(conn: Connection, scope: ScopeRef, claim: str, *, mode: DecisionMode = "human") -> int:
    """add_passage in a confirm release of its own, published: the revision is live from now on."""
    release = confirm(conn, scope, mode=mode)
    revision = add_passage(conn, scope, claim, release=release)
    publish(conn, scope.org_id, release)
    return revision


def supersede(conn: Connection, old: int, scope: ScopeRef, claim: str) -> tuple[int, int]:
    """A confirm release that adds claim and closes old, published. Returns the release and the new revision."""
    release = confirm(conn, scope)
    revision = add_passage(conn, scope, claim, release=release)
    _ = conn.execute("UPDATE knowledge_revisions SET to_release_id = %s WHERE revision_id = %s", (release, old))
    publish(conn, scope.org_id, release)
    return release, revision


def org_of(conn: Connection, revision: int) -> str:
    row = conn.execute("SELECT org_id FROM knowledge_revisions WHERE revision_id = %s", (revision,)).fetchone()
    assert row is not None
    org = row[0]
    assert isinstance(org, str)
    return org


def retract(conn: Connection, revision: int) -> None:
    release = new_release(conn, org_of(conn, revision), "retract")
    _ = conn.execute(
        "UPDATE knowledge_revisions SET status = 'retracted', to_release_id = %s WHERE revision_id = %s",
        (release, revision),
    )
    publish(conn, org_of(conn, revision), release)


def hold(conn: Connection, revision: int) -> None:
    """Held because its quote is gone: the body stays, the revision leaves every read path."""
    release = new_release(conn, org_of(conn, revision), "hold")
    _ = conn.execute(
        "UPDATE knowledge_revisions SET status = 'held', hold_reason = 'quote_lost' WHERE revision_id = %s",
        (revision,),
    )
    publish(conn, org_of(conn, revision), release)


def delete(conn: Connection, revision: int) -> None:
    """Deleted as the deletion cascade leaves it: no body, no vector, no terms."""
    release = new_release(conn, org_of(conn, revision), "delete")
    _ = conn.execute(
        "UPDATE knowledge_revisions SET status = 'deleted', claim_text = NULL, quote_text = NULL, emb = NULL,"
        " emb_model = NULL, doc_len = 0, to_release_id = %s WHERE revision_id = %s",
        (release, revision),
    )
    _ = conn.execute("DELETE FROM revision_terms WHERE revision_id = %s", (revision,))
    publish(conn, org_of(conn, revision), release)
