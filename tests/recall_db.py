"""Helpers for the recall tests: revisions confirmed by a release of their own with their decision record, and
indexed as confirm indexes them.

The releases, decision records and revisions are written with the migration role. A revision's vector and terms go
through the store's write_at_confirm, from a cache row of hash_vector of its passage, so the keyword and the vector
search both find a passage that shares words with the query, and the terms are the ones confirm stores.
"""

import json
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass

import psycopg
from psycopg.types.json import Jsonb

from dure_mem.domain.models import CallerPrincipal, Condition, HmacKey, ScopeRef
from dure_mem.domain.terms import passage_text
from dure_mem.domain.text_norm import embed_text_hmac
from dure_mem.infra.hash_embedder import HASH_MODEL, hash_vector
from dure_mem.infra.postgres.connection_type import Connection
from dure_mem.infra.postgres.uow import PgStore
from dure_mem.ports.store import DecisionMode, LineageInput
from tests.db import DbUnderTest
from tests.store_db import ORGS, add_release, buckets, first_int, open_store

KEY = HmacKey("recall-seed", b"r" * 32)
_SEEDED_FROM = (LineageInput("record", "seed"),)

BOB_PERSONAL = ScopeRef("acme-org", "personal", "bob")
CAROL_PERSONAL = ScopeRef("acme-org", "personal", "carol")
TEAM_A = ScopeRef("acme-org", "team", "team-a")
TEAM_B = ScopeRef("acme-org", "team", "team-b")
ACME = ScopeRef("acme-org", "org", "*")
GLOBEX_ORG = ScopeRef("globex-org", "org", "*")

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
_GATES: dict[str, object] = {
    "quote_match": True,
    "conditions_preserved": True,
    "scope_write_allowed": True,
    "values_unchanged": True,
}


def start_org(conn: Connection, org: str) -> int:
    """An org's init release and its pointer, for a database without the store seed."""
    init = add_release(conn, org, "init")
    _ = conn.execute("INSERT INTO release_pointers (org_id, current_release_id) VALUES (%s, %s)", (org, init))
    return init


def confirm(conn: Connection, scope: ScopeRef, *, mode: DecisionMode = "human") -> int:
    """A confirm release in scope's org with its decision record in scope, as one decision writes them. The pointer
    is not moved."""
    # One transaction, as the release and its record are checked together when it commits.
    with conn.transaction():
        release = add_release(conn, scope.org_id, "confirm")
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


def _insert_unindexed(  # noqa: PLR0913 - each is a different column of the revision
    conn: Connection,
    scope: ScopeRef,
    claim: str,
    *,
    release: int,
    conditions: Sequence[Condition],
    records: Sequence[int],
    external: Sequence[str],
) -> int:
    """An active revision added at release, without a vector, terms or length: what confirm inserts before it
    indexes."""
    return first_int(
        conn.execute(
            "INSERT INTO knowledge_revisions (knowledge_id, rev_no, org_id, scope_type, owner_id, claim_text,"
            " quote_text, quote_norm_hmac, conditions, source_record_ids, external_source_ids, from_release_id)"
            " VALUES (nextval('knowledge_id_seq'), 1, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)"
            " RETURNING revision_id",
            (
                scope.org_id,
                scope.scope_type,
                scope.owner_id,
                claim,
                claim,
                claim.encode(),
                json.dumps([c.to_json() for c in conditions]),
                list(records),
                list(external),
                release,
            ),
        ).fetchone()
    )


def _owner(scope: ScopeRef) -> CallerPrincipal:
    """A caller for whom scope is one of their own, so the index write passes the store's scope filter."""
    return CallerPrincipal(
        org_id=scope.org_id,
        principal_id=scope.owner_id if scope.scope_type == "personal" else "seeder",
        team_id=scope.owner_id if scope.scope_type == "team" else "seeder-team",
        role="member",
        token_kind="human",
        scopes=frozenset(),
    )


@dataclass(frozen=True)
class RecallSeed:
    """Writes recall passages as confirm does: the release and the revision with the migration role, then the
    passage's cache row and its index through the store's write_at_confirm, so the stored terms are passage_terms.

    conn is in autocommit, so each row is committed before the store's own connection looks for it. The other
    helpers of this module take conn for the rows only the migration role writes."""

    conn: Connection
    store: PgStore

    async def add_passage(  # noqa: PLR0913 - each is a different column of the revision
        self,
        scope: ScopeRef,
        claim: str,
        *,
        release: int,
        conditions: Sequence[Condition] = (),
        records: Sequence[int] = (),
        external: Sequence[str] = (),
        model: str = HASH_MODEL,
    ) -> int:
        """An active revision added at release and indexed. Its vector is hash_vector of the passage, stored under
        model whatever model names."""
        revision = _insert_unindexed(
            self.conn, scope, claim, release=release, conditions=conditions, records=records, external=external
        )
        passage = passage_text(claim, [(c.key, c.value) for c in conditions])
        async with self.store.write_tx(_owner(scope)) as uow:
            # A passage seeded twice in one scope finds its cache row there already, with the same vector.
            _ = await uow.embed_cache.put(
                scope, model, embed_text_hmac(KEY.secret, passage), hash_vector(passage), lineage=_SEEDED_FROM
            )
            _ = await uow.commit_release_lock()
            await uow.revision_index.write_at_confirm(revision, model=model, passage=passage, key=KEY)
        return revision

    async def confirmed(self, scope: ScopeRef, claim: str, *, mode: DecisionMode = "human") -> int:
        """add_passage in a confirm release of its own, published: the revision is live from now on."""
        release = confirm(self.conn, scope, mode=mode)
        revision = await self.add_passage(scope, claim, release=release)
        publish(self.conn, scope.org_id, release)
        return revision

    async def supersede(self, old: int, scope: ScopeRef, claim: str) -> tuple[int, int]:
        """A confirm release that adds claim and closes old, published. Returns the release and the new revision."""
        release = confirm(self.conn, scope)
        revision = await self.add_passage(scope, claim, release=release)
        _ = self.conn.execute(
            "UPDATE knowledge_revisions SET to_release_id = %s WHERE revision_id = %s", (release, old)
        )
        publish(self.conn, scope.org_id, release)
        return release, revision

    async def in_every_bucket(self, claim: str) -> dict[int, ScopeRef]:
        """One indexed passage of claim in each of the 14 buckets, each confirmed by a release of its own. Each
        org's pointer then moves to a release after all of them, so the revisions of both orgs are live at both
        pointers and only the scope filter keeps another org's out. Returns each revision's scope."""
        made = {await self.add_passage(scope, claim, release=confirm(self.conn, scope)): scope for scope in buckets()}
        for org in ORGS:
            publish(self.conn, org, add_release(self.conn, org, "hold"))
        return made


@asynccontextmanager
async def open_seed(db: DbUnderTest) -> AsyncGenerator[RecallSeed]:
    """A RecallSeed on db with a store of its own, so seeding takes no connection from the store a test measures."""
    with psycopg.connect(db.migrator_url, autocommit=True) as conn:
        async with open_store(db.app_url) as (store, _):
            yield RecallSeed(conn, store)


def org_of(conn: Connection, revision: int) -> str:
    row = conn.execute("SELECT org_id FROM knowledge_revisions WHERE revision_id = %s", (revision,)).fetchone()
    assert row is not None
    org = row[0]
    assert isinstance(org, str)
    return org


def retract(conn: Connection, revision: int) -> None:
    org = org_of(conn, revision)
    release = add_release(conn, org, "retract")
    _ = conn.execute(
        "UPDATE knowledge_revisions SET status = 'retracted', to_release_id = %s WHERE revision_id = %s",
        (release, revision),
    )
    publish(conn, org, release)


def hold(conn: Connection, revision: int) -> None:
    """Held because its quote is gone: the body stays, the revision leaves every read path."""
    org = org_of(conn, revision)
    release = add_release(conn, org, "hold")
    _ = conn.execute(
        "UPDATE knowledge_revisions SET status = 'held', hold_reason = 'quote_lost' WHERE revision_id = %s",
        (revision,),
    )
    publish(conn, org, release)


def delete(conn: Connection, revision: int) -> None:
    """Deleted as the deletion cascade leaves it: no body, no vector, no terms."""
    org = org_of(conn, revision)
    release = add_release(conn, org, "delete")
    _ = conn.execute(
        "UPDATE knowledge_revisions SET status = 'deleted', claim_text = NULL, quote_text = NULL, emb = NULL,"
        " emb_model = NULL, doc_len = 0, to_release_id = %s WHERE revision_id = %s",
        (release, revision),
    )
    _ = conn.execute("DELETE FROM revision_terms WHERE revision_id = %s", (revision,))
    publish(conn, org, release)
