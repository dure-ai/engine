"""What the change set tests share: a leased record, the release a proposal is based on, and change sets in states
only the migration role can write."""

import json
from collections.abc import Sequence

import psycopg

from dure_mem.domain.models import CallerPrincipal, HmacKey, ScopeRef
from dure_mem.domain.text_norm import content_hmac
from dure_mem.infra.postgres.uow import PgStore
from dure_mem.ports.store import Lease, NewRecord
from tests.store_db import Seeded, buckets, caller, current_release

KEY = HmacKey("test-key-1", b"k" * 32)
TEXT = "Deploys freeze on Fridays. Lunch is at noon. Hotfixes are the exception."

TEAM_A = ScopeRef("acme-org", "team", "team-a")  # where bob's records go
TEAM_B = ScopeRef("acme-org", "team", "team-b")

DIFF_HMAC = bytes(range(32, 64))


async def leased(store: PgStore, by: CallerPrincipal | None = None, scope: ScopeRef = TEAM_A) -> Lease:
    """A collected record of TEXT in scope, leased to the request that stored it."""
    author = by or caller()
    record = NewRecord(scope, author.principal_id, content_hmac(KEY.secret, TEXT), KEY.key_id, TEXT, None)
    async with store.write_tx(author) as uow:
        return await uow.records.add(record)


def base(seeded: Seeded) -> int:
    """The release acme-org's pointer names."""
    with psycopg.connect(seeded.db.migrator_url) as conn:
        return current_release(conn, "acme-org")


def seed_change_set(  # noqa: PLR0913 - one argument for each thing a test varies
    seeded: Seeded,
    record_id: int,
    *,
    status: str = "rejected",
    judge_version: str = "fake@x1+j1",
    items: str = "[]",
    reasons: Sequence[str] = ("auto_mode_off",),
) -> int:
    """A change set of a team-a record written by the migration role, in a state the store's own writes do not
    reach. items is the JSON its items column holds; reasons are the ones it waits for, the one it is listed under
    first."""
    [(change_set_id,)] = seeded.db.query(
        "INSERT INTO change_sets (record_id, org_id, scope_type, owner_id, base_release_id, items, primary_verdict,"
        " verbalized_confidence, effective_confidence, confidence_formula_version, judge_version, diff_hmac,"
        " pending_reason, reasons, status)"
        " VALUES (%s, 'acme-org', 'team', 'team-a', %s, %s::jsonb, 'new', 0.5, 0.5, 'conf-v0', %s, %s,"
        " %s, %s::text[], %s) RETURNING change_set_id",
        record_id,
        base(seeded),
        items,
        judge_version,
        DIFF_HMAC,
        reasons[0],
        list(reasons),
        status,
    )
    assert isinstance(change_set_id, int)
    return change_set_id


def waiting(  # noqa: PLR0913 - one argument for each column a test may need to set
    seeded: Seeded,
    scope: ScopeRef,
    verdict: str = "new",
    *,
    reason: str = "auto_mode_off",
    judge_version: str = "fake@x1+j1",
    age: str = "0 days",
    target: int | None = None,
    status: str = "pending",
    more_reasons: Sequence[str] = (),
) -> int:
    """A change set of a record of its own in scope, written by the migration role and made age ago, with one item
    that carries the verdict and names target. It waits for reason, which it is listed under, and for more_reasons.
    Returns its id."""
    [(release,)] = seeded.db.query("SELECT current_release_id FROM release_pointers WHERE org_id = %s", scope.org_id
    )
    [(record_id,)] = seeded.db.query("INSERT INTO raw_records (org_id, scope_type, owner_id, source_kind, content_hmac, hmac_key_id, ingest_status)"
        " VALUES (%s, %s, %s, 'mcp_record', %s, 'test-key-1', 'judged') RETURNING record_id",
        scope.org_id,
        scope.scope_type,
        scope.owner_id,
        b"queue",
    )
    item: dict[str, object] = {
        "claim_id": 1,
        "claim_text": f"claim of {scope.owner_id}",
        "quote_text": f"quote of {scope.owner_id}",
        "conditions": [],
        "verdict": verdict,
        "confidence": 0.5,
        "inconsistency": None,
        "target_revision_id": target,
        "conditions_quoted": True,
        "value_changed": False,
    }
    [(change_set_id,)] = seeded.db.query("INSERT INTO change_sets (record_id, org_id, scope_type, owner_id, base_release_id, items, primary_verdict,"
        " verbalized_confidence, effective_confidence, confidence_formula_version, judge_version, diff_hmac,"
        " pending_reason, reasons, status, created_at)"
        " VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s, 0.5, 0.5, 'conf-v0', %s, %s, %s, %s::text[], %s,"
        " now() - %s::interval) RETURNING change_set_id",
        record_id,
        scope.org_id,
        scope.scope_type,
        scope.owner_id,
        release,
        json.dumps([item]),
        verdict,
        judge_version,
        DIFF_HMAC,
        reason,
        [reason, *more_reasons],
        status,
        age,
    )
    assert isinstance(change_set_id, int)
    return change_set_id


def hold(seeded: Seeded, revision_id: int, reason: str = "quote_lost") -> None:
    """Put a revision on hold the way the store keeps one: without its text when what it rested on was deleted."""
    seeded.db.execute("UPDATE knowledge_revisions SET status = 'held', hold_reason = %s,"
        " claim_text = CASE WHEN %s = 'source_deleted' THEN NULL ELSE claim_text END,"
        " quote_text = CASE WHEN %s = 'source_deleted' THEN NULL ELSE quote_text END"
        " WHERE revision_id = %s",
        reason,
        reason,
        reason,
        revision_id,
    )


def everywhere(seeded: Seeded) -> dict[ScopeRef, tuple[int, int]]:
    """One waiting change set and one held revision in each of the 14 buckets: (change set, revision) by bucket."""
    placed: dict[ScopeRef, tuple[int, int]] = {}
    for bucket in buckets():
        hold(seeded, seeded.revisions[bucket])
        placed[bucket] = (waiting(seeded, bucket), seeded.revisions[bucket])
    return placed


def requote(seeded: Seeded, revision_id: int, quote: str) -> None:
    """Give a seeded revision, whose claim and quote are one text, a quote of its own."""
    seeded.db.execute("UPDATE knowledge_revisions SET quote_text = %s WHERE revision_id = %s",
        quote,
        revision_id,
    )


def change_sets(seeded: Seeded, columns: str) -> list[tuple[object, ...]]:
    return seeded.db.query(f"SELECT {columns} FROM change_sets ORDER BY change_set_id")  # noqa: S608 - column names written in the calling test
