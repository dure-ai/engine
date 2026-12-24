"""What the change set tests share: a leased record, the release a proposal is based on, and change sets in states
only the migration role can write."""

from collections.abc import Sequence

import psycopg

from dure_mem.domain.models import CallerPrincipal, HmacKey, ScopeRef
from dure_mem.domain.text_norm import content_hmac
from dure_mem.infra.postgres.uow import PgStore
from dure_mem.ports.store import Lease, NewRecord
from tests.store_db import Seeded, caller, current_release, migrator_rows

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
    [(change_set_id,)] = migrator_rows(
        seeded.db,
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


def change_sets(seeded: Seeded, columns: str) -> list[tuple[object, ...]]:
    return migrator_rows(seeded.db, f"SELECT {columns} FROM change_sets ORDER BY change_set_id")  # noqa: S608 - column names written in the calling test
