"""What the tests of a stored record share: the scopes they write to, a text and its sentences, a leased record of
that text, and the rows a test reads or changes behind the store."""

from dure_mem.domain.models import CallerPrincipal, ScopeRef
from dure_mem.domain.text_norm import content_hmac
from dure_mem.infra.postgres.uow import PgStore
from dure_mem.ports.store import Lease, NewRecord
from tests.record_world import KEY
from tests.store_db import Seeded, caller

TEAM_A = ScopeRef("acme-org", "team", "team-a")  # where bob's records go
TEAM_B = ScopeRef("acme-org", "team", "team-b")
BOB = ScopeRef("acme-org", "personal", "bob")
ORG = ScopeRef("acme-org", "org", "*")
GLOBEX_TEAM_A = ScopeRef("globex-org", "team", "team-a")

FREEZE = "Deploys freeze on Fridays."
LUNCH = "Lunch is at noon."
HOTFIX = "Hotfixes are the exception."
TEXT = f"{FREEZE} {LUNCH} {HOTFIX}"
FREEZE_CLAIM = "Deploys freeze on Fridays"
LUNCH_CLAIM = "Lunch is at noon"


async def leased(store: PgStore, by: CallerPrincipal | None = None, scope: ScopeRef = TEAM_A) -> Lease:
    """A collected record of TEXT in scope, leased to the request that stored it."""
    author = by or caller()
    record = NewRecord(scope, author.principal_id, content_hmac(KEY.secret, TEXT), KEY.key_id, TEXT, None)
    async with store.write_tx(author) as uow:
        return await uow.records.add(record)


def raw_records(seeded: Seeded, columns: str) -> list[tuple[object, ...]]:
    return seeded.db.query(f"SELECT {columns} FROM raw_records ORDER BY record_id")  # noqa: S608 - column names written in the calling test


def sources(seeded: Seeded, revision_id: int) -> object:
    [(found,)] = seeded.db.query(
        "SELECT source_record_ids FROM knowledge_revisions WHERE revision_id = %s", revision_id
    )
    return found


def hold(seeded: Seeded, revision_id: int, reason: str = "quote_lost") -> None:
    """Put a revision on hold the way the store keeps one: without its text when what it rested on was deleted."""
    seeded.db.execute(
        "UPDATE knowledge_revisions SET status = 'held', hold_reason = %s,"
        " claim_text = CASE WHEN %s = 'source_deleted' THEN NULL ELSE claim_text END,"
        " quote_text = CASE WHEN %s = 'source_deleted' THEN NULL ELSE quote_text END"
        " WHERE revision_id = %s",
        reason,
        reason,
        reason,
        revision_id,
    )


def retract(seeded: Seeded, revision_id: int) -> None:
    seeded.db.execute("UPDATE knowledge_revisions SET status = 'retracted' WHERE revision_id = %s", revision_id)
