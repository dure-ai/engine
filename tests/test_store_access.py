"""What the store admits, what its repositories return, and what it never puts in a session setting."""

from dataclasses import replace
from types import SimpleNamespace
from typing import cast

import anyio
import psycopg
import pytest

from dure_mem.config import PoolSettings
from dure_mem.domain.models import CallerPrincipal, InternalCapability, ScopeRef
from dure_mem.domain.tokens import Role
from dure_mem.errors import StoreAccessError, StoreError
from dure_mem.infra.postgres.uow import LocalSetting, PgStore
from dure_mem.ports.store import Lease, NewRecord, StorePort
from tests.store_db import (
    ONE_CONNECTION,
    Seeded,
    add_release,
    add_revision,
    app_backends_waiting_on_a_lock,
    caller,
    current_release,
    open_store,
    wait_for,
    with_role,
)

pytestmark = pytest.mark.anyio


async def test_pg_store_is_a_store_port(store: PgStore) -> None:
    port: StorePort = store

    assert port is store


async def test_write_tx_rejects_a_missing_caller(seeded: Seeded) -> None:
    async with open_store(seeded.db.app_url) as (store, _):
        with pytest.raises(StoreAccessError):
            async with store.write_tx(cast(CallerPrincipal, cast(object, None))):
                pass


async def test_read_tx_rejects_an_object_that_only_looks_like_a_caller(seeded: Seeded) -> None:
    lookalike = SimpleNamespace(**vars(caller()))

    async with open_store(seeded.db.app_url) as (store, _):
        with pytest.raises(StoreAccessError):
            async with store.read_tx(cast(CallerPrincipal, cast(object, lookalike))):
                pass


async def test_a_refused_caller_takes_no_connection(seeded: Seeded) -> None:
    async with open_store(seeded.db.app_url) as (store, pool):
        with pytest.raises(StoreAccessError):
            async with store.read_tx(cast(CallerPrincipal, cast(object, None))):
                pass

        assert pool.get_stats().get("requests_num", 0) == 0


@pytest.mark.parametrize("role", ["member", "reviewer"])
@pytest.mark.parametrize("kind", ["read", "write"])
async def test_admin_review_is_refused_for_a_non_admin(store: PgStore, role: Role, kind: str) -> None:
    who = with_role(caller(), role)
    tx = store.read_tx if kind == "read" else store.write_tx

    refused = r"^invalid admission: admin review needs the admin role$"
    with pytest.raises(StoreAccessError, match=refused):
        async with tx(who, admin_review=True):
            pass


@pytest.mark.parametrize(
    "admin_review", ["false", "no", 1, 0, None], ids=["false-text", "no-text", "one", "zero", "none"]
)
@pytest.mark.parametrize("kind", ["read", "write"])
async def test_admin_review_that_is_not_a_bool_is_refused_before_a_connection_is_taken(
    seeded: Seeded, kind: str, admin_review: object
) -> None:
    # An admin, so a value read by truthiness would open the whole org.
    admin = with_role(caller(), "admin")
    async with open_store(seeded.db.app_url) as (store, pool):
        tx = store.read_tx if kind == "read" else store.write_tx
        with pytest.raises(StoreAccessError, match=r"^invalid admission: admin_review must be a bool, got "):
            async with tx(admin, admin_review=cast(bool, admin_review)):
                pass

        assert pool.get_stats().get("requests_num", 0) == 0


async def test_write_tx_refuses_a_capability_for_another_org(store: PgStore) -> None:
    capability = InternalCapability("auto_confirm", "globex-org", "test")

    refused = r"^invalid admission: the internal capability is for another org$"
    with pytest.raises(StoreAccessError, match=refused):
        async with store.write_tx(caller(), internal_capability=capability):
            pass


async def test_write_tx_accepts_a_capability_for_the_caller_org(store: PgStore) -> None:
    capability = InternalCapability("auto_confirm", "acme-org", "test")

    async with store.write_tx(caller(), internal_capability=capability) as uow:
        admission = uow.admission

    assert (admission.caller, admission.internal_capability) == (caller(), capability)


@pytest.mark.parametrize(
    "capability",
    [SimpleNamespace(kind="auto_confirm", org_id="acme-org", reason="test"), "auto_confirm"],
    ids=["look-alike", "string"],
)
async def test_write_tx_refuses_an_internal_capability_that_is_not_one(seeded: Seeded, capability: object) -> None:
    async with open_store(seeded.db.app_url) as (store, pool):
        refused = "^invalid admission: the internal capability must be an InternalCapability$"
        with pytest.raises(StoreAccessError, match=refused):
            async with store.write_tx(caller(), internal_capability=cast(InternalCapability, capability)):
                pass

        assert pool.get_stats().get("requests_num", 0) == 0


async def test_commit_release_lock_returns_the_release_it_locked(seeded: Seeded, store: PgStore) -> None:
    with psycopg.connect(seeded.db.migrator_url) as conn:
        expected = current_release(conn, "acme-org")

    async with store.write_tx(caller()) as uow:
        locked = await uow.commit_release_lock()

    assert locked == expected


async def test_commit_release_lock_reads_the_pointer_after_the_lock_is_granted(seeded: Seeded) -> None:
    # Another session moves the pointer while holding its lock. The write waits, and the release it gets is
    # the one committed by that session, not the one in effect when it started waiting.
    settings = PoolSettings(min_size=1, max_size=1, checkout_timeout_s=2.0, lock_timeout_s=5.0)
    locked: list[int] = []
    async with open_store(seeded.db.app_url, settings) as (store, _):
        with psycopg.connect(seeded.db.migrator_url) as mover:
            moved_to = add_release(mover, "acme-org")
            _ = mover.execute("SELECT 1 FROM release_pointers WHERE org_id = 'acme-org' FOR UPDATE")
            _ = mover.execute("UPDATE release_pointers SET current_release_id = %s WHERE org_id = 'acme-org'", (moved_to,))

            async def write() -> None:
                async with store.write_tx(caller()) as uow:
                    locked.append(await uow.commit_release_lock())

            with anyio.fail_after(5):
                async with anyio.create_task_group() as tasks:
                    tasks.start_soon(write)
                    await wait_for(lambda: app_backends_waiting_on_a_lock(seeded.db) == 1)
                    mover.commit()

    assert locked == [moved_to]


async def test_read_tx_refuses_a_row_lock(store: PgStore) -> None:
    with pytest.raises(StoreError) as caught:
        async with store.read_tx(caller()) as uow:
            await uow.commit_release_lock()

    assert caught.value.sqlstate == "25006"


async def test_write_tx_locks_only_the_caller_org_pointer(seeded: Seeded, store: PgStore) -> None:
    async with store.write_tx(caller("globex-org", "bob")) as uow:
        with psycopg.connect(seeded.db.migrator_url) as other:
            await uow.commit_release_lock()

            row = other.execute("SELECT 1 FROM release_pointers WHERE org_id = 'acme-org' FOR UPDATE NOWAIT").fetchone()

    assert row == (1,)


async def test_write_tx_locks_the_pointer_of_the_second_org(seeded: Seeded, store: PgStore) -> None:
    async with store.write_tx(caller("globex-org", "bob")) as uow:
        with psycopg.connect(seeded.db.migrator_url) as other:
            await uow.commit_release_lock()

            with pytest.raises(psycopg.errors.LockNotAvailable):
                _ = other.execute("SELECT 1 FROM release_pointers WHERE org_id = 'globex-org' FOR UPDATE NOWAIT")


async def test_a_unit_of_work_offers_no_way_to_end_its_transaction(store: PgStore) -> None:
    async with store.read_tx(caller()) as uow:
        public = sorted(name for name in dir(uow) if not name.startswith("_"))

    assert public == [
        "admission",
        "audit",
        "commit_release_lock",
        "embed_cache",
        "knowledge",
        "records",
        "releases",
        "revision_index",
        "revision_search",
        "revision_sources",
        "set_local",
        "suppressions",
        "waiting_records",
    ]


async def test_write_tx_holds_the_pointer_lock_until_it_ends(seeded: Seeded, store: PgStore) -> None:
    async with store.write_tx(caller()) as uow:
        with psycopg.connect(seeded.db.migrator_url) as other:
            await uow.commit_release_lock()

            with pytest.raises(psycopg.errors.LockNotAvailable):
                _ = other.execute("SELECT 1 FROM release_pointers WHERE org_id = 'acme-org' FOR UPDATE NOWAIT")


async def test_write_tx_releases_the_pointer_lock_at_exit(seeded: Seeded, store: PgStore) -> None:
    async with store.write_tx(caller()) as uow:
        await uow.commit_release_lock()

    with psycopg.connect(seeded.db.migrator_url) as other:
        row = other.execute("SELECT 1 FROM release_pointers WHERE org_id = 'acme-org' FOR UPDATE NOWAIT").fetchone()

    assert row == (1,)


def _release_window(seeded: Seeded) -> dict[str, int]:
    """In bob's team scope: a revision added at r1, one closed at r1, and one retracted at r0, beside the
    seed's revision that is live at both releases."""
    scope = ScopeRef("acme-org", "team", "team-a")
    with psycopg.connect(seeded.db.migrator_url) as conn:
        r0 = current_release(conn, "acme-org")
        r1 = add_release(conn, "acme-org")
        return {
            "r0": r0,
            "r1": r1,
            "live": seeded.revisions[scope],
            "added_at_r1": add_revision(conn, scope, from_release=r1),
            "closed_at_r1": add_revision(conn, scope, from_release=r0, to_release=r1),
            "retracted": add_revision(conn, scope, from_release=r0, status="retracted"),
        }


@pytest.mark.parametrize(
    ("pin", "expected"),
    [("r0", {"live", "closed_at_r1"}), ("r1", {"live", "added_at_r1"})],
    ids=["pinned-at-r0", "pinned-at-r1"],
)
async def test_list_visible_returns_only_revisions_live_at_the_pinned_release(
    seeded: Seeded, store: PgStore, pin: str, expected: set[str]
) -> None:
    ids = _release_window(seeded)
    names = {rev: name for name, rev in ids.items() if name not in ("r0", "r1")}

    async with store.read_tx(caller()) as uow:
        rows = await uow.knowledge.list_visible(ids[pin], limit=100)

    team_rows = {names[row.revision_id] for row in rows if row.revision_id in names}
    assert team_rows == expected


async def test_list_visible_rejects_a_limit_below_one(store: PgStore) -> None:
    with pytest.raises(ValueError, match="limit"):
        async with store.read_tx(caller()) as uow:
            _ = await uow.knowledge.list_visible(await uow.releases.current_id(), limit=0)


@pytest.mark.parametrize("target", ["hidden", "missing"])
async def test_get_returns_none_for_a_hidden_or_missing_revision(seeded: Seeded, store: PgStore, target: str) -> None:
    hidden = seeded.revisions[ScopeRef("acme-org", "personal", "alice")]
    revision_id = hidden if target == "hidden" else hidden + 10_000

    async with store.read_tx(caller()) as uow:
        found = await uow.knowledge.get(revision_id, await uow.releases.current_id())

    assert found is None


# The names an implementation would use to pass the caller to SQL through settings. Custom settings never
# appear in pg_settings, so each is read with current_setting(name, true): NULL when it was never set, "" once
# a SET LOCAL of it has ended.
IDENTITY_SETTINGS = ("dure.org_id", "dure.principal_id", "dure.team_id", "dure.role", "dure.admin_review")


async def test_no_session_setting_holds_the_caller_identity_after_a_transaction(seeded: Seeded) -> None:
    async with open_store(seeded.db.app_url, ONE_CONNECTION) as (store, pool):
        async with store.write_tx(caller()) as uow:
            await uow.commit_release_lock()

        async with pool.connection() as conn:
            cur = await conn.execute(
                "SELECT name, current_setting(name, true) FROM unnest(%s::text[]) AS name", (list(IDENTITY_SETTINGS),)
            )
            rows = await cur.fetchall()

    assert [(name, value) for name, value in rows if value not in (None, "")] == []


async def test_set_local_rejects_a_name_outside_the_allow_list(store: PgStore) -> None:
    with pytest.raises(ValueError, match=r"dure\.org_id"):
        async with store.read_tx(caller()) as uow:
            _ = await uow.set_local(cast(LocalSetting, cast(object, "dure.org_id")), "acme-org")


# Admin review widens what a transaction reads and indexes, never the records it stores or the suppressions it checks
# them against.
ANOTHER_TEAM = ScopeRef("acme-org", "team", "team-b")


async def test_admin_review_does_not_open_another_teams_records(store: PgStore) -> None:
    admin = with_role(caller(), "admin")

    with pytest.raises(StoreAccessError, match="not one of the caller's own scopes"):
        async with store.write_tx(admin, admin_review=True) as uow:
            await uow.records.lock_content(ANOTHER_TEAM, b"\x00" * 32)


async def test_admin_review_does_not_open_another_teams_suppressions(store: PgStore) -> None:
    admin = with_role(caller(), "admin")

    with pytest.raises(StoreAccessError, match="not one of the caller's own scopes"):
        async with store.read_tx(admin, admin_review=True) as uow:
            _ = await uow.suppressions.suppressed_quotes(ANOTHER_TEAM, [b"\x00" * 32])


async def _expired_record_of_dave(seeded: Seeded, store: PgStore) -> Lease:
    """A collected record in dave's personal scope (team-b) whose lease has run out."""
    dave = caller(principal="dave")
    scope = ScopeRef("acme-org", "personal", "dave")
    async with store.write_tx(dave) as uow:
        lease = await uow.records.add(NewRecord(scope, "dave", b"\x01" * 32, "test-key-1", "Deploys stop.", None))
    with psycopg.connect(seeded.db.migrator_url) as conn:
        row = conn.execute(
            "UPDATE raw_records SET next_retry_at = now() - interval '1 second' RETURNING next_retry_at"
        ).fetchone()
    assert row is not None
    return replace(lease, until=row[0])


async def test_admin_review_does_not_let_an_admin_take_over_another_principals_record(
    seeded: Seeded, store: PgStore
) -> None:
    lease = await _expired_record_of_dave(seeded, store)

    with pytest.raises(StoreError, match="no collected record"):
        async with store.write_tx(with_role(caller(), "admin"), admin_review=True) as uow:
            _ = await uow.records.take_over(lease.record_id)


async def test_admin_review_does_not_let_an_admin_mark_another_principals_record(seeded: Seeded, store: PgStore) -> None:
    lease = await _expired_record_of_dave(seeded, store)

    async with store.write_tx(with_role(caller(), "admin"), admin_review=True) as uow:
        held = await uow.records.mark_judged(lease)

    with psycopg.connect(seeded.db.migrator_url) as conn:
        status = conn.execute("SELECT ingest_status FROM raw_records").fetchall()
    assert (held, status) == (False, [("collected",)])
