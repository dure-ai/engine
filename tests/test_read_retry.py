"""A read whose connection is lost runs once more; a write never runs again. Checked on a real server, from the
store up to the error a tool caller sees."""

from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import override

import anyio
import psycopg
import pytest
from httpx2 import AsyncClient
from mcp.server.mcpserver import Context
from psycopg import sql
from psycopg_pool import AsyncConnectionPool

from dure_mem.adapters.mcp.call_writes import note_write_committed
from dure_mem.adapters.mcp.entry import READ, TOOL_RULES, DureMCPServer
from dure_mem.adapters.mcp.server import MCP_PATH, create_app
from dure_mem.config import PoolSettings
from dure_mem.domain.models import ScopeRef
from dure_mem.errors import (
    ConnectionLostError,
    DriverDiag,
    DureError,
    LockTimeoutError,
    StoreError,
    StoreUnavailableError,
)
from dure_mem.infra.postgres.connection_type import AsyncConnection
from dure_mem.infra.postgres.read_retry import runs_again
from dure_mem.infra.postgres.uow import PgStore
from dure_mem.ports.store import UnitOfWork
from tests.auth_world import MemoryAudit, World
from tests.db import DbUnderTest
from tests.mcp_http_client import serving
from tests.store_db import (
    Seeded,
    caller,
    end_session_at_commit,
    open_store,
    pointer_locked,
    terminate_app_connections,
    terminate_backend,
)
from tests.untyped import JsonObject, json_list, json_object

pytestmark = pytest.mark.anyio

# What bob (acme-org, team-a) sees: the org bucket, his team's bucket and his own.
BOB_SEES = (ScopeRef("acme-org", "org", "*"), ScopeRef("acme-org", "team", "team-a"), ScopeRef("acme-org", "personal", "bob"))


@dataclass
class Runs:
    """The backend each run of a block ran on, in order."""

    backends: list[int] = field(default_factory=list[int])


def backend_in_transaction(db: DbUnderTest) -> int:
    """The pid of the one app connection with a transaction open, seen from another session."""
    with psycopg.connect(db.migrator_url, autocommit=True) as conn:
        rows = conn.execute(
            "SELECT pid FROM pg_stat_activity"
            " WHERE usename = 'dure_app' AND datname = %s AND state = 'idle in transaction'",
            (db.name,),
        ).fetchall()
    match rows:
        case [(int(pid),)]:
            return pid
        case _:
            raise AssertionError(f"expected one app transaction, found {rows}")


# Which runs of a read block lose their connection, counted from 1.
def first_run(run: int) -> bool:
    return run == 1


def every_run(_run: int) -> bool:
    return True


def no_run(_run: int) -> bool:
    return False


def read_visible(
    db: DbUnderTest, runs: Runs, *, lose_on: Callable[[int], bool]
) -> Callable[[UnitOfWork], Awaitable[list[int]]]:
    """A read block that records its backend and, on the runs lose_on picks, loses its connection between its two
    reads."""

    async def block(uow: UnitOfWork) -> list[int]:
        release = await uow.releases.current_id()
        runs.backends.append(backend_in_transaction(db))
        if lose_on(len(runs.backends)):
            terminate_app_connections(db.migrator_url, db.name)
        return [r.revision_id for r in await uow.knowledge.list_visible(release, limit=100)]

    return block


@pytest.fixture
def commit_ends_the_session(seeded: Seeded) -> Seeded:
    """Make COMMIT of any write transaction that locks a release pointer end its own session.

    The unit of work has no write repository, so the row the commit trips on is written by a row policy that the
    app role's SELECT ... FOR UPDATE meets. A deferred trigger on that row runs at COMMIT and ends the session."""
    with psycopg.connect(seeded.db.migrator_url) as conn:
        _ = conn.execute("CREATE TABLE commit_marker (n int)")
    end_session_at_commit(seeded.db.migrator_url, sql.Identifier("commit_marker"))
    with psycopg.connect(seeded.db.migrator_url) as conn:
        _ = conn.execute(
            "CREATE FUNCTION mark_commit() RETURNS boolean LANGUAGE plpgsql SECURITY DEFINER AS"
            " $$ BEGIN INSERT INTO commit_marker VALUES (1); RETURN true; END $$"
        )
        _ = conn.execute("ALTER TABLE release_pointers ENABLE ROW LEVEL SECURITY")
        _ = conn.execute("CREATE POLICY mark_on_read ON release_pointers USING (mark_commit())")
    return seeded


# The store.


async def test_a_read_that_loses_its_connection_runs_again_on_a_new_connection(seeded: Seeded, store: PgStore) -> None:
    runs = Runs()

    seen = await store.read(caller(), read_visible(seeded.db, runs, lose_on=first_run))

    assert seen == sorted(seeded.revisions[scope] for scope in BOB_SEES)
    assert len(runs.backends) == 2
    assert runs.backends[0] != runs.backends[1]


async def test_a_read_run_again_is_logged(seeded: Seeded, store: PgStore, caplog: pytest.LogCaptureFixture) -> None:
    _ = await store.read(caller(), read_visible(seeded.db, Runs(), lose_on=first_run))

    assert [r.getMessage() for r in caplog.records if r.name == "dure_mem.infra.postgres.uow"] == [
        "a read lost its connection (run 1); running it again on a new connection"
    ]


async def test_a_read_that_stalls_past_the_idle_timeout_runs_once_and_is_not_retryable(seeded: Seeded) -> None:
    # The server ends the session because the block sat idle in its transaction. A second run would stall the same
    # way, so it is not run again, and the caller is not told to resend.
    settings = PoolSettings(min_size=1, max_size=2, checkout_timeout_s=2.0, idle_in_transaction_timeout_s=0.2)
    ran: list[int] = []

    async def stall(uow: UnitOfWork) -> object:
        ran.append(1)
        release = await uow.releases.current_id()
        await anyio.sleep(0.5)
        return await uow.knowledge.list_visible(release, limit=10)

    async with open_store(seeded.db.app_url, settings) as (store, _):
        with pytest.raises(ConnectionLostError) as caught:
            _ = await store.read(caller(), stall)

    assert caught.value.sqlstate == "25P03"
    assert caught.value.retryable is False
    assert ran == [1]


async def test_a_read_that_keeps_its_connection_runs_once(seeded: Seeded, store: PgStore) -> None:
    runs = Runs()

    seen = await store.read(caller(), read_visible(seeded.db, runs, lose_on=no_run))

    assert seen == sorted(seeded.revisions[scope] for scope in BOB_SEES)
    assert len(runs.backends) == 1


async def test_a_second_loss_in_a_row_is_not_run_again(seeded: Seeded, store: PgStore) -> None:
    runs = Runs()

    with pytest.raises(StoreUnavailableError) as caught:
        _ = await store.read(caller(), read_visible(seeded.db, runs, lose_on=every_run))

    assert caught.value.retryable is True
    assert len(runs.backends) == 2


class DeadOnCheckout(AsyncConnectionPool[AsyncConnection]):
    """Ends the server session of every connection it hands out, so each transaction start loses its connection."""

    def __init__(self, db: DbUnderTest) -> None:
        super().__init__(db.app_url, min_size=1, max_size=1, timeout=5.0, open=False)
        self._migrator_url: str = db.migrator_url
        self.checkouts: int = 0

    @override
    async def getconn(self, timeout: float | None = None) -> AsyncConnection:
        conn = await super().getconn(timeout)
        self.checkouts += 1
        terminate_backend(self._migrator_url, conn.info.backend_pid)
        return conn


async def test_a_read_whose_every_start_loses_its_connection_checks_out_four_connections(seeded: Seeded) -> None:
    # The store tries the start twice, and read runs the whole read twice.
    runs = Runs()
    async with DeadOnCheckout(seeded.db) as pool:
        store = PgStore(pool, transaction_timeout_s=60.0, write_committed=note_write_committed)
        with pytest.raises(ConnectionLostError) as caught:
            _ = await store.read(caller(), read_visible(seeded.db, runs, lose_on=no_run))

    assert caught.value.retryable is True
    assert pool.checkouts == 4
    assert runs.backends == []


async def test_a_read_block_that_tries_to_write_is_not_run_again(store: PgStore) -> None:
    # The transaction is read-only, so the server refuses the row lock; nothing was lost.
    ran: list[int] = []

    async def block(uow: UnitOfWork) -> int:
        ran.append(1)
        return await uow.commit_release_lock()

    with pytest.raises(StoreError) as caught:
        _ = await store.read(caller(), block)

    assert caught.value.sqlstate == "25006"
    assert ran == [1]


async def test_a_failure_of_the_block_itself_is_not_run_again(store: PgStore) -> None:
    ran: list[int] = []

    async def block(uow: UnitOfWork) -> object:
        ran.append(1)
        return await uow.knowledge.list_visible(await uow.releases.current_id(), limit=0)

    with pytest.raises(ValueError, match="limit"):
        _ = await store.read(caller(), block)

    assert ran == [1]


async def test_a_write_that_loses_its_connection_inside_its_block_is_not_run_again(seeded: Seeded, store: PgStore) -> None:
    with pytest.raises(StoreUnavailableError) as caught:
        async with store.write_tx(caller()) as uow:
            await uow.commit_release_lock()
            terminate_app_connections(seeded.db.migrator_url, seeded.db.name)
            _ = await uow.releases.current_id()

    assert caught.value.retryable is False
    assert runs_again(caught.value, 1) is False


async def test_a_write_that_loses_its_connection_during_commit_is_not_run_again(
    commit_ends_the_session: Seeded, store: PgStore
) -> None:
    with pytest.raises(ConnectionLostError) as caught:
        async with store.write_tx(caller()) as uow:
            await uow.commit_release_lock()

    assert caught.value.retryable is False
    assert runs_again(caught.value, 1) is False


# The rule, for each kind of failure a read can end with. A read-only block that lost its connection runs again
# once; nothing else does.

RULE_CASES: list[tuple[str, StoreError, int, bool]] = [
    ("lost-in-a-read-first-run", ConnectionLostError("lost", retryable=True), 1, True),
    ("lost-in-a-read-second-run", ConnectionLostError("lost", retryable=True), 2, False),
    ("lost-in-a-write", ConnectionLostError("lost", retryable=False), 1, False),
    ("no-free-connection", StoreUnavailableError("no connection", retryable=True), 1, False),
    ("pool-closed", StoreUnavailableError("closed", retryable=False), 1, False),
    ("lock-timeout", LockTimeoutError("lock", driver=DriverDiag("LockNotAvailable", sqlstate="55P03")), 1, False),
    ("refused-statement", StoreError("refused", driver=DriverDiag("ReadOnlySqlTransaction", sqlstate="25006")), 1, False),
]


@pytest.mark.parametrize(
    ("failure", "runs", "expected"), [case[1:] for case in RULE_CASES], ids=[case[0] for case in RULE_CASES]
)
async def test_only_a_read_that_lost_its_connection_runs_again_and_only_once(
    failure: StoreError, runs: int, expected: bool
) -> None:
    assert runs_again(failure, runs) is expected


# What a tool caller sees.

TOOLS = ("read_revisions", "lock_release", "write_then_read", "write_then_lock", "write_then_refuse")


@dataclass
class Pause:
    """Lets a test hold a tool after its write committed, while another call runs."""

    committed: anyio.Event = field(default_factory=anyio.Event)
    resume: anyio.Event = field(default_factory=anyio.Event)


def build_mcp(store: PgStore, db: DbUnderTest, pause: Pause) -> DureMCPServer:
    mcp = DureMCPServer(MemoryAudit(), {**TOOL_RULES, **dict.fromkeys(TOOLS, READ)})

    async def read(losses: int) -> list[int]:
        return await store.read(caller(), read_visible(db, Runs(), lose_on=lambda run: run <= losses))

    async def commit_a_write() -> None:
        async with store.write_tx(caller()) as uow:
            _ = await uow.releases.current_id()

    # The store is seeded for other principals than the token's, so the tools use a seeded caller.
    @mcp.tool()
    async def read_revisions(losses: int, ctx: Context) -> dict[str, list[int]]:
        """Read, losing the connection on the first `losses` runs."""
        return {"revisions": await read(losses)}

    @mcp.tool()
    async def lock_release(ctx: Context) -> dict[str, int]:
        async with store.write_tx(caller()) as uow:
            return {"release": await uow.commit_release_lock()}

    @mcp.tool()
    async def write_then_read(losses: int, wait: bool, ctx: Context) -> dict[str, list[int]]:
        """Commit a write, optionally wait for the test, then read."""
        await commit_a_write()
        if wait:
            pause.committed.set()
            with anyio.fail_after(5):
                await pause.resume.wait()
        return {"revisions": await read(losses)}

    @mcp.tool()
    async def write_then_lock(ctx: Context) -> dict[str, int]:
        await commit_a_write()
        return await lock_release(ctx)

    @mcp.tool()
    async def write_then_refuse(ctx: Context) -> dict[str, int]:
        """Commit a write, then answer with a code of the tool's own choosing."""
        await commit_a_write()
        raise DureError("STALE_CHANGE_SET", "the proposal changed", new_change_set_id=7)

    return mcp


@pytest.fixture
def pause() -> Pause:
    return Pause()


@pytest.fixture
async def tool_client(seeded: Seeded, store: PgStore, world: World, pause: Pause) -> AsyncIterator[AsyncClient]:
    async with serving(create_app(world.verifier, build_mcp(store, seeded.db, pause))) as client:
        yield client


async def call_tool(client: AsyncClient, world: World, tool: str, arguments: dict[str, object]) -> JsonObject:
    response = await client.post(
        MCP_PATH,
        json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tool, "arguments": arguments}},
        headers={
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
            "Authorization": f"Bearer {world.issue()}",
        },
    )
    assert response.status_code == 200
    return json_object(response.json()["result"])


def envelope(result: JsonObject) -> JsonObject:
    assert result["isError"] is True
    return json_object(result["structuredContent"])


def server_error_text(result: JsonObject) -> object:
    """The text of a generic server error, after checking that the result carries no envelope."""
    assert result["isError"] is True
    assert result.get("structuredContent") is None
    return json_object(json_list(result["content"])[0])["text"]


STORE_UNAVAILABLE = {
    "error_code": "STORE_UNAVAILABLE",
    "message": "the database is unavailable; the same call may be sent again",
    "retryable": True,
    "details": {"new_change_set_id": None, "retry_after_s": None, "field": None},
}


async def test_a_tool_whose_read_loses_its_connection_once_gets_its_result(
    tool_client: AsyncClient, world: World, seeded: Seeded
) -> None:
    result = await call_tool(tool_client, world, "read_revisions", {"losses": 1})

    assert result["isError"] is False
    assert result["structuredContent"] == {"revisions": sorted(seeded.revisions[scope] for scope in BOB_SEES)}


async def test_a_tool_whose_read_loses_its_connection_twice_gets_a_retryable_envelope(
    tool_client: AsyncClient, world: World
) -> None:
    result = await call_tool(tool_client, world, "read_revisions", {"losses": 2})

    assert envelope(result) == STORE_UNAVAILABLE


async def test_a_tool_that_wrote_and_then_lost_its_read_twice_is_not_told_to_retry(
    tool_client: AsyncClient, world: World, caplog: pytest.LogCaptureFixture
) -> None:
    # Sending the call again would commit its write a second time.
    result = await call_tool(tool_client, world, "write_then_read", {"losses": 2, "wait": False})

    assert server_error_text(result) == "Error executing tool write_then_read"
    assert logged_tool_failures(caplog) == [ConnectionLostError]


async def test_a_tool_whose_lock_wait_times_out_gets_a_retryable_envelope(
    tool_client: AsyncClient, world: World, seeded: Seeded
) -> None:
    with pointer_locked(seeded.db.migrator_url, "acme-org"):
        result = await call_tool(tool_client, world, "lock_release", {})

    assert envelope(result) == {
        "error_code": "LOCK_TIMEOUT",
        "message": "a lock wait timed out; the same call may be sent again",
        "retryable": True,
        "details": {"new_change_set_id": None, "retry_after_s": None, "field": None},
    }


async def test_a_tool_that_wrote_and_then_timed_out_on_a_lock_is_not_told_to_retry(
    tool_client: AsyncClient, world: World, seeded: Seeded, caplog: pytest.LogCaptureFixture
) -> None:
    with pointer_locked(seeded.db.migrator_url, "acme-org"):
        result = await call_tool(tool_client, world, "write_then_lock", {})

    assert server_error_text(result) == "Error executing tool write_then_lock"
    assert logged_tool_failures(caplog) == [LockTimeoutError]


async def test_a_dure_error_a_tool_raises_keeps_its_code_after_a_committed_write(tool_client: AsyncClient, world: World) -> None:
    result = await call_tool(tool_client, world, "write_then_refuse", {})

    assert envelope(result) == {
        "error_code": "STALE_CHANGE_SET",
        "message": "the proposal changed",
        "retryable": True,
        "details": {"new_change_set_id": 7, "retry_after_s": None, "field": None},
    }


def entry_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == "dure_mem.adapters.mcp.entry"]


async def test_a_store_failure_answered_with_store_unavailable_is_logged(
    tool_client: AsyncClient, world: World, caplog: pytest.LogCaptureFixture
) -> None:
    _ = await call_tool(tool_client, world, "read_revisions", {"losses": 2})

    assert entry_warnings(caplog) == [
        "tool read_revisions failed with ConnectionLostError (sqlstate 57P01); the caller gets STORE_UNAVAILABLE"
    ]


async def test_a_store_failure_answered_with_lock_timeout_is_logged(
    tool_client: AsyncClient, world: World, seeded: Seeded, caplog: pytest.LogCaptureFixture
) -> None:
    with pointer_locked(seeded.db.migrator_url, "acme-org"):
        _ = await call_tool(tool_client, world, "lock_release", {})

    assert entry_warnings(caplog) == [
        "tool lock_release failed with LockTimeoutError (sqlstate 55P03); the caller gets LOCK_TIMEOUT"
    ]


async def test_a_write_in_one_call_does_not_change_the_answer_of_a_concurrent_call(
    tool_client: AsyncClient, world: World, pause: Pause
) -> None:
    # Both calls share one event loop, as they do in a server.
    written: list[JsonObject] = []
    reader: JsonObject = {}

    async def write() -> None:
        written.append(await call_tool(tool_client, world, "write_then_read", {"losses": 2, "wait": True}))

    with anyio.fail_after(10):
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(write)
            await pause.committed.wait()
            reader = await call_tool(tool_client, world, "read_revisions", {"losses": 2})
            pause.resume.set()

    assert envelope(reader) == STORE_UNAVAILABLE
    assert server_error_text(written[0]) == "Error executing tool write_then_read"


async def test_a_tool_whose_write_loses_its_connection_during_commit_is_not_told_to_retry(
    commit_ends_the_session: Seeded, tool_client: AsyncClient, world: World, caplog: pytest.LogCaptureFixture
) -> None:
    # The write may have committed, so the caller gets only that the tool failed: no envelope, nothing retryable.
    result = await call_tool(tool_client, world, "lock_release", {})

    assert server_error_text(result) == "Error executing tool lock_release"
    assert logged_tool_failures(caplog) == [ConnectionLostError]


def logged_tool_failures(caplog: pytest.LogCaptureFixture) -> list[type[BaseException]]:
    """The class of what each crashed tool raised, from the server log."""
    return [
        type(record.exc_info[1].__cause__)
        for record in caplog.records
        if record.exc_info is not None and record.exc_info[1] is not None and record.exc_info[1].__cause__ is not None
    ]
