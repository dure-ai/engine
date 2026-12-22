"""The Postgres token lookup and audit writer, with the app role: one statement finds a token and its principal,
nothing is cached, a lookup gives its connection back however it ends, and a refused tool call leaves one committed
audit row."""

from collections.abc import AsyncIterator
from dataclasses import replace
from datetime import UTC, datetime
from typing import LiteralString

import anyio
import psycopg
import pytest

from dure_mem.adapters.mcp.auth import TokenVerifier
from dure_mem.domain.models import CallerPrincipal
from dure_mem.domain.principals import PrincipalRecord
from dure_mem.domain.tokens import IssuedToken
from dure_mem.errors import StoreUnavailableError
from dure_mem.infra.postgres.entry_audit import PgEntryAudit
from dure_mem.infra.postgres.pool import AsyncPool, close_pool
from dure_mem.infra.postgres.token_store import pg_token_lookup
from dure_mem.ports.tokens import TokenLookup, TokenMatch, TokenRecord
from tests.db import DbUnderTest
from tests.store_db import (
    ONE_CONNECTION,
    TEST_SETTINGS,
    app_backends_waiting_on_a_lock,
    open_store,
    open_test_pool,
    table_locked,
    terminate_backend,
    wait_for,
)

CREATED = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
REVOKED = datetime(2026, 12, 2, 9, 0, tzinfo=UTC)


def migrator(db: DbUnderTest, statement: LiteralString, *params: object) -> list[tuple[object, ...]]:
    with psycopg.connect(db.migrator_url) as conn:
        cur = conn.execute(statement, params)
        return cur.fetchall() if cur.description is not None else []


def add_token(db: DbUnderTest, token_id: str, *, revoked_at: datetime | None = None) -> str:
    token = IssuedToken.new()
    _ = migrator(
        db,
        "INSERT INTO api_tokens (token_id, token_hash, org_id, principal_id, kind, scopes, revoked_at, created_by,"
        " created_at) VALUES (%s, %s, 'acme', 'bob', 'human', '{memory:read,memory:write:team}', %s, 'dure_migrator', %s)",
        token_id,
        token.digest,
        revoked_at,
        CREATED,
    )
    return token.plaintext


@pytest.fixture
def db(fresh_db: DbUnderTest) -> DbUnderTest:
    _ = migrator(fresh_db, "INSERT INTO principals (org_id, principal_id, team_id, role) VALUES ('acme', 'bob', 'core', 'member')")
    return fresh_db


@pytest.fixture
async def pool(db: DbUnderTest) -> AsyncIterator[AsyncPool]:
    app_pool = await open_test_pool(db.app_url, TEST_SETTINGS)
    try:
        yield app_pool
    finally:
        await close_pool(app_pool)


@pytest.fixture
def tokens(pool: AsyncPool) -> TokenLookup:
    return pg_token_lookup(pool)


async def find(tokens: TokenLookup, plaintext: str) -> TokenMatch | None:
    return await tokens(IssuedToken.digest_of(plaintext))


@pytest.mark.anyio
async def test_a_token_is_found_with_its_principal(db: DbUnderTest, tokens: TokenLookup) -> None:
    plaintext = add_token(db, "tok-1")
    assert await find(tokens, plaintext) == TokenMatch(
        TokenRecord(
            token_id="tok-1",
            org_id="acme",
            principal_id="bob",
            kind="human",
            scopes=frozenset({"memory:read", "memory:write:team"}),
            expires_at=None,
            revoked_at=None,
            last_used_at=None,
            created_by="dure_migrator",
            created_at=CREATED,
        ),
        PrincipalRecord("bob", "core", "member"),
    )


@pytest.mark.anyio
async def test_an_unknown_digest_finds_nothing(db: DbUnderTest, tokens: TokenLookup) -> None:
    _ = add_token(db, "tok-1")
    assert await find(tokens, "dure_never-issued") is None


@pytest.mark.anyio
async def test_a_revoked_token_is_found_with_its_revocation(db: DbUnderTest, tokens: TokenLookup) -> None:
    match = await find(tokens, add_token(db, "tok-1", revoked_at=REVOKED))
    assert match is not None
    assert match.token.revoked_at == REVOKED


@pytest.mark.anyio
async def test_a_role_change_applies_to_the_next_lookup(db: DbUnderTest, tokens: TokenLookup) -> None:
    plaintext = add_token(db, "tok-1")
    _ = await find(tokens, plaintext)
    _ = migrator(db, "UPDATE principals SET role = 'reviewer' WHERE org_id = 'acme' AND principal_id = 'bob'")
    match = await find(tokens, plaintext)
    assert match is not None
    assert match.principal == PrincipalRecord("bob", "core", "reviewer")


@pytest.mark.anyio
async def test_a_revocation_applies_to_the_next_lookup(db: DbUnderTest, tokens: TokenLookup) -> None:
    plaintext = add_token(db, "tok-1")
    _ = await find(tokens, plaintext)
    _ = migrator(db, "UPDATE api_tokens SET revoked_at = %s WHERE token_id = 'tok-1'", REVOKED)
    match = await find(tokens, plaintext)
    assert match is not None
    assert match.token.revoked_at == REVOKED


@pytest.mark.anyio
async def test_a_demoted_principal_token_loses_the_scopes_above_the_new_cap(db: DbUnderTest, tokens: TokenLookup) -> None:
    _ = migrator(db, "UPDATE principals SET role = 'reviewer' WHERE org_id = 'acme' AND principal_id = 'bob'")
    token = IssuedToken.new()
    _ = migrator(
        db,
        "INSERT INTO api_tokens (token_id, token_hash, org_id, principal_id, kind, scopes, created_by)"
        " VALUES ('tok-r', %s, 'acme', 'bob', 'human', '{memory:read,memory:decide}', 'dure_migrator')",
        token.digest,
    )
    verifier = TokenVerifier(tokens)
    assert (await verifier.verify([f"Bearer {token.plaintext}"])).scopes == {"memory:read", "memory:decide"}
    _ = migrator(db, "UPDATE principals SET role = 'member' WHERE org_id = 'acme' AND principal_id = 'bob'")
    assert (await verifier.verify([f"Bearer {token.plaintext}"])).scopes == {"memory:read"}


@pytest.mark.anyio
async def test_a_connection_lost_during_the_lookup_is_a_retryable_unavailable_store(
    db: DbUnderTest, tokens: TokenLookup, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The server ends the session after the pool handed the connection out, so the pool's own check cannot catch
    it, as in a database restart or failover."""
    plaintext = add_token(db, "tok-1")
    execute = psycopg.AsyncCursor.execute

    async def ended_then_execute(
        self: psycopg.AsyncCursor[object], query: object, *args: object, **kwargs: object
    ) -> object:
        # Only the lookup itself; the migrator's own statement goes through this method too.
        if "api_tokens" in str(query):
            monkeypatch.setattr(psycopg.AsyncCursor, "execute", execute)
            terminate_backend(db.migrator_url, self.connection.info.backend_pid)
        return await execute(self, query, *args, **kwargs)  # pyright: ignore[reportCallIssue, reportArgumentType, reportUnknownVariableType]

    monkeypatch.setattr(psycopg.AsyncCursor, "execute", ended_then_execute)
    with pytest.raises(StoreUnavailableError) as caught:
        _ = await find(tokens, plaintext)
    assert caught.value.retryable is True


@pytest.mark.anyio
async def test_the_token_and_its_principal_are_read_in_one_statement(
    db: DbUnderTest, tokens: TokenLookup, monkeypatch: pytest.MonkeyPatch
) -> None:
    plaintext = add_token(db, "tok-1")
    statements: list[str] = []
    execute = psycopg.AsyncCursor.execute

    async def recording(self: psycopg.AsyncCursor[object], query: object, *args: object, **kwargs: object) -> object:
        statements.append(str(query))
        return await execute(self, query, *args, **kwargs)  # pyright: ignore[reportCallIssue, reportArgumentType, reportUnknownVariableType]

    monkeypatch.setattr(psycopg.AsyncCursor, "execute", recording)
    _ = await find(tokens, plaintext)
    reads = [s for s in statements if "api_tokens" in s or "principals" in s]
    assert len(reads) == 1
    assert "principals" in reads[0]


@pytest.mark.anyio
async def test_a_pool_that_has_no_free_connection_in_time_is_a_retryable_unavailable_store(db: DbUnderTest) -> None:
    plaintext = add_token(db, "tok-1")
    one = await open_test_pool(db.app_url, replace(ONE_CONNECTION, checkout_timeout_s=0.3))
    held = await one.getconn()
    try:
        with pytest.raises(StoreUnavailableError) as caught:
            _ = await find(pg_token_lookup(one), plaintext)
    finally:
        await one.putconn(held)
        await close_pool(one)
    assert caught.value.retryable is True


@pytest.mark.anyio
async def test_a_cancelled_lookup_gives_its_connection_back_to_the_pool(db: DbUnderTest) -> None:
    """The lookup waits on a table lock and is cancelled there, as at the request time limit; with one connection,
    the next lookup gets it back."""
    plaintext = add_token(db, "tok-1")
    one = await open_test_pool(db.app_url, replace(ONE_CONNECTION, lock_timeout_s=3.0))
    try:
        lookup = pg_token_lookup(one)
        with table_locked(db, "api_tokens"):
            with anyio.CancelScope() as scope:
                async with anyio.create_task_group() as tg:
                    tg.start_soon(find, lookup, plaintext)
                    await wait_for(lambda: app_backends_waiting_on_a_lock(db) == 1)
                    scope.cancel()
            assert scope.cancelled_caught
        match = await find(lookup, plaintext)
    finally:
        await close_pool(one)
    assert match is not None


@pytest.mark.anyio
async def test_a_refused_call_leaves_one_committed_audit_row(db: DbUnderTest) -> None:
    bob = CallerPrincipal("acme", "bob", "core", "member", "human", frozenset({"memory:read"}))
    async with open_store(db.app_url) as (store, _):
        await PgEntryAudit(store).record_entry_rejection(bob, "memory_policy", "rejected_scope", "INSUFFICIENT_SCOPE")
    rows = migrator(
        db,
        "SELECT org_id, actor_principal_id, actor_role, tool, target_kind, target_id, result, error_code"
        " FROM decision_audit_log",
    )
    assert rows == [("acme", "bob", "member", "memory_policy", "query", "-", "rejected_scope", "INSUFFICIENT_SCOPE")]
