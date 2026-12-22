"""The app role's connection pool for the store, on the event loop."""

import math
from collections.abc import Mapping
from types import MappingProxyType

import anyio
from psycopg_pool import AsyncConnectionPool, PoolTimeout

from dure_mem.config import DbUrl, PoolSettings
from dure_mem.errors import DbConnectError
from dure_mem.infra.postgres.connection_type import AsyncConnection

type AsyncPool = AsyncConnectionPool[AsyncConnection]


# How often the server checks, while a statement runs, that the client is still connected. A cancel on the event loop
# closes the connection without cancelling the statement on the server (see session.py), so this is what ends such a
# statement and releases its transaction's locks.
CLIENT_CHECK_S = 1.0


def server_settings(settings: PoolSettings) -> dict[str, str]:
    """The Postgres settings each pooled connection gets, in the whole milliseconds the server takes."""
    seconds = {
        "lock_timeout": settings.lock_timeout_s,
        "statement_timeout": settings.statement_timeout_s,
        "idle_in_transaction_session_timeout": settings.idle_in_transaction_timeout_s,
        "client_connection_check_interval": CLIENT_CHECK_S,
    }
    return {name: f"{round(value * 1000)}ms" for name, value in seconds.items()}


# A dead network path leaves a socket read blocked, and no server timeout reaches it. Keepalives probe an idle
# connection after 30 s, every 10 s, 3 times; tcp_user_timeout drops one whose sent data stays unacknowledged
# for 60 s, where the platform supports it.
TCP_KEEPALIVES: Mapping[str, int] = MappingProxyType(
    {
        "keepalives": 1,
        "keepalives_idle": 30,
        "keepalives_interval": 10,
        "keepalives_count": 3,
        "tcp_user_timeout": 60_000,
    }
)


def open_wait(settings: PoolSettings, open_wait_s: float | None) -> float:
    """How long an open waits for its first connections: open_wait_s, or checkout_timeout_s when it is None."""
    if open_wait_s is not None and not (math.isfinite(open_wait_s) and open_wait_s > 0):
        raise ValueError("open_wait_s must be a finite number above 0")
    return settings.checkout_timeout_s if open_wait_s is None else open_wait_s


def checked_url(url: str) -> DbUrl:
    """url, refused before any pool tries to connect, so neither the error nor the pool's warnings show a string
    that libpq may have split inside the password, or quote one it cannot parse."""
    db_url = DbUrl(url)
    if not db_url.is_unambiguous:
        raise DbConnectError(f"cannot connect to {db_url.redacted()}")
    return db_url


async def open_pool(url: str, settings: PoolSettings, *, open_wait_s: float | None = None) -> AsyncPool:
    """Open the pool and wait for min_size connections, or raise DbConnectError naming the server but not the
    password. Each connection gets TCP keepalives and the server timeouts when it is created; the pool checks
    a connection when it is checked out and replaces it if it is dead, before any transaction starts on it.

    The open waits open_wait_s, or checkout_timeout_s when it is None; every checkout waits checkout_timeout_s.
    When the open fails or is cancelled, the pool is closed before the error leaves, so none of its tasks or
    connection attempts is left running."""
    wait_s = open_wait(settings, open_wait_s)
    db_url = checked_url(url)
    timeouts = server_settings(settings)

    async def configure(conn: AsyncConnection) -> None:
        # In autocommit, so a connection the pool opens in the background never sits idle in a transaction.
        await conn.set_autocommit(True)
        for name, value in timeouts.items():
            _ = await conn.execute("SELECT set_config(%s, %s, false)", (name, value))
        await conn.set_autocommit(False)

    pool: AsyncPool = AsyncConnectionPool(
        url,
        min_size=settings.min_size,
        max_size=settings.max_size,
        timeout=settings.checkout_timeout_s,
        kwargs=dict(TCP_KEEPALIVES),
        configure=configure,
        check=AsyncConnectionPool.check_connection,
        open=False,
    )
    try:
        await pool.open(wait=True, timeout=wait_s)
    except PoolTimeout as e:
        await close_pool(pool)
        # The pool logs why each attempt failed; the timeout itself carries no server detail or secret.
        raise DbConnectError(f"cannot connect to {db_url.redacted()}: no connection within {wait_s} s") from e
    except BaseException:
        # The open starts the pool's tasks before it waits, so a cancel scope or wait_for around it, or any other
        # failure of the wait, would leave them running.
        await close_pool(pool)
        raise
    return pool


async def close_pool(pool: AsyncPool) -> None:
    """Close pool and wait for its tasks, even inside a cancelled scope; the pool bounds the wait itself."""
    with anyio.CancelScope(shield=True):
        await pool.close()
