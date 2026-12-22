"""The app role's connection pool for the store, on the event loop."""

import logging
import math
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import anyio
import psycopg
from psycopg_pool import AsyncConnectionPool, PoolTimeout

from dure_mem.config import DbUrl, PoolSettings
from dure_mem.errors import DbConnectError
from dure_mem.infra.postgres.connection_type import AsyncConnection

logger = logging.getLogger(__name__)

type AsyncPool = AsyncConnectionPool[AsyncConnection]

# Sets one setting for the session, outside any transaction (configure runs in autocommit).
SET_FOR_THE_SESSION = "SELECT set_config(%s, %s, false)"


def server_settings(settings: PoolSettings) -> dict[str, str]:
    """The Postgres timeouts each pooled connection gets, in the whole milliseconds the server takes."""
    seconds = {
        "lock_timeout": settings.lock_timeout_s,
        "statement_timeout": settings.statement_timeout_s,
        "idle_in_transaction_session_timeout": settings.idle_in_transaction_timeout_s,
    }
    return {name: f"{round(value * 1000)}ms" for name, value in seconds.items()}


# How often the server checks, while a statement runs, that the client is still connected. A cancel on the event loop
# closes the connection without cancelling the statement on the server (see session.py), so this is what ends such a
# statement and releases its transaction's locks.
CLIENT_CHECK_S = 1.0
CLIENT_CHECK = "client_connection_check_interval"


@dataclass
class ClientCheck:
    """Whether one pool's connections get CLIENT_CHECK. A server that cannot tell that a client has gone (the Windows
    build) refuses any value but 0. The first refusal is logged once, and later connections of the pool skip the
    setting, so there a cancelled statement runs on until lock_timeout or statement_timeout ends it. Mutable on
    purpose: it is the pool's own memory of the server's answer. The sync pool configures connections in several
    threads at once, hence the lock."""

    refused: bool = False
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def value(self) -> str:
        return f"{round(CLIENT_CHECK_S * 1000)}ms"

    def note_refusal(self) -> None:
        with self._lock:
            first = not self.refused
            self.refused = True
        if first:
            logger.warning(
                "the database server refuses %s; a cancelled statement runs on until lock_timeout or"
                " statement_timeout ends it",
                CLIENT_CHECK,
            )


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
    client_check = ClientCheck()

    async def configure(conn: AsyncConnection) -> None:
        # In autocommit, so a connection the pool opens in the background never sits idle in a transaction, and a
        # setting the server refuses leaves no failed transaction behind.
        await conn.set_autocommit(True)
        for name, value in timeouts.items():
            _ = await conn.execute(SET_FOR_THE_SESSION, (name, value))
        if not client_check.refused:
            try:
                _ = await conn.execute(SET_FOR_THE_SESSION, (CLIENT_CHECK, client_check.value))
            except psycopg.errors.InvalidParameterValue:
                client_check.note_refusal()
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
