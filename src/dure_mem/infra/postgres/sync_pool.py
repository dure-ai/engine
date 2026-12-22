"""Temporary: the app role's sync connection pool, for the token lookup, the ledger sink and the startup role check,
which still run sync, in worker threads or before the event loop starts. Removed by #122, which moves them onto the
async pool in pool.py. src/ruff.toml bans this module inside the package; its users' imports carry a noqa with the
reason. It keeps its own copy of the open block of pool.open_pool until then.
"""

from psycopg_pool import ConnectionPool, PoolTimeout  # noqa: TID251 - Temporary: this module is the sync pool. Removed by #122.

from dure_mem.config import PoolSettings
from dure_mem.errors import DbConnectError
from dure_mem.infra.postgres.connection_type import Connection
from dure_mem.infra.postgres.pool import TCP_KEEPALIVES, checked_url, open_wait, server_settings

SyncPool = ConnectionPool[Connection]


def open_sync_pool(url: str, settings: PoolSettings, *, open_wait_s: float | None = None) -> SyncPool:
    """The sync counterpart of pool.open_pool, with the same connection settings, checks and errors."""
    wait_s = open_wait(settings, open_wait_s)
    db_url = checked_url(url)
    timeouts = server_settings(settings)

    def configure(conn: Connection) -> None:
        # In autocommit, so a connection the pool opens in the background never sits idle in a transaction.
        conn.autocommit = True
        for name, value in timeouts.items():
            _ = conn.execute("SELECT set_config(%s, %s, false)", (name, value))
        conn.autocommit = False

    pool: SyncPool = ConnectionPool(
        url,
        min_size=settings.min_size,
        max_size=settings.max_size,
        timeout=settings.checkout_timeout_s,
        kwargs=dict(TCP_KEEPALIVES),
        configure=configure,
        check=ConnectionPool.check_connection,
        open=False,
    )
    try:
        pool.open(wait=True, timeout=wait_s)
    except PoolTimeout as e:
        pool.close()
        # The pool logs why each attempt failed; the timeout itself carries no server detail or secret.
        raise DbConnectError(f"cannot connect to {db_url.redacted()}: no connection within {wait_s} s") from e
    except BaseException:
        # The open starts the pool's threads before it waits, so any failure of the wait, such as a timeout above
        # threading.TIMEOUT_MAX or an interrupt, would leave them running.
        pool.close()
        raise
    return pool
