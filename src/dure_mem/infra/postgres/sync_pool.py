"""The app role's sync connection pool, for the token lookup, the ledger sink and the startup role check.

The store runs on the async pool in pool.py. These three users still run sync, in worker threads or before the
event loop starts; #122 moves them onto the async pool and removes this module. The lint rule in src/ruff.toml that
keeps the sync pool out of the package names this module and its users as its only exceptions.
"""

from psycopg_pool import ConnectionPool, PoolTimeout  # noqa: TID251 - this module is the sync pool

from dure_mem.config import PoolSettings
from dure_mem.errors import DbConnectError
from dure_mem.infra.postgres.connection_type import Connection
from dure_mem.infra.postgres.pool import TCP_KEEPALIVES, checked_url, open_wait, server_timeouts

SyncPool = ConnectionPool[Connection]


def open_sync_pool(url: str, settings: PoolSettings, *, open_wait_s: float | None = None) -> SyncPool:
    """The sync counterpart of pool.open_pool, with the same connection settings, checks and errors."""
    wait_s = open_wait(settings, open_wait_s)
    db_url = checked_url(url)
    timeouts = server_timeouts(settings)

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
        kwargs=TCP_KEEPALIVES,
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
