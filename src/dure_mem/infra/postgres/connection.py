"""Opening database connections without letting the password reach errors or logs."""

import math

import psycopg
from psycopg.conninfo import make_conninfo

from dure_mem.config import PoolSettings
from dure_mem.db_url import DbUrl
from dure_mem.errors import DbConnectError
from dure_mem.infra.postgres.connection_type import Connection
from dure_mem.infra.postgres.server_limits import SET_SERVER_LIMITS, TCP_KEEPALIVES, server_limit_params


def connect(url: str, *, autocommit: bool = False) -> Connection:
    return _open(url, autocommit=autocommit, params={})


def connect_bounded(url: str, settings: PoolSettings) -> Connection:
    """One autocommit connection with the limits of a pooled one, for a check that runs before the pool opens: the
    connect gives up after checkout_timeout_s, rounded up to the whole seconds libpq takes, a dead network path is
    found by the same keepalives, and the connection gets the pool's server timeouts, so neither the connect nor a
    statement on it can hang. It does not get the pool's client check (pool.ClientCheck): that ends a statement whose
    connection an event-loop cancel closed, and this connection runs before the loop, where nothing cancels it.
    Raises DbConnectError as connect does."""
    params = {"connect_timeout": math.ceil(settings.checkout_timeout_s), **TCP_KEEPALIVES}
    conn = _open(url, autocommit=True, params=params)
    try:
        _ = conn.execute(SET_SERVER_LIMITS, server_limit_params(settings))
    except psycopg.Error as e:
        conn.close()
        raise DbConnectError.from_driver(
            f"cannot set the server timeouts on {DbUrl(url).redacted()} ({type(e).__name__})", e.sqlstate
        ) from None
    return conn


def _open(url: str, *, autocommit: bool, params: dict[str, int]) -> Connection:
    db_url = DbUrl(url)
    # libpq's own message names the fields it read, so for a string it may have split inside the password it
    # would repeat part of the password; such a string is refused before connecting.
    if not db_url.is_unambiguous:
        raise DbConnectError(f"cannot connect to {db_url.redacted()}", retryable=False)
    # from None: the driver exception and its chain stay out of tracebacks and logs.
    try:
        return psycopg.connect(make_conninfo(url, **params), autocommit=autocommit)
    except psycopg.ProgrammingError:
        # libpq quotes the conninfo it could not use, and that can include the password.
        raise DbConnectError("cannot connect: invalid database url", retryable=False) from None
    except psycopg.Error as e:
        raise DbConnectError.from_driver(f"cannot connect to {db_url.redacted()}: {e}", e.sqlstate) from None
