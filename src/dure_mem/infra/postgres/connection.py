"""Opening database connections without letting the password reach errors or logs."""

import math

import psycopg
from psycopg.conninfo import make_conninfo

from dure_mem.config import DbUrl, PoolSettings
from dure_mem.errors import DbConnectError
from dure_mem.infra.postgres.connection_type import Connection
from dure_mem.infra.postgres.pool import TCP_KEEPALIVES, server_settings


def connect(url: str, *, autocommit: bool = False) -> Connection:
    return _open(url, autocommit=autocommit, params={})


def connect_bounded(url: str, settings: PoolSettings) -> Connection:
    """One autocommit connection with the limits of a pooled one, for a check that runs before the pool opens: the
    connect gives up after checkout_timeout_s, rounded up to the whole seconds libpq takes, a dead network path is
    found by the same keepalives, and the connection gets the pool's server timeouts, so neither the connect nor a
    statement on it can hang. Raises DbConnectError as connect does."""
    params = {"connect_timeout": math.ceil(settings.checkout_timeout_s), **TCP_KEEPALIVES}
    conn = _open(url, autocommit=True, params=params)
    try:
        for name, value in server_settings(settings).items():
            _ = conn.execute("SELECT set_config(%s, %s, false)", (name, value))
    except psycopg.Error as e:
        conn.close()
        raise DbConnectError(
            f"cannot set the server timeouts on {DbUrl(url).redacted()} ({type(e).__name__})", sqlstate=e.sqlstate
        ) from None
    return conn


def _open(url: str, *, autocommit: bool, params: dict[str, int]) -> Connection:
    db_url = DbUrl(url)
    # libpq's own message names the fields it read, so for a string it may have split inside the password it
    # would repeat part of the password; such a string is refused before connecting.
    if not db_url.is_unambiguous:
        raise DbConnectError(f"cannot connect to {db_url.redacted()}")
    # from None: the driver exception and its chain stay out of tracebacks and logs.
    try:
        return psycopg.connect(make_conninfo(url, **params), autocommit=autocommit)
    except psycopg.ProgrammingError:
        # libpq quotes the conninfo it could not use, and that can include the password.
        raise DbConnectError("cannot connect: invalid database url") from None
    except psycopg.Error as e:
        raise DbConnectError(f"cannot connect to {db_url.redacted()}: {e}", sqlstate=e.sqlstate) from None
