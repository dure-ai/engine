"""The limits every app-role connection gets, pooled or the startup role check's own: the server timeouts, the TCP
keepalives, and the one statement that sets the timeouts on a connection."""

from collections.abc import Mapping
from types import MappingProxyType

from dure_mem.config import PoolSettings


def server_settings(settings: PoolSettings) -> dict[str, str]:
    """The Postgres timeouts every app-role connection gets, in the whole milliseconds the server takes. The pool adds
    client_connection_check_interval on its own connections (pool.ClientCheck), since only there can a cancel close a
    connection while a statement runs."""
    seconds = {
        "lock_timeout": settings.lock_timeout_s,
        "statement_timeout": settings.statement_timeout_s,
        "idle_in_transaction_session_timeout": settings.idle_in_transaction_timeout_s,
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


# Sets every server timeout in one statement, so a connection gets them in one round trip. Run it in autocommit, so a
# connection never sits idle in a transaction while it is configured.
SET_SERVER_LIMITS = "SELECT set_config(name, value, false) FROM unnest(%s::text[], %s::text[]) AS limits(name, value)"


def server_limit_params(settings: PoolSettings) -> tuple[list[str], list[str]]:
    """The parameters of SET_SERVER_LIMITS for settings: the setting names, and their values in the same order."""
    limits = server_settings(settings)
    return list(limits), list(limits.values())
