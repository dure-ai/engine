"""Opening database connections without letting the password reach errors or logs."""

from __future__ import annotations

from typing import Any

import psycopg
from psycopg import conninfo

from dure_mem.errors import DbConnectError


def redact_url(url: str) -> str:
    """user@host:port/dbname, with no password. Accepts a URL or a key=value conninfo string."""
    try:
        parts = conninfo.conninfo_to_dict(url)
    except psycopg.Error:
        return "<unparseable database url>"
    return f"{parts.get('user', '')}@{parts.get('host', '')}:{parts.get('port', '')}/{parts.get('dbname', '')}"


def connect(url: str, **kwargs: Any) -> psycopg.Connection[Any]:
    # from None: the driver exception and its chain stay out of tracebacks and logs.
    try:
        return psycopg.connect(url, **kwargs)
    except psycopg.ProgrammingError:
        # libpq quotes the conninfo it could not parse, and that can include the password.
        raise DbConnectError("cannot connect: invalid database url") from None
    except psycopg.Error as e:
        raise DbConnectError(f"cannot connect to {redact_url(url)}: {e}", sqlstate=e.sqlstate) from None
