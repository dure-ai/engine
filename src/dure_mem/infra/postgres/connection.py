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
    try:
        password = conninfo.conninfo_to_dict(url).get("password")
    except psycopg.Error:
        # libpq echoes the part it could not parse, which may hold the password.
        raise DbConnectError("cannot connect: invalid database url") from None
    try:
        return psycopg.connect(url, **kwargs)
    except psycopg.Error as e:
        detail = str(e)
        if password:
            detail = detail.replace(str(password), "***")
        # from None: the driver exception and its chain stay out of tracebacks and logs.
        raise DbConnectError(f"cannot connect to {redact_url(url)}: {detail}") from None
