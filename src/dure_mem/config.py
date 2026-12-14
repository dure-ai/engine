"""Engine settings, read from the environment."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

import psycopg
from psycopg import conninfo


def redact_url(url: str) -> str:
    """user@host:port/dbname, with no password. Accepts a URL or a key=value conninfo string.

    A URL whose fields may hold part of the password is replaced by a fixed placeholder as a whole: once libpq
    has split it in the wrong place, none of its fields mean what they say."""
    try:
        parts = conninfo.conninfo_to_dict(url)
    except psycopg.Error:
        return "<unparseable database url>"
    fields = {key: str(value) for key, value in parts.items()}
    if _looks_split(fields):
        return "<ambiguous database url: percent-encode special characters in the user and password>"
    return f"{fields.get('user', '')}@{fields.get('host', '')}:{fields.get('port', '')}/{fields.get('dbname', '')}"


def _looks_split(fields: Mapping[str, str]) -> bool:
    """Whether libpq may have split a URL inside its password, at an unescaped @ or /.

    libpq ends the user info at the first @ and the host at the first /. An unescaped @ in the password moves its
    tail into the host and the fields after it; an unescaped / ends the host before the user info, so the URL is read as host:port and
    its tail becomes the dbname. Either way the @ that really ends the user info is left inside a field other
    than the password, and checking every such field also covers a tail that reaches a query parameter. A user
    name holding an escaped @ looks the same after decoding, so it is hidden too. IPv6 hosts and socket
    directories hold no @, so they stay readable."""
    return any("@" in value for key, value in fields.items() if key != "password")


@dataclass(frozen=True)
class DbSettings:
    """app_url connects as dure_app, the restricted role that serves requests."""

    app_url: str

    def __post_init__(self) -> None:
        if not self.app_url:
            raise ValueError("the app database URL is empty: set DURE_DB_URL")

    @classmethod
    def from_env(cls) -> DbSettings:
        # Unset and empty both mean "not set": libpq reads "" as "use the defaults".
        return cls(app_url=os.environ.get("DURE_DB_URL", ""))

    def __repr__(self) -> str:
        return f"DbSettings(app_url={redact_url(self.app_url)!r})"


# Operator commands connect with this; a process that serves requests never reads it.
MIGRATOR_URL_ENV = "DURE_MIGRATOR_DB_URL"


@dataclass(frozen=True)
class OperatorSettings:
    """migrator_url connects as the table owner, for the operator commands only."""

    migrator_url: str

    def __post_init__(self) -> None:
        if not self.migrator_url:
            raise ValueError(f"{MIGRATOR_URL_ENV} is not set")

    @classmethod
    def from_env(cls) -> OperatorSettings:
        # Unset and empty both mean "not set", as for DbSettings.
        return cls(migrator_url=os.environ.get(MIGRATOR_URL_ENV, ""))

    def __repr__(self) -> str:
        return f"OperatorSettings(migrator_url={redact_url(self.migrator_url)!r})"
