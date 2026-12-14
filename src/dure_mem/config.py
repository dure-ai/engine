"""Engine settings, read from the environment."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

import psycopg
from psycopg import conninfo

# libpq reads a connection string as a URI only after one of these prefixes, matched case-sensitively.
_URI_PREFIXES = ("postgresql://", "postgres://")
# One port, or one per host; an empty entry means the default.
_PORT_LIST = re.compile(r"[0-9]*(?:,[0-9]*)*")


def redact_url(url: str) -> str:
    """user@host:port/dbname, without the password. Accepts a URI or a key=value conninfo string.

    A URI that libpq may have split inside its password is shown as a fixed placeholder (see url_may_split)."""
    try:
        parts = conninfo.conninfo_to_dict(url)
    except psycopg.Error:
        return "<unparseable database url>"
    if url_may_split(url):
        return "<ambiguous database url: percent-encode special characters in the user and password>"
    return f"{parts.get('user', '')}@{parts.get('host', '')}:{parts.get('port', '')}/{parts.get('dbname', '')}"


def url_may_split(url: str) -> bool:
    """Whether libpq may read part of this URI's password as another field, which an error or repr would show.

    libpq takes the user info up to the first @ unless a / comes first, and applies query parameters after the
    URI parts, so a later parameter can overwrite a field that held part of the password. The parsed fields
    cannot show that; the raw shape can. A URI passes only with at most one @, no / or ? before it, and a port
    of digits. One case stays out of reach: a URI with no @ whose password is all digits reads as a valid
    host:port, such as postgresql://app:12345/dure. A key=value string cannot split: each value ends at a space
    unless quoted. Neither can a string libpq fails to parse, which never connects."""
    if not url.startswith(_URI_PREFIXES):
        return False
    try:
        port = conninfo.conninfo_to_dict(url).get("port", "")
    except psycopg.Error:
        return False
    after_prefix = url.split("://", 1)[1]
    user_info, at, _ = after_prefix.partition("@")
    return (
        after_prefix.count("@") > 1
        or (at != "" and any(sep in user_info for sep in "/?"))
        or _PORT_LIST.fullmatch(str(port)) is None
    )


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
