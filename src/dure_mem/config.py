"""Engine settings, read from the environment."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import psycopg
from psycopg import conninfo

# libpq reads a connection string as a URI only after one of these prefixes, matched case-sensitively.
_URI_PREFIXES = ("postgresql://", "postgres://")
# One port, or one per host; an empty entry means the default.
_PORT_LIST = re.compile(r"[0-9]*(?:,[0-9]*)*")
_UNPARSEABLE = "<unparseable database url>"
_AMBIGUOUS = "<ambiguous database url: percent-encode special characters in the user and password>"


@dataclass(frozen=True)
class DbUrl:
    """A database connection string, parsed once, that knows whether libpq reads it as written and how to show
    it without the password."""

    text: str = field(repr=False)
    # libpq's parse of text, or None when libpq cannot parse it.
    _fields: Mapping[str, str] | None = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_fields", self._parse(self.text))

    @property
    def is_unambiguous(self) -> bool:
        """Whether libpq parses the text and cannot have read part of the password as another field."""
        return self._fields is not None and not self._may_split(self._fields)

    def redacted(self) -> str:
        """user@host:port/dbname without the password, or a placeholder when the fields cannot be trusted."""
        if self._fields is None:
            return _UNPARSEABLE
        if self._may_split(self._fields):
            return _AMBIGUOUS
        get = self._fields.get
        return f"{get('user', '')}@{get('host', '')}:{get('port', '')}/{get('dbname', '')}"

    def __repr__(self) -> str:
        return f"DbUrl({self.redacted()!r})"

    @staticmethod
    def _parse(text: str) -> Mapping[str, str] | None:
        try:
            parsed = conninfo.conninfo_to_dict(text)
        # A percent-escape that is not UTF-8, such as %FF, fails while the driver decodes it, outside psycopg.Error.
        except (psycopg.Error, UnicodeError):
            return None
        return MappingProxyType({key: str(value) for key, value in parsed.items()})

    def _may_split(self, fields: Mapping[str, str]) -> bool:
        """The shape rule for a URI. libpq takes the user info up to the first @ unless a / comes first, and applies
        query parameters after the URI parts, so a later parameter can overwrite a field that held part of the
        password; the parsed fields cannot show that, the raw text can. A URI passes only with at most one @, no /
        or ? before it, and a port of digits. A URI with no @ whose password is all digits still passes, because it
        reads as a valid host:port (postgresql://app:12345/dure). A key=value string cannot split: each value ends
        at a space unless quoted."""
        if not self.text.startswith(_URI_PREFIXES):
            return False
        after_prefix = self.text.split("://", 1)[1]
        user_info, at, _ = after_prefix.partition("@")
        return (
            after_prefix.count("@") > 1
            or (at != "" and any(sep in user_info for sep in "/?"))
            or _PORT_LIST.fullmatch(fields.get("port", "")) is None
        )


def _check_setting(url: DbUrl, env: str) -> None:
    """A database URL setting must be set and read by libpq as written, so it fails at startup, not at connect."""
    if url.text == "":
        raise ValueError(f"{env} is not set")
    if not url.is_unambiguous:
        raise ValueError(f"{env} is not a usable database url: {url.redacted()}")


APP_URL_ENV = "DURE_DB_URL"


@dataclass(frozen=True)
class DbSettings:
    """app connects as dure_app, the restricted role that serves requests."""

    app: DbUrl

    def __post_init__(self) -> None:
        _check_setting(self.app, APP_URL_ENV)

    @classmethod
    def from_env(cls) -> DbSettings:
        # Unset and empty both mean "not set": libpq reads "" as "use the defaults".
        return cls(app=DbUrl(os.environ.get(APP_URL_ENV, "")))


# Operator commands connect with this; a process that serves requests never reads it.
MIGRATOR_URL_ENV = "DURE_MIGRATOR_DB_URL"


@dataclass(frozen=True)
class OperatorSettings:
    """migrator connects as the table owner, for the operator commands only."""

    migrator: DbUrl

    def __post_init__(self) -> None:
        _check_setting(self.migrator, MIGRATOR_URL_ENV)

    @classmethod
    def from_env(cls) -> OperatorSettings:
        # Unset and empty both mean "not set", as for DbSettings.
        return cls(migrator=DbUrl(os.environ.get(MIGRATOR_URL_ENV, "")))

    @property
    def migrator_url(self) -> str:
        """The connection string itself, password included, for connect()."""
        return self.migrator.text
