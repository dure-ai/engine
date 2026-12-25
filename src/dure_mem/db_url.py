"""A database connection string as a value: whether libpq reads it as written, and how to show it without the
password. It imports the driver only for its connection string parser; it opens no connection and runs no query."""

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import override

import psycopg
from psycopg import conninfo

# libpq reads a connection string as a URI only after one of these prefixes, matched case-sensitively.
_URI_PREFIXES = ("postgresql://", "postgres://")
# One port, or one per host; an empty entry means the default.
_PORT_LIST = re.compile(r"[0-9]*(?:,[0-9]*)*")
_UNPARSEABLE = "<unparseable database url>"
# The shape rule also refuses a raw @ or ? that libpq reads fine, such as ?application_name=a@b, so the advice
# covers the whole URL, not the user and password only.
_AMBIGUOUS = "<ambiguous database url: percent-encode @, / and ? anywhere in the url>"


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

    @override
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
        reads as a valid host:port (postgresql://app:12345/dure).

        A key=value string is not checked. A value ends at a space unless quoted, but libpq keeps the last of a
        repeated keyword, so text after the password can still become another field: in "user=app password=abc
        user=SECRETPART" the user is SECRETPART. That reads the same as a valid string, so it cannot be detected
        here and such a string is shown as libpq parses it."""
        if not self.text.startswith(_URI_PREFIXES):
            return False
        after_prefix = self.text.split("://", 1)[1]
        user_info, at, _ = after_prefix.partition("@")
        return (
            after_prefix.count("@") > 1
            or (at != "" and any(sep in user_info for sep in "/?"))
            or _PORT_LIST.fullmatch(fields.get("port", "")) is None
        )
