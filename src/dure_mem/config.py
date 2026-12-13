"""Engine settings, read from the environment."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timedelta

import psycopg
from psycopg import conninfo

from dure_mem.domain.models import TokenKind


def redact_url(url: str) -> str:
    """user@host:port/dbname, with no password. Accepts a URL or a key=value conninfo string."""
    try:
        parts = conninfo.conninfo_to_dict(url)
    except psycopg.Error:
        return "<unparseable database url>"
    return f"{parts.get('user', '')}@{parts.get('host', '')}:{parts.get('port', '')}/{parts.get('dbname', '')}"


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


@dataclass(frozen=True)
class TokenSettings:
    """Lifetimes for newly issued tokens, by kind. None issues a token with no expiry.

    The values are proposals, not design: v1.4 leaves expiry and rotation open (decision 27) and allows a null
    expires_at. Verification does not read these; it checks the expires_at stored on each token.
    """

    agent_ttl: timedelta | None = timedelta(days=30)
    human_ttl: timedelta | None = timedelta(days=90)

    def expires_at(self, kind: TokenKind, issued_at: datetime) -> datetime | None:
        ttl = {"agent": self.agent_ttl, "human": self.human_ttl}[kind]
        return None if ttl is None else issued_at + ttl


@dataclass(frozen=True)
class ServerSettings:
    """Where the HTTP server listens. Loopback by default; team deployment (#25) sets the host explicitly."""

    host: str = "127.0.0.1"
