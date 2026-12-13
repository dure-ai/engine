"""Engine settings. Only the database URLs exist so far."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dure_mem.infra.postgres.connection import redact_url


@dataclass(frozen=True)
class DbSettings:
    """app_url connects as dure_app at runtime. migrator_url is the table owner, used only by migrations and
    operator commands; it is None in a process that serves requests."""

    app_url: str
    migrator_url: str | None = None

    @classmethod
    def from_env(cls) -> DbSettings:
        return cls(app_url=os.environ["DURE_DB_URL"], migrator_url=os.environ.get("DURE_MIGRATOR_DB_URL"))

    def __repr__(self) -> str:
        migrator = None if self.migrator_url is None else redact_url(self.migrator_url)
        return f"DbSettings(app_url={redact_url(self.app_url)!r}, migrator_url={migrator!r})"
