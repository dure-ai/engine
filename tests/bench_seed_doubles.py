"""Stand-ins for what the bench seed opens and calls, so its own steps can be run without a server: connections
that report a peer and record their statements, and the migration and operator calls reduced to their results."""

from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Self

from psycopg import sql

from dure_mem.domain.principals import OrgSeed

RELEASE_ID = 1


@dataclass(frozen=True)
class Peer:
    """The two fields of psycopg's ConnectionInfo the seed reads."""

    host: str
    hostaddr: str


LOCAL = Peer(host="localhost", hostaddr="127.0.0.1")


@dataclass
class RecordingConnection:
    info: Peer
    statements: list[str] = field(default_factory=list[str])

    def execute(self, statement: str | sql.Composable, params: object = None) -> Self:
        self.statements.append(statement if isinstance(statement, str) else statement.as_string())
        return self

    def fetchone(self) -> tuple[int]:
        return (RELEASE_ID,)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, tb: TracebackType | None
    ) -> None:
        return None


@dataclass
class Connections:
    """Called in place of connect. Each call opens a connection reporting the next queued peer, or a local one
    when none is queued."""

    peers: list[Peer] = field(default_factory=list[Peer])
    opened: list[RecordingConnection] = field(default_factory=list[RecordingConnection])

    def __call__(self, url: str, *, autocommit: bool = False) -> RecordingConnection:
        conn = RecordingConnection(self.peers.pop(0) if self.peers else LOCAL)
        self.opened.append(conn)
        return conn

    def statements_with(self, text: str) -> list[str]:
        return [statement for conn in self.opened for statement in conn.statements if text in statement]


def no_migrations(conn: RecordingConnection, sql_dir: Path) -> list[str]:
    return []


@dataclass(frozen=True)
class StubOperator:
    conn: RecordingConnection
    org_id: str

    def seed(self, seed: OrgSeed) -> str | None:
        return "stub-admin-token"

    def issue_token(self, principal_id: str, kind: str, scopes: frozenset[str] | None) -> str:
        return "stub-agent-token"
