"""Stand-ins for database connections, for the tests of the local-server check: they record what was opened and
what was run, and report the peer the test gives them."""

from dataclasses import dataclass, field
from types import TracebackType
from typing import Self

from psycopg import sql


@dataclass(frozen=True)
class Peer:
    """What a connection reports of the server it reached, as psycopg's conn.info does."""

    host: str
    hostaddr: str


LOCAL = Peer(host="localhost", hostaddr="127.0.0.1")


@dataclass
class RecordingConnection:
    """A connection that reports one peer and keeps the text of the statements run on it."""

    info: Peer
    statements: list[str] = field(default_factory=list[str])

    def execute(self, statement: str | sql.Composable, params: object = None) -> None:
        self.statements.append(statement if isinstance(statement, str) else statement.as_string())

    def __enter__(self) -> Self:
        return self

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None) -> None:
        return None


@dataclass
class Connections:
    """Fills the place of the connect function. Each connection reports the next of `peers`, and the last one
    from then on."""

    peers: tuple[Peer, ...] = (LOCAL,)
    opened: list[RecordingConnection] = field(default_factory=list[RecordingConnection])
    urls: list[str] = field(default_factory=list[str])

    def __call__(self, url: str, *, autocommit: bool = False) -> RecordingConnection:
        peer = self.peers[min(len(self.opened), len(self.peers) - 1)]
        connection = RecordingConnection(info=peer)
        self.opened.append(connection)
        self.urls.append(url)
        return connection

    @property
    def statements(self) -> list[str]:
        return [statement for connection in self.opened for statement in connection.statements]
