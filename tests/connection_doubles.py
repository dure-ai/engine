"""Stand-ins for database connections, for the tests of the local-server check: they record what was opened and
what was run, and report the peer the test gives them."""

from dataclasses import dataclass, field
from types import TracebackType
from typing import Self

from tests.local_server import Peer

LOCAL = Peer(host="localhost", hostaddr="127.0.0.1")


@dataclass
class RecordingConnection:
    """A connection that reports one peer and keeps the statements run on it."""

    info: Peer
    statements: list[object] = field(default_factory=list[object])

    def execute(self, statement: object, params: object = None) -> None:
        self.statements.append(statement)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None) -> None:
        return None


@dataclass
class Connections:
    """Fills the place of the connect function. Each connection reports the next peer of `peers`, and the last
    one from then on."""

    peers: list[Peer] = field(default_factory=lambda: [LOCAL])
    opened: list[RecordingConnection] = field(default_factory=list[RecordingConnection])
    urls: list[str] = field(default_factory=list[str])

    def __call__(self, url: str, *, autocommit: bool = False) -> RecordingConnection:
        peer = self.peers[min(len(self.opened), len(self.peers) - 1)]
        connection = RecordingConnection(info=peer)
        self.opened.append(connection)
        self.urls.append(url)
        return connection

    @property
    def statements(self) -> list[object]:
        return [statement for connection in self.opened for statement in connection.statements]
