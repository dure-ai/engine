"""A stand-in for opening a database connection, for the tests of the local-server check."""

from tests.local_server import Peer

LOCAL = Peer(host="localhost", hostaddr="127.0.0.1")


class Probe:
    """Fills the ReachedPeer role without a server: records each URL it is asked about and reports one peer."""

    def __init__(self, peer: Peer = LOCAL) -> None:
        self.asked: list[str] = []
        self._peer: Peer = peer

    def __call__(self, url: str) -> Peer:
        self.asked.append(url)
        return self._peer
