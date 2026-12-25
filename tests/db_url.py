"""Which server the database tests run on.

The tests set the password of dure_app, a cluster-wide role, to a constant of this repository. So the server
DURE_TEST_DB_URL names has to be on this machine, by the rules of tests/local_server.py. DURE_TEST_DB_ALLOW_REMOTE=1
turns that check off, for a throwaway server reached by another address, such as a service container."""

from collections.abc import Mapping

import psycopg
import pytest

from tests.local_server import NotLocalServerError, Peer, ReachedPeer, require_local_server

URL_VARIABLE = "DURE_TEST_DB_URL"
ALLOW_REMOTE_VARIABLE = "DURE_TEST_DB_ALLOW_REMOTE"
# The one value that allows a remote server. Anything else, also another truthy spelling, leaves the check on.
ALLOW_REMOTE = "1"
# Long enough for a slow local server, short enough that an address nothing answers at ends the check.
PEER_CONNECT_TIMEOUT_S = 10


def connected_peer(url: str) -> Peer:
    """Opens a connection, runs nothing on it, and returns the server it reached."""
    with psycopg.connect(url, connect_timeout=PEER_CONNECT_TIMEOUT_S) as conn:
        return Peer(host=conn.info.host, hostaddr=conn.info.hostaddr)


def admin_url_from(environ: Mapping[str, str], reached_peer: ReachedPeer) -> str:
    """The URL the database tests connect with. Unset or empty skips the calling test, or fails it in CI. A URL
    that may reach, or did reach, a server that is not on this machine fails it, unless the opt-in is set."""
    url = environ.get(URL_VARIABLE)
    if not url:
        if environ.get("CI"):
            pytest.fail(f"{URL_VARIABLE} is not set")
        pytest.skip(f"{URL_VARIABLE} is not set")
    if environ.get(ALLOW_REMOTE_VARIABLE) == ALLOW_REMOTE:
        return url
    refusal = _refusal(url, reached_peer)
    if refusal is not None:
        pytest.fail(
            f"{URL_VARIABLE} {refusal}. The tests set the dure_app password for the whole server to a constant of"
            f" this repository, so they run only against a local one. Set {ALLOW_REMOTE_VARIABLE}={ALLOW_REMOTE} if"
            " the server is a throwaway one.",
            pytrace=False,
        )
    return url


def _refusal(url: str, reached_peer: ReachedPeer) -> str | None:
    # Returned, not raised into pytest.fail, so the report is the one message and not a chain of two.
    try:
        require_local_server(url, reached_peer)
    except NotLocalServerError as e:
        return str(e)
    return None
