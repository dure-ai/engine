"""Which server the database tests run on.

The tests set the password of dure_app, a cluster-wide role, to a constant of this repository. So the server
DURE_TEST_DB_URL names has to be on this machine, by the rules of tests/local_server.py: the hosts the URL names
are checked once, and where a connection went is checked on each connection the test setup opens, since two
connections made with one URL can reach different servers. DURE_TEST_DB_ALLOW_REMOTE=1 turns both checks off, for
a throwaway server reached by another address, such as a service container."""

from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import NoReturn, Self

import pytest
from psycopg import conninfo

from dure_mem.infra.postgres.connection import connect
from dure_mem.infra.postgres.connection_type import Connection
from tests.local_server import NotLocalServerError, require_local_connection, require_local_hosts

URL_VARIABLE = "DURE_TEST_DB_URL"
ALLOW_REMOTE_VARIABLE = "DURE_TEST_DB_ALLOW_REMOTE"
# The one value that allows a remote server. Anything else, also another truthy spelling, leaves the checks on.
ALLOW_REMOTE = "1"
# Long enough for a slow local server, short enough that an address nothing answers at ends the setup.
CONNECT_TIMEOUT_S = 10


@dataclass(frozen=True)
class AdminServer:
    """The server the database tests run on, reached as the migration role, with the decision whether it has to
    be on this machine. The two are kept together so that the setup opens no connection without that decision:
    get connections from connection(), and do not connect to url directly. url is there to derive the URLs of
    the per-test databases from.

    Raises NotLocalServerError when made to be local with a URL that names a host that is not."""

    url: str = field(repr=False)
    must_be_local: bool

    def __post_init__(self) -> None:
        if self.must_be_local:
            require_local_hosts(self.url)

    @classmethod
    def from_environ(cls, environ: Mapping[str, str]) -> Self:
        """Unset or empty skips the calling test, or fails it in CI. A URL that may reach a server that is not on
        this machine fails it, unless the opt-in is set. No connection is opened."""
        url = environ.get(URL_VARIABLE) or None
        if url is None:
            if environ.get("CI"):
                pytest.fail(f"{URL_VARIABLE} is not set")
            pytest.skip(f"{URL_VARIABLE} is not set")
        try:
            return cls(url, must_be_local=environ.get(ALLOW_REMOTE_VARIABLE) != ALLOW_REMOTE)
        except NotLocalServerError as e:
            refusal = str(e)
        return _fail(refusal)

    @contextmanager
    def connection(self, dbname: str | None = None) -> Generator[Connection]:
        """An autocommit connection to the database of the URL, or to dbname. When the server has to be local, the
        connection is given only once it is known to have reached this machine; otherwise the calling test fails
        with nothing run on it. A failed connect raises DbConnectError, which does not repeat the password."""
        url = self.url if dbname is None else conninfo.make_conninfo(self.url, dbname=dbname)
        with connect(conninfo.make_conninfo(url, connect_timeout=CONNECT_TIMEOUT_S), autocommit=True) as conn:
            if self.must_be_local:
                self._fail_unless_local(conn)
            yield conn

    @staticmethod
    def _fail_unless_local(conn: Connection) -> None:
        try:
            require_local_connection(conn.info.host, conn.info.hostaddr)
        except NotLocalServerError as e:
            refusal = str(e)
        else:
            return
        _fail(refusal)


def _fail(refusal: str) -> NoReturn:
    # Called outside the except block that caught the refusal, so the report is the one message and not a chain
    # of two.
    pytest.fail(
        f"{URL_VARIABLE} {refusal}. The tests set the dure_app password for the whole server to a constant of this"
        f" repository, so they run only against a local one. Set {ALLOW_REMOTE_VARIABLE}={ALLOW_REMOTE} if the server"
        " is a throwaway one.",
        pytrace=False,
    )
