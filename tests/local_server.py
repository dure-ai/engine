"""Whether a database URL, and a connection made with it, stay on this machine. For setup that changes a whole
server, such as setting the password of a cluster-wide role.

Two facts are checked, because the URL does not show the second: every host the URL names is local, and a
connection made with it reached a local address. PGHOSTADDR or a service file can send a URL that names a local
host to another server, and with several hosts or addresses to choose from, two connections can reach different
ones; so the second fact is one to check on each connection. Neither check sees through a tunnel or a forwarded
port on a loopback address."""

import ipaddress
from collections.abc import Mapping
from dataclasses import dataclass

from psycopg import conninfo

from dure_mem.config import DbUrl


class NotLocalServerError(Exception):
    """The URL may reach a server that is not on this machine, did reach one, or cannot be read.

    No message repeats what libpq read from the URL or what the connection reported. A password libpq split can
    end up in the host, and in a key=value string a keyword repeated after the password does that with no sign of
    it in the text."""


@dataclass(frozen=True)
class Peer:
    """What a connection reports about the server it reached. The two are kept together because the address
    alone cannot tell a socket from a connection that reported nothing."""

    host: str
    hostaddr: str

    @property
    def is_local(self) -> bool:
        """A loopback address, or a socket, which has no address. The host name is not counted for a TCP
        connection: a local name may have been sent elsewhere."""
        return _is_loopback(self.hostaddr) if self.hostaddr else _is_socket_directory(self.host)


def require_local_peer(peer: Peer) -> None:
    """Raises NotLocalServerError for a connection that did not reach this machine. That server has been given
    the password by then, so check before running anything, and check the URL first."""
    if not peer.is_local:
        raise NotLocalServerError(
            "reached a server that is not on a loopback address or a socket; PGHOSTADDR or a service file may have"
            " chosen it"
        )


def require_local_hosts(url: str) -> None:
    """Raises NotLocalServerError unless the URL can be read, names no service, and names every host by a local
    address. Nothing is connected to, so a refused URL's password is sent nowhere."""
    if not DbUrl(url).is_unambiguous:
        raise NotLocalServerError(
            "cannot be read as written; percent-encode any @, / or ? in the password, and check the host and the"
            " port"
        )
    params = conninfo.conninfo_to_dict(url)
    # A service file can give a hostaddr that the URL does not show, and libpq connects to it.
    if "service" in params:
        raise NotLocalServerError("names a service; name the host by a loopback address, localhost or a socket directory")
    hosts = _named_hosts(params)
    # PGHOST or a service file would choose the server for a host the URL leaves out.
    if not hosts or "" in hosts:
        raise NotLocalServerError(
            "names no host, or leaves one of several empty; name each by a loopback address, localhost or a socket"
            " directory"
        )
    if not all(_names_local_host(host) for host in hosts):
        raise NotLocalServerError(
            "names a host or hostaddr that is not a loopback address, localhost or a socket directory"
        )


def _named_hosts(params: Mapping[str, object]) -> tuple[str, ...]:
    # Every entry of host and hostaddr, since libpq may connect to any of them. An empty entry is kept: libpq
    # fills it from its defaults.
    named = ",".join(str(params[key]) for key in ("host", "hostaddr") if key in params)
    return tuple(named.split(",")) if named else ()


def _names_local_host(host: str) -> bool:
    # Any name other than localhost is not local, since only the connection would show what it resolves to.
    return _is_socket_directory(host) or host.lower() == "localhost" or _is_loopback(host)


def _is_socket_directory(host: str) -> bool:
    return host.startswith("/")


def _is_loopback(address: str) -> bool:
    try:
        return ipaddress.ip_address(address).is_loopback
    except ValueError:
        return False
