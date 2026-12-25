"""The rules that say a database URL, and a connection made with it, stay on this machine. Nothing here connects to
a database: the test gives the peer a connection would report."""

import pytest

from tests.local_server import NotLocalServerError, Peer, require_local_hosts, require_local_peer

SECRET = "s3cr3t-migrator-password"

@pytest.mark.parametrize(
    "url",
    [
        "postgresql://dure_migrator:pw@127.0.0.1:55530/dure",
        "postgresql://dure_migrator:pw@127.0.0.2:55530/dure",
        "postgresql://dure_migrator:pw@[::1]:55530/dure",
        "postgresql://dure_migrator:pw@localhost:55530/dure",
        "postgresql://dure_migrator:pw@LocalHost:55530/dure",
        "postgresql://dure_migrator:pw@%2Fvar%2Frun%2Fpostgresql/dure",
        "host=/var/run/postgresql dbname=dure user=dure_migrator",
        "postgresql://dure_migrator:pw@127.0.0.1:55530,[::1]:55531/dure",
        "postgresql://dure_migrator:pw@localhost:55530/dure?hostaddr=127.0.0.1",
        "hostaddr=127.0.0.1 port=55530 dbname=dure user=dure_migrator",
    ],
    ids=[
        "ipv4-loopback",
        "another-address-of-the-loopback-net",
        "ipv6-loopback",
        "localhost",
        "localhost-in-another-case",
        "socket-directory",
        "socket-directory-as-keywords",
        "several-hosts-all-local",
        "local-host-and-local-hostaddr",
        "hostaddr-alone",
    ],
)
def test_a_url_naming_only_local_addresses_is_accepted(url: str) -> None:
    require_local_hosts(url)


@pytest.mark.parametrize(
    ("url", "refused"),
    [
        ("postgresql://dure_migrator:pw@db.invalid:5432/dure", "db.invalid"),
        ("postgresql://dure_migrator:pw@192.0.2.10:5432/dure", "192.0.2.10"),
        ("postgresql://dure_migrator:pw@0.0.0.0:5432/dure", "0.0.0.0"),
        ("postgresql://dure_migrator:pw@[2001:db8::1]:5432/dure", "2001:db8::1"),
        ("postgresql://dure_migrator:pw@localhost.db.invalid:5432/dure", "localhost.db.invalid"),
        ("postgresql://dure_migrator:pw@127.0.0.1:1,db.invalid:5432/dure", "db.invalid"),
        ("postgresql://dure_migrator:pw@localhost:1/dure?hostaddr=192.0.2.10", "192.0.2.10"),
        ("host=db.invalid dbname=dure user=dure_migrator", "db.invalid"),
    ],
    ids=[
        "remote-name",
        "remote-ipv4",
        "unspecified-address",
        "remote-ipv6",
        "name-that-only-starts-with-localhost",
        "one-remote-host-among-local-ones",
        "local-name-with-a-remote-hostaddr",
        "remote-name-as-keywords",
    ],
)
def test_a_url_naming_a_host_that_is_not_local_is_refused_without_repeating_it(url: str, refused: str) -> None:
    with pytest.raises(NotLocalServerError, match="names a host or hostaddr that is not a loopback address") as caught:
        require_local_hosts(url)
    assert refused not in str(caught.value)


@pytest.mark.parametrize(
    ("url", "refusal"),
    [
        ("postgresql://dure_migrator:pw@/dure", "names no host"),
        ("dbname=dure user=dure_migrator", "names no host"),
        ("postgresql://dure_migrator:pw@127.0.0.1:1,:2/dure", "leaves one of several empty"),
    ],
    ids=["url-without-a-host", "keywords-without-a-host", "an-empty-host-among-several"],
)
def test_a_url_that_leaves_a_host_to_libpqs_defaults_is_refused(url: str, refusal: str) -> None:
    with pytest.raises(NotLocalServerError, match=refusal):
        require_local_hosts(url)


@pytest.mark.parametrize(
    ("url", "refusal"),
    [
        (f"postgresql://dure_migrator:{SECRET}@db.invalid:5432/dure", "names a host or hostaddr"),
        (f"postgresql://dure_migrator:p@{SECRET}@127.0.0.1:1/dure", "cannot be read as written"),
        (f"host=127.0.0.1 port=1 password=abc host={SECRET}", "names a host or hostaddr"),
        (f"postgresql://dure_migrator:{SECRET}@127.0.0.1:not-a-port/dure", "cannot be read as written"),
    ],
    ids=[
        "password-in-its-place",
        "password-split-at-an-at-sign",
        "keyword-repeated-after-the-password",
        "url-libpq-cannot-parse",
    ],
)
def test_no_refusal_repeats_text_from_the_url(url: str, refusal: str) -> None:
    with pytest.raises(NotLocalServerError, match=refusal) as caught:
        require_local_hosts(url)
    assert SECRET not in str(caught.value)


def test_a_url_naming_a_service_is_refused() -> None:
    with pytest.raises(NotLocalServerError, match="names a service"):
        require_local_hosts("postgresql://dure_migrator:pw@127.0.0.1:55530/dure?service=elsewhere")


@pytest.mark.parametrize(
    "url",
    ["host=127.0.0.1 hostaddr='' dbname=dure", "postgresql://dure_migrator:pw@127.0.0.1:55530/dure?hostaddr="],
    ids=["keywords", "url"],
)
def test_a_url_with_an_empty_hostaddr_is_refused(url: str) -> None:
    with pytest.raises(NotLocalServerError, match="leaves one of several empty"):
        require_local_hosts(url)


def test_a_peer_at_a_loopback_address_is_accepted() -> None:
    require_local_peer(Peer(host="localhost", hostaddr="127.0.0.1"))


def test_a_peer_at_another_address_is_refused_without_naming_it() -> None:
    with pytest.raises(NotLocalServerError, match="reached a server that is not on a loopback address") as caught:
        require_local_peer(Peer(host="localhost", hostaddr="192.0.2.10"))
    assert "192.0.2.10" not in str(caught.value)


@pytest.mark.parametrize(
    ("peer", "local"),
    [
        (Peer(host="localhost", hostaddr="127.0.0.1"), True),
        (Peer(host="localhost", hostaddr="::1"), True),
        (Peer(host="db.invalid", hostaddr="127.0.0.1"), True),
        (Peer(host="/var/run/postgresql", hostaddr=""), True),
        (Peer(host="localhost", hostaddr="192.0.2.10"), False),
        (Peer(host="127.0.0.1", hostaddr="192.0.2.10"), False),
        (Peer(host="/var/run/postgresql", hostaddr="192.0.2.10"), False),
        (Peer(host="localhost", hostaddr=""), False),
        (Peer(host="", hostaddr=""), False),
    ],
    ids=[
        "ipv4-loopback",
        "ipv6-loopback",
        "any-name-at-a-loopback-address",
        "socket",
        "local-name-at-a-remote-address",
        "loopback-name-at-a-remote-address",
        "socket-directory-with-a-remote-address",
        "local-name-without-an-address",
        "nothing-reported",
    ],
)
def test_a_peer_is_local_at_a_loopback_address_or_on_a_socket(peer: Peer, local: bool) -> None:
    assert peer.is_local is local
