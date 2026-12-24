"""The bench seed's guard on the server it changes: it sets the cluster-wide dure_app password, so it runs only
against a server its --admin-url names by a local address, and with a password made for that run. Nothing here
connects to a database."""

from pathlib import Path

import pytest

from scripts.bench_concurrency import seed as bench_seed
from scripts.bench_concurrency.seed import AdminUrlRefusedError, new_app_password, require_local_server, seed

SECRET = "s3cr3t-migrator-password"


@pytest.mark.parametrize(
    "admin_url",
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
def test_an_admin_url_naming_only_local_addresses_is_accepted(admin_url: str) -> None:
    require_local_server(admin_url)


@pytest.mark.parametrize(
    ("admin_url", "refused"),
    [
        ("postgresql://dure_migrator:pw@db.invalid:5432/dure?connect_timeout=1", "db.invalid"),
        ("postgresql://dure_migrator:pw@192.0.2.10:5432/dure?connect_timeout=1", "192.0.2.10"),
        ("postgresql://dure_migrator:pw@0.0.0.0:5432/dure?connect_timeout=1", "0.0.0.0"),
        ("postgresql://dure_migrator:pw@[2001:db8::1]:5432/dure?connect_timeout=1", "2001:db8::1"),
        ("postgresql://dure_migrator:pw@localhost.db.invalid:5432/dure?connect_timeout=1", "localhost.db.invalid"),
        ("postgresql://dure_migrator:pw@127.0.0.1:1,db.invalid:5432/dure?connect_timeout=1", "db.invalid"),
        ("postgresql://dure_migrator:pw@localhost:1/dure?hostaddr=192.0.2.10&connect_timeout=1", "192.0.2.10"),
        ("host=db.invalid dbname=dure user=dure_migrator connect_timeout=1", "db.invalid"),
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
def test_seed_refuses_an_admin_url_naming_a_host_that_is_not_local(admin_url: str, refused: str) -> None:
    with pytest.raises(AdminUrlRefusedError) as caught:
        _ = seed(admin_url, 1)
    assert f"'{refused}'" in str(caught.value)


@pytest.mark.parametrize(
    "admin_url",
    [
        "postgresql://dure_migrator:pw@/dure?connect_timeout=1",
        "dbname=dure user=dure_migrator connect_timeout=1",
        "postgresql://dure_migrator:pw@127.0.0.1:1,:2/dure?connect_timeout=1",
    ],
    ids=["url-without-a-host", "keywords-without-a-host", "an-empty-host-among-several"],
)
def test_seed_refuses_an_admin_url_that_leaves_a_host_to_libpqs_defaults(admin_url: str) -> None:
    with pytest.raises(AdminUrlRefusedError):
        _ = seed(admin_url, 1)


def test_the_refusal_names_the_host_and_not_the_password() -> None:
    with pytest.raises(AdminUrlRefusedError) as caught:
        _ = seed(f"postgresql://dure_migrator:{SECRET}@db.invalid:5432/dure?connect_timeout=1", 1)
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize(
    "admin_url",
    [f"postgresql://dure_migrator:{SECRET}@[bad", f"postgresql://dure_migrator:{SECRET}@localhost/%FF"],
    ids=["malformed-host", "not-utf8"],
)
def test_seed_refuses_an_admin_url_it_cannot_read_without_repeating_it(admin_url: str) -> None:
    with pytest.raises(AdminUrlRefusedError) as caught:
        _ = seed(admin_url, 1)
    assert SECRET not in str(caught.value)
    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__ is True


def test_the_command_exits_2_on_a_refused_admin_url_and_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "bench"
    argv = ["--admin-url", "postgresql://dure_migrator:pw@db.invalid:5432/dure?connect_timeout=1"]
    with pytest.raises(SystemExit) as caught:
        _ = bench_seed.main([*argv, "--out-dir", str(out_dir)])
    assert caught.value.code == 2
    assert "'db.invalid'" in capsys.readouterr().err
    assert not out_dir.exists()


def test_each_run_gets_a_password_of_its_own() -> None:
    first, second = new_app_password(), new_app_password()
    assert first != second
    assert len(first) >= 32
