"""The bench seed's guard on the server it changes: it sets the cluster-wide dure_app password, so it runs only
against a server its --admin-url names by a local address and that the connection did reach, and with a password
made for that run, kept in a file of its owner's. Nothing here connects to a database: where seed would connect,
it gets the connections of tests/bench_seed_doubles.py."""

from pathlib import Path

import pytest
from psycopg import conninfo

from scripts.bench_concurrency import seed as bench_seed
from scripts.bench_concurrency.seed import (
    AdminUrlRefusedError,
    new_app_password,
    reached_local_server,
    require_local_server,
    seed,
    write_private,
)
from tests.bench_seed_doubles import LOCAL, Connections, Peer, StubOperator, no_migrations

SECRET = "s3cr3t-migrator-password"
LOCAL_URL = "postgresql://dure_migrator:pw@localhost:55530/dure"
ELSEWHERE = Peer(host="localhost", hostaddr="192.0.2.10")


@pytest.fixture
def connections(monkeypatch: pytest.MonkeyPatch) -> Connections:
    """Seed's connections, migrations and operator replaced, so a seed call runs to its end without a server.
    Every connection reports a local peer unless the test queues others."""
    opened = Connections()
    monkeypatch.setattr(bench_seed, "connect", opened)
    monkeypatch.setattr(bench_seed, "apply_migrations", no_migrations)
    monkeypatch.setattr(bench_seed, "OrgOperator", StubOperator)
    return opened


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
    with pytest.raises(AdminUrlRefusedError, match="names a host or hostaddr that is not a loopback address") as caught:
        _ = seed(admin_url, 1)
    assert refused not in str(caught.value)


@pytest.mark.parametrize(
    "admin_url",
    [
        "postgresql://dure_migrator:pw@/dure",
        "dbname=dure user=dure_migrator",
        "postgresql://dure_migrator:pw@127.0.0.1:1,:2/dure",
    ],
    ids=["url-without-a-host", "keywords-without-a-host", "an-empty-host-among-several"],
)
def test_an_admin_url_that_leaves_a_host_to_libpqs_defaults_is_refused(admin_url: str) -> None:
    with pytest.raises(AdminUrlRefusedError):
        require_local_server(admin_url)


def test_seed_opens_no_connection_for_an_admin_url_without_a_host(connections: Connections) -> None:
    with pytest.raises(AdminUrlRefusedError):
        _ = seed("dbname=dure user=dure_migrator", 1)
    assert connections.opened == []


@pytest.mark.parametrize(
    ("admin_url", "refusal"),
    [
        (f"postgresql://dure_migrator:{SECRET}@db.invalid:5432/dure?connect_timeout=1", "names a host or hostaddr"),
        (f"postgresql://dure_migrator:p@{SECRET}@127.0.0.1:1/dure?connect_timeout=1", "cannot read --admin-url"),
        (f"host=127.0.0.1 port=1 password=abc host={SECRET} connect_timeout=1", "names a host or hostaddr"),
    ],
    ids=["password-in-its-place", "password-split-at-an-at-sign", "keyword-repeated-after-the-password"],
)
def test_no_refusal_repeats_text_from_the_admin_url(
    admin_url: str, refusal: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "bench"
    with pytest.raises(SystemExit) as caught:
        _ = bench_seed.main(["--admin-url", admin_url, "--out-dir", str(out_dir)])
    printed = capsys.readouterr()
    assert caught.value.code == 2
    assert refusal in printed.err
    assert SECRET not in printed.err
    assert SECRET not in printed.out


@pytest.mark.parametrize(
    ("admin_url", "read_as_host"),
    [
        (f"postgresql://dure_migrator:p@{SECRET}@127.0.0.1:1/dure", f"{SECRET}@127.0.0.1"),
        (f"host=127.0.0.1 port=1 password=abc host={SECRET}", SECRET),
    ],
    ids=["password-split-at-an-at-sign", "keyword-repeated-after-the-password"],
)
def test_libpq_reads_part_of_such_a_password_as_the_host(admin_url: str, read_as_host: str) -> None:
    assert conninfo.conninfo_to_dict(admin_url)["host"] == read_as_host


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
    assert caught.value.__context__ is None


def test_the_command_exits_2_on_a_refused_admin_url_and_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "bench"
    argv = ["--admin-url", "postgresql://dure_migrator:pw@db.invalid:5432/dure?connect_timeout=1"]
    with pytest.raises(SystemExit) as caught:
        _ = bench_seed.main([*argv, "--out-dir", str(out_dir)])
    assert caught.value.code == 2
    assert "names a host or hostaddr that is not a loopback address" in capsys.readouterr().err
    assert not out_dir.exists()


def test_each_run_gets_a_password_of_its_own() -> None:
    first, second = new_app_password(), new_app_password()
    assert first != second
    assert len(first) >= 32


def test_seed_runs_nothing_on_a_connection_that_reached_another_server(connections: Connections) -> None:
    connections.peers = [ELSEWHERE]
    with pytest.raises(AdminUrlRefusedError, match="reached a server that is not on a loopback address") as caught:
        _ = seed(LOCAL_URL, 1)
    assert "192.0.2.10" not in str(caught.value)
    assert connections.opened[0].statements == []


def test_seed_checks_its_second_connection_too_and_sets_no_password_elsewhere(connections: Connections) -> None:
    connections.peers = [LOCAL, ELSEWHERE]
    with pytest.raises(AdminUrlRefusedError, match="reached a server that is not on a loopback address") as caught:
        _ = seed(LOCAL_URL, 1)
    assert "192.0.2.10" not in str(caught.value)
    assert len(connections.opened) == 2
    assert connections.opened[1].statements == []


def test_seed_sets_the_password_it_returns_in_the_app_url(connections: Connections) -> None:
    app_url, _ = seed(LOCAL_URL, 1)
    password = str(conninfo.conninfo_to_dict(app_url)["password"])
    assert len(password) >= 32
    assert connections.statements_with("ALTER ROLE") == [f"ALTER ROLE dure_app PASSWORD '{password}'"]


def test_two_seeds_set_different_passwords(connections: Connections) -> None:
    _ = seed(LOCAL_URL, 1)
    _ = seed(LOCAL_URL, 1)
    first, second = connections.statements_with("ALTER ROLE")
    assert first != second


def test_the_command_writes_the_app_url_and_the_token_for_their_owner_only(
    connections: Connections, tmp_path: Path
) -> None:
    out_dir = tmp_path / "bench"
    assert bench_seed.main(["--admin-url", LOCAL_URL, "--rows", "1", "--out-dir", str(out_dir)]) == 0
    modes = {entry.name: entry.stat().st_mode & 0o777 for entry in out_dir.iterdir()}
    password = connections.statements_with("ALTER ROLE")[0].removeprefix("ALTER ROLE dure_app PASSWORD ").strip("'")
    assert modes == {"app_url": 0o600, "token": 0o600}
    assert (out_dir / "app_url").read_text(encoding="utf-8") == conninfo.make_conninfo(
        LOCAL_URL, dbname="dure_bench", user="dure_app", password=password
    )
    assert (out_dir / "token").read_text(encoding="utf-8") == "stub-agent-token"


@pytest.mark.parametrize(
    ("host", "hostaddr", "local"),
    [
        ("127.0.0.1", "127.0.0.1", True),
        ("localhost", "::1", True),
        ("/var/run/postgresql", "", True),
        ("localhost", "192.0.2.10", False),
        ("127.0.0.1", "192.0.2.10", False),
        ("/var/run/postgresql", "192.0.2.10", False),
        ("localhost", "", False),
        ("", "", False),
    ],
    ids=[
        "loopback-ipv4",
        "loopback-ipv6",
        "socket",
        "local-name-at-a-remote-address",
        "loopback-host-at-a-remote-address",
        "socket-directory-at-a-remote-address",
        "a-name-without-an-address",
        "nothing-reported",
    ],
)
def test_a_connection_is_local_by_the_address_it_reached(host: str, hostaddr: str, local: bool) -> None:
    assert reached_local_server(host, hostaddr) is local


def test_a_written_file_is_readable_by_its_owner_only(tmp_path: Path) -> None:
    path = tmp_path / "app_url"
    write_private(path, "postgresql://dure_app:pw@127.0.0.1/dure_bench")
    assert path.stat().st_mode & 0o777 == 0o600
    assert path.read_text(encoding="utf-8") == "postgresql://dure_app:pw@127.0.0.1/dure_bench"


def test_a_file_that_was_readable_by_others_is_replaced_by_one_that_is_not(tmp_path: Path) -> None:
    path = tmp_path / "app_url"
    _ = path.write_text("old", encoding="utf-8")
    path.chmod(0o644)
    write_private(path, "new")
    assert path.stat().st_mode & 0o777 == 0o600
    assert path.read_text(encoding="utf-8") == "new"


def test_a_link_at_the_path_is_replaced_and_its_target_left_alone(tmp_path: Path) -> None:
    target = tmp_path / "someone-elses-file"
    _ = target.write_text("untouched", encoding="utf-8")
    target.chmod(0o644)
    path = tmp_path / "out" / "app_url"
    path.parent.mkdir()
    path.symlink_to(target)
    write_private(path, "new")
    assert not path.is_symlink()
    assert path.read_text(encoding="utf-8") == "new"
    assert target.read_text(encoding="utf-8") == "untouched"
    assert target.stat().st_mode & 0o777 == 0o644


def test_writing_leaves_no_other_file_beside_it(tmp_path: Path) -> None:
    write_private(tmp_path / "app_url", "new")
    assert [entry.name for entry in tmp_path.iterdir()] == ["app_url"]
