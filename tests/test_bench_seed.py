"""The bench seed's guard on the server it changes: it sets the cluster-wide dure_app password, so it runs only
against a server its --admin-url names by a local address and that the connection did reach, and with a password
made for that run, kept in a file of its owner's. Nothing here connects to a database."""

from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Self

import pytest

from scripts.bench_concurrency import seed as bench_seed
from scripts.bench_concurrency.seed import (
    AdminUrlRefusedError,
    is_local_peer,
    new_app_password,
    require_local_server,
    seed,
    write_private,
)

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


@dataclass(frozen=True)
class Peer:
    host: str
    hostaddr: str


@dataclass
class ConnectionElsewhere:
    """What psycopg gives for a URL naming localhost when PGHOSTADDR sends the connection to another server."""

    info: Peer = Peer(host="localhost", hostaddr="192.0.2.10")
    statements: list[object] = field(default_factory=list[object])

    def execute(self, statement: object, params: object = None) -> None:
        self.statements.append(statement)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None, tb: TracebackType | None) -> None:
        return None


def test_seed_runs_nothing_on_a_connection_that_reached_another_server(monkeypatch: pytest.MonkeyPatch) -> None:
    elsewhere = ConnectionElsewhere()
    monkeypatch.setattr(bench_seed, "connect", lambda url, autocommit: elsewhere)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    with pytest.raises(AdminUrlRefusedError) as caught:
        _ = seed("postgresql://dure_migrator:pw@localhost:55530/dure", 1)
    assert "'192.0.2.10'" in str(caught.value)
    assert elsewhere.statements == []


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
    assert is_local_peer(host, hostaddr) is local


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
