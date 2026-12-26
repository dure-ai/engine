"""Which server the database tests may run on. Building the template sets the cluster-wide dure_app password to a
constant of this repository, so DURE_TEST_DB_URL has to stay on this machine, and so does every connection the
setup opens with it, unless DURE_TEST_DB_ALLOW_REMOTE=1 says the server is a throwaway one. Where a connection
would be opened, the tests here give the ones of tests/connection_doubles.py, except the last two."""

import os
import subprocess
import sys
from collections.abc import Callable, Mapping
from pathlib import Path

import pytest
from psycopg import conninfo

from tests import admin_server as admin_server_module
from tests.admin_server import AdminServer
from tests.connection_doubles import Connections, Peer
from tests.db import build_template, temporary_database
from tests.local_server import NotLocalServerError

LOCAL_URL = "postgresql://dure_migrator:pw@127.0.0.1:55530/dure"
REMOTE_URL = "postgresql://dure_migrator:pw@db.invalid:5432/dure"
HERE = Peer(host="127.0.0.1", hostaddr="127.0.0.1")
ELSEWHERE = Peer(host="127.0.0.1", hostaddr="192.0.2.10")


type ConnectionsReporting = Callable[..., Connections]


@pytest.fixture
def connections_reporting(monkeypatch: pytest.MonkeyPatch) -> ConnectionsReporting:
    """Replaces the connections the server under test opens. They report the peers given, one each and the last
    from then on."""

    def replace(*peers: Peer) -> Connections:
        opened = Connections(peers)
        monkeypatch.setattr(admin_server_module, "connect", opened)
        return opened

    return replace


@pytest.mark.parametrize("environ", [{}, {"DURE_TEST_DB_URL": ""}], ids=["unset", "empty"])
def test_the_database_tests_are_skipped_without_a_url(environ: Mapping[str, str]) -> None:
    with pytest.raises(pytest.skip.Exception, match="DURE_TEST_DB_URL is not set"):
        _ = AdminServer.from_environ(environ)


@pytest.mark.parametrize("environ", [{"CI": "true"}, {"CI": "true", "DURE_TEST_DB_URL": ""}], ids=["unset", "empty"])
def test_the_database_tests_fail_in_ci_without_a_url(environ: Mapping[str, str]) -> None:
    with pytest.raises(pytest.fail.Exception, match="DURE_TEST_DB_URL is not set"):
        _ = AdminServer.from_environ(environ)


def test_a_url_on_this_machine_is_used_as_given_and_has_to_stay_local() -> None:
    server = AdminServer.from_environ({"DURE_TEST_DB_URL": LOCAL_URL})
    assert server.url == LOCAL_URL
    assert server.must_be_local is True


def test_a_url_naming_another_machine_fails_the_tests_and_says_how_to_allow_it() -> None:
    with pytest.raises(pytest.fail.Exception) as caught:
        _ = AdminServer.from_environ({"DURE_TEST_DB_URL": REMOTE_URL})
    message = str(caught.value)
    assert "DURE_TEST_DB_URL names a host or hostaddr that is not a loopback address" in message
    assert "DURE_TEST_DB_ALLOW_REMOTE=1" in message


def test_a_url_naming_another_machine_fails_in_ci_too() -> None:
    with pytest.raises(pytest.fail.Exception, match="names a host or hostaddr"):
        _ = AdminServer.from_environ({"CI": "true", "DURE_TEST_DB_URL": REMOTE_URL})


def test_no_connection_is_opened_to_read_the_environment(connections_reporting: ConnectionsReporting) -> None:
    connections = connections_reporting(HERE)
    _ = AdminServer.from_environ({"DURE_TEST_DB_URL": LOCAL_URL})
    assert connections.urls == []


def test_the_opt_in_allows_a_url_naming_another_machine() -> None:
    server = AdminServer.from_environ({"DURE_TEST_DB_URL": REMOTE_URL, "DURE_TEST_DB_ALLOW_REMOTE": "1"})
    assert server.url == REMOTE_URL
    assert server.must_be_local is False


@pytest.mark.parametrize("value", ["", "0", "true", "yes", " 1", "11"], ids=repr)
def test_only_the_exact_opt_in_value_allows_another_machine(value: str) -> None:
    environ = {"DURE_TEST_DB_URL": REMOTE_URL, "DURE_TEST_DB_ALLOW_REMOTE": value}
    with pytest.raises(pytest.fail.Exception, match="names a host or hostaddr"):
        _ = AdminServer.from_environ(environ)


@pytest.mark.parametrize(
    "environ",
    [{"DURE_TEST_DB_ALLOW_REMOTE": "1"}, {"DURE_TEST_DB_ALLOW_REMOTE": "1", "DURE_TEST_DB_URL": ""}],
    ids=["unset", "empty"],
)
def test_the_opt_in_does_not_stand_in_for_a_url(environ: Mapping[str, str]) -> None:
    with pytest.raises(pytest.skip.Exception, match="DURE_TEST_DB_URL is not set"):
        _ = AdminServer.from_environ(environ)


def test_a_connection_that_reached_a_local_server_is_given(connections_reporting: ConnectionsReporting) -> None:
    connections = connections_reporting(HERE)
    with AdminServer(LOCAL_URL, must_be_local=True).connection() as conn:
        _ = conn.execute("SELECT 1")
    assert connections.statements == ["SELECT 1"]


def test_a_connection_that_reached_another_server_fails_the_test_and_runs_nothing(connections_reporting: ConnectionsReporting) -> None:
    connections = connections_reporting(ELSEWHERE)
    with (
        pytest.raises(pytest.fail.Exception, match="DURE_TEST_DB_URL reached a server that is not on a loopback"),
        AdminServer(LOCAL_URL, must_be_local=True).connection() as conn,
    ):
        _ = conn.execute("SELECT 1")
    assert connections.statements == []


def test_each_connection_is_checked_not_only_the_first(connections_reporting: ConnectionsReporting) -> None:
    connections = connections_reporting(HERE, ELSEWHERE)
    server = AdminServer(LOCAL_URL, must_be_local=True)
    with server.connection() as conn:
        _ = conn.execute("SELECT 1")
    with pytest.raises(pytest.fail.Exception, match="reached a server"), server.connection() as conn:
        _ = conn.execute("ALTER ROLE dure_app PASSWORD 'x'")
    assert connections.statements == ["SELECT 1"]


def test_a_server_allowed_to_be_remote_is_not_checked(connections_reporting: ConnectionsReporting) -> None:
    connections = connections_reporting(ELSEWHERE)
    with AdminServer(REMOTE_URL, must_be_local=False).connection() as conn:
        _ = conn.execute("SELECT 1")
    assert connections.statements == ["SELECT 1"]


def test_a_connection_names_the_database_it_was_asked_for(connections_reporting: ConnectionsReporting) -> None:
    connections = connections_reporting(HERE)
    with AdminServer(LOCAL_URL, must_be_local=True).connection("dure_other"):
        pass
    assert conninfo.conninfo_to_dict(connections.urls[0])["dbname"] == "dure_other"


def test_a_connection_without_a_database_keeps_the_one_of_the_url(connections_reporting: ConnectionsReporting) -> None:
    connections = connections_reporting(HERE)
    with AdminServer(LOCAL_URL, must_be_local=True).connection():
        pass
    assert conninfo.conninfo_to_dict(connections.urls[0])["dbname"] == "dure"


def test_a_database_is_not_created_on_a_connection_that_reached_another_server(connections_reporting: ConnectionsReporting) -> None:
    connections = connections_reporting(ELSEWHERE)
    server = AdminServer(LOCAL_URL, must_be_local=True)
    with pytest.raises(pytest.fail.Exception, match="reached a server"), temporary_database(server, "dure_x"):
        pass
    assert connections.statements == []


def test_a_database_is_not_dropped_on_a_connection_that_reached_another_server(
    connections_reporting: ConnectionsReporting,
) -> None:
    connections = connections_reporting(HERE, ELSEWHERE)
    server = AdminServer(LOCAL_URL, must_be_local=True)
    with pytest.raises(pytest.fail.Exception, match="reached a server"), temporary_database(server, "dure_x"):
        pass
    assert connections.statements == ['CREATE DATABASE "dure_x"']


def test_a_server_that_has_to_be_local_cannot_be_made_with_a_url_naming_another_machine() -> None:
    with pytest.raises(NotLocalServerError, match="names a host or hostaddr"):
        _ = AdminServer(REMOTE_URL, must_be_local=True)


def test_the_app_password_is_not_set_on_a_connection_that_reached_another_server(connections_reporting: ConnectionsReporting) -> None:
    connections = connections_reporting(ELSEWHERE)
    server = AdminServer(LOCAL_URL, must_be_local=True)
    with pytest.raises(pytest.fail.Exception, match="reached a server"):
        build_template(server, "dure_tpl", "dure-app-test-password")
    assert connections.statements == []


def test_the_test_server_gives_a_connection(admin_server: AdminServer) -> None:
    """The check as conftest wires it, on a real connection. It is also the one test the run below starts with a
    remote URL."""
    with admin_server.connection() as conn:
        assert conn.execute("SELECT 1").fetchone() == (1,)


def test_a_database_test_errors_on_a_url_naming_another_machine() -> None:
    """Through conftest: a pytest run of its own, on the one database test above, with a remote URL."""
    # Without the options and the opt-in of the run this test is part of.
    dropped = {"DURE_TEST_DB_ALLOW_REMOTE", "PYTEST_ADDOPTS"}
    environ = {key: value for key, value in os.environ.items() if key not in dropped}
    environ["DURE_TEST_DB_URL"] = REMOTE_URL
    node = "tests/test_admin_server.py::test_the_test_server_gives_a_connection"
    run = subprocess.run(  # noqa: S603 - this interpreter running pytest on one test of this file
        [sys.executable, "-m", "pytest", node, "-p", "no:cacheprovider"],
        env=environ,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
        cwd=Path(__file__).parents[1],
    )
    assert "DURE_TEST_DB_URL names a host or hostaddr that is not a loopback address" in run.stdout
    assert "1 error" in run.stdout
    assert run.returncode == 1
