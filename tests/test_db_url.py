"""Which server the database tests may run on. Building the template sets the cluster-wide dure_app password to a
constant of this repository, so DURE_TEST_DB_URL has to stay on this machine unless DURE_TEST_DB_ALLOW_REMOTE=1
says the server is a throwaway one."""

import os
import subprocess
import sys
from collections.abc import Mapping

import pytest

from tests.db_url import admin_url_from, connected_peer
from tests.local_server import Peer
from tests.peer_probe import Probe

SECRET = "s3cr3t-migrator-password"
LOCAL_URL = "postgresql://dure_migrator:pw@127.0.0.1:55530/dure"
REMOTE_URL = "postgresql://dure_migrator:pw@db.invalid:5432/dure"
ELSEWHERE = Peer(host="127.0.0.1", hostaddr="192.0.2.10")


@pytest.mark.parametrize("environ", [{}, {"DURE_TEST_DB_URL": ""}], ids=["unset", "empty"])
def test_the_database_tests_are_skipped_without_a_url(environ: Mapping[str, str]) -> None:
    with pytest.raises(pytest.skip.Exception, match="DURE_TEST_DB_URL is not set"):
        _ = admin_url_from(environ, Probe())


@pytest.mark.parametrize("environ", [{"CI": "true"}, {"CI": "true", "DURE_TEST_DB_URL": ""}], ids=["unset", "empty"])
def test_the_database_tests_fail_in_ci_without_a_url(environ: Mapping[str, str]) -> None:
    with pytest.raises(pytest.fail.Exception, match="DURE_TEST_DB_URL is not set"):
        _ = admin_url_from(environ, Probe())


def test_a_url_on_this_machine_is_used_as_given() -> None:
    assert admin_url_from({"DURE_TEST_DB_URL": LOCAL_URL}, Probe()) == LOCAL_URL


def test_a_url_naming_another_machine_fails_the_tests_and_says_how_to_allow_it() -> None:
    with pytest.raises(pytest.fail.Exception) as caught:
        _ = admin_url_from({"DURE_TEST_DB_URL": REMOTE_URL}, Probe())
    message = str(caught.value)
    assert "DURE_TEST_DB_URL names a host or hostaddr that is not a loopback address" in message
    assert "DURE_TEST_DB_ALLOW_REMOTE=1" in message


def test_a_url_naming_another_machine_fails_in_ci_too() -> None:
    with pytest.raises(pytest.fail.Exception, match="names a host or hostaddr"):
        _ = admin_url_from({"CI": "true", "DURE_TEST_DB_URL": REMOTE_URL}, Probe())


def test_no_connection_is_opened_for_a_url_naming_another_machine() -> None:
    probe = Probe()
    with pytest.raises(pytest.fail.Exception):
        _ = admin_url_from({"DURE_TEST_DB_URL": REMOTE_URL}, probe)
    assert probe.asked == []


def test_a_local_url_that_reached_another_server_fails_the_tests() -> None:
    with pytest.raises(pytest.fail.Exception, match="DURE_TEST_DB_URL reached a server that is not on a loopback"):
        _ = admin_url_from({"DURE_TEST_DB_URL": LOCAL_URL}, Probe(ELSEWHERE))


def test_the_failure_does_not_repeat_the_password() -> None:
    url = f"host=127.0.0.1 port=1 password=abc host={SECRET}"
    with pytest.raises(pytest.fail.Exception) as caught:
        _ = admin_url_from({"DURE_TEST_DB_URL": url}, Probe())
    assert SECRET not in str(caught.value)


def test_the_opt_in_allows_a_url_naming_another_machine_and_opens_no_connection() -> None:
    probe = Probe(ELSEWHERE)
    environ = {"DURE_TEST_DB_URL": REMOTE_URL, "DURE_TEST_DB_ALLOW_REMOTE": "1"}
    assert admin_url_from(environ, probe) == REMOTE_URL
    assert probe.asked == []


@pytest.mark.parametrize("value", ["", "0", "true", "yes", " 1", "11"], ids=repr)
def test_only_the_exact_opt_in_value_allows_another_machine(value: str) -> None:
    environ = {"DURE_TEST_DB_URL": REMOTE_URL, "DURE_TEST_DB_ALLOW_REMOTE": value}
    with pytest.raises(pytest.fail.Exception, match="names a host or hostaddr"):
        _ = admin_url_from(environ, Probe())


@pytest.mark.parametrize(
    "environ",
    [{"DURE_TEST_DB_ALLOW_REMOTE": "1"}, {"DURE_TEST_DB_ALLOW_REMOTE": "1", "DURE_TEST_DB_URL": ""}],
    ids=["unset", "empty"],
)
def test_the_opt_in_does_not_stand_in_for_a_url(environ: Mapping[str, str]) -> None:
    with pytest.raises(pytest.skip.Exception, match="DURE_TEST_DB_URL is not set"):
        _ = admin_url_from(environ, Probe())


def test_the_test_server_is_reached_at_a_local_address(admin_url: str) -> None:
    """The check as conftest wires it, on a real connection. The admin_url fixture has run the same check, so this
    passes whenever it is reached; it is also the one test the run below starts with a remote URL."""
    if os.environ.get("DURE_TEST_DB_ALLOW_REMOTE") == "1":
        pytest.skip("DURE_TEST_DB_ALLOW_REMOTE=1: the test server may be on another machine")
    assert connected_peer(admin_url).is_local is True


def test_a_database_test_errors_on_a_url_naming_another_machine() -> None:
    """Through conftest: a pytest run of its own, on the one database test above, with a remote URL."""
    environ = {key: value for key, value in os.environ.items() if key != "DURE_TEST_DB_ALLOW_REMOTE"}
    environ["DURE_TEST_DB_URL"] = REMOTE_URL
    node = "tests/test_db_url.py::test_the_test_server_is_reached_at_a_local_address"
    run = subprocess.run(  # noqa: S603 - this interpreter running pytest on one test of this file
        [sys.executable, "-m", "pytest", node, "-p", "no:cacheprovider"],
        env=environ,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert "DURE_TEST_DB_URL names a host or hostaddr that is not a loopback address" in run.stdout
    assert "1 error" in run.stdout
    assert run.returncode == 1
