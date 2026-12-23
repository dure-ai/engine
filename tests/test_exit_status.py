"""One exit-status table for dure and dure-serve."""

import pytest

from dure_mem.adapters import cli, exit_status
from dure_mem.adapters.exit_status import ExitStatus
from dure_mem.adapters.mcp import server
from dure_mem.config import MIGRATOR_URL_ENV, PoolSettings
from dure_mem.errors import DbConnectError

SETUP_LINES = (
    "  2  usage error, a missing or invalid setting, a database url that cannot be used, a database role the\n"
    "     program may not run as, or a database failure that starting again does not fix (sqlstate class 28\n"
    "     or 42)\n"
)
DB_UNAVAILABLE_LINES = (
    "  5  the database could not be reached, or a startup check could not run; starting again later may\n"
    "     succeed, but a wrong password or database name also ends here, so read the message if it keeps\n"
    "     failing\n"
)


def test_each_exit_status_is_defined_once_with_its_own_number() -> None:
    defined = {name: value.code for name, value in vars(exit_status).items() if isinstance(value, ExitStatus)}
    assert defined == {"OK": 0, "REFUSED": 1, "SETUP": 2, "DATABASE": 3, "BUSY": 4, "DB_UNAVAILABLE": 5}


@pytest.mark.parametrize("module", [cli, server], ids=["dure", "dure-serve"])
def test_a_program_keeps_no_exit_status_of_its_own(module: object) -> None:
    assert [name for name in vars(module) if name.startswith("EXIT_")] == []


@pytest.mark.parametrize(("retryable", "code"), [(True, 5), (False, 2)], ids=["retryable", "not-retryable"])
def test_a_failed_connection_exits_by_whether_starting_again_may_help(retryable: bool, code: int) -> None:
    error = DbConnectError("cannot connect to dure_app@db.example", retryable=retryable)
    assert exit_status.db_connect_status(error).code == code


def test_help_text_lists_the_given_statuses_in_order_and_wraps_a_long_line() -> None:
    statuses = (ExitStatus(7, "short"), ExitStatus(12, "word " * 30 + "end"))
    assert exit_status.help_text(statuses) == (
        "exit status:\n"
        "  7  short\n"
        "  12  " + "word " * 18 + "word\n"
        "      " + "word " * 11 + "end\n"
    )


def _help(main: object, capsys: pytest.CaptureFixture[str]) -> str:
    assert callable(main)
    with pytest.raises(SystemExit):
        _ = main(["--help"])
    return capsys.readouterr().out


def test_dure_help_lists_every_status_it_can_end_with(capsys: pytest.CaptureFixture[str]) -> None:
    out = _help(cli.main, capsys)
    assert out.endswith(
        "exit status:\n"
        "  0  done, or the server stopped when asked\n"
        "  1  request refused; nothing was written\n"
        + SETUP_LINES
        + "  3  unexpected database error\n"
        "  4  another session held a lock the command needs for too long; nothing was written, run it again\n"
        + DB_UNAVAILABLE_LINES
    )


def test_dure_serve_help_lists_only_the_statuses_it_can_end_with(capsys: pytest.CaptureFixture[str]) -> None:
    out = _help(server.main, capsys)
    assert out.endswith(
        "exit status:\n  0  done, or the server stopped when asked\n" + SETUP_LINES + DB_UNAVAILABLE_LINES + "\n"
        "options:\n  -h, --help  show this help message and exit\n"
    )


@pytest.mark.parametrize(("retryable", "code"), [(True, 5), (False, 2)], ids=["retryable", "not-retryable"])
def test_dure_and_dure_serve_exit_alike_for_the_same_failed_connection(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], retryable: bool, code: int
) -> None:
    error = DbConnectError("cannot connect to someone@db.example", retryable=retryable)

    def fail_connect(url: str, *, autocommit: bool = False) -> object:
        raise error

    def fail_check(url: str, settings: PoolSettings) -> None:
        raise error

    monkeypatch.setenv(MIGRATOR_URL_ENV, "postgresql://dure_migrator@db.example/dure")
    monkeypatch.setenv("DURE_DB_URL", "postgresql://dure_app@db.example/dure")
    monkeypatch.setattr(cli, "connect", fail_connect)
    monkeypatch.setattr(server, "check_app_role", fail_check)

    codes = (cli.main(["token", "list", "--org", "acme"]), server.main([]))

    assert codes == (code, code)
    assert capsys.readouterr().err == (
        "dure: cannot connect to someone@db.example\ndure-serve: cannot connect to someone@db.example\n"
    )
