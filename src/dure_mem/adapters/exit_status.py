"""The exit statuses of the engine's programs, dure and dure-serve. One table, so a number means the same thing in
both, and each program's help text is built from the rows it can end with."""

import textwrap
from collections.abc import Sequence
from dataclasses import dataclass

from dure_mem.errors import DbConnectError

_HELP_WIDTH = 100


@dataclass(frozen=True)
class ExitStatus:
    """One exit status: its number and the line that documents it. They are kept together so the help text cannot
    describe a number the program does not return."""

    code: int
    meaning: str

    def help_line(self) -> str:
        label = f"  {self.code}  "
        return textwrap.fill(
            self.meaning, width=_HELP_WIDTH, initial_indent=label, subsequent_indent=" " * len(label)
        )


OK = ExitStatus(0, "done, or the server stopped when asked")
REFUSED = ExitStatus(1, "request refused; nothing was written")
# Also argparse's own status for a usage error. A service manager must not restart on it.
SETUP = ExitStatus(
    2,
    "usage error, a missing or invalid setting, a database url that cannot be parsed, a database role the program"
    " may not run as, a database failure that starting again does not fix (sqlstate class 28 or 42), a Python"
    " older than the server runs on, or a server that could not start, as when its port is in use",
)
DATABASE = ExitStatus(3, "unexpected database error")
BUSY = ExitStatus(
    4, "another session held a lock the command needs for too long; nothing was written, run it again"
)
# Unlike SETUP, starting again later can succeed, as when the engine starts before the database after a reboot, so a
# service manager may restart on it.
DB_UNAVAILABLE = ExitStatus(
    5,
    "the database could not be reached, or a startup check could not run; starting again later may succeed, but"
    " every failure to connect ends here, a wrong password, database name or connection option too, so read the"
    " message if it keeps failing",
)


def help_text(statuses: Sequence[ExitStatus]) -> str:
    """The "exit status:" section of a program's help, one entry per status the program can end with."""
    return "\n".join(["exit status:", *(status.help_line() for status in statuses)]) + "\n"


def db_connect_status(error: DbConnectError) -> ExitStatus:
    """The status for a failed database connection, the same in every program: DB_UNAVAILABLE when starting again
    later may succeed, SETUP when it cannot."""
    return DB_UNAVAILABLE if error.retryable else SETUP
