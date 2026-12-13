"""Engine errors. Only the database startup errors exist so far; the rest of the hierarchy comes with later issues."""


class DbConnectError(Exception):
    """A database connection failed. The message names the host and database but never the password."""


class DbRoleError(Exception):
    """The runtime database role holds more power than the app may have, so startup stops (12.5)."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("unsafe database role: " + "; ".join(problems))
        self.problems: list[str] = problems
