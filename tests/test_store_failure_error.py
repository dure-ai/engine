"""store_failure_error: the one rule for which store failures a caller may send again, at every request boundary."""

import pytest

from dure_mem.errors import (
    CommitRefusedError,
    ConnectionLostError,
    DureError,
    LockTimeoutError,
    StoreAccessError,
    StoreError,
    StoreUnavailableError,
    store_failure_error,
)

SEND_AGAIN = {
    "STORE_UNAVAILABLE": "the database is unavailable; the same call may be sent again",
    "LOCK_TIMEOUT": "a lock wait timed out; the same call may be sent again",
}


@pytest.mark.parametrize(
    ("failure", "code"),
    [
        (StoreUnavailableError("no database connection became free in time", retryable=True), "STORE_UNAVAILABLE"),
        (ConnectionLostError("the database connection was lost", retryable=True), "STORE_UNAVAILABLE"),
        (LockTimeoutError("a lock wait passed lock_timeout"), "LOCK_TIMEOUT"),
        (StoreUnavailableError("the connection pool is closed", retryable=False), None),
        (ConnectionLostError("the database connection was lost", retryable=False), None),
        (StoreError("the database refused the request (UndefinedTable)"), None),
        (StoreAccessError("the caller may not see this scope"), None),
        (CommitRefusedError("a failure inside the transaction was caught"), None),
    ],
    ids=[
        "pool-timeout",
        "lost-read",
        "lock-timeout",
        "pool-closed",
        "lost-write",
        "plain",
        "access",
        "commit-refused",
    ],
)
def test_only_a_failure_the_same_request_may_be_sent_again_after_gets_an_error(
    failure: StoreError, code: str | None
) -> None:
    error = store_failure_error(failure)
    if code is None:
        assert error is None
    else:
        assert isinstance(error, DureError)
        assert (error.error_code, error.message, error.envelope()["retryable"]) == (code, SEND_AGAIN[code], True)
