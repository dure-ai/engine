"""store_failure_code: the one rule for which store failures a caller may send again, at every request boundary."""

import pytest

from dure_mem.errors import (
    CommitRefusedError,
    ConnectionLostError,
    ErrorCode,
    LockTimeoutError,
    StoreAccessError,
    StoreError,
    StoreUnavailableError,
    store_failure_code,
)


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
def test_only_a_failure_the_same_request_may_be_sent_again_after_gets_a_code(
    failure: StoreError, code: ErrorCode | None
) -> None:
    assert store_failure_code(failure) == code
