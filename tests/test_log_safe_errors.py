"""The error types whose message may be written to the log as it is: errors.LogSafeError and its subclasses.

A type belongs there only when every place that raises it builds the message from fixed text plus codes and
identifiers. No test can check that of the raisers; a reviewer does. What the first test here does is fail when a type
joins the family, until the type is added to LOG_SAFE, so the addition is a line in a diff that someone reads.
"""

import pytest

from dure_mem import errors
from dure_mem.errors import LogSafeError

LOG_SAFE = {"DbRoleError", "NoTimeForCallError"}


def log_safe_types() -> set[str]:
    found: set[str] = set()
    pending = [LogSafeError]
    while pending:
        for sub in pending.pop().__subclasses__():
            found.add(sub.__name__)
            pending.append(sub)
    return found


def test_the_error_types_whose_message_may_be_logged_are_exactly_these() -> None:
    assert log_safe_types() == LOG_SAFE


@pytest.mark.parametrize(
    "name",
    ["StoreError", "StoreUnavailableError", "DbConnectError", "LlmUnavailableError", "DureError"],
)
def test_an_error_that_can_carry_other_text_is_not_log_safe(name: str) -> None:
    """A store error can have the driver's error, which quotes row values, as its cause; a connect error's message
    ends with the driver's own; an LLM failure's detail and a tool error's message are free text."""
    assert not issubclass(getattr(errors, name), LogSafeError)
