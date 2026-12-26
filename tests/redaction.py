"""What the tests that keep a secret or a row out of sight share: the password the password tests plant, and where an
error or a log record could show either."""

import logging
import traceback
from collections.abc import Iterable, Iterator

SECRET = "s3cret-Pa55word-xyz"


def error_texts(error: BaseException) -> tuple[str, str, str]:
    """Where an error is shown: its str, its repr and its traceback. The traceback also prints the error's cause, and
    its context unless that was suppressed with `from None`."""
    return str(error), repr(error), "".join(traceback.format_exception(error))


def linked(error: BaseException) -> Iterator[BaseException]:
    """Every error reachable from error through __cause__ or __context__, a context suppressed with `from None`
    included: error_texts does not show that one, and a handler that walks the chain itself finds it."""
    for link in (error.__cause__, error.__context__):
        if link is not None:
            yield link
            yield from linked(link)


def written(records: Iterable[logging.LogRecord]) -> list[str]:
    """Each record as a handler writes it: the message, then the traceback with its whole chain."""
    formatter = logging.Formatter()
    return [formatter.format(record) for record in records]


def assert_hidden(*texts: str) -> None:
    """None of texts holds SECRET. A call with no texts fails: it would pass without having looked anywhere."""
    assert texts
    for text in texts:
        assert SECRET not in text
