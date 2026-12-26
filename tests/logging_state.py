"""What the tests of dure-serve's logging share: the format they expect, and the undoing of what the configuration
leaves behind, so a test that configures logging, or runs dure-serve's main, does not change what the tests after it
see. conftest.py does the undoing around every test.

The configuration replaces the root logger's handlers, pytest's capture handlers among them, so inside such a test
caplog sees nothing from the moment logging is configured: the test reads the engine's own handler, which writes to
standard error, through capsys.
"""

import logging
from collections.abc import Generator
from contextlib import contextmanager

ENGINE_FORMAT = "%(asctime)s %(levelname)s %(name)s [%(request_id)s]: %(message)s"
# The time at the start of a line, as a pattern.
LOG_TIME = r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3}"
# An id in the form the reverse proxy sends.
SAMPLE_ID = "0123456789abcdef0123456789abcdef"
# The loggers the configuration sets a level on, and those uvicorn sets one on when it is given a log level.
_LEVELLED = ("", "dure_mem", "uvicorn", "uvicorn.error", "uvicorn.access", "uvicorn.asgi")


def root_handler_formats() -> list[str | None]:
    return [None if h.formatter is None else h.formatter._fmt for h in logging.getLogger().handlers]


@contextmanager
def engine_logging_undone() -> Generator[None]:
    """Afterwards every handler that was put on the root logger inside is off it, and the levels the configuration
    sets are back. A handler the configuration took off is not put back: around a whole test the only ones are
    pytest's, which it adds again for each phase of a test."""
    root = logging.getLogger()
    handlers_before = list(root.handlers)
    levels = {name: logging.getLogger(name).level for name in _LEVELLED}
    try:
        yield
    finally:
        for handler in [handler for handler in root.handlers if handler not in handlers_before]:
            root.removeHandler(handler)
        for name, level in levels.items():
            logging.getLogger(name).setLevel(level)


@contextmanager
def root_without_handlers() -> Generator[None]:
    """The root logger as a fresh process has it, with no handler, and what was on it put back afterwards."""
    root = logging.getLogger()
    handlers = list(root.handlers)
    for handler in handlers:
        root.removeHandler(handler)
    try:
        yield
    finally:
        for handler in list(root.handlers):
            root.removeHandler(handler)
        for handler in handlers:
            root.addHandler(handler)
