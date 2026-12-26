"""dure-serve's logging configuration: one handler on the root logger with the engine's format, whatever a library
configures later; libraries at WARNING and the engine at its own level; the request id on every line."""

import logging
import re
import sys
from typing import TextIO, cast

import pytest

from dure_mem.adapters.mcp.entry import DureMCPServer
from dure_mem.adapters.mcp.server import configure_logging, set_log_level
from dure_mem.ports.request_id import REQUEST_ID
from tests.auth_world import MemoryAudit
from tests.logging_state import ENGINE_FORMAT, LOG_TIME, SAMPLE_ID, root_handler_formats, root_without_handlers


def test_the_mcp_sdk_alone_would_put_its_own_format_on_an_unconfigured_root() -> None:
    """The hazard the configuration is there for: building the server configures a root logger that has no handler."""
    with root_without_handlers():
        _ = DureMCPServer(MemoryAudit())
        formats = root_handler_formats()
    assert formats == ["%(message)s"]


def test_after_setup_the_root_has_one_handler_with_the_engines_format() -> None:
    configure_logging()
    assert root_handler_formats() == [ENGINE_FORMAT]


def test_the_handler_writes_to_standard_error() -> None:
    configure_logging()
    (handler,) = logging.getLogger().handlers
    assert isinstance(handler, logging.StreamHandler)
    assert cast("logging.StreamHandler[TextIO]", handler).stream is sys.stderr


def test_setup_replaces_a_handler_that_was_there_before() -> None:
    with root_without_handlers():
        logging.basicConfig(format="%(message)s")
        configure_logging()
        formats = root_handler_formats()
    assert formats == [ENGINE_FORMAT]


def test_building_the_server_after_setup_leaves_the_one_handler_and_its_format() -> None:
    configure_logging()
    _ = DureMCPServer(MemoryAudit())
    assert root_handler_formats() == [ENGINE_FORMAT]


def test_building_the_server_after_setup_leaves_the_root_level() -> None:
    configure_logging()
    _ = DureMCPServer(MemoryAudit())
    assert logging.getLogger().level == logging.WARNING


def test_setup_twice_still_leaves_one_handler() -> None:
    configure_logging()
    configure_logging()
    assert root_handler_formats() == [ENGINE_FORMAT]


def test_the_root_is_at_warning_and_the_engine_at_info_after_setup() -> None:
    configure_logging()
    assert (logging.getLogger().level, logging.getLogger("dure_mem").level) == (logging.WARNING, logging.INFO)


@pytest.mark.parametrize(
    ("level", "number"),
    [("DEBUG", 10), ("INFO", 20), ("WARNING", 30), ("ERROR", 40), ("CRITICAL", 50)],
    ids=["debug", "info", "warning", "error", "critical"],
)
def test_the_log_level_sets_the_engine_and_the_http_server_but_not_the_root(level: str, number: int) -> None:
    configure_logging()
    set_log_level(level)  # pyright: ignore[reportArgumentType] - each parameter is one of the level names
    levels = [logging.getLogger(name).level for name in ("dure_mem", "uvicorn", "")]
    assert levels == [number, number, logging.WARNING]


@pytest.mark.parametrize("library", ["mcp.server.streamable_http_manager", "httpx2", "httpx"])
def test_a_librarys_info_record_is_not_written_at_the_default_level(
    capsys: pytest.CaptureFixture[str], library: str
) -> None:
    configure_logging()
    logging.getLogger(library).info("Terminating session: None")
    assert capsys.readouterr().err == ""


def test_a_librarys_warning_is_written(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging()
    logging.getLogger("mcp.server.lowlevel").warning("a library warning")
    assert re.fullmatch(LOG_TIME + r" WARNING mcp\.server\.lowlevel \[-\]: a library warning\n", capsys.readouterr().err)


def test_an_engine_info_record_is_written_at_the_default_level(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging()
    logging.getLogger("dure_mem.infra.postgres.pool").info("the pool is open")
    line = capsys.readouterr().err
    assert re.fullmatch(LOG_TIME + r" INFO dure_mem\.infra\.postgres\.pool \[-\]: the pool is open\n", line)


def test_an_engine_debug_record_is_written_only_at_debug(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging()
    logging.getLogger("dure_mem.app.ingest_service").debug("before")
    set_log_level("DEBUG")
    logging.getLogger("dure_mem.app.ingest_service").debug("after")
    assert capsys.readouterr().err.splitlines()[0].endswith("DEBUG dure_mem.app.ingest_service [-]: after")


def test_the_http_servers_lines_go_through_the_same_handler(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging()
    logging.getLogger("uvicorn.error").info("Application startup complete.")
    line = capsys.readouterr().err
    assert re.fullmatch(LOG_TIME + r" INFO uvicorn\.error \[-\]: Application startup complete\.\n", line)


@pytest.mark.parametrize(
    "logger_name",
    ["dure_mem.infra.postgres.session", "dure_mem.security", "uvicorn.error", "mcp.server.lowlevel", "asyncio"],
)
def test_a_record_from_a_child_logger_carries_the_request_id(
    capsys: pytest.CaptureFixture[str], logger_name: str
) -> None:
    """The record reaches the root's handler by propagation, which skips a filter set on the root logger itself."""
    configure_logging()
    token = REQUEST_ID.set(SAMPLE_ID)
    try:
        logging.getLogger(logger_name).warning("in a request")
    finally:
        REQUEST_ID.reset(token)
    assert capsys.readouterr().err.endswith(f" WARNING {logger_name} [{SAMPLE_ID}]: in a request\n")


def test_a_filter_on_the_root_logger_would_miss_a_child_loggers_record() -> None:
    """Why the id is added on the handler: logging applies a logger's filters only to records logged on that logger."""
    seen: list[str] = []

    def note(record: logging.LogRecord) -> bool:
        seen.append(record.name)
        return True

    root = logging.getLogger()
    root.addFilter(note)
    try:
        logging.getLogger("dure_mem.infra.postgres.session").warning("from a child")
        root.warning("from the root")
    finally:
        root.removeFilter(note)
    assert seen == ["root"]


def test_a_line_outside_any_request_has_a_dash_for_the_id(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging()
    logging.getLogger("dure_mem.adapters.mcp.server").warning("at startup")
    assert capsys.readouterr().err.endswith(" WARNING dure_mem.adapters.mcp.server [-]: at startup\n")


def test_a_traceback_is_written_through_the_same_handler(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging()
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        logging.getLogger("uvicorn.error").exception("Exception in ASGI application")
    first, *rest = capsys.readouterr().err.splitlines()
    assert re.fullmatch(LOG_TIME + r" ERROR uvicorn\.error \[-\]: Exception in ASGI application", first)
    assert rest[-1] == "RuntimeError: boom"


def test_a_record_the_filter_did_not_see_is_written_with_a_dash_not_refused() -> None:
    configure_logging()
    (handler,) = logging.getLogger().handlers
    record = logging.LogRecord("dure_mem.some", logging.WARNING, __file__, 1, "made elsewhere", None, None)
    assert handler.format(record).endswith(" WARNING dure_mem.some [-]: made elsewhere")
