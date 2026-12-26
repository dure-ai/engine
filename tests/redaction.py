"""What the password tests share: the password they plant, and the check that it is shown nowhere."""

import traceback

SECRET = "s3cret-Pa55word-xyz"


def error_texts(error: BaseException) -> tuple[str, str, str]:
    """Where an error is shown: its str, its repr and its traceback. The traceback also prints the error's cause, and
    its context unless that was suppressed with `from None`."""
    return str(error), repr(error), "".join(traceback.format_exception(error))


def assert_hidden(*texts: str) -> None:
    """None of texts holds SECRET. A call with no texts fails: it would pass without having looked anywhere."""
    assert texts
    for text in texts:
        assert SECRET not in text
