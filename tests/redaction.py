"""What the password tests share: the password they plant, and the check that it is shown nowhere."""

import traceback

SECRET = "s3cret-Pa55word-xyz"


def error_texts(error: BaseException) -> tuple[str, str, str]:
    """Where an error is shown: its str, its repr and its traceback, which also prints its cause and context."""
    return str(error), repr(error), "".join(traceback.format_exception(error))


def assert_hidden(*texts: str) -> None:
    """None of texts holds SECRET."""
    for text in texts:
        assert SECRET not in text
