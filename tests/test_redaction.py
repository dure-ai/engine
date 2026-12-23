"""The helpers the password tests share: where an error is shown, and the check that the secret is in none of it."""

import pytest

from tests.redaction import SECRET, assert_hidden, error_texts


def raised(message: str, *, cause: Exception | None = None) -> ValueError:
    try:
        raise ValueError(message) from cause
    except ValueError as error:
        return error


def test_an_error_is_shown_as_its_str_its_repr_and_its_traceback() -> None:
    text, shown_repr, trace = error_texts(raised("cannot connect"))

    assert (text, shown_repr) == ("cannot connect", "ValueError('cannot connect')")
    assert trace.startswith("Traceback (most recent call last):")
    assert trace.endswith("ValueError: cannot connect\n")


def test_the_traceback_of_an_error_includes_its_cause() -> None:
    _, _, trace = error_texts(raised("cannot connect", cause=RuntimeError("the driver said more")))

    assert "RuntimeError: the driver said more" in trace


def test_texts_without_the_secret_pass() -> None:
    assert_hidden("cannot connect to dure_app@db.internal:5432/dure", "")


def test_a_check_of_no_texts_fails_instead_of_passing_unseen() -> None:
    with pytest.raises(AssertionError):
        assert_hidden()


def test_a_text_that_holds_the_secret_fails() -> None:
    with pytest.raises(AssertionError):
        assert_hidden("clean", f"password={SECRET}")


def test_a_secret_left_only_in_the_cause_is_found() -> None:
    error = raised("cannot connect", cause=RuntimeError(f"password={SECRET}"))

    with pytest.raises(AssertionError):
        assert_hidden(*error_texts(error))
