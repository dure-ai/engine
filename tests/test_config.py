"""The settings objects refuse an empty database URL, however it was given, and hide its password."""

from __future__ import annotations

import pytest
from psycopg import conninfo

from dure_mem.config import DbSettings, OperatorSettings, redact_url


def test_settings_refuse_an_empty_url() -> None:
    with pytest.raises(ValueError, match="DURE_DB_URL"):
        DbSettings(app_url="")


@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
def test_from_env_refuses_a_missing_url(monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv("DURE_DB_URL", raising=False)
    else:
        monkeypatch.setenv("DURE_DB_URL", value)
    with pytest.raises(ValueError, match="DURE_DB_URL"):
        DbSettings.from_env()


def test_operator_settings_refuse_an_empty_url() -> None:
    with pytest.raises(ValueError, match="DURE_MIGRATOR_DB_URL"):
        OperatorSettings(migrator_url="")


@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
def test_operator_from_env_refuses_a_missing_url(monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv("DURE_MIGRATOR_DB_URL", raising=False)
    else:
        monkeypatch.setenv("DURE_MIGRATOR_DB_URL", value)
    with pytest.raises(ValueError, match="DURE_MIGRATOR_DB_URL"):
        OperatorSettings.from_env()


def test_operator_settings_repr_hides_the_password() -> None:
    settings = OperatorSettings(migrator_url="postgresql://dure_migrator:s3cret-9q8w@db.internal:5432/dure")
    assert repr(settings) == "OperatorSettings(migrator_url='dure_migrator@db.internal:5432/dure')"


AMBIGUOUS = "<ambiguous database url: percent-encode special characters in the user and password>"


@pytest.mark.parametrize(
    ("url", "fragment"),
    [
        ("postgresql://app:pa@ss@db.internal:5432/dure", "ss"),
        ("postgresql://app:pa/ss@db.internal:5432/dure", "pa"),
        ("postgresql://app:12/ss@db.internal:5432/dure", "12"),
        ("postgresql://app:pa@ss@/dure", "ss"),
        ("postgresql://app:pa@ss?options=x@db.internal/dure", "ss"),
    ],
    ids=["at-sign", "slash", "slash-after-digits", "at-sign-no-host", "at-sign-then-query"],
)
def test_redact_url_hides_a_url_split_inside_the_password(url: str, fragment: str) -> None:
    # libpq puts part of the password in a field that would be shown; checking that first keeps the case real.
    parts = conninfo.conninfo_to_dict(url)
    shown = [str(value) for key, value in parts.items() if key in ("user", "host", "port", "dbname")]
    assert any(fragment in value for value in shown)

    assert redact_url(url) == AMBIGUOUS


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("postgresql://app:pa:ss@db.internal:5432/dure", "app@db.internal:5432/dure"),
        ("postgresql://app:pa%40s%2Fs@db.internal:5432/dure", "app@db.internal:5432/dure"),
        ("postgresql://app:s3cret@[2001:db8::1]:5432/dure", "app@2001:db8::1:5432/dure"),
        ("postgresql://app:s3cret@%2Fvar%2Frun%2Fpostgresql/dure", "app@/var/run/postgresql:/dure"),
        ("host=/var/run/postgresql user=app password=s3cret dbname=dure", "app@/var/run/postgresql:/dure"),
    ],
    ids=["colon-in-password", "escaped-password", "ipv6-host", "socket-dir-url", "socket-dir-keywords"],
)
def test_redact_url_shows_a_clean_url_without_its_password(url: str, expected: str) -> None:
    assert redact_url(url) == expected


def test_redact_url_hides_an_escaped_at_sign_in_the_user() -> None:
    # After decoding it looks the same as a split URL, so it is hidden too.
    assert redact_url("postgresql://app%40corp:s3cret@db.internal/dure") == AMBIGUOUS


def test_redact_url_hides_an_unparseable_url() -> None:
    assert redact_url("postgresql://app:s3cret@[bad") == "<unparseable database url>"


def test_settings_repr_hides_a_url_split_inside_the_password() -> None:
    settings = DbSettings(app_url="postgresql://app:pa@ss@db.internal:5432/dure")

    assert repr(settings) == f"DbSettings(app_url={AMBIGUOUS!r})"
