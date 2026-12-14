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
        # More than one @.
        ("postgresql://app:pa@ss@db.internal:5432/dure", "ss"),
        ("postgresql://app:pa@s3cret:9876@db.internal/dure?port=5432", "s3cret"),
        # A / before the @.
        ("postgresql://app:12/ss@db.internal:5432/dure", "12"),
        ("postgresql://app:9876/s3cret@db.internal:5432/?dbname=dure", "9876"),
        ("postgresql://app:8080/s3cret?password=x@db.internal:5432/dure", "s3cret"),
        # A ? before the @.
        ("postgresql://db.internal?user=app&password=s3cret@123", "s3cret"),
        # A port that is not digits.
        ("postgresql://app:secret", "secret"),
        ("postgresql://app:s3cret/dure", "s3cret"),
        ("postgresql://app:pa/ss?host=db.internal", "pa"),
        # More than one of the above.
        ("postgresql://app:pa/ss@db.internal:5432/dure", "pa"),
        ("postgresql://app:pa/s3cret@db.internal:5432/?dbname=dure", "pa"),
    ],
    ids=[
        "two-at-signs",
        "two-at-signs-port-overwritten",
        "slash-after-digits",
        "slash-dbname-overwritten",
        "slash-password-parameter",
        "query-before-at-sign",
        "no-at-sign",
        "no-at-sign-with-dbname",
        "no-at-sign-host-parameter",
        "slash",
        "slash-port-and-dbname",
    ],
)
def test_redact_url_hides_a_url_split_inside_the_password(url: str, fragment: str) -> None:
    # libpq puts part of the password in a field other than the password; checking that first keeps the case real.
    parts = conninfo.conninfo_to_dict(url)
    others = [str(value) for key, value in parts.items() if key != "password"]
    assert any(fragment in value for value in others)

    assert redact_url(url) == AMBIGUOUS


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("postgresql://app:pa:ss@db.internal:5432/dure", "app@db.internal:5432/dure"),
        ("postgresql://app:pa%40s%2Fs@db.internal:5432/dure", "app@db.internal:5432/dure"),
        ("postgresql://app%40corp:s3cret@db.internal/dure", "app@corp@db.internal:/dure"),
        ("postgres://app:s3cret@db.internal/dure", "app@db.internal:/dure"),
        ("postgresql://app:s3cret@[2001:db8::1]:5432/dure", "app@2001:db8::1:5432/dure"),
        ("postgresql://app:s3cret@db1:5432,db2:/dure", "app@db1,db2:5432,/dure"),
        ("postgresql://app:s3cret@%2Fvar%2Frun%2Fpostgresql/dure", "app@/var/run/postgresql:/dure"),
        ("postgresql:///dure?host=/var/run/postgresql&user=app&password=s3cret", "app@/var/run/postgresql:/dure"),
        ("host=/var/run/postgresql user=app password=s3cret dbname=dure", "app@/var/run/postgresql:/dure"),
        ("host=db.internal user=app@corp password=s3cret dbname=dure", "app@corp@db.internal:/dure"),
    ],
    ids=[
        "colon-in-password",
        "escaped-password",
        "escaped-at-sign-in-user",
        "short-prefix",
        "ipv6-host",
        "two-hosts",
        "socket-dir-url",
        "socket-dir-parameter",
        "socket-dir-keywords",
        "at-sign-in-keyword-user",
    ],
)
def test_redact_url_shows_a_clean_url_without_its_password(url: str, expected: str) -> None:
    assert redact_url(url) == expected


def test_redact_url_hides_an_unparseable_url() -> None:
    assert redact_url("postgresql://app:s3cret@[bad") == "<unparseable database url>"


def test_settings_repr_hides_a_url_split_inside_the_password() -> None:
    settings = DbSettings(app_url="postgresql://app:pa@ss@db.internal:5432/dure")

    assert repr(settings) == f"DbSettings(app_url={AMBIGUOUS!r})"
