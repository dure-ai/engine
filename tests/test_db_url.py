"""DbUrl parses a connection string once, tells whether libpq reads it as written, and shows it without the
password: a placeholder for a URL libpq may have split inside the password, and for one it cannot parse."""

import pytest
from psycopg import conninfo

from dure_mem.db_url import DbUrl
from tests.redaction import SECRET, assert_hidden

CLEAN = "postgresql://dure_migrator:s3cret-9q8w@db.internal:5432/dure"
SPLIT = "postgresql://app:pa@ss@db.internal:5432/dure"
AMBIGUOUS = "<ambiguous database url: percent-encode @, / and ? anywhere in the url>"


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
def test_db_url_hides_a_url_split_inside_the_password(url: str, fragment: str) -> None:
    # libpq puts part of the password in a field other than the password; checking that first keeps the case real.
    parts = conninfo.conninfo_to_dict(url)
    others = [str(value) for key, value in parts.items() if key != "password"]
    assert any(fragment in value for value in others)

    db_url = DbUrl(url)

    assert db_url.redacted() == AMBIGUOUS
    assert db_url.is_unambiguous is False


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
def test_db_url_shows_a_clean_url_without_its_password(url: str, expected: str) -> None:
    db_url = DbUrl(url)

    assert db_url.redacted() == expected
    assert db_url.is_unambiguous is True


@pytest.mark.parametrize(
    "url",
    ["postgresql://app:s3cret@[bad", "postgresql://localhost/%FF", "postgresql://app:%FF@localhost/dure"],
    ids=["bad-ipv6-host", "non-utf8-dbname", "non-utf8-password"],
)
def test_db_url_hides_an_unparseable_url(url: str) -> None:
    db_url = DbUrl(url)

    assert db_url.redacted() == "<unparseable database url>"
    assert db_url.is_unambiguous is False


def test_db_url_cannot_see_a_repeated_keyword_in_a_key_value_string() -> None:
    # A documented limit: libpq keeps the last of a repeated keyword, so text written after the password can
    # become the user name, and nothing in the parsed fields or the raw text tells it from a valid string.
    url = "host=127.0.0.1 user=dure_migrator password=abc user=SECRETPART dbname=dure"

    db_url = DbUrl(url)

    assert db_url.is_unambiguous is True
    assert db_url.redacted() == "SECRETPART@127.0.0.1:/dure"


def test_db_url_repr_hides_the_password() -> None:
    assert repr(DbUrl(CLEAN)) == "DbUrl('dure_migrator@db.internal:5432/dure')"


def test_db_url_repr_hides_a_url_split_inside_the_password() -> None:
    assert repr(DbUrl(SPLIT)) == f"DbUrl({AMBIGUOUS!r})"


def test_db_url_repr_hides_a_password_that_is_not_utf8() -> None:
    # The driver fails to decode %FF with a UnicodeDecodeError whose .object holds the password bytes.
    url = f"postgresql://dure_app:%FF{SECRET}@127.0.0.1:5432/dure"
    with pytest.raises(UnicodeDecodeError) as raw:
        _ = conninfo.conninfo_to_dict(url)
    assert SECRET.encode() in bytes(raw.value.object)

    db_url = DbUrl(url)

    assert repr(db_url) == "DbUrl('<unparseable database url>')"
    assert_hidden(repr(db_url), str(db_url), db_url.redacted())
