"""A token's state, decided on its record with one clock, the SQL form of "active" that must agree with it, and the
one list of api_tokens columns its readers select."""

from dataclasses import fields
from datetime import UTC, datetime, timedelta
from typing import get_type_hints

import psycopg
import pytest
from psycopg import sql

from dure_mem.infra.postgres.operator_registry import ACTIVE
from dure_mem.infra.postgres.token_store import token_columns
from dure_mem.ports.tokens import TokenColumns, TokenRecord, TokenState
from tests.db import DbUnderTest

NOW = datetime(2026, 12, 22, 9, 0, tzinfo=UTC)
HOUR = timedelta(hours=1)


def record(*, expires_at: datetime | None = None, revoked_at: datetime | None = None) -> TokenRecord:
    return TokenRecord(
        token_id="tok-1",
        org_id="acme",
        principal_id="bob",
        kind="agent",
        scopes=frozenset({"memory:read"}),
        expires_at=expires_at,
        revoked_at=revoked_at,
        last_used_at=None,
        created_by="dure_migrator",
        created_at=NOW - 24 * HOUR,
    )


# (expires_at, revoked_at) relative to now, and the state at now. Shared with the SQL contract below.
CASES: dict[str, tuple[timedelta | None, timedelta | None, TokenState]] = {
    "no-expiry": (None, None, "active"),
    "future-expiry": (HOUR, None, "active"),
    "past-expiry": (-HOUR, None, "expired"),
    "expires-now": (timedelta(0), None, "expired"),
    "revoked": (None, -HOUR, "revoked"),
    "revoked-and-expired": (-HOUR, -HOUR, "revoked"),
    "revoked-before-a-future-expiry": (HOUR, -HOUR, "revoked"),
}


def at(now: datetime, offset: timedelta | None) -> datetime | None:
    return None if offset is None else now + offset


@pytest.mark.parametrize(("expires", "revoked", "state"), CASES.values(), ids=CASES.keys())
def test_a_tokens_state_is_decided_on_its_record(
    expires: timedelta | None, revoked: timedelta | None, state: TokenState
) -> None:
    assert record(expires_at=at(NOW, expires), revoked_at=at(NOW, revoked)).state_at(NOW) == state


def test_an_expiry_without_a_time_zone_counts_as_expired() -> None:
    naive = datetime(2030, 1, 1)  # cannot be compared with an aware clock
    assert record(expires_at=naive).state_at(NOW) == "expired"


@pytest.mark.parametrize(("expires", "revoked", "state"), CASES.values(), ids=CASES.keys())
def test_the_sql_active_condition_agrees_with_state_at(
    fresh_db: DbUnderTest, expires: timedelta | None, revoked: timedelta | None, state: TokenState
) -> None:
    """ACTIVE reads the database's now(); the case's times are built from that same now() in one statement, so
    the two judge the same instant."""
    query = sql.SQL(
        "SELECT now(), ({active}) FROM (SELECT now() + %(expires)s AS expires_at, now() + %(revoked)s AS revoked_at) t"
    ).format(active=ACTIVE)
    with psycopg.connect(fresh_db.migrator_url) as conn:
        row = conn.execute(query, {"expires": expires, "revoked": revoked}).fetchone()
    assert row is not None
    now, active = row
    assert isinstance(now, datetime)
    assert active == (record(expires_at=at(now, expires), revoked_at=at(now, revoked)).state_at(now) == "active")
    assert active == (state == "active")


def test_the_token_columns_are_the_api_tokens_columns_but_the_digest(fresh_db: DbUnderTest) -> None:
    with psycopg.connect(fresh_db.migrator_url) as conn:
        rows = conn.execute(
            "SELECT column_name FROM information_schema.columns WHERE table_name = 'api_tokens'"
        ).fetchall()
        selected = token_columns("api_tokens").as_string(conn)
    assert {name for (name,) in rows} - {"token_hash"} == {
        "token_id",
        "org_id",
        "principal_id",
        "kind",
        "scopes",
        "expires_at",
        "revoked_at",
        "last_used_at",
        "created_by",
        "created_at",
    }
    assert selected == (
        '"api_tokens"."token_id", "api_tokens"."org_id", "api_tokens"."principal_id", "api_tokens"."kind",'
        ' "api_tokens"."scopes", "api_tokens"."expires_at", "api_tokens"."revoked_at", "api_tokens"."last_used_at",'
        ' "api_tokens"."created_by", "api_tokens"."created_at"'
    )


def test_a_token_record_has_a_field_for_each_column_it_is_read_from() -> None:
    """TokenColumns is what the readers select and TokenRecord what they build: a column added to one and not the
    other fails here, including one from_row would drop."""
    assert list(get_type_hints(TokenColumns)) == [field.name for field in fields(TokenRecord)]
