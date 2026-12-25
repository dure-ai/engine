"""DbUnderTest.query and DbUnderTest.execute: one statement as the migration role, in a session of its own."""

import psycopg
import pytest
from psycopg import sql

from tests.db import DbUnderTest


def test_query_returns_every_row_of_the_statement(fresh_db: DbUnderTest) -> None:
    assert fresh_db.query("SELECT n, n * 2 FROM generate_series(1, 3) AS n ORDER BY n") == [(1, 2), (2, 4), (3, 6)]


def test_query_binds_its_parameters(fresh_db: DbUnderTest) -> None:
    assert fresh_db.query("SELECT %s::text, %s::int", "it's", 7) == [("it's", 7)]


def test_query_takes_a_composed_statement(fresh_db: DbUnderTest) -> None:
    statement = sql.SQL("SELECT count(*) FROM {}").format(sql.Identifier("principals"))

    assert fresh_db.query(statement) == [(0,)]


def test_query_runs_as_the_migration_role_not_as_the_app_role(fresh_db: DbUnderTest) -> None:
    with psycopg.connect(fresh_db.migrator_url) as conn:
        migration_role = conn.execute("SELECT current_user::text").fetchall()

    assert fresh_db.query("SELECT current_user::text") == migration_role
    assert migration_role != [("dure_app",)]


def test_query_commits_what_its_statement_wrote(fresh_db: DbUnderTest) -> None:
    returned = fresh_db.query(
        "INSERT INTO principals (org_id, principal_id, team_id, role) VALUES ('o', 'p', 't', %s) RETURNING role",
        "member",
    )

    assert returned == [("member",)]
    assert fresh_db.query("SELECT role FROM principals") == [("member",)]


def test_execute_commits_a_statement_that_returns_no_rows(fresh_db: DbUnderTest) -> None:
    fresh_db.execute("INSERT INTO principals (org_id, principal_id, team_id, role) VALUES ('o', %s, 't', 'admin')", "p")

    assert fresh_db.query("SELECT principal_id, role FROM principals") == [("p", "admin")]


def test_a_statement_the_database_refuses_raises_the_drivers_error(fresh_db: DbUnderTest) -> None:
    with pytest.raises(psycopg.errors.UndefinedTable):
        fresh_db.execute("DELETE FROM no_such_table")
