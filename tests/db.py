"""Shared test helpers for the database tests. Fixtures that use them live in conftest.py."""

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import psycopg
from psycopg import conninfo, sql

from dure_mem.infra.postgres.migrate import apply_migrations
from tests.admin_server import AdminServer

SQL_DIR = Path(__file__).resolve().parents[1] / "sql"

# A statement a test runs: text it wrote or built, or one composed with psycopg.sql.
type Statement = str | sql.SQL | sql.Composed


@dataclass(frozen=True)
class DbUnderTest:
    """One test's database, with the URL of each role, and the one-statement queries a test checks or arranges it
    with."""

    name: str
    migrator_url: str
    app_url: str

    def query(self, statement: Statement, *params: object) -> list[tuple[object, ...]]:
        """The rows of one statement, run as the migration role in a session of its own and committed."""
        with self._migrator_session() as conn:
            return conn.execute(self._query_text(statement), params).fetchall()

    def execute(self, statement: Statement, *params: object) -> None:
        """query, for a statement that returns no rows."""
        with self._migrator_session() as conn:
            _ = conn.execute(self._query_text(statement), params)

    def _migrator_session(self) -> psycopg.Connection:
        return psycopg.connect(self.migrator_url, autocommit=True)

    @staticmethod
    def _query_text(statement: Statement) -> bytes | sql.SQL | sql.Composed:
        # psycopg types query text as LiteralString; a statement a test builds is any str, so it goes as bytes.
        return statement.encode() if isinstance(statement, str) else statement


def with_db(url: str, dbname: str, **override: str) -> str:
    return conninfo.make_conninfo(url, dbname=dbname, **override)


@contextmanager
def temporary_database(server: AdminServer, name: str, template: str | None = None) -> Generator[str]:
    """Create the database and drop it on the way out, also when the body raised. Both statements run on
    connections the server has checked, so nothing is created or dropped on a server it does not allow. A drop
    refused that way leaves the database where it was created, and its failure is the one reported, also when
    the body had raised."""
    create = sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name))
    if template is not None:
        create = sql.SQL("{} TEMPLATE {}").format(create, sql.Identifier(template))
    with server.connection() as conn:
        _ = conn.execute(create)
    try:
        yield name
    finally:
        with server.connection() as conn:
            _ = conn.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name)))


def build_template(server: AdminServer, name: str, app_password: str) -> None:
    """Applies sql/ to the database and sets dure_app's password, which changes the role for the whole server. So
    it runs on a connection the server has checked."""
    with server.connection(name) as conn:
        apply_migrations(conn, SQL_DIR)
        _ = conn.execute(sql.SQL("ALTER ROLE dure_app PASSWORD {}").format(sql.Literal(app_password)))


def principal_insert(role: str) -> sql.Composed:
    """Insert principal p of team t in org o."""
    return sql.SQL("INSERT INTO principals (org_id, principal_id, team_id, role) VALUES ('o', 'p', 't', {})").format(
        sql.Literal(role)
    )


def api_token_insert(kind: str) -> sql.Composed:
    """Insert token t for principal p in org o."""
    return sql.SQL(
        "INSERT INTO api_tokens (token_id, token_hash, org_id, principal_id, kind, scopes, created_by)"
        " VALUES ('t', '\\x00', 'o', 'p', {}, '{{memory:read}}', 'x')"
    ).format(sql.Literal(kind))
