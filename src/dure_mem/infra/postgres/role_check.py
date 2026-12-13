"""verify_db_role: the startup check that the runtime role is the restricted dure_app role (12.5, contract test 7).

It checks effective privileges through has_*_privilege, so a column-level grant counts the same as a
table grant. has_*_privilege does not see privileges a NOINHERIT role (dure_app is one) can reach with
SET ROLE, so any role membership is reported as a problem on its own.
"""

from __future__ import annotations

from typing import Any

import psycopg

from dure_mem.errors import DbRoleError

# Append-only ledgers: the app inserts rows but never changes or removes them.
APPEND_ONLY_TABLES = ("releases", "decision_records", "decision_audit_log", "deletion_receipts")

_ROLE_ATTRIBUTES = ("rolsuper", "rolcreatedb", "rolcreaterole", "rolbypassrls")


def verify_db_role(conn: psycopg.Connection[Any]) -> None:
    """Raise DbRoleError listing every problem, or return if the connected role is safe to serve requests."""
    problems: list[str] = []

    row = conn.execute(
        "SELECT rolsuper, rolcreatedb, rolcreaterole, rolbypassrls FROM pg_roles WHERE rolname = current_user"
    ).fetchone()
    if row is None:
        raise DbRoleError(["current role not found in pg_roles"])
    problems += [name.removeprefix("rol") for name, value in zip(_ROLE_ATTRIBUTES, row, strict=True) if value]

    members = conn.execute(
        "SELECT r.rolname FROM pg_auth_members m JOIN pg_roles r ON r.oid = m.roleid"
        " WHERE m.member = (SELECT oid FROM pg_roles WHERE rolname = current_user) ORDER BY r.rolname"
    ).fetchall()
    problems += [f"member of {name}" for (name,) in members]

    missing = [
        f"table {table} is missing"
        for table in (*APPEND_ONLY_TABLES, "api_tokens", "principals")
        if conn.execute("SELECT to_regclass(%s)", (f"public.{table}",)).fetchone() == (None,)
    ]
    if missing:
        raise DbRoleError(problems + missing)

    for table in APPEND_ONLY_TABLES:
        problems += _table_privileges(conn, table, ("DELETE", "TRUNCATE"))
        problems += _updatable_columns(conn, table, allowed=())

    problems += _table_privileges(conn, "api_tokens", ("INSERT", "DELETE", "TRUNCATE"))
    problems += _updatable_columns(conn, "api_tokens", allowed=("last_used_at",))

    problems += _table_privileges(conn, "principals", ("INSERT", "DELETE", "TRUNCATE"))
    problems += _updatable_columns(conn, "principals", allowed=())

    if problems:
        raise DbRoleError(problems)


def _table_privileges(conn: psycopg.Connection[Any], table: str, privileges: tuple[str, ...]) -> list[str]:
    found: list[str] = []
    for privilege in privileges:
        row = conn.execute(
            "SELECT has_table_privilege(current_user, %s, %s)", (f"public.{table}", privilege)
        ).fetchone()
        if row is not None and row[0]:
            found.append(f"{privilege} on {table}")
    return found


def _updatable_columns(conn: psycopg.Connection[Any], table: str, allowed: tuple[str, ...]) -> list[str]:
    # A table-level UPDATE grant shows up on every column, so this also catches it.
    rows = conn.execute(
        """
        SELECT a.attname FROM pg_attribute a
         WHERE a.attrelid = %s::regclass AND a.attnum > 0 AND NOT a.attisdropped
           AND NOT (a.attname = ANY(%s))
           AND has_column_privilege(current_user, a.attrelid, a.attnum, 'UPDATE')
         ORDER BY a.attnum
        """,
        (f"public.{table}", list(allowed)),
    ).fetchall()
    return [f"UPDATE ({row[0]}) on {table}" for row in rows]
