"""Applies the SQL files in sql/ in name order. Each file is written to be safe to run again (IF NOT EXISTS,
CREATE OR REPLACE), so there is no applied-versions table: running all of them is the upgrade."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import psycopg


def migration_files(sql_dir: Path) -> list[Path]:
    return sorted(sql_dir.glob("[0-9][0-9][0-9]_*.sql"))


def apply_migrations(conn: psycopg.Connection[Any], sql_dir: Path) -> list[str]:
    """Run every migration in one transaction as the connected role, which must be the table owner.
    Returns the file names applied."""
    files = migration_files(sql_dir)
    if not files:
        raise FileNotFoundError(f"no migrations in {sql_dir}")
    with conn.transaction():
        for path in files:
            conn.execute(path.read_bytes())
    return [p.name for p in files]
