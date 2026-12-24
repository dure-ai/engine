"""Reads migration 001 as text, so a test can compare a closed list in the code with the CHECK that stores it."""

import re

from tests.db import SQL_DIR


def sql_check_values(table: str, column: str) -> set[str]:
    """The values a CHECK (column IN (...)) on the table's column allows, read from migration 001.

    It reads text, not SQL, so it has two limits. It sees migration 001 only: a value a later migration adds to a
    CHECK is not found. And it takes a table to end at the first line that is exactly `);`, as every table in 001
    does: a table that ended another way would be read together with the one after it.
    """
    sql = (SQL_DIR / "001_init_v0_1.sql").read_text(encoding="utf-8")
    # Up to the statement's closing line, so a column of the same name in a later table is not read as this one's.
    created = re.search(rf"^CREATE TABLE IF NOT EXISTS {table} \(\n(.*?)^\);", sql, re.DOTALL | re.MULTILINE)
    assert created is not None, f"no table {table}"
    check = re.search(rf"\b{column}\s+text NOT NULL CHECK \({column} IN \((.*?)\)\)", created.group(1), re.DOTALL)
    assert check is not None, f"no CHECK on {table}.{column}"
    return set(re.findall(r"'([^']+)'", check.group(1)))
