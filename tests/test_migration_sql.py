"""The reader of CHECK lists in migration 001 finds a column's values in its own table only."""

import pytest

from tests.migration_sql import sql_check_values


def test_the_values_of_a_check_on_one_line_are_read() -> None:
    assert sql_check_values("llm_usage_ledger", "scope_type") == {"personal", "team", "org"}


def test_the_values_of_a_check_spread_over_several_lines_are_read() -> None:
    assert sql_check_values("decision_audit_log", "result") >= {"rejected_role", "rejected_scope", "admin_review_used"}


def test_a_column_of_a_later_table_is_not_read_as_this_table_s() -> None:
    # embed_cache has no purpose column; llm_usage_ledger, the next table in the file, has one.
    with pytest.raises(AssertionError, match=r"no CHECK on embed_cache\.purpose"):
        _ = sql_check_values("embed_cache", "purpose")


def test_a_table_the_migration_does_not_create_is_reported() -> None:
    with pytest.raises(AssertionError, match="no table no_such_table"):
        _ = sql_check_values("no_such_table", "purpose")
