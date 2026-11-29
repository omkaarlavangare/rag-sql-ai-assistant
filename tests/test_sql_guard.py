"""Tests for generated SQL validation and result bounding."""

import pytest

from assistant.tools.sql_guard import SQLValidationError, validate_select


def test_select_without_limit_gets_default_limit() -> None:
    """A valid SELECT receives the configured row bound."""
    query = validate_select("SELECT product_id FROM orders", max_rows=17)

    assert query == "SELECT product_id FROM orders LIMIT 17"


def test_large_limit_is_clamped() -> None:
    """A model cannot raise the maximum returned result size."""
    query = validate_select("SELECT * FROM orders LIMIT 10000", max_rows=200)

    assert query.endswith("LIMIT 200")


@pytest.mark.parametrize(
    "query",
    [
        "DELETE FROM orders",
        "DROP TABLE orders",
        "PRAGMA table_info(orders)",
        "ATTACH DATABASE 'other.db' AS other",
        "SELECT 1; SELECT 2",
        "SELECT * FROM orders LIMIT -1",
        "SELECT * FROM orders LIMIT ?",
    ],
)
def test_non_select_or_unbounded_construct_is_rejected(query: str) -> None:
    """Non-SELECT statements and unsafe row bounds are rejected."""
    with pytest.raises(SQLValidationError):
        validate_select(query)


def test_with_select_is_allowed() -> None:
    """A CTE ending in SELECT remains a valid read-only query."""
    query = validate_select("WITH recent AS (SELECT 1 AS n) SELECT n FROM recent")

    assert query.endswith("LIMIT 200")
