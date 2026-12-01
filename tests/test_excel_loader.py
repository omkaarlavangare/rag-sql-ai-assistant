"""Tests for XLSX to session-local SQLite ingestion."""

from pathlib import Path

import pytest
from openpyxl import Workbook

from assistant.ingest.excel_loader import load_excel
from assistant.tools.sql_engine import SQLExecutionError


def _make_workbook(path: Path) -> None:
    workbook = Workbook()
    sheet = workbook.create_sheet("Sales Orders")
    sheet.append(["Product Name", "Unit Price", "Product Name"])
    sheet.append(["Laptop", 1000, "Laptop copy"])
    sheet.append(["Monitor", 300, "Monitor copy"])
    workbook.create_sheet("Customers").append(["Customer ID", "Customer Name"])
    workbook.save(path)


def test_load_excel_cleans_tables_and_columns_and_executes_select(tmp_path: Path) -> None:
    """Workbook sheets become cleaned SQLite tables with queryable rows."""
    path = tmp_path / "source.xlsx"
    _make_workbook(path)
    database = load_excel(path, max_file_bytes=1024 * 1024, max_sheets=10)

    assert database.table_row_counts == {"sales_orders": 2, "customers": 0}
    assert database.table_columns["sales_orders"] == [
        "product_name",
        "unit_price",
        "product_name_1",
    ]
    result = database.execute_select(
        "SELECT product_name, unit_price FROM sales_orders ORDER BY unit_price DESC",
        max_rows=1,
        timeout_seconds=1,
    )
    assert result["records"][0] == {"product_name": "Laptop", "unit_price": 1000}
    assert len(result["records"]) == 1
    with pytest.raises(SQLExecutionError):
        database.execute_select(
            "DELETE FROM sales_orders",
            max_rows=10,
            timeout_seconds=1,
        )
    database.close()


def test_load_excel_rejects_sheet_limit(tmp_path: Path) -> None:
    """Workbooks beyond the configured sheet cap are rejected."""
    path = tmp_path / "source.xlsx"
    _make_workbook(path)

    try:
        load_excel(path, max_file_bytes=1024 * 1024, max_sheets=1)
    except ValueError as exc:
        assert "allowed 1 sheets" in str(exc)
    else:
        raise AssertionError("Expected the workbook sheet count to be rejected.")


def test_load_excel_rejects_cell_limit(tmp_path: Path) -> None:
    """Workbook rows are bounded by the configured total cell limit."""
    path = tmp_path / "source.xlsx"
    _make_workbook(path)

    with pytest.raises(ValueError, match="2-cell data limit"):
        load_excel(path, max_file_bytes=1024 * 1024, max_sheets=10, max_cells=2)


def test_load_excel_uses_original_filename_when_upload_path_has_no_extension(
    tmp_path: Path,
) -> None:
    """Chainlit's temporary upload path does not need to retain the user's suffix."""
    original_path = tmp_path / "source.xlsx"
    upload_path = tmp_path / "temporary-upload"
    _make_workbook(original_path)
    original_path.replace(upload_path)

    database = load_excel(
        upload_path,
        max_file_bytes=1024 * 1024,
        max_sheets=10,
        source_filename="orders.xlsx",
    )

    assert database.table_row_counts["sales_orders"] == 2
    database.close()
