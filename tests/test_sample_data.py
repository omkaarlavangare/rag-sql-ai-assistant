"""Verify the bundled fictional data and its documented demonstration answers."""

from pathlib import Path

import pandas as pd
from pypdf import PdfReader

from assistant.agents.executor import _extract_facts_from_chunks
from assistant.ingest.excel_loader import load_excel
from assistant.ingest.pdf_loader import load_pdf_chunks

SAMPLE_DIR = Path(__file__).parents[1] / "sample_data"
AS_OF_DATE = "2026-11-30"


def _query(database, query: str) -> list[dict[str, object]]:
    return database.execute_select(query, max_rows=20, timeout_seconds=5)["records"]


def test_synthetic_workbook_relations_economics_and_date_coverage() -> None:
    """The workbook loads through the production ingestion path and reconciles."""
    workbook_path = SAMPLE_DIR / "sample_sales.xlsx"
    database = load_excel(
        workbook_path,
        max_file_bytes=5 * 1024 * 1024,
        max_sheets=10,
        max_cells=100_000,
    )
    try:
        assert database.table_row_counts == {
            "customers": 200,
            "orders": 1_500,
            "products": 30,
            "returns": 100,
        }
        assert set(database.table_columns) == {"customers", "orders", "products", "returns"}
        orders = pd.read_excel(workbook_path, sheet_name="Orders")
        products = pd.read_excel(workbook_path, sheet_name="Products")
        customers = pd.read_excel(workbook_path, sheet_name="Customers")
        returns = pd.read_excel(workbook_path, sheet_name="Returns")

        assert products["Category"].nunique() == 6
        assert customers["Region"].nunique() == 5
        assert customers["Region"].value_counts().to_dict() == {
            "West": 40,
            "East": 40,
            "Central": 40,
            "North": 40,
            "South": 40,
        }
        assert orders["Order Date"].min() == "2024-01-01"
        assert orders["Order Date"].max() == "2026-11-30"
        monthly_counts = orders.groupby(orders["Order Date"].str[:7]).size()
        assert len(monthly_counts) == 35
        assert monthly_counts.min() == 42
        assert monthly_counts.max() == 43
        assert (
            (orders["Unit Price"] * orders["Quantity"]).round(2)
            == orders["Gross Revenue"].round(2)
        ).all()
        assert (
            (orders["Gross Revenue"] - orders["Discount Amount"]).round(2)
            == orders["Revenue"].round(2)
        ).all()
        assert (
            (orders["Unit Cost"] * orders["Quantity"]).round(2)
            == orders["Total Cost"].round(2)
        ).all()
        assert (
            (orders["Revenue"] - orders["Total Cost"]).round(2)
            == orders["Profit"].round(2)
        ).all()
        assert (orders["Delivery Date"] >= orders["Order Date"]).all()
        assert (
            orders["Shipping Fee"]
            == orders["Revenue"].map(lambda revenue: 0 if revenue >= 500 else 12.95)
        ).all()
        assert (
            orders["Discount Rate"]
            == orders["Membership Tier"].map({"Premium": 0.1, "Standard": 0.0})
        ).all()
        assert (returns["Request Date"] >= returns["Order ID"].map(
            orders.set_index("Order ID")["Delivery Date"]
        )).all()

        assert _query(
            database,
            "SELECT COUNT(*) AS missing FROM orders o "
            "LEFT JOIN products p ON p.product_id = o.product_id "
            "LEFT JOIN customers c ON c.customer_id = o.customer_id "
            "WHERE p.product_id IS NULL OR c.customer_id IS NULL",
        )[0]["missing"] == 0
        assert _query(
            database,
            "SELECT COUNT(*) AS missing FROM returns r "
            "LEFT JOIN orders o ON o.order_id = r.order_id WHERE o.order_id IS NULL",
        )[0]["missing"] == 0
    finally:
        database.close()


def test_starter_sql_and_hybrid_answers_match_the_workbook() -> None:
    """The SQL top five and policy-driven laptop count are reproducible."""
    database = load_excel(
        SAMPLE_DIR / "sample_sales.xlsx",
        max_file_bytes=5 * 1024 * 1024,
        max_sheets=10,
        max_cells=100_000,
    )
    try:
        top_five = _query(
            database,
            "SELECT p.product_name, ROUND(SUM(o.revenue), 2) AS total_revenue "
            "FROM orders o JOIN products p ON p.product_id = o.product_id "
            "WHERE o.order_date >= '2025-01-01' AND o.order_date < '2026-01-01' "
            "GROUP BY p.product_id, p.product_name "
            "ORDER BY SUM(o.revenue) DESC, p.product_name LIMIT 5",
        )
        assert top_five == [
            {"product_name": "Aster Pro Smartphone", "total_revenue": 48246.1},
            {"product_name": "Polaris Pro 16 Laptop", "total_revenue": 46414.2},
            {"product_name": "Vega Business 13 Laptop", "total_revenue": 42217.5},
            {"product_name": "Aurora 14 Laptop", "total_revenue": 36706.6},
            {"product_name": "Nova Fold Smartphone", "total_revenue": 36689.4},
        ]
        hybrid = _query(
            database,
            "SELECT SUM(o.quantity) AS laptop_units, COUNT(*) AS transactions "
            "FROM orders o JOIN products p ON p.product_id = o.product_id "
            "WHERE p.category = 'Laptops' "
            "AND o.order_date >= '2025-01-01' AND o.order_date < '2026-01-01' "
            f"AND o.order_date >= date('{AS_OF_DATE}', '-24 months') "
            f"AND o.order_date <= '{AS_OF_DATE}'",
        )[0]
        assert hybrid == {"laptop_units": 153, "transactions": 79}
        expired_laptops = _query(
            database,
            "SELECT SUM(o.quantity) AS units "
            "FROM orders o JOIN products p ON p.product_id = o.product_id "
            "WHERE p.category = 'Laptops' AND o.order_date < '2024-11-30'",
        )[0]["units"]
        assert expired_laptops and expired_laptops > 0

        return_counts = _query(
            database,
            "SELECT COUNT(*) AS total, "
            "SUM(CASE WHEN date(r.request_date) <= date(o.delivery_date, '+30 days') "
            "AND r.item_condition != 'Physically damaged' "
            "AND r.accessories_included = 'Yes' AND r.accidental_damage = 'No' "
            "THEN 1 ELSE 0 END) AS eligible, "
            "SUM(CASE WHEN date(r.request_date) > date(o.delivery_date, '+30 days') "
            "THEN 1 ELSE 0 END) AS late "
            "FROM returns r JOIN orders o ON o.order_id = r.order_id",
        )[0]
        assert return_counts == {"total": 100, "eligible": 55, "late": 30}
        shipping_counts = _query(
            database,
            "SELECT SUM(CASE WHEN revenue >= 500 AND shipping_fee = 0 THEN 1 ELSE 0 END) "
            "AS free_shipping, "
            "SUM(CASE WHEN revenue < 500 AND shipping_fee > 0 THEN 1 ELSE 0 END) "
            "AS charged_shipping FROM orders",
        )[0]
        assert shipping_counts == {"free_shipping": 700, "charged_shipping": 800}
        assert _query(
            database,
            "SELECT "
            "SUM(CASE WHEN replacement_status = 'Eligible' THEN 1 ELSE 0 END) AS eligible, "
            "SUM(CASE WHEN replacement_status = 'Ineligible' THEN 1 ELSE 0 END) AS ineligible "
            "FROM returns",
        )[0] == {"eligible": 17, "ineligible": 6}
    finally:
        database.close()


def test_policy_pdf_is_paginated_and_has_hybrid_facts_in_retrievable_chunks() -> None:
    """Policy rules and warranty facts survive PDF extraction and chunking."""
    pdf_path = SAMPLE_DIR / "sample_policy.pdf"
    reader = PdfReader(pdf_path)
    assert len(reader.pages) == 2
    page_text = [(page.extract_text() or "") for page in reader.pages]
    assert all(f"Page {index}" in text for index, text in enumerate(page_text, start=1))
    all_text = "\n".join(page_text).lower()
    for required in (
        "30 calendar days",
        "24 months from purchase",
        "12 months from purchase",
        "36 months from purchase",
        "6 months from purchase",
        "10% discount",
        "usd 500 or more",
        "7 business days",
        "manufacturing defect",
        "synthetic demonstration data",
    ):
        assert required in all_text

    chunks, page_count = load_pdf_chunks(
        [pdf_path],
        max_file_bytes=10 * 1024 * 1024,
        max_files=3,
        max_pages=100,
    )
    assert page_count == 2
    assert any("30 calendar days after delivery" in chunk["text"] for chunk in chunks)
    assert any("7 business days" in chunk["text"] for chunk in chunks)
    warranty_chunk = next(
        chunk
        for chunk in chunks
        if "Laptop warranty" in chunk["text"] and "24 months from purchase" in chunk["text"]
    )
    facts = _extract_facts_from_chunks(
        [warranty_chunk],
        "How many laptops are still covered by warranty?",
    )
    assert any("24 months" in fact for fact in facts)
