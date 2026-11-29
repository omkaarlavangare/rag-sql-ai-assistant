"""Generate the small bundled Excel and PDF demonstration datasets."""

from pathlib import Path

from openpyxl import Workbook
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

OUTPUT_DIR = Path(__file__).parent


def make_workbook() -> None:
    """Write products, customers, and four years of sample order data."""
    workbook = Workbook()
    products_sheet = workbook.create_sheet("Products")
    for row in [
        ["Product ID", "Product Name", "Category", "List Price"],
        ["P-100", "Northstar Laptop 14", "Laptops", 1199.00],
        ["P-101", "Northstar Laptop Pro", "Laptops", 1699.00],
        ["P-102", "Everyday Chromebook", "Laptops", 549.00],
        ["P-200", "Wireless Headphones", "Electronics", 149.00],
        ["P-201", "Smartphone X", "Electronics", 899.00],
        ["P-202", "4K Monitor 27", "Electronics", 399.00],
        ["P-300", "Desk Lamp", "Home", 49.00],
        ["P-301", "Ergonomic Chair", "Home", 329.00],
    ]:
        products_sheet.append(row)

    customers_sheet = workbook.create_sheet("Customers")
    for row in [
        ["Customer ID", "Customer Name", "Region"],
        ["C-01", "Avery Chen", "West"],
        ["C-02", "Jordan Patel", "East"],
        ["C-03", "Morgan Rivera", "Central"],
        ["C-04", "Taylor Kim", "North"],
        ["C-05", "Casey Brooks", "South"],
    ]:
        customers_sheet.append(row)

    orders_sheet = workbook.create_sheet("Orders")
    for row in [
        [
            "Order ID",
            "Product ID",
            "Customer ID",
            "Order Date",
            "Quantity",
            "Unit Price",
            "Revenue",
        ],
        ["O-2201", "P-100", "C-01", "2022-02-14", 2, 1149.00, 2298.00],
        ["O-2202", "P-200", "C-02", "2022-06-03", 6, 139.00, 834.00],
        ["O-2203", "P-301", "C-03", "2022-11-19", 3, 319.00, 957.00],
        ["O-2301", "P-101", "C-04", "2023-01-12", 2, 1649.00, 3298.00],
        ["O-2302", "P-100", "C-05", "2023-03-08", 3, 1149.00, 3447.00],
        ["O-2303", "P-102", "C-01", "2023-05-17", 4, 529.00, 2116.00],
        ["O-2304", "P-201", "C-02", "2023-08-22", 5, 879.00, 4395.00],
        ["O-2305", "P-100", "C-03", "2023-10-02", 2, 1149.00, 2298.00],
        ["O-2306", "P-200", "C-04", "2023-12-14", 8, 139.00, 1112.00],
        ["O-2401", "P-101", "C-05", "2024-01-27", 3, 1649.00, 4947.00],
        ["O-2402", "P-202", "C-01", "2024-04-11", 8, 379.00, 3032.00],
        ["O-2403", "P-100", "C-02", "2024-07-06", 5, 1149.00, 5745.00],
        ["O-2404", "P-301", "C-03", "2024-09-18", 6, 319.00, 1914.00],
        ["O-2405", "P-201", "C-04", "2024-11-09", 7, 879.00, 6153.00],
        ["O-2406", "P-102", "C-05", "2024-12-20", 8, 529.00, 4232.00],
        ["O-2501", "P-101", "C-01", "2025-01-16", 7, 1649.00, 11543.00],
        ["O-2502", "P-100", "C-02", "2025-02-24", 8, 1149.00, 9192.00],
        ["O-2503", "P-201", "C-03", "2025-03-13", 12, 879.00, 10548.00],
        ["O-2504", "P-202", "C-04", "2025-05-02", 15, 379.00, 5685.00],
        ["O-2505", "P-102", "C-05", "2025-06-21", 10, 529.00, 5290.00],
        ["O-2506", "P-200", "C-01", "2025-08-05", 24, 139.00, 3336.00],
        ["O-2507", "P-301", "C-02", "2025-09-14", 10, 319.00, 3190.00],
        ["O-2508", "P-100", "C-03", "2025-11-06", 11, 1149.00, 12639.00],
        ["O-2509", "P-101", "C-04", "2025-12-19", 6, 1649.00, 9894.00],
    ]:
        orders_sheet.append(row)

    for sheet in workbook.worksheets:
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
    workbook.save(OUTPUT_DIR / "sample_sales.xlsx")


def make_policy_pdf() -> None:
    """Write sample return, warranty, and shipping policies for RAG queries."""
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="PolicyTitle",
            parent=styles["Title"],
            alignment=TA_CENTER,
            textColor=colors.HexColor("#17324d"),
        )
    )
    document = SimpleDocTemplate(
        str(OUTPUT_DIR / "sample_policy.pdf"),
        pagesize=(8.5 * inch, 11 * inch),
        rightMargin=0.75 * inch,
        leftMargin=0.75 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.7 * inch,
        title="Northstar Demo Returns and Warranty Policy",
        author="Northstar Demo",
    )
    content = [
        Paragraph("Northstar Demo Returns &amp; Warranty Policy", styles["PolicyTitle"]),
        Spacer(1, 12),
        Paragraph(
            "This example policy is for demonstration only. Return requests must include "
            "the original order number and be submitted through customer support.",
            styles["BodyText"],
        ),
        Spacer(1, 9),
        Paragraph("Returns by product category", styles["Heading2"]),
        Paragraph(
            "Electronics, including laptops, smartphones, monitors, and headphones, may be "
            "returned within 30 calendar days of delivery. Items must be in good condition "
            "with their included accessories. Home products may be returned within 45 "
            "calendar days of delivery.",
            styles["BodyText"],
        ),
        Spacer(1, 9),
        Paragraph("Limited manufacturer warranty", styles["Heading2"]),
        Paragraph(
            "Laptops are covered for 24 months from the purchase date against defects in "
            "materials and workmanship. Smartphones are covered for 12 months. Headphones "
            "and monitors are covered for 12 months. The warranty does not extend the return "
            "window and does not cover accidental damage.",
            styles["BodyText"],
        ),
        Spacer(1, 9),
        Paragraph("Shipping and support", styles["Heading2"]),
        Paragraph(
            "Standard shipping usually takes 3 to 5 business days after dispatch. Contact "
            "support with the order number for delivery or warranty assistance.",
            styles["BodyText"],
        ),
        Spacer(1, 12),
        Table(
            [
                ["Category", "Return window", "Warranty"],
                ["Electronics", "30 calendar days", "See item category"],
                ["Laptops", "30 calendar days", "24 months"],
                ["Home", "45 calendar days", "Not specified"],
            ],
            style=TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dce8f2")),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#8498aa")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("PADDING", (0, 0), (-1, -1), 6),
                ]
            ),
        ),
    ]
    document.build(content)


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    make_workbook()
    make_policy_pdf()
