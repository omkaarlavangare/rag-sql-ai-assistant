"""Generate reproducible synthetic Northstar Electronics demo data."""

from __future__ import annotations

import calendar
import random
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

OUTPUT_DIR = Path(__file__).parent
SEED = 20261203
ORDER_COUNT = 1_500
CUSTOMER_COUNT = 200
RETURN_COUNT = 100
START_DATE = date(2024, 1, 1)
END_DATE = date(2026, 11, 30)
REGIONS = ("West", "East", "Central", "North", "South")
SEGMENTS = ("Consumer", "Small Business", "Education", "Enterprise")
WARRANTY_MONTHS = {
    "Laptops": 24,
    "Smartphones": 12,
    "Monitors": 36,
    "Accessories": 6,
    "Audio": 12,
    "Networking": 12,
}

# (id, name, category, list price cents, unit cost cents, demand weight)
PRODUCTS = (
    ("P-001", "Aurora 14 Laptop", "Laptops", 109_900, 65_000, 6),
    ("P-002", "Polaris Pro 16 Laptop", "Laptops", 179_900, 108_000, 3),
    ("P-003", "Vega Business 13 Laptop", "Laptops", 129_900, 76_000, 5),
    ("P-004", "Nova Creator 15 Laptop", "Laptops", 159_900, 94_000, 3),
    ("P-005", "Orion Chromebook 14", "Laptops", 54_900, 32_000, 4),
    ("P-006", "Aster 6 Smartphone", "Smartphones", 69_900, 39_000, 5),
    ("P-007", "Aster Pro Smartphone", "Smartphones", 109_900, 65_000, 4),
    ("P-008", "Comet Max Smartphone", "Smartphones", 89_900, 52_000, 4),
    ("P-009", "Comet Lite Smartphone", "Smartphones", 49_900, 29_000, 5),
    ("P-010", "Nova Fold Smartphone", "Smartphones", 119_900, 73_000, 2),
    ("P-011", "Polaris 24 Monitor", "Monitors", 24_900, 14_000, 5),
    ("P-012", "Polaris 27 QHD Monitor", "Monitors", 34_900, 20_000, 4),
    ("P-013", "Aurora 32 4K Monitor", "Monitors", 59_900, 36_000, 3),
    ("P-014", "Nova 34 Ultrawide Monitor", "Monitors", 79_900, 49_000, 2),
    ("P-015", "Vega 22 Monitor", "Monitors", 19_900, 11_000, 4),
    ("P-016", "Northstar USB-C Dock", "Accessories", 12_900, 6_000, 8),
    ("P-017", "Northstar Mechanical Keyboard", "Accessories", 9_900, 4_500, 7),
    ("P-018", "Northstar Wireless Mouse", "Accessories", 5_900, 2_500, 10),
    ("P-019", "Northstar 100W Charger", "Accessories", 3_900, 1_600, 9),
    ("P-020", "Northstar HD Webcam", "Accessories", 7_900, 3_500, 6),
    ("P-021", "Northstar Studio Headphones", "Audio", 24_900, 13_000, 5),
    ("P-022", "Northstar Wireless Earbuds", "Audio", 14_900, 7_000, 8),
    ("P-023", "Northstar Desktop Speakers", "Audio", 19_900, 10_000, 5),
    ("P-024", "Northstar Travel Speaker", "Audio", 9_900, 4_500, 6),
    ("P-025", "Northstar Broadcast Headset", "Audio", 29_900, 16_000, 3),
    ("P-026", "Northstar Wi-Fi 6 Router", "Networking", 15_900, 8_500, 4),
    ("P-027", "Northstar Mesh Duo", "Networking", 24_900, 13_000, 3),
    ("P-028", "Northstar Mesh Trio", "Networking", 34_900, 18_500, 2),
    ("P-029", "Northstar 8-Port Switch", "Networking", 11_900, 6_000, 4),
    ("P-030", "Northstar Travel Router", "Networking", 8_900, 4_500, 3),
)


def _money(cents: int) -> float:
    return round(cents / 100, 2)


def _round_cents(amount: Decimal) -> int:
    return int(amount.quantize(Decimal(1), rounding=ROUND_HALF_UP))


def _add_months(value: date, months: int) -> date:
    month_index = value.year * 12 + value.month - 1 + months
    year, month_zero_based = divmod(month_index, 12)
    month = month_zero_based + 1
    day = min(value.day, calendar.monthrange(year, month)[1])
    return date(year, month, day)


def _add_business_days(value: date, days: int) -> date:
    result = value
    added = 0
    while added < days:
        result += timedelta(days=1)
        if result.weekday() < 5:
            added += 1
    return result


def _month_starts() -> list[date]:
    result: list[date] = []
    current = date(START_DATE.year, START_DATE.month, 1)
    while current <= END_DATE:
        result.append(current)
        if current.month == 12:
            current = date(current.year + 1, 1, 1)
        else:
            current = date(current.year, current.month + 1, 1)
    return result


def _append_sheet(
    workbook: Workbook,
    title: str,
    headers: list[str],
    rows: list[list[Any]],
) -> None:
    sheet = workbook.create_sheet(title)
    sheet.append(headers)
    for row in rows:
        sheet.append(row)
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    sheet.sheet_view.showGridLines = False
    for cell in sheet[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="17324D")
        cell.alignment = Alignment(vertical="center")
    sheet.row_dimensions[1].height = 25
    for column in sheet.columns:
        letter = column[0].column_letter
        width = min(max(max(len(str(cell.value or "")) for cell in column) + 2, 12), 34)
        sheet.column_dimensions[letter].width = width
    for row in sheet.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(vertical="top")


def _generate_customers() -> list[dict[str, str]]:
    customers = []
    for index in range(CUSTOMER_COUNT):
        customers.append(
            {
                "customer_id": f"C-{index + 1:04d}",
                "customer_name": f"Synthetic Customer {index + 1:04d}",
                "region": REGIONS[index % len(REGIONS)],
                "customer_segment": SEGMENTS[index % len(SEGMENTS)],
                "membership_tier": "Premium" if index % 4 == 0 else "Standard",
            }
        )
    return customers


def _generate_orders(
    rng: random.Random,
    customers: list[dict[str, str]],
) -> list[dict[str, Any]]:
    orders: list[dict[str, Any]] = []
    months = _month_starts()
    base_count, extra_count = divmod(ORDER_COUNT, len(months))
    for month_index, month_start in enumerate(months):
        month_count = base_count + int(month_index < extra_count)
        days_in_month = calendar.monthrange(month_start.year, month_start.month)[1]
        for month_order in range(month_count):
            order_index = len(orders)
            if order_index == 0:
                order_date = START_DATE
            elif order_index == ORDER_COUNT - 1:
                order_date = END_DATE
            else:
                order_date = month_start + timedelta(days=rng.randrange(days_in_month))

            if month_order < len(PRODUCTS):
                product = PRODUCTS[(month_order + month_index) % len(PRODUCTS)]
            else:
                product = rng.choices(PRODUCTS, weights=[item[5] for item in PRODUCTS], k=1)[0]
            customer = customers[(order_index * 73) % CUSTOMER_COUNT]
            quantity = rng.choices((1, 2, 3, 4), weights=(38, 34, 20, 8), k=1)[0]
            delivery_date = order_date + timedelta(days=rng.randint(1, 7))
            _, product_name, category, list_price_cents, unit_cost_cents, _ = product
            gross_cents = list_price_cents * quantity
            discount_rate = 0.10 if customer["membership_tier"] == "Premium" else 0.0
            discount_cents = _round_cents(Decimal(gross_cents) * Decimal(str(discount_rate)))
            revenue_cents = gross_cents - discount_cents
            cost_cents = unit_cost_cents * quantity
            shipping_cents = 0 if revenue_cents >= 50_000 else 1_295

            orders.append(
                {
                    "order_id": f"O-{order_index + 1:06d}",
                    "product_id": product[0],
                    "product_name": product_name,
                    "category": category,
                    "customer_id": customer["customer_id"],
                    "membership_tier": customer["membership_tier"],
                    "order_date": order_date,
                    "delivery_date": delivery_date,
                    "quantity": quantity,
                    "unit_price_cents": list_price_cents,
                    "gross_revenue_cents": gross_cents,
                    "discount_rate": discount_rate,
                    "discount_amount_cents": discount_cents,
                    "revenue_cents": revenue_cents,
                    "unit_cost_cents": unit_cost_cents,
                    "total_cost_cents": cost_cents,
                    "profit_cents": revenue_cents - cost_cents,
                    "shipping_fee_cents": shipping_cents,
                    "order_total_cents": revenue_cents + shipping_cents,
                }
            )
    return orders


def _generate_returns(
    rng: random.Random,
    orders: list[dict[str, Any]],
) -> list[list[Any]]:
    candidate_orders = [
        order for order in orders if order["order_date"] <= date(2026, 8, 31)
    ]
    selected_orders = rng.sample(candidate_orders, RETURN_COUNT)
    rows: list[list[Any]] = []
    for index, order in enumerate(selected_orders):
        in_window = index < 70
        days_after_delivery = rng.randint(1, 30) if in_window else rng.randint(31, 60)
        request_date = order["delivery_date"] + timedelta(days=days_after_delivery)
        reason = rng.choices(
            ("Changed mind", "Wrong item", "Manufacturing defect"),
            weights=(48, 27, 25),
            k=1,
        )[0]
        condition = rng.choices(
            ("Working", "Defective", "Physically damaged"),
            weights=(68, 25, 7),
            k=1,
        )[0]
        accessories_included = rng.random() < 0.92
        accidental_damage = rng.random() < 0.07
        defect_confirmed = reason == "Manufacturing defect" and rng.random() < 0.82
        within_return_window = days_after_delivery <= 30
        return_approved = (
            within_return_window
            and condition != "Physically damaged"
            and accessories_included
            and not accidental_damage
        )
        return_quantity = rng.randint(1, order["quantity"])
        refund_cents = (
            _round_cents(
                Decimal(order["revenue_cents"])
                * Decimal(return_quantity)
                / Decimal(order["quantity"])
            )
            if return_approved
            else 0
        )
        approval_date = (
            _add_business_days(request_date, rng.randint(1, 3)) if return_approved else None
        )
        refund_date = (
            _add_business_days(approval_date, rng.randint(1, 7))
            if approval_date is not None
            else None
        )

        warranty_claim_date = request_date if reason == "Manufacturing defect" else None
        replacement_status = "Not Requested"
        if warranty_claim_date is not None:
            warranty_expiry = _add_months(
                order["order_date"],
                WARRANTY_MONTHS[order["category"]],
            )
            replacement_eligible = (
                defect_confirmed
                and not accidental_damage
                and accessories_included
                and warranty_claim_date <= warranty_expiry
            )
            replacement_status = "Eligible" if replacement_eligible else "Ineligible"

        rows.append(
            [
                f"R-{index + 1:04d}",
                order["order_id"],
                request_date.isoformat(),
                return_quantity,
                reason,
                condition,
                "Yes" if accessories_included else "No",
                "Yes" if accidental_damage else "No",
                "Yes" if defect_confirmed else "No",
                "Approved" if return_approved else "Rejected",
                approval_date.isoformat() if approval_date else "",
                refund_date.isoformat() if refund_date else "",
                _money(refund_cents),
                replacement_status,
                warranty_claim_date.isoformat() if warranty_claim_date else "",
            ]
        )
    return rows


def _validate_generated_data(
    customers: list[dict[str, str]],
    orders: list[dict[str, Any]],
    returns: list[list[Any]],
) -> None:
    customer_ids = {customer["customer_id"] for customer in customers}
    product_ids = {product[0] for product in PRODUCTS}
    order_ids = {order["order_id"] for order in orders}
    if len(customers) != CUSTOMER_COUNT or len(orders) != ORDER_COUNT:
        raise ValueError("Generated customer or order counts do not match the configured totals.")
    if len({item[0] for item in PRODUCTS}) != len(PRODUCTS) or len(PRODUCTS) != 30:
        raise ValueError("Product identifiers must be unique and the catalog must contain 30 items.")
    if any(order["customer_id"] not in customer_ids for order in orders):
        raise ValueError("An order references an unknown customer.")
    if any(order["product_id"] not in product_ids for order in orders):
        raise ValueError("An order references an unknown product.")
    if any(order["delivery_date"] < order["order_date"] for order in orders):
        raise ValueError("An order has a delivery date before its purchase date.")
    if len({row[1] for row in returns}) != RETURN_COUNT:
        raise ValueError("Return records must reference distinct orders.")
    if any(row[1] not in order_ids for row in returns):
        raise ValueError("A return references an unknown order.")
    if any(order["revenue_cents"] != order["gross_revenue_cents"] - order["discount_amount_cents"] for order in orders):
        raise ValueError("Generated revenue does not reconcile to gross revenue and discounts.")
    if any(order["profit_cents"] != order["revenue_cents"] - order["total_cost_cents"] for order in orders):
        raise ValueError("Generated profit does not reconcile to revenue and cost.")


def make_workbook() -> None:
    """Write related customer, product, order, and return tables."""
    rng = random.Random(SEED)
    customers = _generate_customers()
    orders = _generate_orders(rng, customers)
    returns = _generate_returns(rng, orders)
    _validate_generated_data(customers, orders, returns)

    workbook = Workbook()
    workbook.remove(workbook.active)
    workbook.properties.title = "Northstar Electronics Synthetic Demo Sales"
    workbook.properties.subject = "Fictional, reproducible demonstration data"
    workbook.properties.creator = "Northstar Electronics Demo"
    _append_sheet(
        workbook,
        "Products",
        ["Product ID", "Product Name", "Category", "List Price", "Unit Cost"],
        [
            [product_id, name, category, _money(price), _money(cost)]
            for product_id, name, category, price, cost, _weight in PRODUCTS
        ],
    )
    _append_sheet(
        workbook,
        "Customers",
        ["Customer ID", "Customer Name", "Region", "Customer Segment", "Membership Tier"],
        [
            [
                customer["customer_id"],
                customer["customer_name"],
                customer["region"],
                customer["customer_segment"],
                customer["membership_tier"],
            ]
            for customer in customers
        ],
    )
    _append_sheet(
        workbook,
        "Orders",
        [
            "Order ID",
            "Product ID",
            "Customer ID",
            "Order Date",
            "Quantity",
            "Unit Price",
            "Gross Revenue",
            "Discount Rate",
            "Discount Amount",
            "Revenue",
            "Unit Cost",
            "Total Cost",
            "Profit",
            "Delivery Date",
            "Shipping Fee",
            "Order Total",
            "Membership Tier",
        ],
        [
            [
                order["order_id"],
                order["product_id"],
                order["customer_id"],
                order["order_date"].isoformat(),
                order["quantity"],
                _money(order["unit_price_cents"]),
                _money(order["gross_revenue_cents"]),
                order["discount_rate"],
                _money(order["discount_amount_cents"]),
                _money(order["revenue_cents"]),
                _money(order["unit_cost_cents"]),
                _money(order["total_cost_cents"]),
                _money(order["profit_cents"]),
                order["delivery_date"].isoformat(),
                _money(order["shipping_fee_cents"]),
                _money(order["order_total_cents"]),
                order["membership_tier"],
            ]
            for order in orders
        ],
    )
    _append_sheet(
        workbook,
        "Returns",
        [
            "Return ID",
            "Order ID",
            "Request Date",
            "Quantity Returned",
            "Reason",
            "Item Condition",
            "Accessories Included",
            "Accidental Damage",
            "Confirmed Manufacturing Defect",
            "Return Status",
            "Approval Date",
            "Refund Date",
            "Refund Amount",
            "Replacement Status",
            "Warranty Claim Date",
        ],
        returns,
    )
    for sheet in workbook.worksheets:
        header_map = {cell.value: cell.column for cell in sheet[1]}
        for column_name in (
            "List Price",
            "Unit Cost",
            "Unit Price",
            "Gross Revenue",
            "Discount Amount",
            "Revenue",
            "Total Cost",
            "Profit",
            "Shipping Fee",
            "Order Total",
            "Refund Amount",
        ):
            if column_name in header_map:
                for cells in sheet.iter_cols(
                    min_col=header_map[column_name],
                    max_col=header_map[column_name],
                    min_row=2,
                ):
                    for cell in cells:
                        cell.number_format = '"$"#,##0.00'
        if "Discount Rate" in header_map:
            for cells in sheet.iter_cols(
                min_col=header_map["Discount Rate"],
                max_col=header_map["Discount Rate"],
                min_row=2,
            ):
                for cell in cells:
                    cell.number_format = "0%"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    workbook.save(OUTPUT_DIR / "sample_sales.xlsx")


def _draw_page_chrome(canvas: Any, document: SimpleDocTemplate) -> None:
    canvas.saveState()
    page_width, page_height = letter
    canvas.setFillColor(colors.HexColor("#17324D"))
    canvas.setFont("Helvetica-Bold", 8)
    canvas.drawString(0.75 * inch, page_height - 0.48 * inch, "NORTHSTAR ELECTRONICS")
    canvas.setFont("Helvetica", 8)
    canvas.drawRightString(
        page_width - 0.75 * inch,
        page_height - 0.48 * inch,
        "SYNTHETIC DEMONSTRATION POLICY",
    )
    canvas.setStrokeColor(colors.HexColor("#CBD5E1"))
    canvas.line(0.75 * inch, 0.62 * inch, page_width - 0.75 * inch, 0.62 * inch)
    canvas.setFillColor(colors.HexColor("#526477"))
    canvas.drawString(0.75 * inch, 0.42 * inch, "Fictional sample policy — not a real offer of coverage")
    canvas.drawRightString(page_width - 0.75 * inch, 0.42 * inch, f"Page {document.page}")
    canvas.restoreState()


def make_policy_pdf() -> None:
    """Write clear, paginated sample policies used by retrieval and hybrid demos."""
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="NorthstarTitle",
            parent=styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=23,
            leading=28,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#17324D"),
            spaceAfter=8,
        )
    )
    styles.add(
        ParagraphStyle(
            name="NorthstarSubtitle",
            parent=styles["Normal"],
            alignment=TA_CENTER,
            fontSize=10,
            leading=14,
            textColor=colors.HexColor("#526477"),
            spaceAfter=16,
        )
    )
    styles.add(
        ParagraphStyle(
            name="NorthstarSection",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=14,
            leading=18,
            textColor=colors.HexColor("#176B72"),
            spaceBefore=10,
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            name="NorthstarBody",
            parent=styles["BodyText"],
            fontSize=9.5,
            leading=14,
            spaceAfter=7,
        )
    )
    styles.add(
        ParagraphStyle(
            name="NorthstarSmall",
            parent=styles["BodyText"],
            fontSize=8,
            leading=11,
            textColor=colors.HexColor("#526477"),
        )
    )
    document = SimpleDocTemplate(
        str(OUTPUT_DIR / "sample_policy.pdf"),
        pagesize=letter,
        rightMargin=0.75 * inch,
        leftMargin=0.75 * inch,
        topMargin=0.72 * inch,
        bottomMargin=0.82 * inch,
        title="Northstar Electronics Returns, Warranty and Membership Policy",
        author="Northstar Electronics Synthetic Demo",
        subject="Fictional policy for sample-data demonstrations",
    )
    story = [
        Spacer(1, 0.16 * inch),
        Paragraph("Northstar Electronics", styles["NorthstarTitle"]),
        Paragraph("Returns, Warranty &amp; Membership Policy", styles["NorthstarSubtitle"]),
        Table(
            [[
                Paragraph(
                    "<b>SYNTHETIC DEMONSTRATION DATA</b><br/>"
                    "Northstar Electronics, customers, transactions, products, and policies in "
                    "this document are fictional. This policy exists only to demonstrate "
                    "document retrieval and spreadsheet analysis.",
                    styles["NorthstarBody"],
                )
            ]],
            colWidths=[6.9 * inch],
            style=TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#EAF3F4")),
                    ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor("#91B9BC")),
                    ("LEFTPADDING", (0, 0), (-1, -1), 11),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 11),
                    ("TOPPADDING", (0, 0), (-1, -1), 9),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ]
            ),
        ),
        Spacer(1, 8),
        Paragraph("1. Returns and delivery dates", styles["NorthstarSection"]),
        Paragraph(
            "All six catalog categories—including electronics such as laptops, smartphones, "
            "monitors, accessories, audio equipment, and networking devices—may be returned "
            "within <b>30 calendar days after delivery</b>. The delivery date is day zero; a "
            "request is within the time window when its request date is on or before "
            "delivery date + 30 calendar days. In the workbook, <i>orders.delivery_date</i> "
            "is the delivery date and <i>returns.request_date</i> is the request date.",
            styles["NorthstarBody"],
        ),
        Paragraph(
            "A standard return must be in working/resaleable condition, include the supplied "
            "accessories, and have no accidental or physical damage. Confirmed manufacturing "
            "defects are handled under the warranty replacement rules below. The synthetic "
            "workbook records the return request and outcome separately; a late request is "
            "outside the standard return window.",
            styles["NorthstarBody"],
        ),
        Paragraph("2. Limited product warranty", styles["NorthstarSection"]),
        Paragraph(
            "Warranty coverage begins on the purchase date, not the delivery date. A claim is "
            "covered when it is submitted on or before the expiry date. Expiry is the purchase "
            "date plus the category's stated number of calendar months; if that month has no "
            "matching day, its final calendar day is used. In the workbook, "
            "<i>orders.order_date</i> is the purchase date.",
            styles["NorthstarBody"],
        ),
        Table(
            [
                ["Category warranty", "Warranty period"],
                ["Laptop warranty", "24 months from purchase"],
                ["Smartphone warranty", "12 months from purchase"],
                ["Monitor warranty", "36 months from purchase"],
                ["Accessories warranty", "6 months from purchase"],
                ["Audio and networking warranty", "12 months from purchase"],
            ],
            colWidths=[3.45 * inch, 3.45 * inch],
            style=TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCE8F2")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#17324D")),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor("#AAB8C5")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ]
            ),
        ),
        PageBreak(),
        Paragraph("3. Premium membership discounts", styles["NorthstarSection"]),
        Paragraph(
            "A customer whose membership tier is <b>Premium</b> at purchase receives a "
            "<b>10% discount</b> on the gross merchandise subtotal for all catalog categories. "
            "Standard members receive no membership discount. The discount does not stack with "
            "other promotions. The workbook's <i>orders.membership_tier</i>, "
            "<i>orders.discount_rate</i>, and <i>orders.discount_amount</i> record the tier and "
            "discount applied at the time of sale. All workbook prices are in USD. "
            "<i>orders.revenue</i> is after discounts but before refunds; approved "
            "<i>returns.refund_amount</i> values are tracked separately.",
            styles["NorthstarBody"],
        ),
        Paragraph("4. Free shipping", styles["NorthstarSection"]),
        Paragraph(
            "Standard shipping is free when the order's merchandise revenue after discounts "
            "is <b>USD 500 or more</b>. The USD 500 threshold is inclusive and excludes taxes "
            "and shipping charges. Orders below USD 500 have a standard shipping fee of USD "
            "12.95. In the "
            "workbook, <i>orders.revenue</i> is merchandise revenue after discounts and before "
            "shipping, and <i>orders.shipping_fee</i> records the fee.",
            styles["NorthstarBody"],
        ),
        Paragraph("5. Refund processing", styles["NorthstarSection"]),
        Paragraph(
            "After a return is approved, the refund is processed within <b>7 business days</b>. "
            "The first business day after approval is day one; weekends are not business days. "
            "No company holidays are modeled in this synthetic dataset. The workbook records "
            "approval and refund dates for approved returns.",
            styles["NorthstarBody"],
        ),
        Paragraph("6. Defective product replacement", styles["NorthstarSection"]),
        Paragraph(
            "A product may be replaced when a manufacturing defect is confirmed and the claim "
            "is submitted on or before the applicable warranty expiry date. Accidental or "
            "physical damage is excluded. The customer must return the product with its "
            "supplied accessories; replacement is limited to one per order. The workbook's "
            "<i>returns.warranty_claim_date</i>, <i>returns.confirmed_manufacturing_defect</i>, "
            "<i>returns.accidental_damage</i>, and <i>returns.accessories_included</i> fields "
            "provide the facts needed to evaluate these conditions against the product category "
            "and purchase date.",
            styles["NorthstarBody"],
        ),
        Spacer(1, 8),
        Paragraph(
            "The companion workbook is synthetic Northstar Electronics demonstration data. "
            "All IDs, customer labels, transactions, prices, and outcomes are fictional.",
            styles["NorthstarSmall"],
        ),
    ]
    document.build(story, onFirstPage=_draw_page_chrome, onLaterPages=_draw_page_chrome)


if __name__ == "__main__":
    make_workbook()
    make_policy_pdf()
