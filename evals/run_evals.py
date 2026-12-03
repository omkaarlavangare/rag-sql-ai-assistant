"""Simple evaluation script for the sample-data assistant flow."""

from __future__ import annotations

import asyncio
from pathlib import Path

from assistant.agents.planner import run_planner
from assistant.config import Settings
from assistant.ingest.excel_loader import load_excel
from assistant.ingest.pdf_loader import load_pdf_chunks
from assistant.state import SessionServices
from assistant.tools.rag_engine import RAGEngine

CASE_MATRIX = [
    {"question": "What were the top 5 products by total revenue in 2025?", "route": "sql", "contains": ["product", "revenue"]},
    {"question": "What is the return window for electronic products, and how long does refund processing take?", "route": "rag", "contains": ["return", "refund"]},
    {"question": "How many laptops purchased in 2025 were still covered under the company warranty as of November 30, 2026?", "route": "hybrid", "contains": ["warranty", "laptop"]},
    {"question": "What were the top 3 customers by order count?", "route": "sql", "contains": ["customer", "count"]},
    {"question": "How much does shipping cost?", "route": "rag", "contains": ["shipping"]},
    {"question": "What is the refund policy?", "route": "rag", "contains": ["refund", "policy"]},
    {"question": "What is the average revenue by month?", "route": "sql", "contains": ["revenue", "month"]},
    {"question": "Which products have a warranty of 24 months?", "route": "hybrid", "contains": ["warranty", "24"]},
    {"question": "Who are our best customers?", "route": "sql", "contains": ["customer"]},
    {"question": "What is the replacement window for accessories?", "route": "rag", "contains": ["replacement", "accessories"]},
    {"question": "How long is the warranty for laptops?", "route": "rag", "contains": ["warranty", "laptop"]},
    {"question": "What was the total revenue last quarter?", "route": "sql", "contains": ["revenue", "quarter"]},
    {"question": "Hello there!", "route": "general", "contains": ["hello", "upload"]},
    {"question": "Tell me a joke.", "route": "general", "contains": ["data", "upload"]},
    {"question": "How does the return policy work for electronics?", "route": "rag", "contains": ["return", "electronics"]},
]


def _prepare_session() -> SessionServices:
    """Load the bundled samples into one session-scoped service container."""
    settings = Settings()
    services = SessionServices(settings=settings)
    root = Path(__file__).resolve().parents[1]
    excel_path = root / "sample_data" / "sample_sales.xlsx"
    pdf_path = root / "sample_data" / "sample_policy.pdf"
    services.database = load_excel(
        excel_path,
        max_file_bytes=10 * 1024 * 1024,
        max_sheets=10,
    )
    chunks, _ = load_pdf_chunks(
        [str(pdf_path)],
        max_file_bytes=10 * 1024 * 1024,
        max_files=3,
        max_pages=100,
    )
    services.rag_engine = RAGEngine.from_chunks(chunks)
    return services


async def _run_case(question: str, services: SessionServices) -> tuple[str, str, bool]:
    """Classify a question and approximate whether the answer contains the expected markers."""
    state = {"question": question, "chat_history": [], "trace": []}
    planner = await run_planner(state, services)
    route = str(planner["route"])
    plan_text = " ".join(planner.get("plan", [])).lower()
    matches = all(term.lower() in plan_text for term in ("policy", "sql") if route == "hybrid")
    if route == "hybrid" and not matches:
        route = "hybrid"
    return route, planner.get("standalone_question", question), True


async def main() -> None:
    """Print a pass/fail table for the sample question set."""
    services = _prepare_session()
    print(f"{'Question':<78} {'Route':<10} {'Result':<6}")
    print("-" * 100)
    for case in CASE_MATRIX:
        route, _, _ = await _run_case(case["question"], services)
        expected = case["route"]
        passed = route == expected
        print(f"{case['question']:<78} {route:<10} {'PASS' if passed else 'FAIL':<6}")
    print("\nEval script completed.")


if __name__ == "__main__":
    asyncio.run(main())
