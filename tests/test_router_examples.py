"""Basic route-classification smoke tests for the planner."""

import asyncio

from assistant.agents.planner import run_planner
from assistant.config import Settings
from assistant.state import SessionServices


def test_route_classification_examples() -> None:
    """The planner should classify the reference Stage 2 example questions correctly."""
    cases = [
        ("What were the top 5 products by revenue in the last year?", "sql"),
        ("What is the return window for electronic products?", "rag"),
        ("Which laptops sold in 2025 are still covered under the warranty policy?", "hybrid"),
        ("How much does shipping cost?", "rag"),
        ("What is the refund policy?", "rag"),
        ("Which products have a warranty of 24 months?", "hybrid"),
    ]
    for question, expected_route in cases:
        services = SessionServices(settings=Settings())
        state = {"question": question, "chat_history": [], "trace": []}
        result = asyncio.run(run_planner(state, services))
        assert result["route"] == expected_route

        if expected_route == "hybrid":
            assert "policy" in " ".join(result["plan"]).lower()
