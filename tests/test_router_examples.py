"""Basic route-classification smoke tests for the planner."""

import asyncio
from typing import Any

from assistant.agents.planner import PlannerDecision, run_planner
from assistant.config import Settings
from assistant.state import SessionServices


class FakePlannerRunnable:
    """Return a structured route decision without contacting a provider."""

    def __init__(self, decision: PlannerDecision) -> None:
        self.decision = decision

    async def ainvoke(
        self,
        _messages: Any,
        *,
        config: dict[str, Any],
        **_kwargs: Any,
    ) -> PlannerDecision:
        assert config["metadata"]["llm_purpose"] == "planner"
        return self.decision


class FakePlannerModel:
    """Provide the structured-output interface used by the planner."""

    def __init__(self, decision: PlannerDecision) -> None:
        self.decision = decision

    def with_structured_output(self, _schema: type[PlannerDecision]) -> FakePlannerRunnable:
        return FakePlannerRunnable(self.decision)


def test_route_classification_examples() -> None:
    """The planner should accept structured routes through the shared gateway."""
    cases = [
        ("What were the top 5 products by total revenue in 2025?", "sql"),
        (
            "What is the return window for electronic products, and how long does refund processing take?",
            "rag",
        ),
        (
            "How many laptops purchased in 2025 were still covered under the company warranty as of November 30, 2026?",
            "hybrid",
        ),
        ("How much does shipping cost?", "rag"),
        ("What is the refund policy?", "rag"),
        ("Which products have a warranty of 24 months?", "hybrid"),
    ]
    for question, expected_route in cases:
        services = SessionServices(settings=Settings())
        services.chat_model = FakePlannerModel(
            PlannerDecision(
                standalone_question=question,
                route=expected_route,
                reason="Mocked route for the example.",
                plan=["Retrieve policy evidence first."] if expected_route == "hybrid" else [],
            )
        )
        state = {"question": question, "chat_history": [], "trace": []}
        result = asyncio.run(run_planner(state, services))
        assert result["route"] == expected_route

        if expected_route == "hybrid":
            assert "policy" in " ".join(result["plan"]).lower()
