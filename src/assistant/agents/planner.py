"""Route and question-rewriting planner."""

import logging
import time
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from assistant.llm_gateway import LLMErrorCategory, LLMGatewayError
from assistant.prompts import planner_messages
from assistant.state import AssistantState, SessionServices, TraceEvent

logger = logging.getLogger(__name__)


class PlannerDecision(BaseModel):
    """Structured route decision returned by the planner model."""

    standalone_question: str
    route: Literal["sql", "rag", "hybrid", "general"]
    reason: str
    plan: list[str] = Field(default_factory=list)


def _resolve_follow_up_question(question: str, chat_history: list[dict[str, str]]) -> str:
    """Resolve a few common follow-up patterns using recent chat history."""
    cleaned = question.strip()
    if not cleaned:
        return cleaned
    lowered = cleaned.lower()
    if lowered.startswith(("what about ", "how about ", "and ", "now ", "show ", "why ")) and chat_history:
        previous = chat_history[-1].get("content", "").strip()
        if previous and not previous.lower().startswith(("hello", "hi ")):
            return f"{previous} {cleaned}".strip()
    return cleaned


def _keyword_route(question: str, chat_history: list[dict[str, str]]) -> PlannerDecision:
    """Use a conservative rule-based classifier to guard against weak LLM routing."""
    text = _resolve_follow_up_question(question, chat_history)
    lower = text.lower()
    policy_terms = {
        "warranty",
        "return",
        "shipping",
        "refund",
        "policy",
        "invoice",
        "terms",
        "window",
        "returns",
        "cost",
        "pricing",
        "coverage",
        "replace",
        "replacement",
        "exchange",
        "guarantee",
        "support",
        "after-sales",
    }
    sql_terms = {
        "revenue",
        "top",
        "sum",
        "average",
        "count",
        "last year",
        "year",
        "sales",
        "orders",
        "sold",
        "quarter",
        "month",
        "total",
        "rank",
    }

    if not text or any(
        token in lower for token in ("hello", "hi ", "hey", "thanks", "good morning", "good evening")
    ):
        return PlannerDecision(
            standalone_question=text,
            route="general",
            reason="The question is a greeting or general conversation.",
            plan=["Reply politely and steer the user toward uploading data."],
        )

    policy_hits = sum(1 for term in policy_terms if term in lower)
    sql_hits = sum(1 for term in sql_terms if term in lower)
    if policy_hits and sql_hits:
        return PlannerDecision(
            standalone_question=text,
            route="hybrid",
            reason="The question needs both spreadsheet values and policy facts.",
            plan=[
                "Retrieve the relevant policy fact(s) from the uploaded PDF(s) first.",
                "Use the retrieved fact(s) as constraints in the SQL query to answer the spreadsheet part.",
                "Combine the SQL result and the policy evidence in the final answer.",
            ],
        )
    if policy_hits:
        return PlannerDecision(
            standalone_question=text,
            route="rag",
            reason="The question references document policy or warranty information.",
            plan=["Search the uploaded PDFs for the relevant policy text.", "Answer from the retrieved document evidence."],
        )
    if sql_hits:
        return PlannerDecision(
            standalone_question=text,
            route="sql",
            reason="The question can be answered from spreadsheet data only.",
            plan=["Inspect the uploaded Excel schema.", "Write a safe SQLite query to answer it."],
        )
    return PlannerDecision(
        standalone_question=text,
        route="general",
        reason="The question does not match the available Excel or PDF data sources.",
        plan=["Briefly steer the user back toward their uploaded data and ask a relevant question."],
    )


def _fallback_route(question: str, chat_history: list[dict[str, str]]) -> PlannerDecision:
    """Rule-based fallback when the hosted model is unavailable."""
    return _keyword_route(question, chat_history)


def _planner_failure(
    state: AssistantState,
    question: str,
    started: float,
    error: LLMGatewayError,
) -> dict[str, object]:
    """Return a terminal, sanitized planner failure without selecting another route."""
    logger.warning("Planner invocation failed (%s).", error.category.value)
    duration = round((time.perf_counter() - started) * 1000, 2)
    event: TraceEvent = {
        "agent": "Planner",
        "summary": "The planner could not reach a usable model response.",
        "duration_ms": duration,
        "error": error.category.value,
    }
    return {
        "standalone_question": question,
        "route": "general",
        "plan": ["Report that the hosted language model is unavailable."],
        "final_answer": error.user_message,
        "trace": [*state.get("trace", []), event],
    }


async def run_planner(
    state: AssistantState,
    services: SessionServices,
) -> dict[str, object]:
    """Rewrite and classify one user message, with upload guards and a fallback route."""
    started = time.perf_counter()
    question = state["question"]
    chat_history = state.get("chat_history", [])
    rewritten_question = _resolve_follow_up_question(question, chat_history)
    error_message = ""
    heuristic = _keyword_route(rewritten_question, chat_history)
    sales_keywords = {
        "sales",
        "sold",
        "revenue",
        "orders",
        "top",
        "count",
        "sum",
        "average",
        "year",
        "month",
        "quarter",
    }
    try:
        model = services.get_chat_model("planner")
        decision = await services.get_llm_gateway().ainvoke_structured(
            model,
            PlannerDecision,
            planner_messages(rewritten_question, chat_history),
            purpose="planner",
        )
        if not isinstance(decision, PlannerDecision):
            decision = PlannerDecision.model_validate(decision)
        question_lower = rewritten_question.lower()
        has_sales_signal = any(term in question_lower for term in sales_keywords)
        use_heuristic = (
            (heuristic.route != "general" and decision.route == "general")
            or (heuristic.route == "rag" and decision.route == "hybrid" and not has_sales_signal)
            or (heuristic.route == "hybrid" and decision.route in {"sql", "rag"})
            or (
                heuristic.route == "rag"
                and decision.route == "sql"
                and "return" in question_lower
            )
        )
        if use_heuristic:
            decision = heuristic
    except LLMGatewayError as exc:
        return _planner_failure(state, rewritten_question, started, exc)
    except ValidationError as exc:
        return _planner_failure(
            state,
            rewritten_question,
            started,
            LLMGatewayError(LLMErrorCategory.PROVIDER, "planner", exc),
        )
    except Exception:
        logger.exception("Planner processing failed; using rule-based fallback.")
        decision = heuristic
        reason = decision.reason
        route = decision.route
        plan = decision.plan
        standalone_question = decision.standalone_question.strip() or rewritten_question
        if route == "hybrid":
            if services.database is None or services.rag_engine is None:
                error_message = (
                    "Please upload both an Excel workbook and policy PDFs before asking combined questions."
                )
        elif route == "sql" and services.database is None:
            error_message = (
                "Please upload an Excel (.xlsx) file before asking spreadsheet questions."
            )
        elif route == "rag" and services.rag_engine is None:
            error_message = (
                "Please upload one or more policy PDFs before asking document questions."
            )
    else:
        standalone_question = decision.standalone_question.strip() or rewritten_question
        route = decision.route
        reason = decision.reason.strip()
        plan = decision.plan or [f"Answer using the {route} route."]
        if route == "hybrid":
            plan = [
                "Retrieve the relevant policy fact(s) from the uploaded PDF(s) first.",
                "Use the retrieved fact(s) as constraints in the SQL query to answer the spreadsheet part.",
                "Combine the SQL result and the policy evidence in the final answer.",
            ]
            if services.database is None or services.rag_engine is None:
                error_message = (
                    "Please upload both an Excel workbook and policy PDFs before asking combined questions."
                )
        elif route == "sql" and services.database is None:
            error_message = (
                "Please upload an Excel (.xlsx) file before asking spreadsheet questions."
            )
        elif route == "rag" and services.rag_engine is None:
            error_message = (
                "Please upload one or more policy PDFs before asking document questions."
            )

    duration = round((time.perf_counter() - started) * 1000, 2)
    summary = f"Route: {route}. {reason}".strip()
    event: TraceEvent = {
        "agent": "Planner",
        "summary": summary,
        "duration_ms": duration,
    }
    if error_message:
        event["error"] = error_message
    return {
        "standalone_question": standalone_question,
        "route": route,
        "plan": plan,
        "final_answer": error_message,
        "trace": [*state.get("trace", []), event],
    }
