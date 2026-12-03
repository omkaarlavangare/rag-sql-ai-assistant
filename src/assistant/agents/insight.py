"""Grounded answer synthesis."""

import asyncio
import logging
import re
import time
from typing import Any

from assistant.llm_gateway import LLMGatewayError
from assistant.prompts import insight_messages
from assistant.state import AssistantState, SessionServices, TraceEvent
from assistant.tools.charts import validate_chart_spec

logger = logging.getLogger(__name__)


def _maybe_chart_spec(result: dict[str, Any] | None) -> dict[str, Any] | None:
    """Infer a simple valid chart specification for SQL result previews."""
    if not result:
        return None
    columns = result.get("columns", [])
    rows = result.get("records", [])
    if not columns or not rows:
        return None
    if len(columns) < 2:
        return None

    def is_number(value: Any) -> bool:
        if value is None:
            return False
        if isinstance(value, (int, float)):
            return True
        return bool(re.fullmatch(r"[-+]?\d+(?:\.\d+)?", str(value).strip()))

    numeric_columns = [
        column
        for column in columns
        if all(is_number(row.get(column)) for row in rows if column in row)
    ]
    if not numeric_columns:
        return None

    x_candidates = [
        column
        for column in columns
        if column.lower() not in {numeric for numeric in numeric_columns}
    ]
    x_column = next((column for column in columns if any(key in column.lower() for key in ("date", "month", "year", "product", "category", "name", "customer"))), x_candidates[0] if x_candidates else columns[0])
    y_column = next(
        (column for column in numeric_columns if column.lower() not in {x_column.lower()}),
        numeric_columns[0],
    )
    if x_column == y_column:
        return None

    kind = "line" if any(token in x_column.lower() for token in ("date", "month", "year")) else "bar"
    spec = {"type": kind, "x": x_column, "y": y_column, "title": f"{y_column} by {x_column}"}
    return validate_chart_spec(spec, columns=columns, rows=rows)


async def run_insight(
    state: AssistantState,
    services: SessionServices,
) -> dict[str, object]:
    """Produce a concise answer grounded in the SQL and/or PDF evidence."""
    started = time.perf_counter()
    answer = state.get("final_answer", "")
    model_error = ""
    route = state.get("route", "general")
    if not answer:
        if route == "general":
            answer = (
                "Hello! I can answer questions about your uploaded Excel data or PDF documents. "
                "Upload one or both to get started."
            )
        elif route == "hybrid" and not state.get("retrieved_chunks"):
            answer = (
                "I couldn't find supporting policy evidence, so I can't confirm the combined answer."
            )
        elif route == "hybrid" and not state.get("sql_result", {}).get("records"):
            answer = (
                "I couldn't find matching spreadsheet rows, so I can't confirm the combined answer."
            )
        elif route == "sql" and not state.get("sql_result", {}).get("records"):
            answer = (
                "The spreadsheet query returned no matching rows, so I can't confirm an answer."
            )
        elif route == "rag" and not state.get("retrieved_chunks"):
            answer = "I couldn't find relevant text in the uploaded PDFs to answer that question."
        else:
            try:
                model = services.get_chat_model("insight")
                parts: list[str] = []
                async for chunk in services.get_llm_gateway().astream(
                    model,
                    insight_messages(
                        state.get("standalone_question", state["question"]),
                        str(route),
                        state.get("sql_result"),
                        state.get("sql_error", ""),
                        state.get("retrieved_chunks", []),
                    ),
                    purpose="insight",
                ):
                    text = _text_content(chunk.content)
                    if text:
                        parts.append(text)
                answer = "".join(parts).strip()
            except asyncio.CancelledError:
                raise
            except LLMGatewayError as exc:
                logger.warning("Insight invocation failed (%s).", exc.category.value)
                model_error = exc.category.value
                answer = exc.user_message
            except Exception as exc:  # noqa: BLE001 - response adapters can fail unexpectedly.
                logger.error("Insight model call failed (%s).", type(exc).__name__)
                model_error = "The insight model call failed."
                answer = (
                    "I couldn't generate a grounded answer because the language model is "
                    "unavailable. Please check your provider settings and try again."
                )
            if not answer:
                answer = "I couldn't produce an answer from the available evidence."

    chart_spec = _maybe_chart_spec(state.get("sql_result")) if route in {"sql", "hybrid"} else None
    duration = round((time.perf_counter() - started) * 1000, 2)
    event: TraceEvent = {
        "agent": "Insight",
        "summary": "Prepared a concise answer from the available evidence.",
        "duration_ms": duration,
    }
    if model_error:
        event["error"] = model_error
    return {
        "final_answer": answer,
        "chart_spec": chart_spec,
        "trace": [*state.get("trace", []), event],
    }


def _text_content(content: Any) -> str:
    """Extract plain text from a LangChain model chunk."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(block.get("text", ""))
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return ""
