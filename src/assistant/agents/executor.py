"""SQL and PDF retrieval executor nodes."""

import asyncio
import logging
import re
import time
from typing import Any

from assistant.llm_gateway import LLMGatewayError
from assistant.prompts import sql_messages
from assistant.runtime_controls import run_bounded_thread
from assistant.state import AssistantState, SessionServices, TraceEvent
from assistant.tools.sql_engine import SQLExecutionError
from assistant.tools.sql_guard import SQLValidationError, validate_select

logger = logging.getLogger(__name__)


def _sql_from_response(content: Any) -> str:
    """Extract a plain SQL statement from common model response shapes."""
    if isinstance(content, list):
        content = "\n".join(
            str(block.get("text", ""))
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    query = str(content).strip()
    if query.startswith("```"):
        query = query.split("\n", 1)[-1]
        query = query.removesuffix("```")
    if query.lower().startswith("sql\n"):
        query = query[4:]
    return query.strip()


def _extract_facts_from_chunks(chunks: list[dict[str, Any]], question: str) -> list[str]:
    """Pull a compact list of fact-like statements from retrieved policy chunks."""
    if not chunks:
        return []

    lower_question = question.lower()
    facts: list[str] = []
    for chunk in chunks[:5]:
        text = str(chunk.get("text", "")).strip()
        if not text:
            continue
        for pattern in (
            r"(?:\b\w+\s+)?(?:warranty|return window|return policy|shipping|refund|exchange|coverage)\s*(?:is|=|:|for|of)?\s*(?:\d+\s*(?:days?|weeks?|months?|years?))",
            r"(?:\b\w+\s+)?(?:warranty|return window|return policy|shipping|refund|exchange|coverage)\s*(?:is|=|:|for|of)?\s*(?:\d+(?:\.\d+)?)",
            r"(?:\d+\s*(?:days?|weeks?|months?|years?))\s*(?:warranty|return window|return policy|shipping|refund|exchange|coverage)",
        ):
            matches = re.findall(pattern, text, flags=re.IGNORECASE)
            if matches:
                for match in matches[:2]:
                    if isinstance(match, tuple):
                        value = " ".join(part.strip() for part in match if part).strip()
                    else:
                        value = str(match).strip()
                    if value:
                        facts.append(value)
                        break
        if any(term in lower_question for term in ("warranty", "return", "refund", "shipping")):
            for keyword in ("warranty", "return window", "refund", "shipping"):
                if keyword in text.lower():
                    sentence = text.strip().replace("\n", " ")
                    if len(sentence) > 180:
                        sentence = sentence[:180].rstrip() + "..."
                    facts.append(f"{keyword}: {sentence}")
                    break
        if len(facts) >= 4:
            break
    deduped: list[str] = []
    seen: set[str] = set()
    for fact in facts:
        key = fact.lower().strip()
        if key and key not in seen:
            seen.add(key)
            deduped.append(fact)
    return deduped[:5]


async def run_sql_executor(
    state: AssistantState,
    services: SessionServices,
) -> dict[str, object]:
    """Generate, validate, and execute one guarded read-only SQL query."""
    started = time.perf_counter()
    if state.get("final_answer"):
        return {}
    database = services.database
    if database is None:
        message = "Please upload an Excel (.xlsx) file before asking spreadsheet questions."
        return _sql_error_update(state, started, message, message)

    query = ""
    retry_count = int(state.get("retry_count", 0))
    max_retries = 2
    for attempt in range(max_retries + 1):
        try:
            model = services.get_chat_model("sql_generation")
            response = await services.get_llm_gateway().ainvoke(
                model,
                sql_messages(
                    state.get("standalone_question", state["question"]),
                    database.schema_summary,
                    state.get("retrieved_facts", []),
                    services.settings.sql_max_rows,
                ),
                purpose="sql_generation",
            )
            query = _sql_from_response(response.content)
            query = validate_select(query, max_rows=services.settings.sql_max_rows)
            break
        except asyncio.CancelledError:
            raise
        except LLMGatewayError as exc:
            logger.warning("SQL model invocation failed (%s).", exc.category.value)
            return _sql_error_update(
                state,
                started,
                query,
                exc.user_message,
                retry_count=retry_count,
            )
        except SQLValidationError as exc:
            logger.warning("Generated SQL was blocked by the safety validator.")
            retry_count = min(attempt + 1, max_retries)
            if attempt >= max_retries:
                return _sql_error_update(
                    state,
                    started,
                    query,
                    f"The generated SQL was rejected: {exc}",
                    error=exc,
                    retry_count=retry_count,
                )
        except Exception as exc:  # noqa: BLE001 - response adapters can fail in provider-specific ways.
            logger.error("SQL response processing failed (%s).", type(exc).__name__)
            message = "The SQL query could not be prepared. Please try rephrasing your question."
            return _sql_error_update(
                state,
                started,
                query,
                message,
                error=exc,
                retry_count=retry_count,
            )

    try:
        result = await run_bounded_thread(
            database.execute_select,
            query,
            max_rows=services.settings.sql_max_rows,
            timeout_seconds=services.settings.sql_timeout_seconds,
        )
    except SQLExecutionError as exc:
        logger.warning("Read-only SQL execution failed (%s).", type(exc).__name__)
        retry_count = min(retry_count + 1, max_retries + 1)
        if retry_count > max_retries:
            retry_count = max_retries + 1
        return _sql_error_update(
            state,
            started,
            query,
            f"The SQL failed during execution after {retry_count} attempt(s): {exc}",
            error=exc,
            retry_count=retry_count,
        )

    duration = round((time.perf_counter() - started) * 1000, 2)
    rows = len(result["records"])
    event: TraceEvent = {
        "agent": "Executor",
        "summary": f"Ran a validated query and returned {rows} row(s).",
        "duration_ms": duration,
        "sql": query,
    }
    return {
        "sql_query": query,
        "sql_result": result,
        "sql_error": "",
        "retry_count": retry_count,
        "trace": [*state.get("trace", []), event],
    }


async def run_rag_executor(
    state: AssistantState,
    services: SessionServices,
) -> dict[str, object]:
    """Retrieve the closest PDF chunks and pull fact-like snippets for hybrid queries."""
    started = time.perf_counter()
    if state.get("final_answer"):
        return {}
    engine = services.rag_engine
    if engine is None:
        message = "Please upload one or more policy PDFs before asking document questions."
        return _sql_error_update(state, started, message, message)

    try:
        chunks = await run_bounded_thread(
            engine.retrieve,
            state.get("standalone_question", state["question"]),
            services.settings.rag_top_k,
        )
    except Exception as exc:  # noqa: BLE001 - retrieval backends may raise varied errors.
        logger.error("PDF retrieval failed (%s).", type(exc).__name__)
        message = "The PDF search failed. Please try again or re-upload the documents."
        return _sql_error_update(state, started, message, message, error=exc)

    facts = _extract_facts_from_chunks(chunks, state.get("standalone_question", state["question"]))
    sources = sorted(
        {
            f"{chunk['metadata'].get('source', 'unknown')}, page "
            f"{chunk['metadata'].get('page', 'unknown')}"
            for chunk in chunks
        }
    )
    duration = round((time.perf_counter() - started) * 1000, 2)
    event: TraceEvent = {
        "agent": "Executor",
        "summary": f"Retrieved {len(chunks)} PDF excerpt(s).",
        "duration_ms": duration,
        "sources": sources,
    }
    return {
        "retrieved_chunks": chunks,
        "retrieved_facts": facts,
        "trace": [*state.get("trace", []), event],
    }


def _sql_error_update(
    state: AssistantState,
    started: float,
    query: str,
    message: str,
    *,
    error: Exception | None = None,
    retry_count: int | None = None,
) -> dict[str, object]:
    """Create a user-facing execution failure and trace event."""
    duration = round((time.perf_counter() - started) * 1000, 2)
    event: TraceEvent = {
        "agent": "Executor",
        "summary": message,
        "duration_ms": duration,
        "error": message,
    }
    update: dict[str, object] = {
        "sql_query": query,
        "sql_error": message,
        "final_answer": message,
        "trace": [*state.get("trace", []), event],
    }
    if retry_count is not None:
        update["retry_count"] = retry_count
    elif error is not None:
        update["retry_count"] = state.get("retry_count", 0)
    return update
