"""Typed graph state and per-session service container."""

from dataclasses import dataclass, field
from typing import Any, Literal, NotRequired, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel

from assistant.config import Settings
from assistant.tools.rag_engine import RAGEngine
from assistant.tools.sql_engine import SQLiteDatabase

Route = Literal["sql", "rag", "hybrid", "general"]


class SQLResult(TypedDict):
    """Bounded SQL result returned to the graph."""

    columns: list[str]
    records: list[dict[str, Any]]


class TraceEvent(TypedDict):
    """One observable graph-node result for the UI and logs."""

    agent: str
    summary: str
    duration_ms: float
    sql: NotRequired[str]
    error: NotRequired[str]
    sources: NotRequired[list[str]]


class AssistantState(TypedDict):
    """State passed between the planner, executor, and insight nodes."""

    question: str
    standalone_question: str
    chat_history: list[dict[str, str]]
    schema_summary: str
    route: Route
    plan: list[str]
    sql_query: str
    sql_result: SQLResult
    sql_error: str
    retrieved_chunks: list[dict[str, Any]]
    retrieved_facts: list[str]
    chart_spec: dict[str, Any] | None
    final_answer: str
    trace: list[TraceEvent]
    retry_count: int


@dataclass
class SessionServices:
    """Mutable resources owned by exactly one Chainlit user session."""

    settings: Settings
    database: SQLiteDatabase | None = None
    rag_engine: RAGEngine | None = None
    chat_model: BaseChatModel | None = None
    graph: Any | None = None
    chat_history: list[dict[str, str]] = field(default_factory=list)

    def get_chat_model(self) -> BaseChatModel:
        """Return this session's lazily initialized hosted chat model."""
        if self.chat_model is None:
            from assistant.llm import create_chat_model

            self.chat_model = create_chat_model(self.settings)
        return self.chat_model
