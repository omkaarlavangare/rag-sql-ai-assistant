"""LangGraph construction for the session-scoped SQL + RAG assistant."""

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from assistant.agents.executor import run_rag_executor, run_sql_executor
from assistant.agents.insight import run_insight
from assistant.agents.planner import run_planner
from assistant.state import AssistantState, SessionServices


def build_graph(services: SessionServices):
    """Build a graph whose mutable resources belong to one Chainlit session."""
    builder = StateGraph(AssistantState)

    async def planner_node(state: AssistantState) -> dict[str, object]:
        return await run_planner(state, services)

    async def sql_node(state: AssistantState) -> dict[str, object]:
        return await run_sql_executor(state, services)

    async def rag_node(state: AssistantState) -> dict[str, object]:
        return await run_rag_executor(state, services)

    async def insight_node(state: AssistantState) -> dict[str, object]:
        return await run_insight(state, services)

    builder.add_node("planner", planner_node)
    builder.add_node("sql_executor", sql_node)
    builder.add_node("rag_executor", rag_node)
    builder.add_node("insight", insight_node)
    builder.add_edge(START, "planner")
    builder.add_conditional_edges(
        "planner",
        lambda state: state.get("route", "general"),
        {
            "sql": "sql_executor",
            "rag": "rag_executor",
            "hybrid": "rag_executor",
            "general": "insight",
        },
    )
    builder.add_edge("sql_executor", "insight")
    builder.add_conditional_edges(
        "rag_executor",
        lambda state: state.get("route", "rag"),
        {
            "hybrid": "sql_executor",
            "rag": "insight",
            "sql": "insight",
            "general": "insight",
        },
    )
    builder.add_edge("insight", END)
    return builder.compile(checkpointer=MemorySaver())
