"""Tests for centralized provider calls, retry configuration, and error handling."""

import asyncio
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import pytest

from assistant.agents.executor import run_sql_executor
from assistant.agents.insight import run_insight
from assistant.agents.planner import PlannerDecision
from assistant.config import Settings
from assistant.graph import build_graph
from assistant.llm import create_chat_model
from assistant.llm_gateway import (
    LLMErrorCategory,
    LLMGateway,
    LLMGatewayError,
    get_llm_gateway,
    validate_user_question,
)
from assistant.state import SessionServices


class FakeAuthenticationError(Exception):
    status_code = 401


class FakePermissionError(Exception):
    status_code = 403


class FakeRateLimitError(Exception):
    status_code = 429


class FakeQuotaError(Exception):
    status_code = 429

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.body = {"error": {"code": "insufficient_quota", "message": "sensitive provider body"}}


class FakeServerError(Exception):
    status_code = 503


class FakeConnectionError(Exception):
    pass


class FakeProviderTimeoutError(TimeoutError):
    pass


@pytest.mark.parametrize(
    ("error", "category"),
    [
        (FakeAuthenticationError("secret"), LLMErrorCategory.AUTHENTICATION),
        (FakePermissionError("secret"), LLMErrorCategory.PERMISSION),
        (FakeRateLimitError("secret"), LLMErrorCategory.RATE_LIMIT),
        (FakeQuotaError("secret"), LLMErrorCategory.QUOTA_EXHAUSTED),
        (FakeServerError("secret"), LLMErrorCategory.SERVER),
        (FakeConnectionError("secret"), LLMErrorCategory.NETWORK),
        (FakeProviderTimeoutError("secret"), LLMErrorCategory.TIMEOUT),
    ],
)
def test_gateway_classifies_provider_failures_without_exposing_details(
    error: Exception,
    category: LLMErrorCategory,
) -> None:
    """Provider categories are stable and user messages omit provider payloads."""

    class FailingRunnable:
        async def ainvoke(
            self, _value: Any, *, config: dict[str, Any], **_kwargs: Any
        ) -> None:
            assert config["metadata"]["llm_purpose"] == "planner"
            raise error

    with pytest.raises(LLMGatewayError) as raised:
        asyncio.run(LLMGateway().ainvoke(FailingRunnable(), [], purpose="planner"))

    assert raised.value.category == category
    assert raised.value.original_exception is error
    assert raised.value.__cause__ is error
    assert "secret" not in raised.value.user_message
    assert "sensitive provider body" not in raised.value.user_message


def test_gateway_preserves_ainvoke_result_and_tags_purpose() -> None:
    """The gateway returns the original structured response and labels its call."""
    expected = PlannerDecision(
        standalone_question="Question",
        route="general",
        reason="Test",
        plan=[],
    )

    class FakeRunnable:
        async def ainvoke(
            self, _value: Any, *, config: dict[str, Any], **_kwargs: Any
        ) -> PlannerDecision:
            assert config["metadata"]["llm_purpose"] == "planner"
            return expected

    result = asyncio.run(LLMGateway().ainvoke(FakeRunnable(), [], purpose="planner"))

    assert result is expected


def test_structured_output_setup_failures_are_wrapped() -> None:
    """Errors while preparing structured output stay within gateway handling."""

    class UnsupportedStructuredModel:
        def with_structured_output(self, _schema: type[Any]) -> Any:
            raise FakePermissionError("private setup error")

    with pytest.raises(LLMGatewayError) as raised:
        asyncio.run(
            LLMGateway().ainvoke_structured(
                UnsupportedStructuredModel(),  # type: ignore[arg-type]
                PlannerDecision,
                [],
                purpose="planner",
            )
        )

    assert raised.value.category == LLMErrorCategory.PERMISSION
    assert "private" not in raised.value.user_message


def test_gateway_streams_original_chunks_and_metadata() -> None:
    """Streaming yields unmodified chunks and identifies the insight purpose."""
    chunk = SimpleNamespace(
        content="hello",
        response_metadata={"finish_reason": "stop"},
    )

    class FakeRunnable:
        async def astream(
            self, _value: Any, *, config: dict[str, Any], **_kwargs: Any
        ) -> AsyncIterator[Any]:
            assert config["metadata"]["llm_purpose"] == "insight"
            yield chunk

    async def collect() -> list[Any]:
        return [
            item
            async for item in LLMGateway().astream(
                FakeRunnable(),
                [],
                purpose="insight",
            )
        ]

    result = asyncio.run(collect())

    assert result == [chunk]
    assert result[0].response_metadata == {"finish_reason": "stop"}


def test_gateway_does_not_swallow_cancellation() -> None:
    """Cancellation remains cancellation rather than becoming a provider error."""

    class CancelledRunnable:
        async def ainvoke(
            self, _value: Any, *, config: dict[str, Any], **_kwargs: Any
        ) -> None:
            raise asyncio.CancelledError

        async def astream(
            self, _value: Any, *, config: dict[str, Any], **_kwargs: Any
        ) -> AsyncIterator[Any]:
            yield SimpleNamespace(content="partial")
            raise asyncio.CancelledError

    gateway = LLMGateway()

    async def cancel_stream() -> None:
        async for _chunk in gateway.astream(
            CancelledRunnable(),
            [],
            purpose="insight",
        ):
            pass

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(gateway.ainvoke(CancelledRunnable(), [], purpose="planner"))
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(cancel_stream())


def test_provider_sdk_retry_and_timeout_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    """Provider constructors receive one total Gemini attempt and zero Groq retries."""
    import langchain_google_genai
    import langchain_groq

    received: dict[str, dict[str, Any]] = {}

    def make_factory(provider: str):
        def factory(**kwargs: Any) -> object:
            received[provider] = kwargs
            return object()

        return factory

    monkeypatch.setattr(langchain_groq, "ChatGroq", make_factory("groq"))
    monkeypatch.setattr(
        langchain_google_genai,
        "ChatGoogleGenerativeAI",
        make_factory("gemini"),
    )
    groq_settings = Settings(
        llm_provider="groq",
        groq_api_key="not-a-real-key",
        llm_provider_timeout_seconds=10,
    )
    gemini_settings = Settings(
        llm_provider="gemini",
        google_api_key="not-a-real-key",
        llm_provider_timeout_seconds=10,
    )

    create_chat_model(groq_settings)
    create_chat_model(gemini_settings)

    assert received["groq"]["max_retries"] == 0
    assert received["groq"]["timeout"] == 10
    assert received["gemini"]["max_retries"] == 1
    assert received["gemini"]["timeout"] == 10_000


def test_provider_timeout_setting_must_be_positive() -> None:
    """An invalid provider timeout is rejected during settings validation."""
    for timeout in (0, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            Settings(llm_provider_timeout_seconds=timeout)


class FakePlannerRunnable:
    """Return a mocked structured route or raise a configured provider error."""

    def __init__(self, owner: "FakeModel", decision: PlannerDecision) -> None:
        self.owner = owner
        self.decision = decision

    async def ainvoke(
        self,
        _value: Any,
        *,
        config: dict[str, Any],
        **_kwargs: Any,
    ) -> PlannerDecision:
        self.owner.record(config, "planner")
        error = self.owner.planner_error or self.owner.error
        if error:
            raise error
        return self.decision


class FakeModel:
    """Fake chat model that requires gateway purpose metadata for every call."""

    def __init__(
        self,
        route: str,
        *,
        error: Exception | None = None,
        sql_responses: list[str] | None = None,
        partial_then_error: bool = False,
        planner_error: Exception | None = None,
        sql_error: Exception | None = None,
        insight_error: Exception | None = None,
    ) -> None:
        self.route = route
        self.error = error
        self.sql_responses = list(sql_responses or ["SELECT product FROM products"])
        self.partial_then_error = partial_then_error
        self.planner_error = planner_error
        self.sql_error = sql_error
        self.insight_error = insight_error
        self.calls: list[str] = []

    def record(self, config: dict[str, Any], purpose: str) -> None:
        assert config["metadata"]["llm_purpose"] == purpose
        self.calls.append(purpose)

    def with_structured_output(self, _schema: type[PlannerDecision]) -> FakePlannerRunnable:
        decision = PlannerDecision(
            standalone_question="Which products?",
            route=self.route,  # type: ignore[arg-type]
            reason="Mocked route",
            plan=["Use the mocked source."],
        )
        return FakePlannerRunnable(self, decision)

    async def ainvoke(
        self,
        _value: Any,
        *,
        config: dict[str, Any],
        **_kwargs: Any,
    ) -> Any:
        self.record(config, "sql_generation")
        error = self.sql_error or self.error
        if error:
            raise error
        response = self.sql_responses.pop(0)
        return SimpleNamespace(content=response)

    async def astream(
        self,
        _value: Any,
        *,
        config: dict[str, Any],
        **_kwargs: Any,
    ) -> AsyncIterator[Any]:
        self.record(config, "insight")
        error = self.insight_error or self.error
        if error:
            if self.partial_then_error:
                yield SimpleNamespace(content="partial answer")
            raise error
        yield SimpleNamespace(
            content="Grounded answer",
            response_metadata={"finish_reason": "stop"},
        )


class FakeDatabase:
    """Small synchronous database fake used by the graph and SQL executor tests."""

    schema_summary = "Table products: product (TEXT)"

    def execute_select(
        self,
        _query: str,
        *,
        max_rows: int,
        timeout_seconds: float,
    ) -> dict[str, Any]:
        assert max_rows > 0
        assert timeout_seconds > 0
        return {"columns": ["product"], "records": [{"product": "laptop"}]}


class FakeRAGEngine:
    """Return one deterministic document chunk without embedding or provider access."""

    def retrieve(self, _question: str, top_k: int) -> list[dict[str, Any]]:
        assert top_k > 0
        return [
            {
                "text": "Laptops have a 24-month warranty.",
                "metadata": {"source": "policy.pdf", "page": 1},
            }
        ]


def _initial_state(question: str) -> dict[str, Any]:
    return {
        "question": question,
        "standalone_question": question,
        "chat_history": [],
        "schema_summary": "Table products: product (TEXT)",
        "route": "general",
        "plan": [],
        "sql_query": "",
        "sql_result": {"columns": [], "records": []},
        "sql_error": "",
        "retrieved_chunks": [],
        "retrieved_facts": [],
        "chart_spec": None,
        "final_answer": "",
        "trace": [],
        "retry_count": 0,
    }


def _isolate_gateway(services: SessionServices) -> LLMGateway:
    """Keep process-wide counters isolated between unit tests."""
    gateway = LLMGateway(services.settings)
    services.get_llm_gateway = lambda: gateway  # type: ignore[method-assign]
    return gateway


@pytest.mark.parametrize(
    ("route", "expected_purposes"),
    [
        ("general", ["planner"]),
        ("sql", ["planner", "sql_generation", "insight"]),
        ("rag", ["planner", "insight"]),
        ("hybrid", ["planner", "sql_generation", "insight"]),
    ],
)
def test_all_routes_use_gateway_for_model_calls(
    route: str,
    expected_purposes: list[str],
) -> None:
    """All routed model calls include gateway metadata and preserve route behavior."""
    services = SessionServices(
        settings=Settings(),
        database=FakeDatabase() if route in {"sql", "hybrid"} else None,  # type: ignore[arg-type]
        rag_engine=FakeRAGEngine() if route in {"rag", "hybrid"} else None,  # type: ignore[arg-type]
    )
    _isolate_gateway(services)
    model = FakeModel(route)
    services.chat_model = model  # type: ignore[assignment]
    graph = build_graph(services)

    result = asyncio.run(
        graph.ainvoke(
            _initial_state("Test question"),
            config={"configurable": {"thread_id": f"gateway-{route}"}},
        )
    )

    assert result["route"] == route
    assert model.calls == expected_purposes
    if route != "general":
        assert result["final_answer"] == "Grounded answer"
    else:
        assert "upload" in result["final_answer"].lower()


@pytest.mark.parametrize(
    "error",
    [
        FakeAuthenticationError("private auth body"),
        FakeQuotaError("private quota body"),
        FakeProviderTimeoutError("private timeout body"),
    ],
)
def test_planner_provider_errors_stop_without_heuristic_followup(error: Exception) -> None:
    """A planner provider failure produces a safe terminal result, not a fallback route."""
    services = SessionServices(settings=Settings())
    _isolate_gateway(services)
    model = FakeModel("sql", error=error)
    services.chat_model = model  # type: ignore[assignment]
    graph = build_graph(services)

    result = asyncio.run(
        graph.ainvoke(
            _initial_state("What are the top products?"),
            config={"configurable": {"thread_id": "planner-provider-failure"}},
        )
    )

    assert model.calls == ["planner"]
    assert result["route"] == "general"
    assert "private" not in result["final_answer"]
    message = result["final_answer"].lower()
    if isinstance(error, FakeAuthenticationError):
        assert "authenticate" in message
    elif isinstance(error, FakeQuotaError):
        assert "quota" in message
    else:
        assert "timed out" in message


def test_model_construction_failure_is_terminal_and_sanitized(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A factory error cannot activate heuristic routing or expose its text."""
    import assistant.llm

    secret_text = "private constructor credential"
    factory_calls = 0

    def fail_factory(_settings: Settings) -> Any:
        nonlocal factory_calls
        factory_calls += 1
        raise RuntimeError(secret_text)

    monkeypatch.setattr(assistant.llm, "create_chat_model", fail_factory)
    services = SessionServices(
        settings=Settings(llm_circuit_cooldown_seconds=0.01),
        database=FakeDatabase(),  # type: ignore[arg-type]
    )
    _isolate_gateway(services)
    result = asyncio.run(
        build_graph(services).ainvoke(
            _initial_state("What are the top products?"),
            config={"configurable": {"thread_id": "construction-failure"}},
        )
    )

    assert factory_calls == 1
    assert services.chat_model is None
    assert result["route"] == "general"
    assert "configured" in result["final_answer"].lower()
    assert secret_text not in result["final_answer"]
    assert secret_text not in caplog.text


def test_hybrid_sql_provider_failure_skips_insight_after_pdf_retrieval() -> None:
    """Retrieved PDF evidence does not trigger Insight after terminal SQL provider failure."""
    services = SessionServices(
        settings=Settings(),
        database=FakeDatabase(),  # type: ignore[arg-type]
        rag_engine=FakeRAGEngine(),  # type: ignore[arg-type]
    )
    _isolate_gateway(services)
    model = FakeModel("hybrid", sql_error=FakeRateLimitError("private rate body"))
    services.chat_model = model  # type: ignore[assignment]

    result = asyncio.run(
        build_graph(services).ainvoke(
            _initial_state("Which laptops are covered by warranty?"),
            config={"configurable": {"thread_id": "hybrid-sql-provider-failure"}},
        )
    )

    assert model.calls == ["planner", "sql_generation"]
    assert result["retrieved_chunks"][0]["text"] == "Laptops have a 24-month warranty."
    assert "rate-limited" in result["final_answer"].lower()
    assert "private" not in result["final_answer"]


def test_invalid_planner_structure_does_not_fall_back_to_another_route() -> None:
    """Malformed structured output terminates safely instead of selecting a heuristic route."""

    class MalformedPlannerRunnable:
        def __init__(self, owner: FakeModel) -> None:
            self.owner = owner

        async def ainvoke(
            self, _value: Any, *, config: dict[str, Any], **_kwargs: Any
        ) -> dict[str, str]:
            self.owner.record(config, "planner")
            return {"route": "sql"}

    class MalformedPlannerModel(FakeModel):
        def with_structured_output(
            self,
            _schema: type[PlannerDecision],
        ) -> MalformedPlannerRunnable:
            return MalformedPlannerRunnable(self)

    services = SessionServices(settings=Settings())
    _isolate_gateway(services)
    model = MalformedPlannerModel("sql")
    services.chat_model = model  # type: ignore[assignment]
    graph = build_graph(services)

    result = asyncio.run(
        graph.ainvoke(
            _initial_state("What are the top products?"),
            config={"configurable": {"thread_id": "planner-invalid-structure"}},
        )
    )

    assert model.calls == ["planner"]
    assert result["route"] == "general"
    assert "request failed" in result["final_answer"].lower()


@pytest.mark.parametrize(
    "error",
    [FakeAuthenticationError("private auth body"), FakeQuotaError("private quota body")],
)
def test_sql_provider_errors_are_not_retried(error: Exception) -> None:
    """Provider failures do not consume SQL-format correction retries."""
    services = SessionServices(settings=Settings(), database=FakeDatabase())  # type: ignore[arg-type]
    _isolate_gateway(services)
    model = FakeModel("sql", error=error)
    services.chat_model = model  # type: ignore[assignment]
    state = _initial_state("What are the top products?")
    state["route"] = "sql"

    result = asyncio.run(run_sql_executor(state, services))

    assert model.calls == ["sql_generation"]
    assert result["retry_count"] == 0
    assert "private" not in result["final_answer"]


def test_insight_stream_provider_failure_returns_safe_final_answer() -> None:
    """A stream error after partial output becomes a safe terminal answer."""
    services = SessionServices(settings=Settings())
    _isolate_gateway(services)
    model = FakeModel(
        "sql",
        error=FakeProviderTimeoutError("private timeout body"),
        partial_then_error=True,
    )
    services.chat_model = model  # type: ignore[assignment]
    state = _initial_state("What are the products?")
    state["route"] = "sql"
    state["sql_result"] = {
        "columns": ["product"],
        "records": [{"product": "laptop"}],
    }

    result = asyncio.run(run_insight(state, services))

    assert model.calls == ["insight"]
    assert "timed out" in result["final_answer"].lower()
    assert "private" not in result["final_answer"]


def test_invalid_sql_can_be_corrected_twice() -> None:
    """Two invalid SQL responses can be followed by a successful third generation."""
    services = SessionServices(settings=Settings(), database=FakeDatabase())  # type: ignore[arg-type]
    _isolate_gateway(services)
    model = FakeModel(
        "sql",
        sql_responses=[
            "DELETE FROM products",
            "DROP TABLE products",
            "SELECT product FROM products",
        ],
    )
    services.chat_model = model  # type: ignore[assignment]
    state = _initial_state("What are the products?")
    state["route"] = "sql"

    result = asyncio.run(run_sql_executor(state, services))

    assert model.calls == ["sql_generation"] * 3
    assert result["retry_count"] == 2
    assert result["sql_result"]["records"] == [{"product": "laptop"}]


def test_invalid_sql_stops_after_two_correction_retries() -> None:
    """The SQL correction loop never makes more than three generations."""
    services = SessionServices(settings=Settings(), database=FakeDatabase())  # type: ignore[arg-type]
    _isolate_gateway(services)
    model = FakeModel("sql", sql_responses=["DELETE FROM products"] * 4)
    services.chat_model = model  # type: ignore[assignment]
    state = _initial_state("What are the products?")
    state["route"] = "sql"

    result = asyncio.run(run_sql_executor(state, services))

    assert model.calls == ["sql_generation"] * 3
    assert result["retry_count"] == 2
    assert "rejected" in result["final_answer"].lower()


def test_gateway_is_process_scoped() -> None:
    """All sessions receive the same lightweight gateway instance."""
    assert get_llm_gateway() is get_llm_gateway()


def test_question_and_prompt_input_limits_are_rejected_safely() -> None:
    """Question characters and complete serialized prompt bytes are bounded."""
    validate_user_question("1234", 4)
    with pytest.raises(LLMGatewayError) as question_error:
        validate_user_question("12345", 4)
    assert question_error.value.category == LLMErrorCategory.INPUT_TOO_LARGE

    gateway = LLMGateway(Settings(llm_max_input_bytes=128))
    invocation_count = 0

    class CountingRunnable:
        async def ainvoke(
            self,
            _value: Any,
            *,
            config: dict[str, Any],
            **_kwargs: Any,
        ) -> Any:
            nonlocal invocation_count
            invocation_count += 1
            return object()

    with pytest.raises(LLMGatewayError) as prompt_error:
        asyncio.run(
            gateway.ainvoke(
                CountingRunnable(),
                ["required system instructions", "x" * 256],
                purpose="planner",
            )
        )
    assert prompt_error.value.category == LLMErrorCategory.INPUT_TOO_LARGE
    assert invocation_count == 0


@pytest.mark.parametrize(
    ("provider", "token_parameter"),
    [("groq", "max_tokens"), ("gemini", "max_output_tokens")],
)
def test_output_caps_cover_structured_normal_and_streaming_calls(
    provider: str,
    token_parameter: str,
) -> None:
    """Each invocation style receives the purpose-specific provider token parameter."""
    settings = Settings(llm_provider=provider)  # type: ignore[arg-type]
    gateway = LLMGateway(settings)
    observed: list[tuple[str, int]] = []

    class CapturingRunnable:
        async def ainvoke(
            self,
            _value: Any,
            *,
            config: dict[str, Any],
            **kwargs: Any,
        ) -> Any:
            observed.append((config["metadata"]["llm_purpose"], kwargs[token_parameter]))
            return PlannerDecision(
                standalone_question="Question",
                route="general",
                reason="Test",
            )

        async def astream(
            self,
            _value: Any,
            *,
            config: dict[str, Any],
            **kwargs: Any,
        ) -> AsyncIterator[Any]:
            observed.append((config["metadata"]["llm_purpose"], kwargs[token_parameter]))
            yield SimpleNamespace(content="answer")

    class StructuredModel:
        def with_structured_output(self, _schema: type[Any]) -> CapturingRunnable:
            return CapturingRunnable()

    runnable = CapturingRunnable()

    async def invoke_all() -> None:
        with gateway.question_scope():
            await gateway.ainvoke(runnable, [], purpose="sql_generation")
            await gateway.ainvoke_structured(
                StructuredModel(),  # type: ignore[arg-type]
                PlannerDecision,
                [],
                purpose="planner",
            )
            async for _chunk in gateway.astream(runnable, [], purpose="insight"):
                pass

    asyncio.run(invoke_all())

    assert observed == [
        ("sql_generation", 512),
        ("planner", 512),
        ("insight", 1_024),
    ]


def test_per_question_minute_and_daily_call_budgets() -> None:
    """Reserved calls consume capacity before invocation and share limits across scopes."""
    gateway = LLMGateway(
        Settings(
            llm_max_calls_per_question=1,
            llm_global_calls_per_minute=2,
            llm_global_calls_per_day=3,
        )
    )

    class CountingRunnable:
        async def ainvoke(
            self,
            _value: Any,
            *,
            config: dict[str, Any],
            **_kwargs: Any,
        ) -> object:
            return object()

    async def run() -> None:
        with gateway.question_scope():
            await gateway.ainvoke(CountingRunnable(), [], purpose="planner")
            with pytest.raises(LLMGatewayError) as question_error:
                await gateway.ainvoke(CountingRunnable(), [], purpose="planner")
            assert question_error.value.category == LLMErrorCategory.BUDGET_EXHAUSTED

        with gateway.question_scope():
            await gateway.ainvoke(CountingRunnable(), [], purpose="planner")
        with gateway.question_scope(), pytest.raises(LLMGatewayError) as minute_error:
            await gateway.ainvoke(CountingRunnable(), [], purpose="planner")
        assert minute_error.value.category == LLMErrorCategory.BUDGET_EXHAUSTED

        daily_gateway = LLMGateway(
            Settings(llm_global_calls_per_minute=10, llm_global_calls_per_day=1)
        )
        with daily_gateway.question_scope():
            await daily_gateway.ainvoke(CountingRunnable(), [], purpose="planner")
        with daily_gateway.question_scope(), pytest.raises(LLMGatewayError) as day_error:
            await daily_gateway.ainvoke(CountingRunnable(), [], purpose="planner")
        assert day_error.value.category == LLMErrorCategory.BUDGET_EXHAUSTED

    asyncio.run(run())


def test_concurrent_reservations_cannot_exceed_global_budget() -> None:
    """Parallel sessions reserve against one atomic process-wide counter."""
    gateway = LLMGateway(
        Settings(llm_global_calls_per_minute=3, llm_global_calls_per_day=3)
    )
    invoked = 0

    class DelayedRunnable:
        async def ainvoke(
            self,
            _value: Any,
            *,
            config: dict[str, Any],
            **_kwargs: Any,
        ) -> object:
            nonlocal invoked
            invoked += 1
            await asyncio.sleep(0.01)
            return object()

    async def one_question() -> bool:
        with gateway.question_scope():
            try:
                await gateway.ainvoke(DelayedRunnable(), [], purpose="planner")
            except LLMGatewayError as error:
                assert error.category == LLMErrorCategory.BUDGET_EXHAUSTED
                return False
            return True

    async def run() -> list[bool]:
        return await asyncio.gather(*(one_question() for _ in range(10)))

    results = asyncio.run(run())
    assert sum(results) == 3
    assert invoked == 3


def test_circuit_opens_after_rate_limit_and_recovers_after_cooldown() -> None:
    """A rate-limit response blocks calls during cooldown without automatic retries."""
    gateway = LLMGateway(Settings(llm_circuit_cooldown_seconds=0.01))

    class ToggleRunnable:
        error: Exception | None = FakeRateLimitError("private rate body")
        calls = 0

        async def ainvoke(
            self,
            _value: Any,
            *,
            config: dict[str, Any],
            **_kwargs: Any,
        ) -> object:
            self.calls += 1
            if self.error:
                raise self.error
            return object()

    runnable = ToggleRunnable()

    async def run() -> None:
        with pytest.raises(LLMGatewayError) as provider_error:
            await gateway.ainvoke(runnable, [], purpose="planner")
        assert provider_error.value.category == LLMErrorCategory.RATE_LIMIT
        with pytest.raises(LLMGatewayError) as circuit_error:
            await gateway.ainvoke(runnable, [], purpose="planner")
        assert circuit_error.value.category == LLMErrorCategory.CIRCUIT_OPEN
        assert runnable.calls == 1
        await asyncio.sleep(0.02)
        runnable.error = None
        await gateway.ainvoke(runnable, [], purpose="planner")

    asyncio.run(run())
    assert runnable.calls == 2


def test_stream_cancellation_consumes_reserved_question_capacity() -> None:
    """A cancelled stream remains counted and cannot be retried in the same question."""
    gateway = LLMGateway(Settings(llm_max_calls_per_question=1))

    class CancelledStream:
        async def astream(
            self,
            _value: Any,
            *,
            config: dict[str, Any],
            **_kwargs: Any,
        ) -> AsyncIterator[Any]:
            yield SimpleNamespace(content="partial")
            raise asyncio.CancelledError

        async def ainvoke(
            self,
            _value: Any,
            *,
            config: dict[str, Any],
            **_kwargs: Any,
        ) -> object:
            return object()

    async def run() -> None:
        with gateway.question_scope():
            with pytest.raises(asyncio.CancelledError):
                async for _chunk in gateway.astream(
                    CancelledStream(),
                    [],
                    purpose="insight",
                ):
                    pass
            with pytest.raises(LLMGatewayError) as raised:
                await gateway.ainvoke(CancelledStream(), [], purpose="planner")
            assert raised.value.category == LLMErrorCategory.BUDGET_EXHAUSTED

    asyncio.run(run())


def test_failed_provider_attempt_consumes_question_capacity() -> None:
    """A failed request is reserved before invocation and cannot be retried."""
    gateway = LLMGateway(Settings(llm_max_calls_per_question=1))
    invocation_count = 0

    class FailingRunnable:
        async def ainvoke(
            self,
            _value: Any,
            *,
            config: dict[str, Any],
            **_kwargs: Any,
        ) -> object:
            nonlocal invocation_count
            invocation_count += 1
            raise FakeServerError("private server body")

    async def run() -> None:
        with gateway.question_scope():
            with pytest.raises(LLMGatewayError) as provider_error:
                await gateway.ainvoke(FailingRunnable(), [], purpose="planner")
            assert provider_error.value.category == LLMErrorCategory.SERVER
            with pytest.raises(LLMGatewayError) as budget_error:
                await gateway.ainvoke(FailingRunnable(), [], purpose="planner")
            assert budget_error.value.category == LLMErrorCategory.BUDGET_EXHAUSTED

    asyncio.run(run())
    assert invocation_count == 1
