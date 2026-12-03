"""Centralized model invocation, usage controls, and safe provider errors."""

import asyncio
import contextvars
import json
import logging
import threading
import time
from collections import deque
from collections.abc import AsyncIterator, Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from enum import StrEnum
from functools import lru_cache
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import Runnable

from assistant.config import Settings, get_settings

LLMPurpose = Literal["planner", "sql_generation", "insight"]
logger = logging.getLogger(__name__)


class LLMErrorCategory(StrEnum):
    """Publicly safe categories for provider, budget, and configuration failures."""

    CONFIGURATION = "configuration"
    AUTHENTICATION = "authentication"
    PERMISSION = "permission"
    RATE_LIMIT = "rate_limit"
    QUOTA_EXHAUSTED = "quota_exhausted"
    NETWORK = "network"
    TIMEOUT = "timeout"
    SERVER = "server"
    PROVIDER = "provider"
    BUDGET_EXHAUSTED = "budget_exhausted"
    CIRCUIT_OPEN = "circuit_open"
    INPUT_TOO_LARGE = "input_too_large"


_USER_MESSAGES = {
    LLMErrorCategory.CONFIGURATION: (
        "The language model is not configured correctly. Please contact the app operator."
    ),
    LLMErrorCategory.AUTHENTICATION: (
        "The language model could not authenticate this request. Please contact the app operator."
    ),
    LLMErrorCategory.PERMISSION: (
        "The configured language model is not available to this account."
    ),
    LLMErrorCategory.RATE_LIMIT: (
        "The language model is temporarily rate-limited. Please try again later."
    ),
    LLMErrorCategory.QUOTA_EXHAUSTED: (
        "The language model quota appears to be exhausted. Please try again later."
    ),
    LLMErrorCategory.NETWORK: (
        "The assistant could not connect to the language model. Please try again."
    ),
    LLMErrorCategory.TIMEOUT: (
        "The language model request timed out. Please try again with a simpler question."
    ),
    LLMErrorCategory.SERVER: (
        "The language model is temporarily unavailable. Please try again later."
    ),
    LLMErrorCategory.PROVIDER: ("The language model request failed. Please try again later."),
    LLMErrorCategory.BUDGET_EXHAUSTED: (
        "The assistant has reached its current usage limit. Please wait and try again later."
    ),
    LLMErrorCategory.CIRCUIT_OPEN: (
        "The language model is temporarily paused after a provider or configuration error. "
        "Please try again later."
    ),
    LLMErrorCategory.INPUT_TOO_LARGE: (
        "This request contains too much text to process at once. Please shorten your question "
        "or reduce the amount of uploaded data."
    ),
}

_QUOTA_CODES = {
    "insufficient_quota",
    "insufficientquota",
    "quota_exceeded",
    "quotaexceeded",
    "resource_exhausted",
    "resourceexhausted",
}
_CIRCUIT_FAILURES = {
    LLMErrorCategory.CONFIGURATION,
    LLMErrorCategory.AUTHENTICATION,
    LLMErrorCategory.PERMISSION,
    LLMErrorCategory.RATE_LIMIT,
    LLMErrorCategory.QUOTA_EXHAUSTED,
}


class LLMGatewayError(RuntimeError):
    """A provider error with safe user text and the original exception retained."""

    def __init__(
        self,
        category: LLMErrorCategory,
        purpose: LLMPurpose | None,
        original_exception: Exception | None = None,
    ) -> None:
        self.category = category
        self.purpose = purpose
        self.original_exception = original_exception
        self.user_message = _USER_MESSAGES[category]
        super().__init__(self.user_message)


class _QuestionBudget:
    def __init__(self) -> None:
        self.calls = 0


_question_budget: contextvars.ContextVar[_QuestionBudget | None] = contextvars.ContextVar(
    "llm_question_budget",
    default=None,
)


def _error_status(error: Exception) -> int | None:
    """Return a numeric HTTP-style status exposed by either provider SDK."""
    for attribute in ("status_code", "code"):
        value = getattr(error, attribute, None)
        if isinstance(value, int):
            return value
    return None


def _quota_codes(value: object) -> set[str]:
    """Read structured code fields, never provider message or response text."""
    found: set[str] = set()
    if isinstance(value, Mapping):
        for key, item in value.items():
            if str(key).lower() in {"code", "reason", "status"} and isinstance(item, str):
                found.add(item.lower().replace("-", "_"))
            elif isinstance(item, Mapping):
                found.update(_quota_codes(item))
    return found


def _classify_provider_error(error: Exception) -> LLMErrorCategory:
    """Classify known SDK errors without exposing their messages or response bodies."""
    class_names = {base.__name__.lower() for base in type(error).__mro__}
    status = _error_status(error)
    codes = _quota_codes(getattr(error, "body", None))
    codes.update(_quota_codes(getattr(error, "details", None)))

    if codes & _QUOTA_CODES:
        return LLMErrorCategory.QUOTA_EXHAUSTED
    if status == 401 or any(
        "authentication" in name or "unauthorized" in name for name in class_names
    ):
        return LLMErrorCategory.AUTHENTICATION
    if status == 403 or any("permissiondenied" in name for name in class_names):
        return LLMErrorCategory.PERMISSION
    if status == 429 or any("ratelimit" in name for name in class_names):
        return LLMErrorCategory.RATE_LIMIT
    if any("timeout" in name or "deadlineexceeded" in name for name in class_names) or isinstance(
        error, TimeoutError
    ):
        return LLMErrorCategory.TIMEOUT
    if status is not None and status >= 500:
        return LLMErrorCategory.SERVER
    if any(
        marker in name
        for name in class_names
        for marker in ("connection", "connecterror", "network", "transport")
    ):
        return LLMErrorCategory.NETWORK
    return LLMErrorCategory.PROVIDER


def validate_user_question(question: str, max_chars: int) -> None:
    """Reject an overlong question before graph execution."""
    if len(question) > max_chars:
        raise LLMGatewayError(LLMErrorCategory.INPUT_TOO_LARGE, None)


def _json_default(value: object) -> object:
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        try:
            return model_dump(mode="json")
        except Exception as error:
            raise _InputSerializationError from error
    return repr(value)


class _InputSerializationError(Exception):
    """Raised when a prompt value cannot be safely measured."""


def _input_size_bytes(value: Any, schema: type[Any] | None = None) -> int:
    payload: dict[str, Any] = {"input": value}
    if schema is not None:
        schema_dump = getattr(schema, "model_json_schema", None)
        if callable(schema_dump):
            try:
                payload["structured_schema"] = schema_dump()
            except Exception as error:
                raise _InputSerializationError from error
        else:
            payload["structured_schema"] = repr(schema)
    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        default=_json_default,
        separators=(",", ":"),
    )
    return len(serialized.encode("utf-8"))


def _token_usage(value: Any) -> tuple[int | None, int | None]:
    """Extract usage counts when a provider response exposes them."""
    usage = getattr(value, "usage_metadata", None)
    if not isinstance(usage, Mapping):
        response_metadata = getattr(value, "response_metadata", None)
        if isinstance(response_metadata, Mapping):
            usage = response_metadata.get("token_usage") or response_metadata.get("usage")
    if not isinstance(usage, Mapping):
        return None, None

    input_tokens = usage.get("input_tokens", usage.get("prompt_tokens"))
    output_tokens = usage.get("output_tokens", usage.get("completion_tokens"))
    return (
        input_tokens if isinstance(input_tokens, int) else None,
        output_tokens if isinstance(output_tokens, int) else None,
    )


class LLMGateway:
    """Enforce process-wide call limits around every hosted-model invocation."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._lock = threading.Lock()
        self._minute_calls: deque[float] = deque()
        self._day = datetime.now(UTC).date()
        self._day_calls = 0
        self._attempt_count = 0
        self._circuit_until = 0.0
        self._circuit_category: LLMErrorCategory | None = None

    @staticmethod
    def _config(purpose: LLMPurpose) -> dict[str, dict[str, str]]:
        return {"metadata": {"llm_purpose": purpose}}

    @contextmanager
    def question_scope(self) -> Iterator[None]:
        """Create a fresh per-question call counter for one graph execution."""
        token = _question_budget.set(_QuestionBudget())
        try:
            yield
        finally:
            _question_budget.reset(token)

    def ensure_available(self, purpose: LLMPurpose | None = None) -> None:
        """Reject work while the process-wide provider circuit is open."""
        with self._lock:
            now = time.monotonic()
            if now >= self._circuit_until:
                self._circuit_until = 0.0
                self._circuit_category = None
                return
            category = self._circuit_category or LLMErrorCategory.PROVIDER
        logger.warning(
            "LLM request rejected purpose=%s attempt=0 outcome=circuit_open category=%s "
            "duration_ms=0 input_tokens=None output_tokens=None",
            purpose or "unknown",
            category.value,
        )
        raise LLMGatewayError(LLMErrorCategory.CIRCUIT_OPEN, purpose)

    def record_failure(
        self,
        category: LLMErrorCategory,
        purpose: LLMPurpose | None = None,
    ) -> None:
        """Open the shared cooldown circuit for quota, access, or configuration errors."""
        if category not in _CIRCUIT_FAILURES:
            return
        with self._lock:
            self._circuit_until = time.monotonic() + self.settings.llm_circuit_cooldown_seconds
            self._circuit_category = category
        logger.warning(
            "LLM circuit opened purpose=%s category=%s cooldown_seconds=%.1f",
            purpose or "unknown",
            category.value,
            self.settings.llm_circuit_cooldown_seconds,
        )

    def construction_error(
        self,
        error: Exception,
        purpose: LLMPurpose | None = None,
    ) -> LLMGatewayError:
        """Classify a model-factory failure without logging its exception text."""
        category = _classify_provider_error(error)
        if category == LLMErrorCategory.PROVIDER:
            category = LLMErrorCategory.CONFIGURATION
        self.record_failure(category, purpose)
        logger.warning(
            "LLM model construction failed purpose=%s attempt=0 category=%s duration_ms=0 "
            "input_tokens=None output_tokens=None",
            purpose or "unknown",
            category.value,
        )
        return LLMGatewayError(category, purpose, error)

    def _reserve(self, purpose: LLMPurpose) -> int:
        """Atomically reserve per-question and process-wide call capacity."""
        question = _question_budget.get()
        now = time.monotonic()
        utc_day = datetime.now(UTC).date()
        rejection: LLMErrorCategory | None = None
        with self._lock:
            if now < self._circuit_until:
                rejection = LLMErrorCategory.CIRCUIT_OPEN
            elif question is not None and question.calls >= self.settings.llm_max_calls_per_question:
                rejection = LLMErrorCategory.BUDGET_EXHAUSTED
            else:
                while self._minute_calls and now - self._minute_calls[0] >= 60:
                    self._minute_calls.popleft()
                if utc_day != self._day:
                    self._day = utc_day
                    self._day_calls = 0
                if (
                    len(self._minute_calls) >= self.settings.llm_global_calls_per_minute
                    or self._day_calls >= self.settings.llm_global_calls_per_day
                ):
                    rejection = LLMErrorCategory.BUDGET_EXHAUSTED
                else:
                    self._attempt_count += 1
                    attempt = self._attempt_count
                    if question is not None:
                        question.calls += 1
                    self._minute_calls.append(now)
                    self._day_calls += 1
                    return attempt
        logger.warning(
            "LLM request rejected purpose=%s attempt=0 outcome=budget_or_circuit category=%s "
            "duration_ms=0 input_tokens=None output_tokens=None",
            purpose,
            rejection.value if rejection else "unknown",
        )
        raise LLMGatewayError(rejection or LLMErrorCategory.BUDGET_EXHAUSTED, purpose)

    def _check_input(self, value: Any, purpose: LLMPurpose, schema: type[Any] | None = None) -> None:
        try:
            size_bytes = _input_size_bytes(value, schema)
        except (_InputSerializationError, TypeError, ValueError, RecursionError):
            logger.warning(
                "LLM request rejected purpose=%s attempt=0 outcome=input_size_error "
                "category=%s duration_ms=0 input_tokens=None output_tokens=None",
                purpose,
                LLMErrorCategory.INPUT_TOO_LARGE.value,
            )
            raise LLMGatewayError(LLMErrorCategory.INPUT_TOO_LARGE, purpose) from None
        if size_bytes > self.settings.llm_max_input_bytes:
            logger.warning(
                "LLM request rejected purpose=%s attempt=0 outcome=input_too_large "
                "category=%s duration_ms=0 input_bytes=%d limit_bytes=%d "
                "input_tokens=None output_tokens=None",
                purpose,
                LLMErrorCategory.INPUT_TOO_LARGE.value,
                size_bytes,
                self.settings.llm_max_input_bytes,
            )
            raise LLMGatewayError(LLMErrorCategory.INPUT_TOO_LARGE, purpose)

    def _output_limit(self, purpose: LLMPurpose) -> dict[str, int]:
        limits = {
            "planner": self.settings.llm_planner_max_output_tokens,
            "sql_generation": self.settings.llm_sql_max_output_tokens,
            "insight": self.settings.llm_insight_max_output_tokens,
        }
        name = "max_output_tokens" if self.settings.llm_provider == "gemini" else "max_tokens"
        return {name: limits[purpose]}

    def _log_result(
        self,
        purpose: LLMPurpose,
        attempt: int,
        outcome: str,
        started: float,
        usage: tuple[int | None, int | None] = (None, None),
        category: LLMErrorCategory | None = None,
    ) -> None:
        logger.info(
            "LLM invocation purpose=%s attempt=%d outcome=%s category=%s duration_ms=%.2f "
            "input_tokens=%s output_tokens=%s",
            purpose,
            attempt,
            outcome,
            category.value if category else "none",
            (time.perf_counter() - started) * 1000,
            usage[0],
            usage[1],
        )

    async def ainvoke(
        self,
        runnable: Runnable[Any, Any],
        value: Any,
        *,
        purpose: LLMPurpose,
    ) -> Any:
        """Run one non-streaming model invocation under the shared budgets."""
        return await self._ainvoke(runnable, value, purpose=purpose)

    async def _ainvoke(
        self,
        runnable: Runnable[Any, Any],
        value: Any,
        *,
        purpose: LLMPurpose,
        schema: type[Any] | None = None,
    ) -> Any:
        self._check_input(value, purpose, schema)
        attempt = self._reserve(purpose)
        started = time.perf_counter()
        try:
            result = await runnable.ainvoke(
                value,
                config=self._config(purpose),
                **self._output_limit(purpose),
            )
        except asyncio.CancelledError:
            self._log_result(purpose, attempt, "cancelled", started)
            raise
        except LLMGatewayError as error:
            self.record_failure(error.category, purpose)
            self._log_result(
                purpose,
                attempt,
                "failure",
                started,
                category=error.category,
            )
            raise
        except Exception as error:
            category = _classify_provider_error(error)
            self.record_failure(category, purpose)
            self._log_result(purpose, attempt, "failure", started, category=category)
            raise LLMGatewayError(category, purpose, error) from error
        self._log_result(purpose, attempt, "success", started, usage=_token_usage(result))
        return result

    async def ainvoke_structured(
        self,
        model: BaseChatModel,
        schema: type[Any],
        value: Any,
        *,
        purpose: LLMPurpose,
    ) -> Any:
        """Create and invoke a structured-output runnable under gateway controls."""
        try:
            runnable = model.with_structured_output(schema)
        except asyncio.CancelledError:
            raise
        except LLMGatewayError as error:
            self.record_failure(error.category, purpose)
            raise
        except Exception as error:
            category = _classify_provider_error(error)
            self.record_failure(category, purpose)
            logger.warning(
                "LLM structured setup failed purpose=%s category=%s",
                purpose,
                category.value,
            )
            raise LLMGatewayError(category, purpose, error) from error
        return await self._ainvoke(runnable, value, purpose=purpose, schema=schema)

    async def astream(
        self,
        runnable: Runnable[Any, Any],
        value: Any,
        *,
        purpose: LLMPurpose,
    ) -> AsyncIterator[Any]:
        """Stream original chunks while reserving capacity once for the full request."""
        self._check_input(value, purpose)
        attempt = self._reserve(purpose)
        started = time.perf_counter()
        usage: tuple[int | None, int | None] = (None, None)
        try:
            async for chunk in runnable.astream(
                value,
                config=self._config(purpose),
                **self._output_limit(purpose),
            ):
                chunk_usage = _token_usage(chunk)
                if chunk_usage != (None, None):
                    usage = chunk_usage
                yield chunk
        except asyncio.CancelledError:
            self._log_result(purpose, attempt, "cancelled", started, usage)
            raise
        except GeneratorExit:
            self._log_result(purpose, attempt, "cancelled", started, usage)
            raise
        except LLMGatewayError as error:
            self.record_failure(error.category, purpose)
            self._log_result(
                purpose,
                attempt,
                "failure",
                started,
                usage,
                error.category,
            )
            raise
        except Exception as error:
            category = _classify_provider_error(error)
            self.record_failure(category, purpose)
            self._log_result(purpose, attempt, "failure", started, usage, category)
            raise LLMGatewayError(category, purpose, error) from error
        else:
            self._log_result(purpose, attempt, "success", started, usage)


@lru_cache(maxsize=1)
def get_llm_gateway() -> LLMGateway:
    """Return the process-scoped gateway shared by all Chainlit sessions."""
    return LLMGateway()
