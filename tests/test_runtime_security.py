"""Focused tests for process-wide abuse and lifecycle controls."""

import asyncio
import importlib.util
import logging
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4

import pytest

from assistant import logging_setup
from assistant.agents.insight import run_insight
from assistant.config import Settings
from assistant.graph import build_graph
from assistant.logging_setup import qa_logging_enabled
from assistant.runtime_controls import (
    PasswordAttemptLimiter,
    SessionRegistry,
    SlidingWindowLimiter,
    reserve_slot,
    run_bounded_thread,
)
from assistant.state import SessionServices

_APP_SPEC = importlib.util.spec_from_file_location(
    "app",
    Path(__file__).resolve().parents[1] / "app.py",
)
assert _APP_SPEC is not None and _APP_SPEC.loader is not None
app = importlib.util.module_from_spec(_APP_SPEC)
sys.modules["app"] = app
with patch.object(logging_setup, "configure_logging"):
    _APP_SPEC.loader.exec_module(app)


def test_global_question_and_password_limits_are_shared_across_sessions() -> None:
    limiter = SlidingWindowLimiter(limit=2, window_seconds=60)
    assert limiter.admit()
    assert limiter.admit()
    assert not limiter.admit()

    passwords = PasswordAttemptLimiter(max_failures=2, window_seconds=60)
    assert passwords.check("wrong", "right") == "failed"
    assert passwords.check("wrong", "right") == "locked"
    assert passwords.check("right", "right") == "locked"


def test_concurrent_global_reservations_do_not_exceed_capacity() -> None:
    semaphore = threading.BoundedSemaphore(2)
    barrier = threading.Barrier(8)

    def try_reserve() -> bool:
        barrier.wait()
        with reserve_slot(semaphore) as acquired:
            if acquired:
                time.sleep(0.03)
            return acquired

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _index: try_reserve(), range(8)))

    assert sum(results) == 2
    with reserve_slot(semaphore) as acquired:
        assert acquired


def test_concurrency_slot_is_released_after_exception() -> None:
    semaphore = threading.BoundedSemaphore(1)
    with pytest.raises(RuntimeError), reserve_slot(semaphore) as acquired:
        assert acquired
        raise RuntimeError("expected test failure")
    with reserve_slot(semaphore) as acquired:
        assert acquired


def test_session_operations_are_isolated_and_cleanup_after_disconnect() -> None:
    registry = SessionRegistry(max_sessions=2, idle_timeout_seconds=60)
    cleaned: list[str] = []
    cleanup = lambda value: cleaned.append(value)
    assert registry.register("one", "resource-one", cleanup)
    assert registry.register("two", "resource-two", cleanup)
    assert not registry.register("three", "resource-three", cleanup)

    with registry.operation("one") as admitted:
        assert admitted
        with registry.operation("one") as overlapping:
            assert not overlapping
        registry.remove("one", cleanup)
        assert cleaned == []
    assert cleaned == ["resource-one"]
    registry.remove("two", cleanup)
    assert cleaned == ["resource-one", "resource-two"]


def test_session_registry_expires_idle_sessions() -> None:
    registry = SessionRegistry(max_sessions=1, idle_timeout_seconds=0)
    cleaned: list[str] = []
    assert registry.register("idle", "session-resource", cleaned.append)
    assert registry.expire(cleaned.append) == 1
    assert cleaned == ["session-resource"]


def test_session_cleanup_removes_only_its_chainlit_upload_directory() -> None:
    upload_root = Path(app.__file__).parent / ".files"
    created_root = not upload_root.exists()
    session_dir = upload_root / f"security-test-{uuid4().hex}"
    session_dir.mkdir(parents=True)
    (session_dir / "upload.tmp").write_text("temporary", encoding="utf-8")
    services = SessionServices(settings=Settings(), upload_directory=session_dir)

    try:
        app._cleanup_services(services)
        assert not session_dir.exists()
    finally:
        if created_root:
            upload_root.rmdir()


def test_cancelled_worker_holds_slot_until_thread_finishes() -> None:
    async def exercise() -> None:
        started = threading.Event()
        finish = threading.Event()
        semaphore = threading.BoundedSemaphore(1)

        def worker() -> None:
            started.set()
            finish.wait(timeout=2)

        async def run() -> None:
            with reserve_slot(semaphore) as acquired:
                assert acquired
                await run_bounded_thread(worker)

        task = asyncio.create_task(run())
        assert await asyncio.to_thread(started.wait, 1)
        task.cancel()
        await asyncio.sleep(0.02)
        assert not task.done()
        assert not semaphore.acquire(blocking=False)
        finish.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert semaphore.acquire(blocking=False)
        semaphore.release()

    asyncio.run(exercise())


def test_public_demo_uploads_are_rejected_server_side(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[str] = []

    class FakeMessage:
        def __init__(self, *, content: str, **_kwargs: object) -> None:
            self.content = content

        async def send(self) -> None:
            sent.append(self.content)

    monkeypatch.setattr(app.settings, "public_demo_mode", True)
    monkeypatch.setattr(app.cl, "Message", FakeMessage)

    assert not asyncio.run(app._process_excel_upload("outside-upload-root.xlsx"))
    assert sent and "disabled" in sent[0]


def test_password_gate_protects_message_processing(monkeypatch: pytest.MonkeyPatch) -> None:
    session_id = "security-test-session"
    state: dict[str, object] = {"demo_access_allowed": False}
    sent: list[str] = []

    class FakeMessage:
        def __init__(self, content: str = "not the password", **_kwargs: object) -> None:
            self.content = content
            self.elements: list[object] = []

        async def send(self) -> None:
            sent.append(self.content)

    class FakeUserSession:
        def get(self, key: str) -> object:
            return state.get(key)

        def set(self, key: str, value: object) -> None:
            state[key] = value

    monkeypatch.setattr(
        app.cl,
        "context",
        SimpleNamespace(session=SimpleNamespace(id=session_id)),
    )
    monkeypatch.setattr(app.cl, "user_session", FakeUserSession())
    monkeypatch.setattr(app.cl, "Message", FakeMessage)
    monkeypatch.setattr(app.settings, "demo_access_password", "configured-password")
    monkeypatch.setattr(app, "_PASSWORD_ATTEMPTS", PasswordAttemptLimiter(3, 60))
    monkeypatch.setattr(app, "_run_question", AsyncMock())
    assert app._SESSION_REGISTRY.register(session_id, object(), lambda _value: None)

    try:
        asyncio.run(app.on_message(FakeMessage()))
    finally:
        app._SESSION_REGISTRY.remove(session_id, lambda _value: None)

    assert sent and "password protected" in sent[0]
    app._run_question.assert_not_awaited()


@pytest.mark.parametrize(
    "callback_name",
    ["upload_excel_action", "upload_pdfs_action", "load_sample_action", "clear_data_action"],
)
def test_data_action_callbacks_require_authentication(
    callback_name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    allowed = AsyncMock(return_value=False)
    monkeypatch.setattr(app, "_protected_action_allowed", allowed)
    callback = getattr(app, callback_name)
    asyncio.run(callback(None))
    allowed.assert_awaited_once()


def test_public_demo_disables_detailed_qa_logging() -> None:
    assert not qa_logging_enabled(Settings(public_demo_mode=True, detailed_qa_logging=True))
    assert not qa_logging_enabled(Settings(public_demo_mode=False, detailed_qa_logging=False))


def test_public_demo_does_not_write_detailed_qa_records(monkeypatch: pytest.MonkeyPatch) -> None:
    writer = Mock()
    monkeypatch.setattr(app.settings, "public_demo_mode", True)
    monkeypatch.setattr(app.settings, "detailed_qa_logging", True)
    monkeypatch.setattr(app, "log_qa_record", writer)

    app._write_qa_log(
        session_id="session-id",
        original_question="sensitive question",
        state=None,
        started=time.perf_counter(),
        error="",
    )

    writer.assert_not_called()


def test_disabled_qa_logger_does_not_propagate_sensitive_records(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(logging_setup, "_QA_LOGGING_ENABLED", False)
    with caplog.at_level(logging.INFO, logger="assistant"):
        logging_setup.log_qa_record({"question": "private-question-marker"})
    assert "private-question-marker" not in caplog.text


def test_session_history_is_not_shared() -> None:
    first = SessionServices(settings=Settings())
    second = SessionServices(settings=Settings())
    first.chat_history.append({"role": "user", "content": "private"})
    assert second.chat_history == []


def test_graph_does_not_accumulate_checkpoints() -> None:
    graph = build_graph(SessionServices(settings=Settings()))
    assert graph.checkpointer is None


def test_hybrid_insight_does_not_invent_missing_pdf_evidence() -> None:
    services = SessionServices(settings=Settings())
    state = {
        "question": "Are these items still covered?",
        "standalone_question": "Are these items still covered?",
        "chat_history": [],
        "schema_summary": "",
        "route": "hybrid",
        "plan": [],
        "sql_query": "SELECT * FROM products LIMIT 200",
        "sql_result": {"columns": ["product"], "records": [{"product": "Laptop"}]},
        "sql_error": "",
        "retrieved_chunks": [],
        "retrieved_facts": [],
        "chart_spec": None,
        "final_answer": "",
        "trace": [],
        "retry_count": 0,
    }

    result = asyncio.run(run_insight(state, services))

    assert "can't confirm" in result["final_answer"].lower()
    assert services.chat_model is None
