"""Chainlit entry point for the session-isolated SQL + RAG assistant."""

import asyncio
import logging
import shutil
import sqlite3
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeGuard

import chainlit as cl
import pandas as pd
from chainlit.element import Element
from langchain_core.messages import BaseMessage

from assistant.config import get_settings
from assistant.graph import build_graph
from assistant.ingest import IngestionError
from assistant.ingest.excel_loader import load_excel
from assistant.ingest.pdf_loader import load_pdf_chunks
from assistant.llm_gateway import LLMGatewayError, get_llm_gateway, validate_user_question
from assistant.logging_setup import configure_logging, log_qa_record, qa_logging_enabled
from assistant.runtime_controls import (
    PasswordAttemptLimiter,
    SessionRegistry,
    SlidingWindowLimiter,
    reserve_slot,
    run_bounded_thread,
)
from assistant.state import AssistantState, SessionServices
from assistant.tools.charts import chart_spec_to_figure
from assistant.tools.rag_engine import RAGEngine

settings = get_settings()
configure_logging(settings)
logger = logging.getLogger("assistant.app")
_GLOBAL_QUESTION_LIMITER = SlidingWindowLimiter(
    settings.global_max_questions_per_window,
    settings.rate_limit_window_minutes * 60,
)
_PASSWORD_ATTEMPTS = PasswordAttemptLimiter(
    settings.demo_password_max_failures,
    settings.demo_password_window_minutes * 60,
)
_QUESTION_SLOTS = threading.BoundedSemaphore(settings.max_concurrent_questions)
_INGESTION_SLOTS = threading.BoundedSemaphore(settings.max_concurrent_ingestions)
_SESSION_REGISTRY = SessionRegistry(
    settings.max_active_sessions,
    settings.session_idle_timeout_seconds,
)
_SESSION_CLEANUP_TASK: asyncio.Task[None] | None = None
STARTER_QUESTIONS = [
    "What were the top 5 products by total revenue in 2025?",
    "What is the return window for electronic products, and how long does refund processing take?",
    "How many laptops purchased in 2025 were still covered under the company warranty as of November 30, 2026?",
]


def _services() -> SessionServices:
    """Return the current user's private runtime services."""
    if not _SESSION_REGISTRY.touch(cl.context.session.id):
        raise RuntimeError("The session is inactive or has expired.")
    services = cl.user_session.get("services")
    if not isinstance(services, SessionServices):
        services = SessionServices(settings=settings)
        services.graph = build_graph(services)
        cl.user_session.set("services", services)
    return services


def _max_bytes(size_mb: int) -> int:
    """Convert the user-facing megabyte limit to bytes."""
    return size_mb * 1024 * 1024


def _session_rate_limited() -> bool:
    """Enforce a simple per-session rate limit in a fixed time window."""
    history = cl.user_session.get("rate_limit_history") or []
    now = time.time()
    window_seconds = settings.rate_limit_window_minutes * 60
    history = [stamp for stamp in history if now - float(stamp) < window_seconds]
    if len(history) >= settings.max_questions_per_window:
        cl.user_session.set("rate_limit_history", history)
        return True
    history.append(now)
    cl.user_session.set("rate_limit_history", history)
    return False


def _session_is_authenticated() -> bool:
    """Return whether the current session passed the optional demo gate."""
    if not settings.demo_access_password:
        return True
    return bool(cl.user_session.get("demo_access_allowed"))


def _cleanup_services(value: Any) -> None:
    """Release resources from a disconnected or expired session."""
    if isinstance(value, SessionServices):
        upload_directory = value.upload_directory
        try:
            value.cleanup()
        except sqlite3.Error:
            logger.warning("A session database could not be closed during cleanup.")
        if upload_directory is not None:
            upload_root = (Path(__file__).parent / ".files").resolve()
            resolved_directory = upload_directory.resolve()
            if resolved_directory.parent == upload_root and resolved_directory.exists():
                try:
                    shutil.rmtree(resolved_directory)
                except OSError:
                    logger.warning("A session upload directory could not be removed.")


def _expire_idle_sessions() -> None:
    _SESSION_REGISTRY.expire(_cleanup_services)


async def _session_cleanup_loop() -> None:
    """Periodically release resources belonging to expired sessions."""
    interval = min(60.0, settings.session_idle_timeout_seconds)
    while True:
        await asyncio.sleep(interval)
        _expire_idle_sessions()


def _ensure_session_cleanup_task() -> None:
    global _SESSION_CLEANUP_TASK
    if _SESSION_CLEANUP_TASK is None or _SESSION_CLEANUP_TASK.done():
        _SESSION_CLEANUP_TASK = asyncio.create_task(_session_cleanup_loop())


async def _protected_action_allowed() -> bool:
    """Check that the current session is active and authenticated."""
    session_id = cl.context.session.id
    if not _SESSION_REGISTRY.touch(session_id):
        await cl.Message(content="This session has expired. Please refresh the page.").send()
        return False
    if not _session_is_authenticated():
        await cl.Message(
            content="This demo is password protected. Enter the password in chat before using actions."
        ).send()
        return False
    return True


async def _custom_uploads_allowed() -> bool:
    """Enforce public-demo upload restrictions at the server boundary."""
    if not settings.public_demo_mode:
        return True
    await cl.Message(
        content="Custom file uploads are disabled in this public demo. Use the bundled sample data instead."
    ).send()
    return False


def _delete_uploaded_file(file_path: str | Path) -> None:
    """Delete an ingested file only when it is inside Chainlit's upload directory."""
    upload_root = (Path(__file__).parent / ".files").resolve()
    resolved = Path(file_path).resolve()
    if upload_root not in resolved.parents:
        return
    try:
        resolved.unlink(missing_ok=True)
    except OSError:
        logger.warning("A temporary uploaded file could not be removed.")


def _delete_uploaded_files(file_paths: list[str | Path]) -> None:
    for file_path in file_paths:
        _delete_uploaded_file(file_path)


def _delete_message_uploads(message: cl.Message) -> None:
    elements = [element for element in (message.elements or []) if isinstance(element, Element)]
    _delete_uploaded_files([element.path for element in elements if element.path])


def _upload_actions() -> list[cl.Action]:
    """Create upload actions for a current-message data control card."""
    if settings.public_demo_mode:
        return []
    return [
        cl.Action(
            name="upload_excel",
            label="Upload Excel (.xlsx)",
            payload={},
            icon="table",
        ),
        cl.Action(
            name="upload_pdfs",
            label="Upload PDFs (policy docs)",
            payload={},
            icon="file-text",
        ),
    ]


async def _ask_for_excel() -> None:
    """Prompt the current user to upload one XLSX workbook."""
    if not await _custom_uploads_allowed():
        return
    response = await cl.AskFileMessage(
        content=(
            "Choose an Excel workbook (.xlsx). Uploading a new workbook replaces the current one. "
            f"Workbook data is limited to {settings.excel_max_cells:,} cells."
        ),
        accept={"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": [".xlsx"]},
        max_size_mb=settings.excel_max_size_mb,
        max_files=1,
        timeout=180,
    ).send()
    if not response:
        await cl.Message(
            content="No Excel file was uploaded. You can try again at any time.",
            actions=_upload_actions(),
        ).send()
        return

    await _process_excel_upload(response[0].path, response[0].name)


async def _process_excel_upload(file_path: str, source_filename: str | None = None) -> bool:
    """Reserve ingestion capacity, enforce mode, and remove temporary upload files."""
    if not await _custom_uploads_allowed():
        _delete_uploaded_file(file_path)
        return False
    with reserve_slot(_INGESTION_SLOTS) as acquired:
        if not acquired:
            _delete_uploaded_file(file_path)
            await cl.Message(
                content="Another file is being processed. Please wait and try again."
            ).send()
            return False
        try:
            return await _process_excel_upload_locked(file_path, source_filename)
        finally:
            _delete_uploaded_file(file_path)


async def _process_excel_upload_locked(
    file_path: str,
    source_filename: str | None = None,
) -> bool:
    """Load one workbook while the process-wide ingestion slot is held."""
    progress = cl.Message(content=f"Loading Excel workbook: {source_filename or 'uploaded file'}...")
    await progress.send()
    try:
        database = await run_bounded_thread(
            load_excel,
            file_path,
            max_file_bytes=_max_bytes(settings.excel_max_size_mb),
            max_sheets=settings.excel_max_sheets,
            max_cells=settings.excel_max_cells,
            source_filename=source_filename,
        )
    except (ValueError, OSError) as exc:
        logger.warning("Excel upload rejected (%s).", type(exc).__name__)
        progress.content = str(exc)
        progress.actions = _upload_actions()
        await progress.update()
        return False
    except Exception as exc:  # noqa: BLE001 - parser and embedding libraries raise varied errors.
        logger.error("Unexpected Excel ingestion failure (%s).", type(exc).__name__)
        progress.content = (
            "I couldn't process that workbook. Please check that it is a valid .xlsx file."
        )
        progress.actions = _upload_actions()
        await progress.update()
        return False

    services = _services()
    if services.database is not None:
        services.database.close()
    services.database = database
    summary = "\n".join(
        f"- **{table}** — {', '.join(database.table_columns[table]) or '(no columns)'} "
        f"({database.table_row_counts[table]} rows)"
        for table in database.table_row_counts
    )
    progress.content = f"Excel data is ready:\n\n{summary}"
    progress.actions = _upload_actions()
    await progress.update()
    return True


async def _ask_for_pdfs() -> None:
    """Prompt the current user to upload policy and documentation PDFs."""
    if not await _custom_uploads_allowed():
        return
    response = await cl.AskFileMessage(
        content=(
            "Choose up to "
            f"{settings.pdf_max_files} PDF files (maximum {settings.pdf_max_pages} pages and "
            f"{settings.pdf_max_text_chars:,} extracted characters total). "
            "A new upload replaces the current PDF collection."
        ),
        accept={"application/pdf": [".pdf"]},
        max_size_mb=settings.pdf_max_size_mb,
        max_files=settings.pdf_max_files,
        timeout=180,
    ).send()
    if not response:
        await cl.Message(
            content="No PDF files were uploaded. You can try again at any time.",
            actions=_upload_actions(),
        ).send()
        return

    await _process_pdf_uploads([item.path for item in response])


async def _process_pdf_uploads(file_paths: list[str]) -> bool:
    """Reserve ingestion capacity and remove temporary PDF files."""
    if not await _custom_uploads_allowed():
        _delete_uploaded_files(file_paths)
        return False
    with reserve_slot(_INGESTION_SLOTS) as acquired:
        if not acquired:
            _delete_uploaded_files(file_paths)
            await cl.Message(
                content="Another file is being processed. Please wait and try again."
            ).send()
            return False
        try:
            return await _process_pdf_uploads_locked(file_paths)
        finally:
            _delete_uploaded_files(file_paths)


async def _process_pdf_uploads_locked(file_paths: list[str]) -> bool:
    """Index PDFs while the process-wide ingestion slot is held."""
    progress = cl.Message(content="Reading PDF files and extracting text...")
    await progress.send()
    try:
        chunks, page_count = await run_bounded_thread(
            load_pdf_chunks,
            file_paths,
            max_file_bytes=_max_bytes(settings.pdf_max_size_mb),
            max_files=settings.pdf_max_files,
            max_pages=settings.pdf_max_pages,
            max_text_chars=settings.pdf_max_text_chars,
        )
        progress.content = f"Extracted text from {page_count} PDF page(s). Building search index..."
        await progress.update()
        cache_dir = (
            str(settings.embedding_cache_dir) if settings.embedding_cache_dir is not None else None
        )
        engine = await run_bounded_thread(RAGEngine.from_chunks, chunks, cache_dir=cache_dir)
    except IngestionError as exc:
        logger.warning("PDF upload rejected (%s).", type(exc).__name__)
        progress.content = str(exc)
        progress.actions = _upload_actions()
        await progress.update()
        return False
    except Exception as exc:  # noqa: BLE001 - parser and embedding libraries raise varied errors.
        logger.error("PDF ingestion or embedding failed (%s).", type(exc).__name__)
        progress.content = "I couldn't process those PDFs. Please check the files and try again."
        progress.actions = _upload_actions()
        await progress.update()
        return False

    _services().rag_engine = engine
    sources = ", ".join(sorted({str(item["metadata"]["source"]) for item in chunks}))
    progress.content = (
        f"PDF data is ready: **{page_count} pages**, **{len(chunks)} text chunks** "
        f"from {sources}."
    )
    progress.actions = _upload_actions()
    await progress.update()
    return True


async def _process_attached_files(message: cl.Message) -> bool:
    """Ingest supported files attached directly to a chat message."""
    elements = [
        element for element in (message.elements or []) if isinstance(element, Element)
    ]
    file_paths = [element.path for element in elements if element.path]
    try:
        if not await _custom_uploads_allowed():
            return False
        return await _process_attached_files_content(elements)
    finally:
        _delete_uploaded_files(file_paths)


async def _process_attached_files_content(elements: list[Element]) -> bool:
    """Validate and ingest attached files after the public-mode check."""
    if not elements:
        return False

    excel_files: list[tuple[str, str]] = []
    pdf_paths: list[str] = []
    for element in elements:
        if not element.path or not element.mime:
            await cl.Message(
                content="An attached file could not be accessed. Please try again.",
                actions=_upload_actions(),
            ).send()
            return False
        if element.mime == "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet":
            excel_files.append((element.path, element.name))
        elif element.mime == "application/pdf":
            pdf_paths.append(element.path)
        else:
            await cl.Message(
                content="Only Excel (.xlsx) and PDF files are supported.",
                actions=_upload_actions(),
            ).send()
            return False

    if len(excel_files) > 1:
        await cl.Message(
            content="Attach only one Excel workbook per message.",
            actions=_upload_actions(),
        ).send()
        return False
    if excel_files and not await _process_excel_upload(*excel_files[0]):
        return False
    return not pdf_paths or await _process_pdf_uploads(pdf_paths)


async def _load_sample_data() -> None:
    """Load the bundled XLSX and PDF examples into this session."""
    with reserve_slot(_INGESTION_SLOTS) as acquired:
        if not acquired:
            await cl.Message(
                content="Another file is being processed. Please wait and try again."
            ).send()
            return
        await _load_sample_data_locked()


async def _load_sample_data_locked() -> None:
    """Load bundled examples while the process-wide ingestion slot is held."""
    sample_dir = Path(__file__).parent / "sample_data"
    excel_path = sample_dir / "sample_sales.xlsx"
    pdf_path = sample_dir / "sample_policy.pdf"
    services = _services()
    try:
        database = await run_bounded_thread(
            load_excel,
            excel_path,
            max_file_bytes=_max_bytes(settings.excel_max_size_mb),
            max_sheets=settings.excel_max_sheets,
            max_cells=settings.excel_max_cells,
        )
        chunks, page_count = await run_bounded_thread(
            load_pdf_chunks,
            [pdf_path],
            max_file_bytes=_max_bytes(settings.pdf_max_size_mb),
            max_files=settings.pdf_max_files,
            max_pages=settings.pdf_max_pages,
            max_text_chars=settings.pdf_max_text_chars,
        )
        cache_dir = (
            str(settings.embedding_cache_dir) if settings.embedding_cache_dir is not None else None
        )
        engine = await run_bounded_thread(RAGEngine.from_chunks, chunks, cache_dir=cache_dir)
    except Exception as exc:  # noqa: BLE001 - bundled ingestion needs a safe user-facing failure.
        logger.error("Bundled sample data could not be loaded (%s).", type(exc).__name__)
        await cl.Message(
            content="Sample data could not be loaded. Please check the bundled sample files."
        ).send()
        return

    if services.database is not None:
        services.database.close()
    services.database = database
    services.rag_engine = engine
    table_summary = "\n".join(
        f"- **{table}** — {', '.join(database.table_columns[table])} "
        f"({database.table_row_counts[table]} rows)"
        for table in database.table_row_counts
    )
    await cl.Message(
        content=(
            f"Sample data is ready. Excel tables:\n{table_summary}\n\n"
            f"Policy PDF: {page_count} page(s), {len(chunks)} text chunk(s).\n\n"
            "Try: “What were the top 5 products by total revenue in 2025?” or "
            "“What is the return window for electronic products, and how long does refund processing take?”"
        )
    ).send()


@cl.action_callback("upload_excel")
async def upload_excel_action(_: cl.Action) -> None:
    """Start an Excel workbook upload."""
    if not await _protected_action_allowed() or not await _custom_uploads_allowed():
        return
    with _SESSION_REGISTRY.operation(cl.context.session.id) as admitted:
        if not admitted:
            await cl.Message(content="Another operation is already running in this session.").send()
            return
        try:
            await _ask_for_excel()
        finally:
            await cl.context.emitter.task_end()


@cl.action_callback("upload_pdfs")
async def upload_pdfs_action(_: cl.Action) -> None:
    """Start a PDF collection upload."""
    if not await _protected_action_allowed() or not await _custom_uploads_allowed():
        return
    with _SESSION_REGISTRY.operation(cl.context.session.id) as admitted:
        if not admitted:
            await cl.Message(content="Another operation is already running in this session.").send()
            return
        try:
            await _ask_for_pdfs()
        finally:
            await cl.context.emitter.task_end()


@cl.action_callback("load_sample")
async def load_sample_action(_: cl.Action) -> None:
    """Load bundled demo data for the current session."""
    if not await _protected_action_allowed():
        return
    with _SESSION_REGISTRY.operation(cl.context.session.id) as admitted:
        if not admitted:
            await cl.Message(content="Another operation is already running in this session.").send()
            return
        await _load_sample_data()


@cl.action_callback("clear_data")
async def clear_data_action(_: cl.Action) -> None:
    """Reset the session-local data and chat state."""
    if not await _protected_action_allowed():
        return
    with _SESSION_REGISTRY.operation(cl.context.session.id) as admitted:
        if not admitted:
            await cl.Message(content="Another operation is already running in this session.").send()
            return
        services = _services()
        services.clear_data()
        services.graph = build_graph(services)
        cl.user_session.set("services", services)
        await cl.Message(
            content="This session's data was cleared. Upload new files or load sample data to continue.",
            actions=_upload_actions(),
        ).send()


@cl.action_callback("starter_q_1")
async def starter_q_1_action(_: cl.Action) -> None:
    """Ask a suggested starter question."""
    await on_message(cl.Message(content=STARTER_QUESTIONS[0]))


@cl.action_callback("starter_q_2")
async def starter_q_2_action(_: cl.Action) -> None:
    """Ask a suggested starter question."""
    await on_message(cl.Message(content=STARTER_QUESTIONS[1]))


@cl.action_callback("starter_q_3")
async def starter_q_3_action(_: cl.Action) -> None:
    """Ask a suggested starter question."""
    await on_message(cl.Message(content=STARTER_QUESTIONS[2]))


@cl.on_chat_start
async def on_chat_start() -> None:
    """Initialize private session services and show the starter actions."""
    _ensure_session_cleanup_task()
    session_id = cl.context.session.id
    services = SessionServices(settings=settings)
    services.upload_directory = Path(cl.context.session.files_dir).resolve()
    if not _SESSION_REGISTRY.register(session_id, services, _cleanup_services):
        cl.user_session.set("active_session_admitted", False)
        await cl.Message(
            content="The demo has reached its active-session limit. Please try again later."
        ).send()
        return
    services.graph = build_graph(services)
    cl.user_session.set("services", services)
    cl.user_session.set("active_session_admitted", True)
    cl.user_session.set("demo_access_allowed", not bool(settings.demo_access_password))
    actions = [
        *([] if settings.public_demo_mode else _upload_actions()),
        cl.Action(
            name="load_sample",
            label="Load sample data",
            payload={},
            icon="database",
        ),
        cl.Action(
            name="clear_data",
            label="Clear data",
            payload={},
            icon="trash",
        ),
    ]
    for index, question in enumerate(STARTER_QUESTIONS, start=1):
        actions.append(
            cl.Action(
                name=f"starter_q_{index}",
                label=question,
                payload={},
                icon="sparkles",
            )
        )
    notice = (
        "Privacy notice: questions, spreadsheet context, SQL results, and retrieved document "
        "excerpts may be sent to the configured external AI provider. Do not upload confidential, "
        "personal, or sensitive information."
    )
    if settings.public_demo_mode:
        notice += " This public demo uses bundled sample data; custom file uploads are disabled."
    if settings.public_demo_mode:
        welcome = (
            "Welcome! Load the bundled sample data to try spreadsheet and policy questions. "
            "Custom uploads are disabled in this public demo. Use a starter prompt or ask your "
            "own question.\n\n"
            + notice
        )
    else:
        welcome = (
            "Welcome! Upload an Excel workbook for spreadsheet questions and PDFs for "
            "policy/document questions. Use the starter prompts or ask your own question.\n\n"
            + notice
        )
    if settings.demo_access_password:
        welcome += "\n\nDemo access is password protected. Enter the password in chat to continue."
    await cl.Message(content=welcome, actions=actions).send()


@cl.on_chat_end
async def on_chat_end() -> None:
    """Release session resources when Chainlit reports a disconnect."""
    _SESSION_REGISTRY.remove(cl.context.session.id, _cleanup_services)


@cl.on_message
async def on_message(message: cl.Message) -> None:
    """Serialize per-session work and reserve global question capacity."""
    session_id = cl.context.session.id
    if not _SESSION_REGISTRY.touch(session_id):
        _delete_message_uploads(message)
        await cl.Message(content="This session has expired. Please refresh the page.").send()
        return
    requires_question_slot = bool(message.content.strip()) and _session_is_authenticated()
    acquired_question = False
    if requires_question_slot:
        acquired_question = _QUESTION_SLOTS.acquire(blocking=False)
        if not acquired_question:
            _delete_message_uploads(message)
            await cl.Message(
                content="The assistant is handling its current request capacity. Please try again shortly."
            ).send()
            return
    try:
        with _SESSION_REGISTRY.operation(session_id) as admitted:
            if not admitted:
                _delete_message_uploads(message)
                await cl.Message(
                    content="Another operation is already running in this session."
                ).send()
                return
            await _handle_message(message)
    finally:
        if acquired_question:
            _QUESTION_SLOTS.release()


async def _handle_message(message: cl.Message) -> None:
    """Run the authenticated message logic and record its final result."""
    if settings.demo_access_password and not _session_is_authenticated():
        result = _PASSWORD_ATTEMPTS.check(
            message.content.strip(),
            settings.demo_access_password,
        )
        if result == "success":
            _delete_message_uploads(message)
            cl.user_session.set("demo_access_allowed", True)
            await cl.Message(content="Access granted. Please ask your question.").send()
            return
        if result == "locked":
            _delete_message_uploads(message)
            await cl.Message(
                content="Too many failed password attempts. Please wait before trying again."
            ).send()
            return
        _delete_message_uploads(message)
        await cl.Message(
            content="This demo is password protected. Please enter the correct password to continue."
        ).send()
        return

    original_question = message.content.strip()
    has_attachments = bool(message.elements)
    if not original_question and not has_attachments:
        await cl.Message(content="Please enter a question.").send()
        return
    try:
        validate_user_question(original_question, settings.llm_max_question_chars)
    except LLMGatewayError as exc:
        _delete_message_uploads(message)
        await cl.Message(content=exc.user_message, actions=_upload_actions()).send()
        return
    if original_question and _session_rate_limited():
        _delete_message_uploads(message)
        await cl.Message(
            content=(
                f"You have reached the current per-session limit of "
                f"{settings.max_questions_per_window} questions in "
                f"{settings.rate_limit_window_minutes} minutes. Please wait and try again."
            ),
            actions=_upload_actions(),
        ).send()
        return
    if original_question and not _GLOBAL_QUESTION_LIMITER.admit():
        _delete_message_uploads(message)
        await cl.Message(
            content=(
                f"The process-wide limit of {settings.global_max_questions_per_window} questions "
                f"in {settings.rate_limit_window_minutes} minutes has been reached. Please try later."
            ),
            actions=_upload_actions(),
        ).send()
        return

    if has_attachments:
        if not await _process_attached_files(message):
            return
        if not original_question:
            return

    await _run_question(message, original_question)


async def _run_question(message: cl.Message, original_question: str) -> None:
    """Run the existing graph and render its answer for one admitted question."""
    services = _services()
    graph = services.graph or build_graph(services)
    services.graph = graph
    started = time.perf_counter()
    session_id = cl.context.session.id
    schema_summary = (
        services.database.schema_summary if services.database is not None else "(no Excel uploaded)"
    )
    initial_state: AssistantState = {
        "question": original_question,
        "standalone_question": original_question,
        "chat_history": services.chat_history[-6:],
        "schema_summary": schema_summary,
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

    streamed_answer: list[str] = []
    answer_message = cl.Message(content="")
    await answer_message.send()
    result: AssistantState | None = None
    try:
        with get_llm_gateway().question_scope():
            async with asyncio.timeout(settings.request_timeout_seconds):
                async for event in graph.astream(
                    initial_state,
                    config={"configurable": {"thread_id": session_id}},
                    stream_mode=["messages", "values"],
                    version="v2",
                ):
                    if event["type"] == "messages":
                        payload = event["data"]
                        if isinstance(payload, tuple) and len(payload) == 2:
                            chunk, metadata = payload
                            if (
                                isinstance(chunk, BaseMessage)
                                and isinstance(metadata, dict)
                                and metadata.get("langgraph_node") == "insight"
                            ):
                                token = _text_content(chunk.content)
                                if token:
                                    streamed_answer.append(token)
                                    await answer_message.stream_token(token)
                    elif event["type"] == "values":
                        candidate = event["data"]
                        if _is_assistant_state(candidate):
                            result = candidate
    except TimeoutError:
        logger.warning(
            "Graph request timed out for session %s after %.1f seconds.",
            session_id,
            settings.request_timeout_seconds,
        )
        message_text = (
            "The request timed out. Please try a simpler question or reduce the scope of your query."
        )
        await answer_message.stream_token(message_text)
        answer_message.actions = _upload_actions()
        await answer_message.update()
        _write_qa_log(
            session_id=session_id,
            original_question=original_question,
            state=None,
            started=started,
            error=message_text,
        )
        return
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - graph nodes may raise framework/provider errors.
        logger.error("Graph execution failed (%s).", type(exc).__name__)
        message_text = (
            "Something went wrong while answering. Please try again; the error has been logged."
        )
        await answer_message.stream_token(message_text)
        answer_message.actions = _upload_actions()
        await answer_message.update()
        _write_qa_log(
            session_id=session_id,
            original_question=original_question,
            state=None,
            started=started,
            error=message_text,
        )
        return

    if result is None:
        error_message = "The assistant did not return a result. Please try again."
        logger.error("LangGraph completed without yielding a final state.")
        await cl.Message(content=error_message, actions=_upload_actions()).send()
        _write_qa_log(
            session_id=session_id,
            original_question=original_question,
            state=None,
            started=started,
            error=error_message,
        )
        return

    final_answer = result.get("final_answer", "")
    has_sql_preview = bool(result.get("sql_result", {}).get("records"))
    if not streamed_answer:
        for token in _display_tokens(final_answer):
            await answer_message.stream_token(token)
    elif final_answer and "".join(streamed_answer) != final_answer:
        answer_message.content = final_answer
    if not has_sql_preview:
        answer_message.actions = _upload_actions()
    await answer_message.update()
    await _show_agent_steps(result)
    if result.get("sql_result", {}).get("records"):
        preview = _markdown_table(
            result["sql_result"]["columns"], result["sql_result"]["records"][:10]
        )
        preview_columns = result["sql_result"]["columns"]
        preview_rows = result["sql_result"]["records"][:10]
        plotly_figure = None
        chart_spec = result.get("chart_spec")
        if chart_spec is not None:
            plotly_figure = chart_spec_to_figure(chart_spec, preview_rows)
        elements: list[Element] = [
            cl.Dataframe(
                data=pd.DataFrame(preview_rows, columns=preview_columns),
                display="inline",
                size="large",
            )
        ]
        if plotly_figure is not None:
            elements.append(cl.Plotly(figure=plotly_figure, display="inline"))
        await cl.Message(
            content=f"**SQL result preview**\n\n{preview}",
            elements=elements,
            actions=_upload_actions(),
        ).send()

    services.chat_history.extend(
        [
            {"role": "user", "content": original_question},
            {"role": "assistant", "content": final_answer},
        ]
    )
    services.chat_history = services.chat_history[-6:]
    trace_errors = [
        event.get("error", "") for event in result.get("trace", []) if event.get("error")
    ]
    _write_qa_log(
        session_id=session_id,
        original_question=original_question,
        state=result,
        started=started,
        error=result.get("sql_error", "") or "; ".join(trace_errors),
    )
async def _show_agent_steps(state: AssistantState) -> None:
    """Render planner, executor, and insight details as collapsible Chainlit steps."""
    trace = state.get("trace", [])
    planner_event = next((item for item in trace if item["agent"] == "Planner"), None)
    executor_event = next((item for item in trace if item["agent"] == "Executor"), None)
    insight_event = next((item for item in trace if item["agent"] == "Insight"), None)

    async with cl.Step(name="Planner", type="run", default_open=False) as step:
        step.input = state.get("question", "")
        step.output = (
            f"Standalone question: {state.get('standalone_question', '')}\n\n"
            f"Route: **{state.get('route', 'general')}**\n\n"
            f"Plan:\n"
            + "\n".join(f"{index}. {item}" for index, item in enumerate(state.get("plan", []), 1))
        )
        if planner_event:
            step.output += f"\n\n{planner_event['summary']}"

    async with cl.Step(name="Executor (SQL / Retrieval)", type="tool", default_open=False) as step:
        step.input = state.get("standalone_question", "")
        if state.get("sql_query"):
            step.output = (
                f"```sql\n{state['sql_query']}\n```\n\n"
                f"Returned {len(state.get('sql_result', {}).get('records', []))} row(s)."
            )
        elif state.get("retrieved_chunks"):
            sources = sorted(
                {
                    f"{chunk['metadata'].get('source', 'unknown')}, "
                    f"page {chunk['metadata'].get('page', 'unknown')}"
                    for chunk in state["retrieved_chunks"]
                }
            )
            step.output = "Retrieved excerpts:\n" + "\n".join(f"- {source}" for source in sources)
        elif executor_event:
            step.output = executor_event["summary"]
        else:
            step.output = "Skipped for this route."
        if state.get("sql_error"):
            step.output += f"\n\nExecution note: {state['sql_error']}"

    async with cl.Step(name="Insight", type="llm", default_open=False) as step:
        step.input = state.get("standalone_question", "")
        step.output = state.get("final_answer", "")
        if insight_event:
            step.metadata = {"latency_ms": insight_event["duration_ms"]}


def _write_qa_log(
    *,
    session_id: str,
    original_question: str,
    state: AssistantState | None,
    started: float,
    error: str,
) -> None:
    """Write the required structured record without logging uploaded contents."""
    if not qa_logging_enabled(settings):
        return
    trace = state.get("trace", []) if state else []
    latency = {event["agent"].lower(): event["duration_ms"] for event in trace}
    sources = sorted(
        {
            str(chunk["metadata"].get("source", "unknown"))
            for chunk in (state or {}).get("retrieved_chunks", [])
        }
    )
    record = {
        "timestamp": datetime.now(UTC).isoformat(),
        "session_id": session_id,
        "question": original_question,
        "standalone_question": (state or {}).get("standalone_question", original_question),
        "route": (state or {}).get("route", "general"),
        "plan": (state or {}).get("plan", []),
        "generated_sql": (state or {}).get("sql_query", ""),
        "rows_returned": len((state or {}).get("sql_result", {}).get("records", [])),
        "retrieved_sources": sources,
        "final_answer": (state or {}).get("final_answer", ""),
        "latency_ms": {
            **latency,
            "total": round((time.perf_counter() - started) * 1000, 2),
        },
        "retries_used": (state or {}).get("retry_count", 0),
        "error": error or None,
    }
    log_qa_record(record)


def _markdown_table(columns: list[str], rows: list[dict[str, Any]]) -> str:
    """Render a bounded SQL preview without requiring an extra table package."""
    if not columns or not rows:
        return "_No rows returned._"
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    body = [
        "| " + " | ".join(str(row.get(column, "")).replace("|", "\\|") for column in columns) + " |"
        for row in rows
    ]
    return "\n".join([header, separator, *body])


def _text_content(content: Any) -> str:
    """Extract displayable text from a LangChain streamed message chunk."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(block.get("text", ""))
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return ""


def _is_assistant_state(value: Any) -> TypeGuard[AssistantState]:
    """Narrow LangGraph's untyped values event to the complete application state."""
    required_keys = {
        "question",
        "standalone_question",
        "chat_history",
        "schema_summary",
        "route",
        "plan",
        "sql_query",
        "sql_result",
        "sql_error",
        "retrieved_chunks",
        "retrieved_facts",
        "chart_spec",
        "final_answer",
        "trace",
        "retry_count",
    }
    return isinstance(value, dict) and required_keys.issubset(value)


def _display_tokens(text: str) -> list[str]:
    """Split deterministic fallback answers into displayable stream chunks."""
    if not text:
        return []
    pieces = text.split(" ")
    return [f"{piece} " for piece in pieces[:-1]] + [pieces[-1]]
