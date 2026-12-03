"""Application and per-question JSONL logging configuration."""

import json
import logging
from logging.handlers import RotatingFileHandler
from typing import Any

from assistant.config import Settings

_QA_LOGGING_ENABLED = False


def configure_logging(settings: Settings) -> None:
    """Configure console, rotating application, and structured Q&A logs."""
    global _QA_LOGGING_ENABLED

    settings.log_dir.mkdir(parents=True, exist_ok=True)
    _QA_LOGGING_ENABLED = qa_logging_enabled(settings)

    qa_logger = logging.getLogger("assistant.qa")
    qa_logger.setLevel(logging.INFO)
    qa_logger.propagate = False
    if _QA_LOGGING_ENABLED and not getattr(qa_logger, "_assistant_configured", False):
        qa_handler = RotatingFileHandler(
            settings.log_dir / "qa_log.jsonl",
            maxBytes=settings.log_max_bytes,
            backupCount=settings.log_backup_count,
            encoding="utf-8",
        )
        qa_logger.addHandler(qa_handler)
        qa_logger._assistant_configured = True  # type: ignore[attr-defined]

    app_logger = logging.getLogger("assistant")
    if getattr(app_logger, "_assistant_configured", False):
        return

    app_logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    file_handler = RotatingFileHandler(
        settings.log_dir / "app.log",
        maxBytes=settings.log_max_bytes,
        backupCount=settings.log_backup_count,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    app_logger.addHandler(file_handler)
    app_logger.addHandler(console_handler)

    app_logger._assistant_configured = True  # type: ignore[attr-defined]


def qa_logging_enabled(settings: Settings) -> bool:
    """Detailed Q&A records are opt-in and always disabled in public-demo mode."""
    return settings.detailed_qa_logging and not settings.public_demo_mode


def log_qa_record(record: dict[str, Any]) -> None:
    """Append one JSON-encoded record for a completed question."""
    if _QA_LOGGING_ENABLED:
        logging.getLogger("assistant.qa").info(json.dumps(record, ensure_ascii=True, default=str))
