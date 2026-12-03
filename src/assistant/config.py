"""Environment-driven application settings."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Validated settings shared by application components."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        env_ignore_empty=True,
    )

    llm_provider: Literal["groq", "gemini"] = "groq"
    llm_model: str = "llama-3.3-70b-versatile"
    groq_api_key: str = ""
    google_api_key: str = ""
    excel_max_size_mb: int = Field(default=5, ge=1)
    excel_max_sheets: int = Field(default=10, ge=1)
    excel_max_cells: int = Field(default=100_000, ge=1)
    pdf_max_size_mb: int = Field(default=10, ge=1)
    pdf_max_files: int = Field(default=3, ge=1, le=10)
    pdf_max_pages: int = Field(default=100, ge=1)
    pdf_max_text_chars: int = Field(default=1_000_000, ge=1)
    rag_top_k: int = Field(default=4, ge=1)
    sql_max_rows: int = Field(default=200, ge=1)
    sql_timeout_seconds: float = Field(default=5.0, gt=0)
    request_timeout_seconds: float = Field(default=30.0, gt=0)
    llm_provider_timeout_seconds: float = Field(default=10.0, gt=0, allow_inf_nan=False)
    llm_max_calls_per_question: int = Field(default=5, ge=1)
    llm_global_calls_per_minute: int = Field(default=10, ge=1)
    llm_global_calls_per_day: int = Field(default=300, ge=1)
    llm_max_question_chars: int = Field(default=2_000, ge=1)
    llm_max_input_bytes: int = Field(default=100_000, ge=1)
    llm_planner_max_output_tokens: int = Field(default=512, ge=1)
    llm_sql_max_output_tokens: int = Field(default=512, ge=1)
    llm_insight_max_output_tokens: int = Field(default=1_024, ge=1)
    llm_circuit_cooldown_seconds: float = Field(default=60.0, gt=0, allow_inf_nan=False)
    max_questions_per_window: int = Field(default=5, ge=1)
    rate_limit_window_minutes: int = Field(default=10, ge=1)
    global_max_questions_per_window: int = Field(default=30, ge=1)
    max_concurrent_questions: int = Field(default=2, ge=1)
    max_concurrent_ingestions: int = Field(default=1, ge=1)
    max_active_sessions: int = Field(default=10, ge=1)
    session_idle_timeout_seconds: float = Field(default=1_800, gt=0, allow_inf_nan=False)
    demo_password_max_failures: int = Field(default=5, ge=1)
    demo_password_window_minutes: int = Field(default=10, ge=1)
    demo_access_password: str = ""
    public_demo_mode: bool = False
    detailed_qa_logging: bool = False
    log_dir: Path = Path("logs")
    log_max_bytes: int = Field(default=2 * 1024 * 1024, ge=1024)
    log_backup_count: int = Field(default=3, ge=1)
    embedding_cache_dir: Path | None = None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached, immutable-by-convention process configuration."""
    return Settings()
