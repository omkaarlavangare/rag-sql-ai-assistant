"""Excel workbook loading and conversion into a session-local SQLite database."""

import json
import re
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

from assistant.tools.sql_engine import SQLiteDatabase


def _clean_identifier(value: Any, fallback: str) -> str:
    """Convert a table or column label to a simple lowercase snake_case name."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")
    return cleaned or fallback


def _unique_names(names: list[str]) -> list[str]:
    """Make cleaned identifiers unique without discarding source columns."""
    seen: dict[str, int] = {}
    unique: list[str] = []
    for name in names:
        count = seen.get(name, 0) + 1
        seen[name] = count
        unique.append(name if count == 1 else f"{name}_{count}")
    return unique


def load_excel(
    file_path: str | Path,
    *,
    max_file_bytes: int,
    max_sheets: int,
) -> SQLiteDatabase:
    """Load each workbook sheet into a separate, isolated in-memory SQLite table."""
    path = Path(file_path)
    if path.suffix.lower() != ".xlsx":
        raise ValueError("Please upload an Excel workbook with the .xlsx extension.")
    if not path.is_file():
        raise ValueError("The uploaded Excel file could not be found.")
    if path.stat().st_size > max_file_bytes:
        raise ValueError(f"The Excel file exceeds the {max_file_bytes // (1024 * 1024)} MB limit.")

    try:
        sheets = pd.read_excel(path, sheet_name=None, engine="openpyxl")
    except (OSError, ValueError, ImportError) as exc:
        raise ValueError(
            "The Excel workbook could not be read. Please check the .xlsx file."
        ) from exc
    if not sheets:
        raise ValueError("The Excel workbook does not contain any sheets.")
    if len(sheets) > max_sheets:
        raise ValueError(f"The workbook has more than the allowed {max_sheets} sheets.")

    tables: dict[str, pd.DataFrame] = {}
    table_names = _unique_names(
        [
            _clean_identifier(sheet_name, f"sheet_{index}")
            for index, sheet_name in enumerate(sheets, 1)
        ]
    )
    for (_, frame), table_name in zip(sheets.items(), table_names, strict=True):
        if frame.shape[1] == 0:
            continue
        column_names = [
            _clean_identifier(column, f"column_{index}")
            for index, column in enumerate(frame.columns, 1)
        ]
        frame.columns = _unique_names(column_names)
        tables[table_name] = frame

    if not tables:
        raise ValueError("The workbook contains no sheets with tabular columns.")

    writer = sqlite3.connect(":memory:", check_same_thread=False)
    try:
        for table_name, frame in tables.items():
            frame.to_sql(table_name, writer, if_exists="replace", index=False)
        writer.commit()
        schema = _build_schema_summary(tables)
        return SQLiteDatabase.from_writer(writer, schema)
    except Exception:
        writer.close()
        raise


def _build_schema_summary(tables: dict[str, pd.DataFrame]) -> str:
    """Describe table columns, dtypes, and at most three sample rows each."""
    sections: list[str] = []
    for table_name, frame in tables.items():
        columns = ", ".join(f"{column} ({frame[column].dtype})" for column in frame.columns)
        sample = frame.head(3).astype(object).where(pd.notna(frame), None).to_dict("records")
        sections.append(
            f"Table {table_name}: columns: {columns}; "
            f"row_count: {len(frame)}; sample_rows: {json.dumps(sample, default=str)}"
        )
    return "\n".join(sections)
