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
    max_cells: int = 100_000,
    source_filename: str | None = None,
) -> SQLiteDatabase:
    """Load bounded workbook sheets into separate in-memory SQLite tables."""
    path = Path(file_path)
    filename = source_filename or path.name
    if Path(filename).suffix.lower() != ".xlsx":
        raise ValueError("Please upload an Excel workbook with the .xlsx extension.")
    if not path.is_file():
        raise ValueError("The uploaded Excel file could not be found.")
    if path.stat().st_size > max_file_bytes:
        raise ValueError(f"The Excel file exceeds the {max_file_bytes // (1024 * 1024)} MB limit.")

    try:
        workbook = pd.ExcelFile(path, engine="openpyxl")
    except (OSError, ValueError, ImportError) as exc:
        raise ValueError(
            "The Excel workbook could not be read. Please check the .xlsx file."
        ) from exc
    writer = sqlite3.connect(":memory:", check_same_thread=False)
    try:
        if not workbook.sheet_names:
            raise ValueError("The Excel workbook does not contain any sheets.")
        if len(workbook.sheet_names) > max_sheets:
            raise ValueError(f"The workbook has more than the allowed {max_sheets} sheets.")

        table_names = _unique_names(
            [
                _clean_identifier(sheet_name, f"sheet_{index}")
                for index, sheet_name in enumerate(workbook.sheet_names, 1)
            ]
        )
        schema_sections: list[str] = []
        remaining_cells = max_cells
        for sheet_name, table_name in zip(workbook.sheet_names, table_names, strict=True):
            header = workbook.parse(sheet_name=sheet_name, nrows=0)
            if header.shape[1] == 0:
                continue
            row_limit = remaining_cells // header.shape[1]
            frame = workbook.parse(sheet_name=sheet_name, nrows=row_limit + 1)
            if len(frame) > row_limit:
                raise ValueError(
                    f"The workbook exceeds the configured {max_cells:,}-cell data limit."
                )
            remaining_cells -= len(frame) * frame.shape[1]
            column_names = [
                _clean_identifier(column, f"column_{index}")
                for index, column in enumerate(frame.columns, 1)
            ]
            frame.columns = _unique_names(column_names)
            frame.to_sql(table_name, writer, if_exists="replace", index=False)
            schema_sections.append(_build_schema_section(table_name, frame))
            del frame

        if not schema_sections:
            raise ValueError("The workbook contains no sheets with tabular columns.")
        writer.commit()
        schema = "\n".join(schema_sections)
        return SQLiteDatabase.from_writer(writer, schema)
    except Exception:
        writer.close()
        raise
    finally:
        workbook.close()


def _build_schema_section(table_name: str, frame: pd.DataFrame) -> str:
    """Describe one table's columns, dtypes, row count, and sample rows."""
    columns = ", ".join(f"{column} ({frame[column].dtype})" for column in frame.columns)
    sample = frame.head(3).astype(object).where(pd.notna(frame), None).to_dict("records")
    return (
        f"Table {table_name}: columns: {columns}; "
        f"row_count: {len(frame)}; sample_rows: {json.dumps(sample, default=str)}"
    )
