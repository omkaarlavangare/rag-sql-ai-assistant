"""Read-only query interface for each session's in-memory SQLite database."""

import sqlite3
import threading
import time
from typing import Any


class SQLExecutionError(RuntimeError):
    """Raised when a bounded read-only SQL query cannot complete."""


class SQLiteDatabase:
    """Keep a private writer alive and expose a query-only reader connection."""

    def __init__(
        self,
        writer: sqlite3.Connection,
        reader: sqlite3.Connection,
        schema_summary: str,
        table_row_counts: dict[str, int],
        table_columns: dict[str, list[str]],
    ) -> None:
        self._writer = writer
        self._reader = reader
        self._lock = threading.Lock()
        self.schema_summary = schema_summary
        self.table_row_counts = table_row_counts
        self.table_columns = table_columns

    @classmethod
    def from_writer(cls, writer: sqlite3.Connection, schema_summary: str) -> "SQLiteDatabase":
        """Create a query-only connection sharing the writer's in-memory database."""
        table_names = [
            row[0]
            for row in writer.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"
            )
        ]
        row_counts = {
            table_name: int(writer.execute(f'SELECT COUNT(*) FROM "{table_name}"').fetchone()[0])
            for table_name in table_names
        }
        table_columns = {
            table_name: [
                str(column[1]) for column in writer.execute(f'PRAGMA table_info("{table_name}")')
            ]
            for table_name in table_names
        }
        reader = sqlite3.connect(":memory:", check_same_thread=False)
        # The standard in-memory database cannot be shared through a second connection;
        # use a backup to give the reader an isolated, query-only snapshot.
        writer.backup(reader)
        reader.execute("PRAGMA query_only = ON")
        return cls(writer, reader, schema_summary, row_counts, table_columns)

    def execute_select(
        self,
        query: str,
        *,
        max_rows: int,
        timeout_seconds: float,
    ) -> dict[str, Any]:
        """Execute an already validated SELECT and return at most ``max_rows`` records."""
        with self._lock:
            started = time.monotonic()
            self._reader.set_progress_handler(
                lambda: int(time.monotonic() - started > timeout_seconds),
                1_000,
            )
            try:
                cursor = self._reader.execute(query)
                columns = [description[0] for description in cursor.description or []]
                rows = cursor.fetchmany(max_rows)
                records = [
                    {column: _json_safe(value) for column, value in zip(columns, row, strict=True)}
                    for row in rows
                ]
                return {"columns": columns, "records": records}
            except sqlite3.Error as exc:
                raise SQLExecutionError(
                    "The query failed or exceeded its execution time limit."
                ) from exc
            finally:
                self._reader.set_progress_handler(None, 0)

    def close(self) -> None:
        """Close both connections when replacing or clearing session data."""
        self._reader.close()
        self._writer.close()


def _json_safe(value: Any) -> Any:
    """Convert SQLite values that are not JSON primitives to displayable strings."""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value
