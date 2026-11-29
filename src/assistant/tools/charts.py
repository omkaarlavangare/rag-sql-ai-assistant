"""Chart-spec validation and Plotly figure generation."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px


def validate_chart_spec(
    spec: Any,
    *,
    columns: list[str],
    rows: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Validate a chart spec against the returned SQL columns and row data."""
    if not isinstance(spec, dict):
        return None

    if not rows or not columns:
        return None

    kind = str(spec.get("type", "")).lower()
    x = spec.get("x")
    y = spec.get("y")
    title = spec.get("title") or f"{y} by {x}"
    if kind not in {"bar", "line", "pie", "scatter"}:
        return None
    if not isinstance(x, str) or not isinstance(y, str):
        return None
    if x not in columns or y not in columns or x == y:
        return None

    return {"type": kind, "x": x, "y": y, "title": str(title)}


def chart_spec_to_figure(spec: dict[str, Any], rows: list[dict[str, Any]]) -> Any | None:
    """Convert a validated chart spec into a Plotly figure."""
    if not rows or not isinstance(spec, dict):
        return None
    normalized = validate_chart_spec(spec, columns=list(rows[0].keys()), rows=rows)
    if normalized is None:
        return None

    frame = pd.DataFrame(rows)
    x_col = normalized["x"]
    y_col = normalized["y"]
    title = normalized["title"]

    if normalized["type"] == "bar":
        return px.bar(frame, x=x_col, y=y_col, title=title)
    if normalized["type"] == "line":
        return px.line(frame, x=x_col, y=y_col, title=title)
    if normalized["type"] == "pie":
        return px.pie(frame, names=x_col, values=y_col, title=title)
    return px.scatter(frame, x=x_col, y=y_col, title=title)
