"""SQLGlot validation and row-limit enforcement for generated SQLite queries."""

from sqlglot import exp, parse
from sqlglot.errors import ParseError


class SQLValidationError(ValueError):
    """Raised when a generated SQL statement is not a safe bounded SELECT."""


def validate_select(sql: str, *, max_rows: int = 200) -> str:
    """Accept exactly one SELECT and return SQLite SQL bounded to ``max_rows``."""
    if not sql.strip():
        raise SQLValidationError("The generated SQL query was empty.")
    try:
        statements = [statement for statement in parse(sql, read="sqlite") if statement is not None]
    except ParseError as exc:
        raise SQLValidationError("The generated SQL could not be parsed as SQLite.") from exc

    if len(statements) != 1 or not isinstance(statements[0], exp.Select):
        raise SQLValidationError("Only one SQLite SELECT query is allowed.")

    statement = statements[0]
    limit = statement.args.get("limit")
    if limit is None:
        statement = statement.limit(max_rows)
    else:
        expression = limit.expression
        if not isinstance(expression, exp.Literal) or not expression.is_number:
            raise SQLValidationError("The query LIMIT must be a numeric literal.")
        requested = int(expression.this)
        if requested < 0:
            raise SQLValidationError("The query LIMIT cannot be negative.")
        if requested > max_rows:
            limit.set("expression", exp.Literal.number(max_rows))

    return statement.sql(dialect="sqlite")
