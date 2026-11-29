"""Document ingestion helpers."""


class IngestionError(ValueError):
    """Raised when an uploaded document cannot be safely ingested."""
