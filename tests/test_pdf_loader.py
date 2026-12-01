"""Tests for bounded PDF text extraction."""

from pathlib import Path

import pytest

from assistant.ingest import IngestionError
from assistant.ingest.pdf_loader import load_pdf_chunks


def test_pdf_loader_rejects_extracted_text_over_limit() -> None:
    """Extracted text size is bounded independently of PDF file size and page count."""
    pdf_path = Path(__file__).parents[1] / "sample_data" / "sample_policy.pdf"

    with pytest.raises(IngestionError, match="extracted-text limit"):
        load_pdf_chunks(
            [pdf_path],
            max_file_bytes=10 * 1024 * 1024,
            max_files=3,
            max_pages=100,
            max_text_chars=1,
        )
