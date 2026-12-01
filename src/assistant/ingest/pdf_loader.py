"""PDF page extraction and recursive text chunking."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from assistant.ingest import IngestionError


def load_pdf_chunks(
    file_paths: Sequence[str | Path],
    *,
    max_file_bytes: int,
    max_files: int,
    max_pages: int,
    max_text_chars: int = 1_000_000,
) -> tuple[list[dict[str, Any]], int]:
    """Extract bounded PDF text into source-attributed chunks."""
    if not file_paths:
        raise IngestionError("Upload at least one PDF document.")
    if len(file_paths) > max_files:
        raise IngestionError(f"Upload no more than {max_files} PDF files at a time.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=120,
        add_start_index=True,
    )
    chunks: list[dict[str, Any]] = []
    page_count = 0
    text_char_count = 0
    for raw_path in file_paths:
        path = Path(raw_path)
        if path.suffix.lower() != ".pdf":
            raise IngestionError("Only PDF documents can be uploaded in this action.")
        if not path.is_file():
            raise IngestionError("An uploaded PDF file could not be found.")
        if path.stat().st_size > max_file_bytes:
            raise IngestionError(
                f"Each PDF must be no larger than {max_file_bytes // (1024 * 1024)} MB."
            )
        try:
            reader = PdfReader(path, strict=False)
        except (OSError, PdfReadError, ValueError) as exc:
            raise IngestionError(f"The PDF '{path.name}' could not be read.") from exc

        if page_count + len(reader.pages) > max_pages:
            raise IngestionError(f"The uploaded PDFs exceed the {max_pages}-page total limit.")
        for page_index, page in enumerate(reader.pages, start=1):
            page_count += 1
            text = page.extract_text() or ""
            text_char_count += len(text)
            if text_char_count > max_text_chars:
                raise IngestionError(
                    f"The uploaded PDFs exceed the {max_text_chars:,}-character extracted-text limit."
                )
            if not text.strip():
                continue
            page_chunks = splitter.create_documents(
                [text],
                metadatas=[{"source": path.name, "page": page_index}],
            )
            chunks.extend(
                {
                    "text": chunk.page_content,
                    "metadata": {**chunk.metadata, "page": page_index},
                }
                for chunk in page_chunks
            )

    if not chunks:
        raise IngestionError("No extractable text was found in the uploaded PDFs.")
    return chunks, page_count
