"""Extract text from PDFs while preserving page numbers."""
from pathlib import Path
from typing import Iterator
from pypdf import PdfReader


def extract_pages(pdf_path: Path) -> Iterator[tuple[int, str]]:
    """Yield (page_number, text) for each page of a PDF.

    Page numbers are 1-indexed to match how humans cite papers.
    """
    reader = PdfReader(str(pdf_path))
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        # Normalize whitespace — pypdf often produces awkward line breaks
        text = " ".join(text.split())
        if text.strip():
            yield i, text
