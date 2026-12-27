"""PDF -> pages -> chunks -> Qdrant.

Run from the repo folder:
    uv run python -m app.ingest "path/to/folder" --course "Course name"
"""

import argparse
from collections import Counter
from pathlib import Path
from typing import TypedDict

from pypdf import PdfReader

from app import store

CHUNK_CHARS = 1000  # about 250 tokens; the embedding model can read 512
OVERLAP_CHARS = 150  # repeated between chunks so a sentence isn't lost at a cut
MIN_CHARS = 30  # skip pages with only a word or two


class Chunk(TypedDict):
    text: str
    course: str
    filename: str
    page: int


def read_pages(pdf_path: Path) -> list[str]:
    """Return the text of each page, in order."""
    return [page.extract_text() or "" for page in PdfReader(pdf_path).pages]


def clean_pages(pages: list[str]) -> list[str]:
    """Tidy spacing and remove headers/footers (lines found on most pages)."""
    split = [[" ".join(line.split()) for line in page.splitlines()] for page in pages]
    counts = Counter(line for lines in split for line in set(lines))
    repeated = set()
    if len(pages) >= 5:
        repeated = {line for line, n in counts.items() if n > len(pages) * 0.6}
    return [
        "\n".join(line for line in lines if line and line not in repeated)
        for lines in split
    ]


def split_text(text: str) -> list[str]:
    """Cut long text into overlapping pieces, between words."""
    pieces = []
    start = 0
    while len(text) - start > CHUNK_CHARS:
        end = start + CHUNK_CHARS
        space = max(text.rfind(" ", start, end), text.rfind("\n", start, end))
        if space > start + OVERLAP_CHARS:
            end = space
        pieces.append(text[start:end].strip())
        start = end - OVERLAP_CHARS
    pieces.append(text[start:].strip())
    return pieces


def make_chunks(pages: list[str], course: str, filename: str) -> list[Chunk]:
    """Turn pages into chunks. A chunk never crosses a page."""
    chunks: list[Chunk] = []
    seen = set()  # animated slides give several identical pages; keep the first
    for page_number, text in enumerate(clean_pages(pages), start=1):
        if len(text) < MIN_CHARS or text in seen:
            continue
        seen.add(text)
        for piece in split_text(text):
            chunks.append(
                Chunk(text=piece, course=course, filename=filename, page=page_number)
            )
    return chunks


def ingest_pdf(pdf_path: Path, course: str) -> int:
    """Read one PDF and store it. Returns the number of chunks saved."""
    chunks = make_chunks(read_pages(pdf_path), course, pdf_path.name)
    if not chunks:
        raise ValueError(f"No readable text in {pdf_path.name}. Is it a scan?")
    store.save_document(chunks)
    return len(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Load PDFs into Qdrant")
    parser.add_argument("path", type=Path, help="a PDF, or a folder of PDFs")
    parser.add_argument("--course", required=True)
    args = parser.parse_args()

    pdfs = [args.path] if args.path.is_file() else sorted(args.path.rglob("*.pdf"))
    if not pdfs:
        parser.error(f"no PDFs found in {args.path}")
    for pdf in pdfs:
        try:
            print(f"{pdf.name}: {ingest_pdf(pdf, args.course)} chunks", flush=True)
        except ValueError as error:
            print(f"SKIPPED: {error}", flush=True)


if __name__ == "__main__":
    main()
