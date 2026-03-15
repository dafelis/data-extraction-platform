"""Parse PDFs with LlamaParse and extract markdown table blocks."""

import os
import re
import tempfile

import fitz  # pymupdf
import requests
from llama_parse import LlamaParse


class ForbiddenURLError(Exception):
    """Raised when a PDF URL returns HTTP 403 Forbidden."""


_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "application/pdf,*/*",
    "Accept-Language": "en-US,en;q=0.9",
}


def _download_to_tempfile(url: str) -> str:
    """Download a URL to a temporary PDF file and return the local path.

    First tries a plain request; if the server returns 403, retries with
    browser-like headers (covers most User-Agent-based blocks). Raises
    ForbiddenURLError only if both attempts fail.
    """
    response = requests.get(url, timeout=60)

    if response.status_code == 403:
        # Retry with browser headers — most 403s are User-Agent blocks
        from urllib.parse import urlparse
        parsed = urlparse(url)
        headers = {**_BROWSER_HEADERS, "Referer": f"{parsed.scheme}://{parsed.netloc}/"}
        response = requests.get(url, headers=headers, timeout=60)

    if response.status_code == 403:
        raise ForbiddenURLError(
            f"Access denied (403 Forbidden) for URL: {url}. "
            "The site is blocking automated downloads even with browser headers. "
            "Please download the PDF manually and upload it or provide a local file path."
        )

    response.raise_for_status()
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(response.content)
        return tmp.name


def parse_pdf(source: str, llama_api_key: str) -> tuple[list, str, bool]:
    """Parse a PDF from a local path or URL.

    Returns:
        documents  — list of per-page LlamaParse Document objects
        local_path — path to the local PDF file (may be a temp file for URLs)
        is_temp    — True if local_path is a temp file that should be deleted
    """
    parser = LlamaParse(
        api_key=llama_api_key,
        result_type="markdown",
        verbose=False,
    )

    if source.startswith("http://") or source.startswith("https://"):
        local_path = _download_to_tempfile(source)
        is_temp = True
    else:
        if not os.path.exists(source):
            raise FileNotFoundError(f"PDF not found: {source}")
        local_path = source
        is_temp = False

    documents = parser.load_data(local_path)
    return documents, local_path, is_temp


def _extract_tables_from_text(text: str) -> list[str]:
    """Extract table blocks from a single page's markdown text."""
    tables = []
    current_lines: list[str] = []
    in_table = False

    for line in text.split("\n"):
        if line.strip().startswith("|"):
            current_lines.append(line)
            in_table = True
        else:
            if in_table and current_lines:
                table_text = "\n".join(current_lines)
                if re.search(r"\|[\s\-:]+\|", table_text):
                    tables.append(table_text)
                current_lines = []
                in_table = False

    if in_table and current_lines:
        table_text = "\n".join(current_lines)
        if re.search(r"\|[\s\-:]+\|", table_text):
            tables.append(table_text)

    return tables


def extract_tables(documents: list) -> list[tuple[str, int]]:
    """Extract table blocks from all pages, returning (table_text, page_index) pairs.

    page_index is 0-based and corresponds directly to the pymupdf page index.
    """
    results = []
    for page_idx, doc in enumerate(documents):
        for table_text in _extract_tables_from_text(doc.text):
            results.append((table_text, page_idx))
    return results


def render_page(pdf_path: str, page_index: int, output_path: str, dpi: int = 150) -> None:
    """Render a single PDF page as a PNG image."""
    doc = fitz.open(pdf_path)
    page = doc[page_index]
    pix = page.get_pixmap(dpi=dpi)
    pix.save(output_path)
    doc.close()
