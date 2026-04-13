"""Parse PDFs, Excel files, and HTML pages; extract markdown table blocks."""

import io
import os
import re
import tempfile

import fitz  # pymupdf
import pandas as pd
import requests
from bs4 import BeautifulSoup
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


# ── Excel and HTML parsers ──────────────────────────────────────────────────────

def _df_to_markdown(df: pd.DataFrame) -> str:
    """Convert a DataFrame to a markdown table string."""
    df = df.fillna("").astype(str)
    headers = list(df.columns)
    lines = [
        "| " + " | ".join(str(h) for h in headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def parse_excel(source: str) -> list[str]:
    """Parse an Excel file from a local path or URL.

    Returns a list of markdown table strings, one per non-empty sheet.
    """
    if source.startswith("http://") or source.startswith("https://"):
        resp = requests.get(source, headers=_BROWSER_HEADERS, timeout=60)
        resp.raise_for_status()
        file_obj = io.BytesIO(resp.content)
    else:
        file_obj = source

    xl = pd.ExcelFile(file_obj)
    tables = []
    for sheet_name in xl.sheet_names:
        df = xl.parse(sheet_name)
        if not df.empty:
            tables.append(_df_to_markdown(df))
    return tables


def _html_table_to_markdown(tag) -> str:
    """Convert a BeautifulSoup <table> element to a markdown table string."""
    rows = tag.find_all("tr")
    if not rows:
        return ""
    table_data = [
        [cell.get_text(strip=True) for cell in row.find_all(["th", "td"])]
        for row in rows
    ]
    table_data = [r for r in table_data if any(r)]
    if not table_data:
        return ""
    header = table_data[0]
    n = len(header)
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * n) + " |",
    ]
    for row in table_data[1:]:
        padded = (row + [""] * n)[:n]
        lines.append("| " + " | ".join(padded) + " |")
    return "\n".join(lines)


def parse_html(url: str) -> list[str]:
    """Fetch an HTML page and extract all tables as markdown strings."""
    resp = requests.get(url, headers=_BROWSER_HEADERS, timeout=60)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    tables = []
    for tag in soup.find_all("table"):
        md = _html_table_to_markdown(tag)
        if md:
            tables.append(md)
    return tables


def extract_html_text(url: str) -> str:
    """Fetch an HTML page and return its clean text content.

    Used as a fallback when no <table> elements are found.
    Capped at 50,000 characters to stay within Claude's context.
    """
    resp = requests.get(url, headers=_BROWSER_HEADERS, timeout=60)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    text = soup.get_text(separator="\n", strip=True)
    return text[:50_000]
