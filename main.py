#!/usr/bin/env python3
"""Extract structured data from PDF tables using LlamaParse and Claude."""

import argparse
import json
import os
import sys

import anthropic
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from pdf_table_extractor.extractor import extract_from_table, find_matching_table
from pdf_table_extractor.parser import extract_tables, parse_pdf, render_page


console = Console()


def _find_rows(data: dict | list) -> list[dict] | None:
    """Unwrap nested structures to find a list of row dicts, if one exists."""
    if isinstance(data, list) and data and isinstance(data[0], dict):
        return data
    if isinstance(data, dict):
        for value in data.values():
            found = _find_rows(value)
            if found is not None:
                return found
    return None


def display_result(result: dict | list) -> None:
    """Render extracted data as a rich table in the terminal."""
    rows = _find_rows(result)

    if rows is not None:
        table = Table(show_header=True, header_style="bold cyan")
        columns = list(rows[0].keys())
        for col in columns:
            table.add_column(str(col))
        for row in rows:
            table.add_row(*[str(row.get(col, "")) for col in columns])
        console.print(table)

    elif isinstance(result, dict) and all(
        not isinstance(v, (dict, list)) for v in result.values()
    ):
        table = Table(show_header=True, header_style="bold cyan")
        table.add_column("Field")
        table.add_column("Value")
        for key, value in result.items():
            table.add_row(str(key), str(value))
        console.print(table)

    else:
        console.print_json(json.dumps(result))


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Extract structured JSON from a PDF table using natural language.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python main.py report.pdf \"revenue by quarter\"\n"
            "  python main.py https://example.com/report.pdf \"employee headcount\" -o out.json"
        ),
    )
    parser.add_argument("pdf", help="Local path to a PDF file or a URL")
    parser.add_argument(
        "query",
        help="Natural language description of the table and data you want extracted",
    )
    parser.add_argument(
        "--output", "-o",
        help="Write the extracted JSON to this file (default: print to stdout)",
    )
    parser.add_argument(
        "--screenshot", "-s",
        help="Save a screenshot of the source PDF page to this path (default: table_screenshot.png)",
        nargs="?",
        const="table_screenshot.png",
        default="table_screenshot.png",
    )
    args = parser.parse_args()

    anthropic_key = os.environ.get("ANTHROPIC_API_KEY")
    llama_key = os.environ.get("LLAMA_CLOUD_API_KEY")

    if not anthropic_key:
        print("Error: ANTHROPIC_API_KEY is not set.", file=sys.stderr)
        sys.exit(1)
    if not llama_key:
        print("Error: LLAMA_CLOUD_API_KEY is not set.", file=sys.stderr)
        sys.exit(1)

    client = anthropic.Anthropic(api_key=anthropic_key)

    # Step 1: Parse the PDF — returns per-page documents and the local file path
    print(f"Parsing PDF: {args.pdf}")
    local_path = None
    is_temp = False
    try:
        documents, local_path, is_temp = parse_pdf(args.pdf, llama_key)
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error parsing PDF: {e}", file=sys.stderr)
        sys.exit(1)

    # Step 2: Extract (table_text, page_index) pairs across all pages
    table_pairs = extract_tables(documents)
    print(f"Found {len(table_pairs)} table(s).")

    if not table_pairs:
        print(
            "No tables detected. The PDF may not contain tabular data, "
            "or the tables may be in a format LlamaParse could not parse.",
            file=sys.stderr,
        )
        if is_temp and local_path:
            os.unlink(local_path)
        sys.exit(1)

    # Step 3: Ask Claude which table matches the query
    print(f'\nFinding table matching: "{args.query}"')
    table_texts = [text for text, _ in table_pairs]
    table_index, reason = find_matching_table(table_texts, args.query, client)

    if table_index is None:
        print(f"No matching table found. Reason: {reason}", file=sys.stderr)
        if is_temp and local_path:
            os.unlink(local_path)
        sys.exit(1)

    matched_text, page_index = table_pairs[table_index]
    print(f"Matched table {table_index} (page {page_index + 1}): {reason}")

    # Step 4: Save a screenshot of the source page for visual comparison
    screenshot_path = args.screenshot
    try:
        render_page(local_path, page_index, screenshot_path)
        console.print(f"\n[bold green]Screenshot saved:[/bold green] {os.path.abspath(screenshot_path)}")
        os.startfile(os.path.abspath(screenshot_path))
    except Exception as e:
        console.print(f"[yellow]Warning: could not save screenshot: {e}[/yellow]")

    # Step 5: Extract structured JSON from the matched table
    print("\nExtracting structured data...")
    result = extract_from_table(matched_text, args.query, client)

    output_json = json.dumps(result, indent=2)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(output_json)
        print(f"Result written to: {args.output}")

    console.print("\n[bold]Extracted data:[/bold]")
    display_result(result)

    if is_temp and local_path:
        os.unlink(local_path)


if __name__ == "__main__":
    main()
