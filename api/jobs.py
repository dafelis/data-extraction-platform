"""Job store and background processing logic."""

import asyncio
import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional

import anthropic

from pdf_table_extractor.extractor import (
    extract_from_table,
    extract_from_text,
    extract_full_table,
    find_matching_table,
)
from pdf_table_extractor.parser import (
    ForbiddenURLError,
    extract_html_text,
    extract_tables,
    parse_excel,
    parse_html,
    parse_pdf,
    render_page,
)
from pdf_table_extractor.web_searcher import search_for_source

SCREENSHOTS_DIR = "screenshots"
os.makedirs(SCREENSHOTS_DIR, exist_ok=True)


class JobStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    DONE = "done"
    FAILED = "failed"


@dataclass
class Job:
    id: str
    query: str
    status: JobStatus = JobStatus.PENDING
    created_at: datetime = field(default_factory=datetime.utcnow)
    result: Optional[dict] = None
    screenshot_filename: Optional[str] = None
    page_number: Optional[int] = None
    error: Optional[str] = None
    # Populated for institution-search jobs
    source_url: Optional[str] = None
    source_title: Optional[str] = None
    # For "try next match" — populated after first extraction
    table_texts: list = field(default_factory=list)
    ranked_indices: list = field(default_factory=list)
    current_rank: int = 0
    table_page_numbers: list = field(default_factory=list)   # 0-based, PDF only
    screenshot_map: dict = field(default_factory=dict)        # table_index -> filename
    prefetched_results: dict = field(default_factory=dict)    # rank -> extracted result
    table_scores: dict = field(default_factory=dict)          # table_index -> 0-100 score
    # For "try next source" — populated for institution-search jobs
    source_candidates: list = field(default_factory=list)     # [{url, title}, ...]
    current_source_rank: int = 0


# In-memory job store — replace with Redis for multi-worker / Lambda deployments
_jobs: dict[str, Job] = {}


def create_job(query: str) -> Job:
    job = Job(id=str(uuid.uuid4()), query=query)
    _jobs[job.id] = job
    return job


def create_search_job(query: str, institution: str) -> Job:
    job = Job(id=str(uuid.uuid4()), query=query)
    _jobs[job.id] = job
    return job


def get_job(job_id: str) -> Optional[Job]:
    return _jobs.get(job_id)


async def process_job(
    job: Job,
    pdf_source: str,
    llama_api_key: str,
    anthropic_key: str,
    cleanup_source: bool = False,
) -> None:
    """Run the full extraction pipeline in a background thread pool.

    cleanup_source=True tells us to delete pdf_source when done (used for
    uploaded files, where the caller created the temp file).
    """
    job.status = JobStatus.PROCESSING
    local_path: Optional[str] = None
    is_temp = False

    try:
        client = anthropic.Anthropic(api_key=anthropic_key)

        # parse_pdf is synchronous (blocking network I/O) — run in thread pool
        documents, local_path, is_temp = await asyncio.to_thread(
            parse_pdf, pdf_source, llama_api_key
        )

        table_pairs = extract_tables(documents)
        if not table_pairs:
            job.status = JobStatus.FAILED
            job.error = "No tables found in the document."
            return

        table_texts = [text for text, _ in table_pairs]
        ranked, reason = await asyncio.to_thread(
            find_matching_table, table_texts, job.query, client
        )

        if not ranked:
            job.status = JobStatus.FAILED
            job.error = f"No matching table found: {reason}"
            return

        ranked_indices = [item["index"] for item in ranked]
        job.table_texts = table_texts
        job.ranked_indices = ranked_indices
        job.table_scores = {item["index"]: item["score"] for item in ranked}
        job.current_rank = 0
        job.table_page_numbers = [page_index for _, page_index in table_pairs]

        table_index = ranked_indices[0]
        if table_index >= len(table_pairs):
            job.status = JobStatus.FAILED
            job.error = (
                f"Claude returned table index {table_index} but only "
                f"{len(table_pairs)} table(s) were found. Try rephrasing your query."
            )
            return

        matched_text, page_index = table_pairs[table_index]
        job.page_number = page_index + 1

        # Pre-render screenshots for all ranked tables while PDF is in memory
        for rank, tbl_idx in enumerate(ranked_indices[:5]):
            if tbl_idx < len(table_pairs):
                _, pg_idx = table_pairs[tbl_idx]
                fname = f"{job.id}_rank{rank}.png"
                fpath = os.path.join(SCREENSHOTS_DIR, fname)
                await asyncio.to_thread(render_page, local_path, pg_idx, fpath)
                job.screenshot_map[tbl_idx] = fname

        job.screenshot_filename = job.screenshot_map.get(table_index)

        job.result = await asyncio.to_thread(
            extract_from_table, matched_text, job.query, client
        )
        job.status = JobStatus.DONE

        # Pre-compute extractions for next ranked tables in the background
        if len(ranked_indices) > 1:
            asyncio.create_task(_prefetch_extractions(job, client))

    except ForbiddenURLError as e:
        job.status = JobStatus.FAILED
        job.error = f"FORBIDDEN_URL: {e}"
    except Exception as e:
        job.status = JobStatus.FAILED
        job.error = str(e)

    finally:
        # Clean up parse_pdf's temp file (created for URL sources)
        if is_temp and local_path and os.path.exists(local_path):
            os.unlink(local_path)
        # Clean up the caller's temp file (created for file uploads)
        if cleanup_source and os.path.exists(pdf_source):
            os.unlink(pdf_source)


async def _process_non_pdf_source(job: Job, url: str, anthropic_key: str) -> None:
    """Handle Excel/HTML source: table extraction with full-text fallback."""
    try:
        client = anthropic.Anthropic(api_key=anthropic_key)
        url_clean = url.lower().split("?")[0]

        if url_clean.endswith((".xlsx", ".xls", ".csv")):
            table_texts = await asyncio.to_thread(parse_excel, url)
        else:
            table_texts = await asyncio.to_thread(parse_html, url)

        if not table_texts:
            # Fall back to full-page text extraction
            page_text = await asyncio.to_thread(extract_html_text, url)
            if not page_text.strip():
                job.status = JobStatus.FAILED
                job.error = "No tables or text content found in the source document."
                return
            job.result = await asyncio.to_thread(
                extract_from_text, page_text, job.query, client
            )
            job.status = JobStatus.DONE
            return

        ranked, reason = await asyncio.to_thread(
            find_matching_table, table_texts, job.query, client
        )

        if not ranked:
            job.status = JobStatus.FAILED
            job.error = f"No matching table found: {reason}"
            return

        ranked_indices = [item["index"] for item in ranked]
        job.table_texts = table_texts
        job.ranked_indices = ranked_indices
        job.table_scores = {item["index"]: item["score"] for item in ranked}
        job.current_rank = 0

        table_index = ranked_indices[0]
        if table_index >= len(table_texts):
            job.status = JobStatus.FAILED
            job.error = (
                f"Claude returned table index {table_index} but only "
                f"{len(table_texts)} table(s) were found. Try rephrasing your query."
            )
            return

        job.result = await asyncio.to_thread(
            extract_from_table, table_texts[table_index], job.query, client
        )
        job.status = JobStatus.DONE

        if len(ranked_indices) > 1:
            asyncio.create_task(_prefetch_extractions(job, client))

    except Exception as e:
        job.status = JobStatus.FAILED
        job.error = str(e)


async def process_search_job(
    job: Job,
    institution: str,
    llama_api_key: str,
    anthropic_key: str,
    exa_key: str,
    clarification: str = "",
) -> None:
    """Search for a source document, then run the extraction pipeline."""
    job.status = JobStatus.PROCESSING

    try:
        source = await asyncio.to_thread(
            search_for_source, institution, job.query, anthropic_key, exa_key, clarification
        )
        job.source_url = source["url"]
        job.source_title = source["title"]
        job.source_candidates = source["candidates"]
        job.current_source_rank = 0
    except Exception as e:
        job.status = JobStatus.FAILED
        job.error = f"Could not find a source document: {e}"
        return

    url_clean = source["url"].lower().split("?")[0]
    if url_clean.endswith(".pdf"):
        await process_job(job, source["url"], llama_api_key, anthropic_key)
    else:
        await _process_non_pdf_source(job, source["url"], anthropic_key)


async def _prefetch_extractions(job: Job, client: anthropic.Anthropic) -> None:
    """Silently pre-compute extractions for ranks 1 and 2 after rank 0 is shown."""
    for rank in range(1, min(3, len(job.ranked_indices))):
        if rank in job.prefetched_results:
            continue
        table_index = job.ranked_indices[rank]
        if table_index >= len(job.table_texts):
            continue
        try:
            result = await asyncio.to_thread(
                extract_from_table, job.table_texts[table_index], job.query, client
            )
            job.prefetched_results[rank] = result
        except Exception:
            pass  # prefetch failures are silent


async def advance_job(job: Job, anthropic_key: str) -> None:
    """Extract from the next-ranked table (for 'try next match')."""
    next_rank = job.current_rank + 1
    if next_rank >= len(job.ranked_indices):
        return  # caller should guard against this

    job.current_rank = next_rank
    table_index = job.ranked_indices[next_rank]

    # Update screenshot from pre-rendered map (may be None for non-PDF sources)
    job.screenshot_filename = job.screenshot_map.get(table_index)
    if job.table_page_numbers and table_index < len(job.table_page_numbers):
        job.page_number = job.table_page_numbers[table_index] + 1

    # Use pre-computed result if available — effectively instant
    if next_rank in job.prefetched_results:
        job.result = job.prefetched_results[next_rank]
        job.status = JobStatus.DONE
        return

    # Fall back to computing now
    job.status = JobStatus.PROCESSING
    try:
        client = anthropic.Anthropic(api_key=anthropic_key)
        job.result = await asyncio.to_thread(
            extract_from_table, job.table_texts[table_index], job.query, client
        )
        job.status = JobStatus.DONE
    except Exception as e:
        job.status = JobStatus.FAILED
        job.error = str(e)


async def expand_job(job: Job, anthropic_key: str) -> None:
    """Re-extract the current matched table with all columns and rows."""
    table_index = job.ranked_indices[job.current_rank]
    if table_index >= len(job.table_texts):
        return

    job.status = JobStatus.PROCESSING
    try:
        client = anthropic.Anthropic(api_key=anthropic_key)
        job.result = await asyncio.to_thread(
            extract_full_table, job.table_texts[table_index], client
        )
        job.status = JobStatus.DONE
    except Exception as e:
        job.status = JobStatus.FAILED
        job.error = str(e)


async def advance_source_job(job: Job, llama_api_key: str, anthropic_key: str) -> None:
    """Try the next candidate source document (for 'try next source')."""
    next_rank = job.current_source_rank + 1
    if next_rank >= len(job.source_candidates):
        return

    job.current_source_rank = next_rank
    candidate = job.source_candidates[next_rank]
    job.source_url = candidate["url"]
    job.source_title = candidate["title"]
    job.status = JobStatus.PROCESSING

    # Reset all extraction state for the new source
    job.table_texts = []
    job.ranked_indices = []
    job.current_rank = 0
    job.table_page_numbers = []
    job.screenshot_map = {}
    job.prefetched_results = {}
    job.screenshot_filename = None
    job.page_number = None
    job.result = None
    job.error = None

    url_clean = candidate["url"].lower().split("?")[0]
    if url_clean.endswith(".pdf"):
        await process_job(job, candidate["url"], llama_api_key, anthropic_key)
    else:
        await _process_non_pdf_source(job, candidate["url"], anthropic_key)
