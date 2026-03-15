"""Job store and background processing logic."""

import asyncio
import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional

import anthropic

from pdf_table_extractor.extractor import extract_from_table, find_matching_table
from pdf_table_extractor.parser import ForbiddenURLError, extract_tables, parse_pdf, render_page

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


# In-memory job store — replace with Redis for multi-worker / Lambda deployments
_jobs: dict[str, Job] = {}


def create_job(query: str) -> Job:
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
        table_index, reason = await asyncio.to_thread(
            find_matching_table, table_texts, job.query, client
        )

        if table_index is None:
            job.status = JobStatus.FAILED
            job.error = f"No matching table found: {reason}"
            return

        if table_index >= len(table_pairs):
            job.status = JobStatus.FAILED
            job.error = (
                f"Claude returned table index {table_index} but only "
                f"{len(table_pairs)} table(s) were found. Try rephrasing your query."
            )
            return

        matched_text, page_index = table_pairs[table_index]
        job.page_number = page_index + 1

        screenshot_filename = f"{job.id}.png"
        screenshot_path = os.path.join(SCREENSHOTS_DIR, screenshot_filename)
        await asyncio.to_thread(render_page, local_path, page_index, screenshot_path)
        job.screenshot_filename = screenshot_filename

        job.result = await asyncio.to_thread(
            extract_from_table, matched_text, job.query, client
        )
        job.status = JobStatus.DONE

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
