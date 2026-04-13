"""FastAPI backend for PDF table extraction."""

import os
import tempfile

from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Any

from api.jobs import (
    SCREENSHOTS_DIR,
    JobStatus,
    advance_job,
    advance_source_job,
    create_job,
    create_search_job,
    expand_job,
    get_job,
    process_job,
    process_search_job,
)

load_dotenv()

ANTHROPIC_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
LLAMA_KEY = os.environ.get("LLAMA_CLOUD_API_KEY", "")
EXA_KEY = os.environ.get("EXA_API_KEY", "")

app = FastAPI(
    title="PDF Table Extractor",
    description="Extract structured data from PDF tables using LlamaParse and Claude.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Tighten to specific origins in production
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Response models ────────────────────────────────────────────────────────────

class JobSubmitted(BaseModel):
    job_id: str
    status: str


class JobResult(BaseModel):
    job_id: str
    status: str
    page_number: int | None = None
    result: Any = None
    screenshot_url: str | None = None
    source_url: str | None = None
    source_title: str | None = None
    has_next_table: bool = False
    has_next_source: bool = False
    table_relevance_score: int | None = None
    error: str | None = None


def _to_job_result(job, base_url: str) -> JobResult:
    screenshot_url = None
    if job.screenshot_filename:
        screenshot_url = f"{base_url}screenshots/{job.screenshot_filename}"
    has_next_table = bool(job.ranked_indices) and job.current_rank < len(job.ranked_indices) - 1
    current_table_index = (
        job.ranked_indices[job.current_rank] if job.ranked_indices else None
    )
    table_relevance_score = (
        job.table_scores.get(current_table_index) if current_table_index is not None else None
    )
    has_next_source = (
        bool(job.source_candidates)
        and job.current_source_rank < len(job.source_candidates) - 1
    )
    return JobResult(
        job_id=job.id,
        status=job.status,
        page_number=job.page_number,
        result=job.result,
        screenshot_url=screenshot_url,
        source_url=job.source_url,
        source_title=job.source_title,
        has_next_table=has_next_table,
        has_next_source=has_next_source,
        table_relevance_score=table_relevance_score,
        error=job.error,
    )


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.post(
    "/jobs",
    response_model=JobSubmitted,
    status_code=202,
    summary="Submit a job using a PDF URL",
)
async def submit_job_url(
    background_tasks: BackgroundTasks,
    pdf_url: str = Form(..., description="Publicly accessible URL of a PDF file"),
    query: str = Form(..., description="Natural language description of the table to extract"),
):
    job = create_job(query)
    background_tasks.add_task(process_job, job, pdf_url, LLAMA_KEY, ANTHROPIC_KEY)
    return JobSubmitted(job_id=job.id, status=job.status)


@app.post(
    "/jobs/upload",
    response_model=JobSubmitted,
    status_code=202,
    summary="Submit a job by uploading a PDF file",
)
async def submit_job_upload(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="PDF file to process"),
    query: str = Form(..., description="Natural language description of the table to extract"),
):
    suffix = os.path.splitext(file.filename or "upload")[1] or ".pdf"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    job = create_job(query)
    # cleanup_source=True so process_job deletes the upload temp file when done
    background_tasks.add_task(
        process_job, job, tmp_path, LLAMA_KEY, ANTHROPIC_KEY, True
    )
    return JobSubmitted(job_id=job.id, status=job.status)


@app.post(
    "/jobs/filepath",
    response_model=JobSubmitted,
    status_code=202,
    summary="Submit a job using a local file path",
)
async def submit_job_filepath(
    background_tasks: BackgroundTasks,
    filepath: str = Form(..., description="Absolute local path to a PDF file"),
    query: str = Form(..., description="Natural language description of the table to extract"),
):
    if not os.path.exists(filepath):
        raise HTTPException(status_code=400, detail=f"File not found: {filepath}")
    job = create_job(query)
    background_tasks.add_task(process_job, job, filepath, LLAMA_KEY, ANTHROPIC_KEY)
    return JobSubmitted(job_id=job.id, status=job.status)


@app.post(
    "/jobs/search",
    response_model=JobSubmitted,
    status_code=202,
    summary="Submit a job by searching for a source document by institution name",
)
async def submit_job_search(
    background_tasks: BackgroundTasks,
    institution: str = Form(..., description="Name of the institution to search for"),
    query: str = Form(..., description="Natural language description of the data to extract"),
    clarification: str = Form("", description="Optional clarifying detail, e.g. 'group level not subsidiary', ticker symbol, or country"),
):
    job = create_search_job(query, institution)
    background_tasks.add_task(process_search_job, job, institution, LLAMA_KEY, ANTHROPIC_KEY, EXA_KEY, clarification)
    return JobSubmitted(job_id=job.id, status=job.status)


@app.post(
    "/jobs/{job_id}/next",
    response_model=JobSubmitted,
    status_code=202,
    summary="Try the next-best matching table for a completed job",
)
async def try_next_table(job_id: str, background_tasks: BackgroundTasks):
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if not job.ranked_indices or job.current_rank >= len(job.ranked_indices) - 1:
        raise HTTPException(status_code=400, detail="No more candidate tables available")
    background_tasks.add_task(advance_job, job, ANTHROPIC_KEY)
    return JobSubmitted(job_id=job.id, status=job.status)


@app.post(
    "/jobs/{job_id}/expand",
    response_model=JobSubmitted,
    status_code=202,
    summary="Re-extract the current table with all columns and rows",
)
async def expand_table(job_id: str, background_tasks: BackgroundTasks):
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if not job.ranked_indices:
        raise HTTPException(status_code=400, detail="No table has been matched yet")
    background_tasks.add_task(expand_job, job, ANTHROPIC_KEY)
    return JobSubmitted(job_id=job.id, status=job.status)


@app.post(
    "/jobs/{job_id}/next-source",
    response_model=JobSubmitted,
    status_code=202,
    summary="Try the next candidate source document",
)
async def try_next_source(job_id: str, background_tasks: BackgroundTasks):
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if not job.source_candidates or job.current_source_rank >= len(job.source_candidates) - 1:
        raise HTTPException(status_code=400, detail="No more candidate sources available")
    background_tasks.add_task(advance_source_job, job, LLAMA_KEY, ANTHROPIC_KEY)
    return JobSubmitted(job_id=job.id, status=job.status)


@app.get(
    "/jobs/{job_id}",
    response_model=JobResult,
    summary="Poll a job for its current status and result",
)
async def get_job_status(job_id: str, request: Request):
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return _to_job_result(job, str(request.base_url))


@app.get(
    "/screenshots/{filename}",
    summary="Retrieve the page screenshot for a completed job",
)
async def get_screenshot(filename: str):
    # Prevent path traversal
    safe_name = os.path.basename(filename)
    path = os.path.join(SCREENSHOTS_DIR, safe_name)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Screenshot not found")
    return FileResponse(path, media_type="image/png")
