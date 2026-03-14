"""Streamlit web UI for the PDF Table Extractor."""

import json
import time

import pandas as pd
import requests
import streamlit as st

API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="PDF Table Extractor",
    page_icon="📊",
    layout="wide",
)

st.title("📊 PDF Table Extractor")
st.caption("Extract structured data from any PDF table using natural language.")


# ── Input form ─────────────────────────────────────────────────────────────────

source_type = st.radio("PDF source", ["URL", "Upload file"], horizontal=True)

pdf_url = None
pdf_file = None

if source_type == "URL":
    pdf_url = st.text_input(
        "PDF URL",
        placeholder="https://example.com/report.pdf",
    )
else:
    pdf_file = st.file_uploader("Upload a PDF", type=["pdf"])

query = st.text_input(
    "What do you want to extract?",
    placeholder="e.g. financed emissions targets by sector",
)

ready = query and (pdf_url or pdf_file)

if st.button("Extract", type="primary", disabled=not ready):
    with st.spinner("Submitting job..."):
        try:
            if source_type == "URL":
                resp = requests.post(
                    f"{API_URL}/jobs",
                    data={"pdf_url": pdf_url, "query": query},
                )
            else:
                resp = requests.post(
                    f"{API_URL}/jobs/upload",
                    files={"file": (pdf_file.name, pdf_file, "application/pdf")},
                    data={"query": query},
                )

            if resp.status_code == 202:
                st.session_state["job_id"] = resp.json()["job_id"]
                st.session_state["job_result"] = None
                st.rerun()
            else:
                st.error(f"Failed to submit: {resp.text}")
        except requests.ConnectionError:
            st.error("Cannot reach the backend. Is `uvicorn api.main:app` running?")


# ── Poll for completion ────────────────────────────────────────────────────────

if "job_id" in st.session_state and st.session_state.get("job_result") is None:
    with st.spinner("Processing PDF — this usually takes 30–60 seconds…"):
        while True:
            time.sleep(3)
            resp = requests.get(f"{API_URL}/jobs/{st.session_state['job_id']}")
            if resp.status_code != 200:
                st.session_state["job_result"] = {
                    "status": "failed",
                    "error": f"Backend error {resp.status_code}: {resp.text}. "
                             "If you restarted uvicorn, jobs are lost — please resubmit.",
                }
                st.rerun()
                break
            data = resp.json()
            if data.get("status") in ("done", "failed"):
                st.session_state["job_result"] = data
                st.rerun()
                break


# ── Display results ────────────────────────────────────────────────────────────

def find_rows(data):
    """Unwrap nested structures to find a list of row dicts."""
    if isinstance(data, list) and data and isinstance(data[0], dict):
        return data
    if isinstance(data, dict):
        for v in data.values():
            found = find_rows(v)
            if found is not None:
                return found
    return None


if st.session_state.get("job_result"):
    data = st.session_state["job_result"]

    if data["status"] == "failed":
        st.error(f"Extraction failed: {data.get('error', 'Unknown error')}")

    else:
        left, right = st.columns([3, 2])

        with left:
            st.subheader("Extracted data")
            result = data["result"]
            rows = find_rows(result)

            if rows is not None:
                st.dataframe(pd.DataFrame(rows), use_container_width=True)
            elif isinstance(result, dict):
                st.dataframe(
                    pd.DataFrame(result.items(), columns=["Field", "Value"]),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.json(result)

            st.download_button(
                "⬇ Download JSON",
                data=json.dumps(result, indent=2),
                file_name="extracted_data.json",
                mime="application/json",
            )

        with right:
            page_num = data.get("page_number", "?")
            st.subheader(f"Source — page {page_num}")
            if data.get("screenshot_url"):
                img_resp = requests.get(data["screenshot_url"])
                st.image(img_resp.content, use_container_width=True)

    if st.button("Start over"):
        del st.session_state["job_id"]
        del st.session_state["job_result"]
        st.rerun()
