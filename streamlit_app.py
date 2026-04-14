"""Streamlit web UI for the PDF Table Extractor."""

import io
import json
import time

import pandas as pd
import requests
import streamlit as st

API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="Company data finder (test version)",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Company data finder (test version)")
st.caption("Extract structured data from any PDF, spreadsheet, or webpage using natural language.")


# ── Input form ─────────────────────────────────────────────────────────────────

query = st.text_input(
    "What information would you like to extract?",
    placeholder="e.g. financed emissions targets by sector",
)

st.write("**Source**")
input_mode = st.radio(
    "Source",
    ["Institution name", "Paste a URL", "Upload a file"],
    horizontal=True,
    label_visibility="collapsed",
)

pdf_url = None
pdf_file = None
institution = None
clarification = ""

if input_mode == "Institution name":
    institution = st.text_input(
        "Institution name",
        placeholder="e.g. HSBC, Barclays, Shell",
    )
    clarification = st.text_input(
        "Clarifying detail (optional)",
        placeholder="e.g. 'group level not subsidiary', 'UK operations', ticker symbol",
    )
elif input_mode == "Paste a URL":
    pdf_url = st.text_input("URL", placeholder="https://example.com/report.pdf")
else:
    pdf_file = st.file_uploader("Upload a PDF", type=["pdf"])

ready = query and (pdf_url or pdf_file or institution)

if st.button("Extract", type="primary", disabled=not ready):
    with st.spinner("Submitting job..."):
        try:
            if input_mode == "Institution name":
                resp = requests.post(
                    f"{API_URL}/jobs/search",
                    data={"institution": institution, "query": query, "clarification": clarification},
                )
            elif input_mode == "Paste a URL":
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
                st.session_state["last_query"] = query
                st.rerun()
            else:
                st.error(f"Failed to submit: {resp.text}")
        except requests.ConnectionError:
            st.error("Cannot reach the backend. Is `uvicorn api.main:app` running?")


# ── Poll for completion ────────────────────────────────────────────────────────

if "job_id" in st.session_state and st.session_state.get("job_result") is None:
    with st.spinner("Processing — this usually takes 30–60 seconds…"):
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


def _to_dataframe(result):
    """Convert extracted result to a pandas DataFrame."""
    rows = find_rows(result)
    if rows is not None:
        return pd.DataFrame(rows)
    try:
        normalize_input = result if isinstance(result, list) else [result]
        return pd.json_normalize(normalize_input)
    except Exception:
        return pd.DataFrame([{"Value": str(result)}])


def _to_csv(result: dict) -> bytes:
    return _to_dataframe(result).to_csv(index=False).encode("utf-8")


def _to_excel(result: dict) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        _to_dataframe(result).to_excel(writer, index=False, sheet_name="Extracted Data")
    return buf.getvalue()


if st.session_state.get("job_result"):
    data = st.session_state["job_result"]

    if data["status"] == "failed":
        error_msg = data.get("error") or "Unknown error"

        if error_msg.startswith("FORBIDDEN_URL:"):
            st.error(
                "The PDF URL is blocked (403 Forbidden) — the site prevents automated downloads. "
                "Please download the PDF manually and provide it using one of the options below."
            )
            st.subheader("Retry with a local file")
            retry_tab1, retry_tab2 = st.tabs(["Upload file", "Local file path"])

            with retry_tab1:
                retry_file = st.file_uploader("Upload the PDF you downloaded", type=["pdf"], key="retry_upload")
                if st.button("Retry with uploaded file", disabled=not retry_file):
                    with st.spinner("Submitting job..."):
                        resp = requests.post(
                            f"{API_URL}/jobs/upload",
                            files={"file": (retry_file.name, retry_file, "application/pdf")},
                            data={"query": st.session_state.get("last_query", "")},
                        )
                    if resp.status_code == 202:
                        st.session_state["job_id"] = resp.json()["job_id"]
                        st.session_state["job_result"] = None
                        st.rerun()
                    else:
                        st.error(f"Failed to submit: {resp.text}")

            with retry_tab2:
                retry_path = st.text_input(
                    "Local file path",
                    placeholder=r"C:\Users\you\Downloads\report.pdf",
                    key="retry_path",
                )
                if st.button("Retry with local path", disabled=not retry_path):
                    with st.spinner("Submitting job..."):
                        resp = requests.post(
                            f"{API_URL}/jobs/filepath",
                            data={
                                "filepath": retry_path,
                                "query": st.session_state.get("last_query", ""),
                            },
                        )
                    if resp.status_code == 202:
                        st.session_state["job_id"] = resp.json()["job_id"]
                        st.session_state["job_result"] = None
                        st.rerun()
                    elif resp.status_code == 400:
                        st.error(f"File not found: {retry_path}")
                    else:
                        st.error(f"Failed to submit: {resp.text}")
        else:
            st.error(f"Extraction failed: {error_msg}")
            if data.get("source_url"):
                st.caption(
                    f"Source tried: [{data.get('source_title') or data['source_url']}]({data['source_url']})"
                )
            if data.get("has_next_source"):
                if st.button("Try next source", type="secondary"):
                    with st.spinner("Trying next source…"):
                        resp = requests.post(
                            f"{API_URL}/jobs/{st.session_state['job_id']}/next-source"
                        )
                        if resp.status_code == 202:
                            st.session_state["job_result"] = None
                            st.rerun()
                        else:
                            st.error(f"Failed: {resp.text}")

    else:
        left, right = st.columns([3, 2])

        with left:
            if data.get("source_url"):
                source_label = data.get("source_title") or data["source_url"]
                page_note = f" · page {data['page_number']}" if data.get("page_number") else ""
                st.info(f"**Source:** [{source_label}]({data['source_url']}){page_note}")

            score = data.get("table_relevance_score")
            if score is not None:
                dot = "🟢" if score >= 70 else ("🟡" if score >= 40 else "🔴")
                st.caption(f"Table relevance: {dot} {score}/100")

            st.subheader("Extracted data")
            result = data["result"]
            rows = find_rows(result)

            if rows is not None:
                st.dataframe(pd.DataFrame(rows), use_container_width=True)
            else:
                try:
                    normalize_input = result if isinstance(result, list) else [result]
                    df = pd.json_normalize(normalize_input)
                    st.dataframe(df, use_container_width=True, hide_index=True)
                except Exception:
                    st.json(result)

            btn_col1, btn_col2, btn_col3 = st.columns(3)
            with btn_col1:
                if data.get("has_next_table"):
                    if st.button("Try next match", type="secondary", use_container_width=True):
                        resp = requests.post(f"{API_URL}/jobs/{st.session_state['job_id']}/next")
                        if resp.status_code == 202:
                            st.session_state["job_result"] = None
                            st.rerun()
                        else:
                            st.error(f"Failed: {resp.text}")
            with btn_col2:
                if st.button("Show full table", type="secondary", use_container_width=True):
                    with st.spinner("Extracting full table…"):
                        resp = requests.post(f"{API_URL}/jobs/{st.session_state['job_id']}/expand")
                        if resp.status_code == 202:
                            st.session_state["job_result"] = None
                            st.rerun()
                        else:
                            st.error(f"Failed: {resp.text}")
            with btn_col3:
                if data.get("has_next_source"):
                    if st.button("Try next source", type="secondary", use_container_width=True):
                        with st.spinner("Trying next source…"):
                            resp = requests.post(
                                f"{API_URL}/jobs/{st.session_state['job_id']}/next-source"
                            )
                            if resp.status_code == 202:
                                st.session_state["job_result"] = None
                                st.rerun()
                            else:
                                st.error(f"Failed: {resp.text}")

            dl1, dl2, dl3 = st.columns(3)
            with dl1:
                st.download_button(
                    "⬇ JSON",
                    data=json.dumps(result, indent=2),
                    file_name="extracted_data.json",
                    mime="application/json",
                    use_container_width=True,
                )
            with dl2:
                st.download_button(
                    "⬇ CSV",
                    data=_to_csv(result),
                    file_name="extracted_data.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with dl3:
                st.download_button(
                    "⬇ Excel",
                    data=_to_excel(result),
                    file_name="extracted_data.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                )

        with right:
            if data.get("page_number") and not data.get("source_url"):
                st.subheader(f"Source — page {data['page_number']}")
            elif data.get("page_number"):
                st.subheader(f"Page {data['page_number']}")

            if data.get("screenshot_url"):
                img_resp = requests.get(data["screenshot_url"])
                st.image(img_resp.content, use_container_width=True)

    if st.button("Start over"):
        del st.session_state["job_id"]
        del st.session_state["job_result"]
        st.rerun()
