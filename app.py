"""MediPlain — Accessible, Hallucination-Safe Medical Lab Report Simplifier."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from report_simplifier import (
    SUPPORTED_LANGUAGES,
    extract_pdf_text,
    parse_lab_results,
    simplify_report,
    synthesize_audio,
)

SAMPLES_DIR = Path(__file__).parent / "samples"
SAMPLE_FILES = {
    "CBC & Lipid Panel": SAMPLES_DIR / "sample_cbc_lipid_report.pdf",
    "Diabetes & Thyroid Panel": SAMPLES_DIR / "sample_diabetes_thyroid_report.pdf",
}

STATUS_BADGES = {
    "Normal": "🟢 Normal",
    "High": "🔴 High",
    "Low": "🔵 Low",
    "Check with Doctor": "🟡 Check with Doctor",
}

st.set_page_config(
    page_title="MediPlain — Lab Report Simplifier",
    page_icon="🩺",
    layout="wide",
)

# Prominent top safety disclaimer
st.warning(
    "⚠️ **Educational plain-language summary only — not medical advice. "
    "Always review your report with a licensed doctor.**"
)

st.title("🩺 MediPlain")
st.caption(
    "Accessible, hallucination-safe lab report simplifier. "
    "All numbers and statuses are extracted deterministically in Python first."
)

if "active_pdf_bytes" not in st.session_state:
    st.session_state.active_pdf_bytes = None
if "active_pdf_name" not in st.session_state:
    st.session_state.active_pdf_name = None

with st.sidebar:
    st.header("Settings & Input")

    target_language = st.selectbox(
        "Choose Explanation Language",
        options=list(SUPPORTED_LANGUAGES.keys()),
        index=0,
    )

    uploaded_file = st.file_uploader(
        "Upload Lab Report (PDF)",
        type=["pdf"],
        help="Upload a digital lab report PDF. Values are parsed deterministically.",
    )
    if uploaded_file is not None:
        st.session_state.active_pdf_bytes = uploaded_file.getvalue()
        st.session_state.active_pdf_name = uploaded_file.name

    st.divider()
    st.subheader("Try a Sample Report (1-Click)")
    for label, sample_path in SAMPLE_FILES.items():
        if st.button(f"📄 {label}", width="stretch"):
            if sample_path.exists():
                st.session_state.active_pdf_bytes = sample_path.read_bytes()
                st.session_state.active_pdf_name = sample_path.name
            else:
                st.error(f"Sample file not found: {sample_path.name}")

    st.divider()
    st.info(
        "**Precision & Safety**\n\n"
        "- Lab numbers & ranges are parsed in Python (never guessed by AI).\n"
        "- Out-of-range status is computed mathematically.\n"
        "- Audio playback helps visually impaired and elderly users."
    )

pdf_bytes = st.session_state.active_pdf_bytes
pdf_name = st.session_state.active_pdf_name

if not pdf_bytes:
    st.info(
        "👈 Upload your lab report PDF in the sidebar or click one of the **Try a Sample Report** buttons to begin."
    )
    st.stop()

st.subheader(f"Report: `{pdf_name}`")

with st.spinner("Extracting lab values deterministically..."):
    extracted_text = extract_pdf_text(pdf_bytes)
    parsed_labs = parse_lab_results(extracted_text)

total_count = len(parsed_labs)
normal_count = sum(1 for item in parsed_labs if item["status"] == "Normal")
attention_count = total_count - normal_count

col1, col2, col3 = st.columns(3)
col1.metric("Tests Extracted", total_count)
col2.metric("Within Printed Range", normal_count)
col3.metric("Out of Range / Check", attention_count)

st.markdown("### 1. Verified Lab Values Table")
if parsed_labs:
    table_rows = [
        {
            "Test Name": item["test_name"],
            "Your Value": f"{item['measured_value']:g} {item['unit']}".strip(),
            "Printed Range": item.get("printed_range") or "Not specified",
            "Status": STATUS_BADGES.get(item["status"], item["status"]),
            "PDF Source Line": item["source_line"],
        }
        for item in parsed_labs
    ]
    st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)
else:
    st.warning(
        "No structured lab rows with reference ranges were detected in this PDF. "
        "Please verify the extracted text below or consult your doctor directly."
    )

st.markdown(f"### 2. Plain-Language Explanation & Questions ({target_language})")
with st.spinner(f"Preparing plain-language summary in {target_language}..."):
    summary_md, mode_used = simplify_report(
        text=extracted_text,
        parsed_labs=parsed_labs,
        target_language=target_language,
    )

if mode_used == "gemini":
    st.caption("Generated with Gemini (`gemini-3.8-flash`) grounded strictly on the verified table above.")
else:
    st.caption("Generated using MediPlain's deterministic offline medical glossary (no API key required).")

st.markdown(summary_md)

st.markdown("### 3. Listen Hands-Free")
audio_bytes = synthesize_audio(summary_md, language=target_language)
if audio_bytes:
    st.audio(audio_bytes, format="audio/mp3")
else:
    st.info("Audio playback is currently unavailable (offline or speech service unreachable).")

with st.expander("View Raw Extracted PDF Text"):
    st.text(extracted_text or "(No text extracted)")
