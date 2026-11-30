# MediPlain — Accessible, Hallucination-Safe Lab Report Simplifier

Built for the **Code for Change** hackathon, **MediPlain** helps patients—including elderly, multilingual, and visually impaired users—understand medical lab reports without risking AI hallucinations.

## Precision & Safety Architecture

1. **Deterministic Extraction First (`report_simplifier.py`)**:
   - `extract_pdf_text(pdf_bytes)` extracts full text and tables from PDF reports using `pdfplumber`.
   - `parse_lab_results(text)` uses deterministic Python regex/table parsing to extract `test_name`, `measured_value`, `unit`, `ref_low`, `ref_high`, and `source_line`, and computes `status` (`Normal`, `High`, `Low`, or `Check with Doctor`) mathematically against the report's own printed reference range.
2. **Strict Grounded Translation**:
   - `simplify_report(text, parsed_labs, target_language)` calls `gemini-3.8-flash` (with a 20s timeout) strictly to translate the verified lab results into everyday language and suggest 3–4 **Questions to Ask Your Doctor**—never diagnosing or prescribing.
   - If `GEMINI_API_KEY` is not set or the API is unreachable, MediPlain automatically falls back to a built-in deterministic offline glossary covering common lab tests across all 8 supported languages (**English, Hindi, Marathi, Telugu, Tamil, Kannada, Bengali, Gujarati**).
3. **Hands-Free Accessibility**:
   - `synthesize_audio(summary_text, language)` generates spoken MP3 audio via `gTTS` for `st.audio` playback (and degrades gracefully when offline).

## Project Structure

- `app.py` — Streamlit web interface with safety disclaimer, language selector, PDF uploader, 1-click sample reports, verified lab values table, plain-language summary, and audio player.
- `report_simplifier.py` — Core PDF extraction, deterministic lab parser, Gemini + offline simplifier, and `gTTS` audio synthesis.
- `generate_samples.py` — Generates anonymized demo PDFs in `samples/`.
- `samples/` — Built-in sample lab report PDFs (`sample_cbc_lipid_report.pdf`, `sample_diabetes_thyroid_report.pdf`).
- `test_mediplain.py` — Automated test suite covering extraction, parsing, offline simplification, sample generation, and Streamlit `AppTest`.

## Setup & Usage

```bash
pip install -r requirements.txt
cp .env.example .env   # Optional: add your GEMINI_API_KEY
python generate_samples.py
streamlit run app.py
```

## Running Tests

```bash
python test_mediplain.py
```
