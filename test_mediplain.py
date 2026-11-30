"""Automated tests for MediPlain core logic, sample PDFs, 8-language UI, and Streamlit AppTest."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

from app import UI_TRANSLATIONS
from generate_samples import generate_all_samples
from report_simplifier import (
    SUPPORTED_LANGUAGES,
    extract_pdf_text,
    parse_lab_results,
    simplify_report,
    synthesize_audio,
)

EXPECTED_LANGUAGES = [
    "English",
    "Hindi",
    "Marathi",
    "Telugu",
    "Tamil",
    "Kannada",
    "Bengali",
    "Gujarati",
]


def test_supported_languages_and_ui_translations() -> None:
    assert list(SUPPORTED_LANGUAGES.keys()) == EXPECTED_LANGUAGES
    assert SUPPORTED_LANGUAGES["Kannada"] == "kn"
    assert SUPPORTED_LANGUAGES["Gujarati"] == "gu"
    english_keys = set(UI_TRANSLATIONS["English"].keys())
    for lang in EXPECTED_LANGUAGES:
        assert lang in UI_TRANSLATIONS, f"Missing UI translations for {lang}"
        assert set(UI_TRANSLATIONS[lang].keys()) == english_keys


def test_generate_samples_and_extract() -> None:
    paths = generate_all_samples()
    assert len(paths) == 2
    for path in paths:
        assert path.exists(), f"Missing generated sample: {path}"
        text = extract_pdf_text(path.read_bytes())
        assert len(text) > 50


def test_parse_cbc_lipid_sample() -> None:
    pdf_path = Path(__file__).parent / "samples" / "sample_cbc_lipid_report.pdf"
    text = extract_pdf_text(pdf_path.read_bytes())
    labs = parse_lab_results(text)

    by_name = {item["test_name"]: item for item in labs}
    assert len(by_name) == 7
    assert by_name["Hemoglobin"]["status"] == "Low"
    assert by_name["Hemoglobin"]["measured_value"] == 10.6
    assert by_name["WBC Count"]["status"] == "High"
    assert by_name["WBC Count"]["measured_value"] == 11800.0
    assert by_name["Platelets"]["status"] == "Normal"
    assert by_name["Total Cholesterol"]["status"] == "High"
    assert by_name["LDL Cholesterol"]["status"] == "High"
    assert by_name["HDL Cholesterol"]["status"] == "Normal"
    assert by_name["Triglycerides"]["status"] == "Normal"
    assert "Hemoglobin" in by_name["Hemoglobin"]["source_line"]


def test_parse_diabetes_thyroid_sample() -> None:
    pdf_path = Path(__file__).parent / "samples" / "sample_diabetes_thyroid_report.pdf"
    text = extract_pdf_text(pdf_path.read_bytes())
    labs = parse_lab_results(text)

    by_name = {item["test_name"]: item for item in labs}
    assert len(by_name) == 4
    assert by_name["Fasting Glucose"]["status"] == "High"
    assert by_name["HbA1c"]["status"] == "High"
    assert by_name["Creatinine"]["status"] == "Normal"
    assert by_name["TSH"]["status"] == "High"
    assert by_name["TSH"]["ref_low"] == 0.4
    assert by_name["TSH"]["ref_high"] == 4.0


def test_offline_simplify_all_8_languages() -> None:
    sample_labs = [
        {
            "test_name": "Hemoglobin",
            "measured_value": 10.6,
            "unit": "g/dL",
            "ref_low": 12.0,
            "ref_high": 15.5,
            "status": "Low",
            "source_line": "Hemoglobin 10.6 g/dL 12.0 - 15.5",
            "printed_range": "12.0 - 15.5",
        },
        {
            "test_name": "Creatinine",
            "measured_value": 1.0,
            "unit": "mg/dL",
            "ref_low": 0.7,
            "ref_high": 1.3,
            "status": "Normal",
            "source_line": "Creatinine 1.0 mg/dL 0.7 - 1.3",
            "printed_range": "0.7 - 1.3",
        },
    ]

    with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
        for lang in EXPECTED_LANGUAGES:
            summary, mode = simplify_report("", sample_labs, target_language=lang)
            assert mode == "offline_fallback"
            assert "10.6" in summary
            assert "Hemoglobin" in summary
            assert "1." in summary and "4." in summary


def test_synthesize_audio_handles_empty_and_offline() -> None:
    assert synthesize_audio("", "English") is None
    with patch("report_simplifier.gTTS", side_effect=RuntimeError("offline")):
        assert synthesize_audio("Hemoglobin is normal.", "Kannada") is None
        assert synthesize_audio("Hemoglobin is normal.", "Gujarati") is None


def test_streamlit_app_loads_and_switches_language() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file("app.py", default_timeout=20)
    at.run()
    assert not at.exception
    assert len(at.warning) >= 1

    # Switch UI language to Kannada and click first sample report button
    at.sidebar.selectbox[0].select("Kannada").run()
    assert not at.exception
    assert UI_TRANSLATIONS["Kannada"]["disclaimer"] in at.warning[0].value

    sample_buttons = [b for b in at.sidebar.button if b.key == "btn_sample_cbc"]
    assert len(sample_buttons) == 1
    with patch("report_simplifier.gTTS", side_effect=RuntimeError("offline")):
        sample_buttons[0].click().run()
    assert not at.exception
    assert len(at.dataframe) == 1


if __name__ == "__main__":
    test_supported_languages_and_ui_translations()
    test_generate_samples_and_extract()
    test_parse_cbc_lipid_sample()
    test_parse_diabetes_thyroid_sample()
    test_offline_simplify_all_8_languages()
    test_synthesize_audio_handles_empty_and_offline()
    test_streamlit_app_loads_and_switches_language()
    print("ALL MEDIPLAIN TESTS PASSED!")
