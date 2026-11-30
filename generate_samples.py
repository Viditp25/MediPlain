"""Generate realistic anonymized sample lab report PDFs in samples/."""

from __future__ import annotations

from pathlib import Path

from fpdf import FPDF

SAMPLES_DIR = Path(__file__).parent / "samples"


def _build_report_pdf(
    output_path: Path,
    clinic_name: str,
    patient_label: str,
    age_sex: str,
    report_id: str,
    collected_date: str,
    sections: list[tuple[str, list[tuple[str, str, str, str]]]],
) -> None:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, clinic_name, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, f"Patient: {patient_label}   |   Age/Sex: {age_sex}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 6, f"Report ID: {report_id}   |   Sample Collected: {collected_date}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    for section_title, rows in sections:
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, section_title, new_x="LMARGIN", new_y="NEXT")

        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(72, 7, "Test Name", border=1)
        pdf.cell(32, 7, "Result", border=1)
        pdf.cell(32, 7, "Unit", border=1)
        pdf.cell(54, 7, "Reference Range", border=1, new_x="LMARGIN", new_y="NEXT")

        pdf.set_font("Helvetica", "", 10)
        for test_name, result, unit, ref_range in rows:
            pdf.cell(72, 7, test_name, border=1)
            pdf.cell(32, 7, result, border=1)
            pdf.cell(32, 7, unit, border=1)
            pdf.cell(54, 7, ref_range, border=1, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(5)

    pdf.set_font("Helvetica", "I", 9)
    pdf.cell(
        0,
        6,
        "Disclaimer: Anonymized educational sample report for MediPlain demonstration.",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(output_path))


def generate_all_samples() -> list[Path]:
    """Create both sample lab report PDFs and return their paths."""
    cbc_lipid_path = SAMPLES_DIR / "sample_cbc_lipid_report.pdf"
    _build_report_pdf(
        output_path=cbc_lipid_path,
        clinic_name="Community Health Diagnostics - Lab Report",
        patient_label="Sample Patient A (Anonymized)",
        age_sex="42 / Female",
        report_id="MP-DEMO-101",
        collected_date="2026-11-15",
        sections=[
            (
                "Complete Blood Count (CBC)",
                [
                    ("Hemoglobin", "10.6", "g/dL", "12.0 - 15.5"),
                    ("WBC Count", "11,800", "/uL", "4,000 - 11,000"),
                    ("Platelets", "245,000", "/uL", "150,000 - 450,000"),
                ],
            ),
            (
                "Lipid Profile",
                [
                    ("Total Cholesterol", "228", "mg/dL", "< 200"),
                    ("LDL Cholesterol", "148", "mg/dL", "< 100"),
                    ("HDL Cholesterol", "52", "mg/dL", "> 40"),
                    ("Triglycerides", "140", "mg/dL", "< 150"),
                ],
            ),
        ],
    )

    diabetes_thyroid_path = SAMPLES_DIR / "sample_diabetes_thyroid_report.pdf"
    _build_report_pdf(
        output_path=diabetes_thyroid_path,
        clinic_name="Metro Care Diagnostics - Lab Report",
        patient_label="Sample Patient B (Anonymized)",
        age_sex="54 / Male",
        report_id="MP-DEMO-204",
        collected_date="2026-11-18",
        sections=[
            (
                "Diabetes & Kidney Panel",
                [
                    ("Fasting Glucose", "134", "mg/dL", "70 - 99"),
                    ("HbA1c", "7.1", "%", "4.0 - 5.6"),
                    ("Creatinine", "1.0", "mg/dL", "0.7 - 1.3"),
                ],
            ),
            (
                "Thyroid Panel",
                [
                    ("TSH", "6.4", "mIU/L", "0.4 - 4.0"),
                ],
            ),
        ],
    )

    return [cbc_lipid_path, diabetes_thyroid_path]


if __name__ == "__main__":
    paths = generate_all_samples()
    for p in paths:
        print(f"Generated: {p}")
