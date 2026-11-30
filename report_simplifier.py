"""Deterministic lab report extraction, parsing, and plain-language simplification."""

from __future__ import annotations

import io
import os
import re
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import asdict, dataclass
from typing import Any

import pdfplumber
from dotenv import load_dotenv
from gtts import gTTS

SUPPORTED_LANGUAGES: dict[str, str] = {
    "English": "en",
    "Hindi": "hi",
    "Marathi": "mr",
    "Telugu": "te",
    "Tamil": "ta",
    "Bengali": "bn",
}

GEMINI_MODEL = "gemini-3.8-flash"
GEMINI_TIMEOUT_SECONDS = 20

SYSTEM_PROMPT = """You are MediPlain, an accessible medical lab report translator.
Your ONLY job is to translate the provided, already-extracted lab test results into calm, clear, everyday language that any patient can understand.

STRICT SAFETY RULES:
1. NEVER invent, estimate, or alter any numbers, units, reference ranges, or statuses. Use ONLY the exact values provided in the extracted lab results.
2. NEVER diagnose any disease or medical condition.
3. NEVER prescribe, recommend, or suggest any medication, supplement, dosage, or treatment plan.
4. ONLY explain what each extracted test generally measures in simple everyday words, and what the patient's printed status (Normal, High, Low, or Check with Doctor) means in general terms.
5. End with a section titled "Questions to Ask Your Doctor" (translated into the target language) containing 3 to 4 practical, specific questions the patient can bring to their appointment.
6. Keep sentences short, warm, and easy to read aloud for elderly or visually impaired users.
"""

_NON_LAB_PREFIXES = (
    "patient",
    "name",
    "age",
    "sex",
    "gender",
    "date",
    "dob",
    "report",
    "sample",
    "collected",
    "received",
    "doctor",
    "dr.",
    "referred",
    "clinic",
    "hospital",
    "laboratory",
    "lab id",
    "page ",
    "phone",
    "address",
    "email",
    "test name",
    "parameter",
    "investigation",
    "result",
    "reference",
    "units",
    "note:",
    "disclaimer",
    "end of report",
)

# Matches: Test Name | Value | Unit (optional) | Ref Range (low - high OR < high OR > low)
_RANGE_LINE_RE = re.compile(
    r"^(?P<name>[A-Za-z][A-Za-z0-9\s\(\)\/\-\.,'%]+?)\s+"
    r"(?P<value>\d[\d,]*(?:\.\d+)?)\s+"
    r"(?P<unit>[A-Za-z%\/\^\d\.\*\u00b5\u03bc]+(?:/[A-Za-z\d\.\u00b5\u03bc]+)?)?\s*"
    r"(?:\(?\s*(?:Ref(?:\.|erence)?(?:\s*Range)?:?)?\s*"
    r"(?P<low>\d[\d,]*(?:\.\d+)?)\s*(?:-|–|—|to)\s*(?P<high>\d[\d,]*(?:\.\d+)?)\s*\)?)\s*$",
    re.IGNORECASE,
)

_ONE_SIDED_LINE_RE = re.compile(
    r"^(?P<name>[A-Za-z][A-Za-z0-9\s\(\)\/\-\.,'%]+?)\s+"
    r"(?P<value>\d[\d,]*(?:\.\d+)?)\s+"
    r"(?P<unit>[A-Za-z%\/\^\d\.\*\u00b5\u03bc]+(?:/[A-Za-z\d\.\u00b5\u03bc]+)?)?\s*"
    r"(?:\(?\s*(?:Ref(?:\.|erence)?(?:\s*Range)?:?)?\s*"
    r"(?P<op><=|>=|<|>)\s*(?P<bound>\d[\d,]*(?:\.\d+)?)\s*\)?)\s*$",
    re.IGNORECASE,
)

_FALLBACK_TEST_INFO: dict[str, dict[str, str]] = {
    "hemoglobin": {
        "display": "Hemoglobin",
        "plain": "Measures the protein in your red blood cells that carries oxygen from your lungs to the rest of your body.",
    },
    "wbc": {
        "display": "White Blood Cell (WBC) Count",
        "plain": "Measures the immune cells in your blood that help your body respond to infections or inflammation.",
    },
    "platelet": {
        "display": "Platelet Count",
        "plain": "Measures tiny cell fragments in your blood that help form clots to stop bleeding.",
    },
    "fasting glucose": {
        "display": "Fasting Glucose",
        "plain": "Measures the amount of sugar (glucose) in your blood after you have not eaten for several hours.",
    },
    "glucose": {
        "display": "Blood Glucose",
        "plain": "Measures the amount of sugar in your blood, which is your body's main source of energy.",
    },
    "hba1c": {
        "display": "HbA1c",
        "plain": "Shows your average blood sugar level over the past 2 to 3 months.",
    },
    "total cholesterol": {
        "display": "Total Cholesterol",
        "plain": "Measures the overall amount of cholesterol (a waxy, fat-like substance) in your blood.",
    },
    "ldl": {
        "display": "LDL Cholesterol",
        "plain": "Often called 'bad' cholesterol because excess amounts can build up in blood vessel walls over time.",
    },
    "hdl": {
        "display": "HDL Cholesterol",
        "plain": "Often called 'good' cholesterol because it helps carry extra cholesterol away from your blood vessels.",
    },
    "triglycerides": {
        "display": "Triglycerides",
        "plain": "Measures a common type of fat in your blood that stores unused energy from food.",
    },
    "tsh": {
        "display": "TSH (Thyroid-Stimulating Hormone)",
        "plain": "Measures a hormone from your brain's pituitary gland that signals how active your thyroid gland is.",
    },
    "creatinine": {
        "display": "Creatinine",
        "plain": "Measures a normal waste product filtered by your kidneys, helping show how well your kidneys are filtering.",
    },
}

_LANGUAGE_LABELS: dict[str, dict[str, str]] = {
    "English": {
        "summary_heading": "Plain-Language Summary",
        "questions_heading": "Questions to Ask Your Doctor",
        "normal": "Normal (within the printed range)",
        "high": "High (above the printed range)",
        "low": "Low (below the printed range)",
        "check": "Check with Doctor (range could not be verified automatically)",
        "no_labs": "No structured lab values could be automatically matched from this report.",
        "q1": "Which of my out-of-range results are most important to focus on right now?",
        "q2": "Could any recent meals, hydration, stress, or current medications affect these numbers?",
        "q3": "Should any of these tests be repeated after some time to see if they change?",
        "q4": "What everyday habits or follow-up steps would you recommend based on my full health history?",
    },
    "Hindi": {
        "summary_heading": "सरल भाषा में सारांश",
        "questions_heading": "अपने डॉक्टर से पूछने के लिए सवाल",
        "normal": "सामान्य (प्रिंटेड सीमा के भीतर)",
        "high": "अधिक (प्रिंटेड सीमा से ऊपर)",
        "low": "कम (प्रिंटेड सीमा से नीचे)",
        "check": "डॉक्टर से जांच कराएं",
        "no_labs": "इस रिपोर्ट से कोई लैब मान स्वचालित रूप से नहीं पढ़ा जा सका।",
        "q1": "मेरी रिपोर्ट में सीमा से बाहर आए कौन से परिणाम अभी सबसे अधिक महत्वपूर्ण हैं?",
        "q2": "क्या भोजन, पानी की कमी, तनाव या चल रही दवाओं का इन संख्याओं पर असर पड़ सकता है?",
        "q3": "क्या इनमें से किसी जांच को कुछ समय बाद दोबारा कराने की जरूरत है?",
        "q4": "मेरी पूरी सेहत को देखते हुए आप कौन से अगले कदम सुझाएंगे?",
    },
    "Marathi": {
        "summary_heading": "सोप्या भाषेत सारांश",
        "questions_heading": "डॉक्टरांना विचारण्याचे प्रश्न",
        "normal": "सामान्य (छापील मर्यादेत)",
        "high": "जास्त (छापील मर्यादेपेक्षा जास्त)",
        "low": "कमी (छापील मर्यादेपेक्षा कमी)",
        "check": "डॉक्टरांचा सल्ला घ्या",
        "no_labs": "या अहवालातून कोणतीही चाचणी मूल्ये आपोआप वाचता आली नाहीत.",
        "q1": "मर्यादेबाहेर असलेल्या या निकालांपैकी कोणते निकाल सध्या सर्वात महत्त्वाचे आहेत?",
        "q2": "अलीकडील आहार, पाणी पिणे, ताण किंवा औषधांचा या आकड्यांवर परिणाम होऊ शकतो का?",
        "q3": "यातील कोणती चाचणी काही काळानंतर पुन्हा करण्याची गरज आहे का?",
        "q4": "माझ्या संपूर्ण आरोग्याचा विचार करता पुढे काय काळजी घ्यावी?",
    },
    "Telugu": {
        "summary_heading": "సులభమైన భాషలో సారాంశం",
        "questions_heading": "మీ డాక్టర్‌ను అడగవలసిన ప్రశ్నలు",
        "normal": "సాధారణం (సూచించిన పరిధిలో ఉంది)",
        "high": "ఎక్కువ (సూచించిన పరిధి కంటే ఎక్కువ)",
        "low": "తక్కువ (సూచించిన పరిధి కంటే తక్కువ)",
        "check": "డాక్టర్‌తో తనిఖీ చేయండి",
        "no_labs": "ఈ రిపోర్ట్ నుండి ల్యాబ్ విలువలను స్వయంచాలకంగా చదవడం సాధ్యం కాలేదు.",
        "q1": "పరిధి దాటి ఉన్న ఫలితాలలో ఇప్పుడు ఏవి ఎక్కువ ముఖ్యమైనవి?",
        "q2": "ఆహారం, నీరు, ఒత్తిడి లేదా ప్రస్తుత మందులు ఈ విలువలపై ప్రభావం చూపవచ్చా?",
        "q3": "కొంతకాలం తర్వాత వీటిలో ఏవైనా పరీక్షలు మళ్లీ చేయించాలా?",
        "q4": "నా పూర్తి ఆరోగ్య చరిత్ర ఆధారంగా తదుపరి సూచనలు ఏమిటి?",
    },
    "Tamil": {
        "summary_heading": "எளிய மொழியில் சுருக்கம்",
        "questions_heading": "உங்கள் மருத்துவரிடம் கேட்க வேண்டிய கேள்விகள்",
        "normal": "சாதாரணம் (குறிப்பிட்ட வரம்பிற்குள் உள்ளது)",
        "high": "அதிகம் (குறிப்பிட்ட வரம்பை விட அதிகம்)",
        "low": "குறைவு (குறிப்பிட்ட வரம்பை விடக் குறைவு)",
        "check": "மருத்துவரிடம் சரிபார்க்கவும்",
        "no_labs": "இந்த அறிக்கையிலிருந்து ஆய்வக மதிப்புகளை தானாகப் படிக்க முடியவில்லை.",
        "q1": "வரம்பிற்கு வெளியே உள்ள முடிவுகளில் இப்போது எது மிகவும் முக்கியமானது?",
        "q2": "உணவு, நீர்ச்சத்து, மன அழுத்தம் அல்லது மருந்துகள் இந்த எண்களை பாதித்திருக்கலாமா?",
        "q3": "சில காலத்திற்குப் பிறகு இந்தப் பரிசோதனைகளில் எதையாவது மீண்டும் செய்ய வேண்டுமா?",
        "q4": "என் முழு உடல்நல வரலாற்றின் அடிப்படையில் அடுத்த படிகள் என்ன?",
    },
    "Bengali": {
        "summary_heading": "সহজ ভাষায় সারসংক্ষেপ",
        "questions_heading": "আপনার ডাক্তারকে জিজ্ঞাসা করার প্রশ্ন",
        "normal": "স্বাভাবিক (নির্ধারিত সীমার মধ্যে)",
        "high": "বেশি (নির্ধারিত সীমার উপরে)",
        "low": "কম (নির্ধারিত সীমার নিচে)",
        "check": "ডাক্তারের সাথে পরামর্শ করুন",
        "no_labs": "এই রিপোর্ট থেকে কোনো ল্যাব মান স্বয়ংক্রিয়ভাবে পড়া যায়নি।",
        "q1": "সীমার বাইরে থাকা ফলাফলগুলোর মধ্যে এখন কোনটি সবচেয়ে গুরুত্বপূর্ণ?",
        "q2": "খাবার, পানিশূন্যতা, মানসিক চাপ বা চলমান ওষুধ কি এই মানগুলোতে প্রভাব ফেলতে পারে?",
        "q3": "কিছুদিন পর এই পরীক্ষাগুলোর কোনোটি আবার করার প্রয়োজন আছে কি?",
        "q4": "আমার সম্পূর্ণ স্বাস্থ্য ইতিহাস অনুযায়ী পরবর্তী করণীয় কী?",
    },
}


@dataclass
class LabResult:
    test_name: str
    measured_value: float
    unit: str
    ref_low: float | None
    ref_high: float | None
    status: str
    source_line: str
    printed_range: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _to_float(num_str: str) -> float:
    return float(num_str.replace(",", "").strip())


def extract_pdf_text(pdf_bytes: bytes) -> str:
    """Extract full text and table rows from PDF bytes using pdfplumber."""
    if not pdf_bytes:
        return ""

    chunks: list[str] = []
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for page in pdf.pages:
            page_text = (page.extract_text() or "").strip()
            if page_text:
                chunks.append(page_text)

            tables = page.extract_tables() or []
            for table in tables:
                for row in table:
                    if not row:
                        continue
                    cleaned = " ".join(cell.strip() for cell in row if cell and cell.strip())
                    if cleaned and cleaned not in page_text:
                        chunks.append(cleaned)

    return "\n".join(chunks).strip()


def _is_non_lab_line(line: str) -> bool:
    lower = line.lower().strip()
    if len(lower) < 5:
        return True
    return any(lower.startswith(prefix) for prefix in _NON_LAB_PREFIXES)


def _is_non_lab_name(name: str) -> bool:
    lower = name.lower().strip()
    if len(lower) < 2:
        return True
    return any(lower.startswith(prefix) for prefix in _NON_LAB_PREFIXES)


def _compute_status(
    value: float,
    ref_low: float | None,
    ref_high: float | None,
    op: str | None = None,
) -> str:
    if ref_low is not None and ref_high is not None:
        if value < ref_low:
            return "Low"
        if value > ref_high:
            return "High"
        return "Normal"
    if ref_high is not None and ref_low is None:
        if op == "<" and value >= ref_high:
            return "High"
        if value > ref_high:
            return "High"
        return "Normal"
    if ref_low is not None and ref_high is None:
        if op == ">" and value <= ref_low:
            return "Low"
        if value < ref_low:
            return "Low"
        return "Normal"
    return "Check with Doctor"


def _normalize_line_for_regex(line: str) -> str:
    # Convert pipe-delimited table text into space-separated tokens while preserving source_line
    return re.sub(r"\s+", " ", line.replace("|", " ")).strip()


def parse_lab_results(text: str) -> list[dict[str, Any]]:
    """Deterministically parse lab values, reference ranges, and status from extracted text."""
    if not text:
        return []

    results: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, float]] = set()

    for raw_line in text.splitlines():
        source_line = raw_line.strip()
        if not source_line or _is_non_lab_line(source_line):
            continue

        normalized = _normalize_line_for_regex(source_line)
        if _is_non_lab_line(normalized):
            continue

        match = _RANGE_LINE_RE.match(normalized)
        if match:
            name = match.group("name").strip(" :-")
            if _is_non_lab_name(name):
                continue
            val = _to_float(match.group("value"))
            unit = (match.group("unit") or "").strip()
            ref_low = _to_float(match.group("low"))
            ref_high = _to_float(match.group("high"))
            if ref_low > ref_high:
                continue
            status = _compute_status(val, ref_low, ref_high)
            printed_range = f"{match.group('low')} - {match.group('high')}"
            key = (name.lower(), val)
            if key not in seen_keys:
                seen_keys.add(key)
                results.append(
                    LabResult(
                        test_name=name,
                        measured_value=val,
                        unit=unit,
                        ref_low=ref_low,
                        ref_high=ref_high,
                        status=status,
                        source_line=source_line,
                        printed_range=printed_range,
                    ).to_dict()
                )
            continue

        one_sided = _ONE_SIDED_LINE_RE.match(normalized)
        if one_sided:
            name = one_sided.group("name").strip(" :-")
            if _is_non_lab_name(name):
                continue
            val = _to_float(one_sided.group("value"))
            unit = (one_sided.group("unit") or "").strip()
            op = one_sided.group("op")
            bound = _to_float(one_sided.group("bound"))
            ref_low = bound if op in (">", ">=") else None
            ref_high = bound if op in ("<", "<=") else None
            status = _compute_status(val, ref_low, ref_high, op=op)
            printed_range = f"{op} {one_sided.group('bound')}"
            key = (name.lower(), val)
            if key not in seen_keys:
                seen_keys.add(key)
                results.append(
                    LabResult(
                        test_name=name,
                        measured_value=val,
                        unit=unit,
                        ref_low=ref_low,
                        ref_high=ref_high,
                        status=status,
                        source_line=source_line,
                        printed_range=printed_range,
                    ).to_dict()
                )

    return results


def _lookup_offline_test_info(test_name: str) -> dict[str, str]:
    lower = test_name.lower()
    for key, info in _FALLBACK_TEST_INFO.items():
        if key in lower:
            return info
    return {
        "display": test_name,
        "plain": "Measures a specific marker from your lab report that your doctor uses alongside your symptoms and health history.",
    }


def _offline_simplify(parsed_labs: list[dict[str, Any]], target_language: str) -> str:
    labels = _LANGUAGE_LABELS.get(target_language, _LANGUAGE_LABELS["English"])
    lines: list[str] = [f"### {labels['summary_heading']}", ""]

    if not parsed_labs:
        lines.append(labels["no_labs"])
    else:
        status_map = {
            "Normal": labels["normal"],
            "High": labels["high"],
            "Low": labels["low"],
            "Check with Doctor": labels["check"],
        }
        for lab in parsed_labs:
            info = _lookup_offline_test_info(lab["test_name"])
            val_str = f"{lab['measured_value']:g}"
            unit_str = f" {lab['unit']}" if lab.get("unit") else ""
            range_str = f" (Printed range: {lab['printed_range']})" if lab.get("printed_range") else ""
            status_text = status_map.get(lab["status"], labels["check"])
            lines.append(
                f"- **{lab['test_name']}** — **{val_str}{unit_str}**{range_str} — *{status_text}*\n"
                f"  {info['plain']}"
            )

    lines.extend(
        [
            "",
            f"### {labels['questions_heading']}",
            f"1. {labels['q1']}",
            f"2. {labels['q2']}",
            f"3. {labels['q3']}",
            f"4. {labels['q4']}",
        ]
    )
    return "\n".join(lines)


def _call_gemini(
    parsed_labs: list[dict[str, Any]],
    target_language: str,
    api_key: str,
) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=GEMINI_TIMEOUT_SECONDS * 1000),
    )

    lab_lines = []
    for lab in parsed_labs:
        unit = f" {lab['unit']}" if lab.get("unit") else ""
        printed_range = lab.get("printed_range") or "Not specified"
        lab_lines.append(
            f"- {lab['test_name']}: {lab['measured_value']:g}{unit} | "
            f"Printed Range: {printed_range} | Deterministic Status: {lab['status']}"
        )

    user_prompt = (
        f"Target Language: {target_language}\n\n"
        "Verified Extracted Lab Results (use ONLY these numbers and statuses):\n"
        + ("\n".join(lab_lines) if lab_lines else "No structured lab values were extracted.")
        + f"\n\nWrite the plain-language explanation and 3-4 Questions to Ask Your Doctor entirely in {target_language}."
    )

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.2,
        ),
    )
    return (response.text or "").strip()


def simplify_report(
    text: str,
    parsed_labs: list[dict[str, Any]],
    target_language: str = "English",
) -> tuple[str, str]:
    """Return (summary_markdown, mode_used) where mode_used is 'gemini' or 'offline_fallback'."""
    if target_language not in SUPPORTED_LANGUAGES:
        target_language = "English"

    load_dotenv(override=True)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()

    if api_key and not api_key.lower().startswith("your_"):
        try:
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(_call_gemini, parsed_labs, target_language, api_key)
                result = future.result(timeout=GEMINI_TIMEOUT_SECONDS)
            if result:
                return result, "gemini"
        except (FuturesTimeoutError, Exception):
            pass

    return _offline_simplify(parsed_labs, target_language), "offline_fallback"


def _strip_markdown_for_tts(text: str) -> str:
    cleaned = re.sub(r"[#*_`>]+", " ", text)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def synthesize_audio(summary_text: str, language: str = "English") -> bytes | None:
    """Generate MP3 audio bytes using gTTS; returns None gracefully if offline or on error."""
    if not summary_text or not summary_text.strip():
        return None

    lang_code = SUPPORTED_LANGUAGES.get(language, "en")
    spoken_text = _strip_markdown_for_tts(summary_text)
    if not spoken_text:
        return None

    try:
        buf = io.BytesIO()
        tts = gTTS(text=spoken_text, lang=lang_code, slow=False)
        tts.write_to_fp(buf)
        buf.seek(0)
        return buf.read()
    except Exception:
        return None
