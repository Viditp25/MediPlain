"""MediPlain — Accessible, Hallucination-Safe Medical Lab Report Simplifier."""

from __future__ import annotations

import html
from pathlib import Path

import pandas as pd
import streamlit as st

from report_simplifier import (
    LANGUAGE_OPTIONS,
    extract_pdf_text,
    get_localized_test_name,
    normalize_language,
    parse_lab_results,
    simplify_report,
    synthesize_audio,
)

SAMPLES_DIR = Path(__file__).parent / "samples"
SAMPLE_FILES = {
    "sample_cbc": SAMPLES_DIR / "sample_cbc_lipid_report.pdf",
    "sample_diabetes": SAMPLES_DIR / "sample_diabetes_thyroid_report.pdf",
}

UI_TRANSLATIONS: dict[str, dict[str, str]] = {
    "English": {
        "disclaimer": "Educational plain-language summary only — not medical advice. Always review your report with a licensed doctor.",
        "subtitle": "Accessible, hallucination-safe lab report simplifier. All numbers and statuses are extracted deterministically in Python first.",
        "sidebar_header": "Settings & Input",
        "language_label": "Choose Language",
        "upload_label": "Upload Lab Report (PDF)",
        "upload_help": "Upload a digital lab report PDF. Values are parsed deterministically.",
        "sample_header": "Try a Sample Report (1-Click)",
        "sample_cbc": "CBC & Lipid Panel",
        "sample_diabetes": "Diabetes & Thyroid",
        "safety_note": "**Precision & Safety**\n\n- Lab numbers & ranges are parsed in Python (never guessed by AI).\n- Out-of-range status is computed mathematically.\n- Audio playback helps visually impaired and elderly users.",
        "empty_prompt": "Upload your lab report PDF in the sidebar or click one of the **Try a Sample Report** buttons to begin.",
        "report_heading": "Report",
        "metric_total": "Total Tests",
        "metric_normal": "Normal",
        "metric_attention": "Flagged / Out of Range",
        "table_heading": "1. Verified Lab Values Table",
        "col_test": "Test Name",
        "col_value": "Your Value",
        "col_range": "Printed Range",
        "col_status": "Status",
        "col_source": "PDF Source Line",
        "not_specified": "Not specified",
        "status_normal": "Normal",
        "status_high": "High",
        "status_low": "Low",
        "status_check": "Check with Doctor",
        "no_labs_warning": "No structured lab rows with reference ranges were detected in this PDF. Please verify the extracted text below or consult your doctor directly.",
        "summary_heading": "2. Plain-Language Explanation & Questions",
        "mode_gemini": "Generated with Gemini (`gemini-3.8-flash`) grounded strictly on the verified table above.",
        "mode_offline": "Generated using MediPlain's deterministic offline medical glossary (no API key required).",
        "audio_heading": "3. Listen Hands-Free",
        "audio_unavailable": "Audio playback is currently unavailable (offline or speech service unreachable).",
        "raw_text_expander": "View Raw Extracted PDF Text",
    },
    "Hindi": {
        "disclaimer": "केवल शैक्षिक सरल-भाषा सारांश — चिकित्सकीय सलाह नहीं। हमेशा अपनी रिपोर्ट किसी लाइसेंस प्राप्त डॉक्टर को दिखाएं।",
        "subtitle": "सुलभ और सटीक लैब रिपोर्ट सरलता ऐप। सभी संख्याएं और स्थितियां पहले Python द्वारा सटीक रूप से निकाली जाती हैं।",
        "sidebar_header": "सेटिंग्स और इनपुट",
        "language_label": "भाषा चुनें",
        "upload_label": "लैब रिपोर्ट अपलोड करें (PDF)",
        "upload_help": "डिजिटल लैब रिपोर्ट PDF अपलोड करें। मान सटीक रूप से पढ़े जाते हैं।",
        "sample_header": "नमूना रिपोर्ट आज़माएं (1-क्लिक)",
        "sample_cbc": "CBC & Lipid Panel",
        "sample_diabetes": "Diabetes & Thyroid",
        "safety_note": "**सटीकता और सुरक्षा**\n\n- लैब संख्याएं और सीमाएं Python में पढ़ी जाती हैं (AI द्वारा अनुमान नहीं)।\n- सामान्य/असामान्य स्थिति गणितीय रूप से तय होती है।\n- ऑडियो प्लेबैक बुजुर्गों और दृष्टिबाधित उपयोगकर्ताओं की मदद करता है।",
        "empty_prompt": "शुरू करने के लिए साइडबार में अपनी लैब रिपोर्ट PDF अपलोड करें या **नमूना रिपोर्ट आज़माएं** बटन पर क्लिक करें।",
        "report_heading": "रिपोर्ट",
        "metric_total": "कुल जांच",
        "metric_normal": "सामान्य",
        "metric_attention": "सीमा से बाहर / जांचें",
        "table_heading": "1. सत्यापित लैब मान तालिका",
        "col_test": "जांच का नाम",
        "col_value": "आपका मान",
        "col_range": "प्रिंटेड सीमा",
        "col_status": "स्थिति",
        "col_source": "PDF स्रोत पंक्ति",
        "not_specified": "उल्लिखित नहीं",
        "status_normal": "सामान्य",
        "status_high": "अधिक",
        "status_low": "कम",
        "status_check": "डॉक्टर से पूछें",
        "no_labs_warning": "इस PDF में संदर्भ सीमाओं के साथ कोई संरचित लैब पंक्ति नहीं मिली। कृपया नीचे निकाला गया पाठ देखें या डॉक्टर से सलाह लें।",
        "summary_heading": "2. सरल भाषा में व्याख्या और सवाल",
        "mode_gemini": "ऊपर दी गई सत्यापित तालिका के आधार पर Gemini (`gemini-3.8-flash`) द्वारा तैयार।",
        "mode_offline": "MediPlain के सटीक ऑफ़लाइन मेडिकल शब्दकोश द्वारा तैयार (API कुंजी की आवश्यकता नहीं)।",
        "audio_heading": "3. सुनें (हैंड्स-फ्री ऑडियो)",
        "audio_unavailable": "ऑडियो प्लेबैक अभी उपलब्ध नहीं है (ऑफ़लाइन या स्पीच सेवा अनुपलब्ध)।",
        "raw_text_expander": "PDF से निकाला गया मूल पाठ देखें",
    },
    "Marathi": {
        "disclaimer": "केवळ शैक्षणिक सोप्या भाषेतील सारांश — वैद्यकीय सल्ला नाही. नेहमी आपल्या अहवालाची डॉक्टरांकडून तपासणी करून घ्या.",
        "subtitle": "सुलभ आणि अचूक लॅब अहवाल सोपा करणारे अ‍ॅप. सर्व आकडे आणि स्थिती आधी Python द्वारे अचूकपणे काढल्या जातात.",
        "sidebar_header": "सेटिंग्ज आणि इनपुट",
        "language_label": "भाषा निवडा",
        "upload_label": "लॅब अहवाल अपलोड करा (PDF)",
        "upload_help": "डिजिटल लॅब अहवाल PDF अपलोड करा. मूल्ये अचूकपणे वाचली जातात.",
        "sample_header": "नमुना अहवाल पहा (1-क्लिक)",
        "sample_cbc": "CBC & Lipid Panel",
        "sample_diabetes": "Diabetes & Thyroid",
        "safety_note": "**अचूकता आणि सुरक्षितता**\n\n- लॅब आकडे आणि मर्यादा Python मध्ये वाचल्या जातात (AI अंदाज नाही).\n- मर्यादेबाहेरील स्थिती गणिताने ठरवली जाते.\n- ऑडिओ प्लेबॅक ज्येष्ठ व दृष्टिहीन वापरकर्त्यांना मदत करतो.",
        "empty_prompt": "सुरू करण्यासाठी साइडबारमध्ये PDF अपलोड करा किंवा **नमुना अहवाल पहा** बटणावर क्लिक करा.",
        "report_heading": "अहवाल",
        "metric_total": "एकूण चाचण्या",
        "metric_normal": "सामान्य",
        "metric_attention": "मर्यादेबाहेर / तपासा",
        "table_heading": "1. प्रमाणित लॅब मूल्य तक्ता",
        "col_test": "चाचणीचे नाव",
        "col_value": "तुमचे मूल्य",
        "col_range": "छापील मर्यादा",
        "col_status": "स्थिती",
        "col_source": "PDF मूळ ओळ",
        "not_specified": "नमूद नाही",
        "status_normal": "सामान्य",
        "status_high": "जास्त",
        "status_low": "कमी",
        "status_check": "डॉक्टरांचा सल्ला घ्या",
        "no_labs_warning": "या PDF मध्ये संदर्भ मर्यादांसह कोणतीही चाचणी ओळ आढळली नाही. कृपया खालील मजकूर तपासा किंवा डॉक्टरांचा सल्ला घ्या.",
        "summary_heading": "2. सोप्या भाषेत स्पष्टीकरण आणि प्रश्न",
        "mode_gemini": "वरील प्रमाणित तक्त्यावर आधारित Gemini (`gemini-3.8-flash`) द्वारे तयार.",
        "mode_offline": "MediPlain च्या ऑफ़लाइन वैद्यकीय शब्दकोशाद्वारे तयार (API की आवश्यक नाही).",
        "audio_heading": "3. ऐका (हँड्स-फ्री ऑडिओ)",
        "audio_unavailable": "ऑडिओ प्लेबॅक सध्या उपलब्ध नाही (ऑफलाइन किंवा सेवा अनुपलब्ध).",
        "raw_text_expander": "PDF मधून काढलेला मूळ मजकूर पहा",
    },
    "Telugu": {
        "disclaimer": "కేవలం అవగాహన కోసం సులభమైన సారాంశం మాత్రమే — వైద్య సలహా కాదు. ఎల్లప్పుడూ మీ రిపోర్ట్‌ను డాక్టర్‌తో సమీక్షించండి.",
        "subtitle": "సులభమైన మరియు ఖచ్చితమైన ల్యాబ్ రిపోర్ట్ వివరణ యాప్. అన్ని సంఖ్యలు మరియు స్థితులు ముందుగా Python ద్వారా ఖచ్చితంగా సేకరించబడతాయి.",
        "sidebar_header": "సెట్టింగ్‌లు & ఇన్‌పుట్",
        "language_label": "భాషను ఎంచుకోండి",
        "upload_label": "ల్యాబ్ రిపోర్ట్ అప్‌లోడ్ చేయండి (PDF)",
        "upload_help": "డిజిటల్ ల్యాబ్ రిపోర్ట్ PDF అప్‌లోడ్ చేయండి.",
        "sample_header": "నమూనా రిపోర్ట్ ప్రయత్నించండి (1-క్లిక్)",
        "sample_cbc": "CBC & Lipid Panel",
        "sample_diabetes": "Diabetes & Thyroid",
        "safety_note": "**ఖచ్చితత్వం & భద్రత**\n\n- ల్యాబ్ సంఖ్యలు Python లో సేకరించబడతాయి (AI ఊహించదు).\n- పరిధి స్థితి గణితపరంగా లెక్కించబడుతుంది.\n- ఆడియో ప్లేబ్యాక్ వృద్ధులు మరియు దృష్టి లోపం ఉన్నవారికి సహాయపడుతుంది.",
        "empty_prompt": "ప్రారంభించడానికి సైడ్‌బార్‌లో మీ PDF అప్‌లోడ్ చేయండి లేదా **నమూనా రిపోర్ట్** బటన్‌ను క్లిక్ చేయండి.",
        "report_heading": "రిపోర్ట్",
        "metric_total": "మొత్తం పరీక్షలు",
        "metric_normal": "సాధారణం",
        "metric_attention": "పరిధి వెలుపల / తనిఖీ",
        "table_heading": "1. ధృవీకరించబడిన ల్యాబ్ విలువల పట్టిక",
        "col_test": "పరీక్ష పేరు",
        "col_value": "మీ విలువ",
        "col_range": "సూచించిన పరిధి",
        "col_status": "స్థితి",
        "col_source": "PDF మూల వరుస",
        "not_specified": "పేర్కొనలేదు",
        "status_normal": "సాధారణం",
        "status_high": "ఎక్కువ",
        "status_low": "తక్కువ",
        "status_check": "డాక్టర్‌తో తనిఖీ చేయండి",
        "no_labs_warning": "ఈ PDF లో రిఫరెన్స్ పరిధులతో కూడిన ల్యాబ్ వరుసలు కనుగొనబడలేదు. దయచేసి దిగువ ఉన్న టెక్స్ట్‌ను చూడండి.",
        "summary_heading": "2. సులభమైన వివరణ & ప్రశ్నలు",
        "mode_gemini": "పై ధృవీకరించబడిన పట్టిక ఆధారంగా Gemini (`gemini-3.8-flash`) ద్వారా రూపొందించబడింది.",
        "mode_offline": "MediPlain ఆఫ్‌లైన్ మెడికల్ పదకోశం ద్వారా రూపొందించబడింది (API కీ అవసరం లేదు).",
        "audio_heading": "3. వినండి (హ్యాండ్స్-ఫ్రీ ఆడియో)",
        "audio_unavailable": "ఆడియో ప్లేబ్యాక్ ప్రస్తుతం అందుబాటులో లేదు.",
        "raw_text_expander": "PDF నుండి తీసిన అసలు టెక్స్ట్ చూడండి",
    },
    "Tamil": {
        "disclaimer": "கல்வி நோக்கத்திற்கான எளிய மொழிச் சுருக்கம் மட்டுமே — மருத்துவ ஆலோசனை அல்ல. எப்போதும் உங்கள் அறிக்கையை மருத்துவரிடம் காண்பிக்கவும்.",
        "subtitle": "எளிமையான மற்றும் துல்லியமான ஆய்வக அறிக்கை விளக்க செயலி. அனைத்து எண்களும் நிலைகளும் முதலில் Python மூலம் துல்லியமாகப் பிரித்தெடுக்கப்படுகின்றன.",
        "sidebar_header": "அமைப்புகள் & உள்ளீடு",
        "language_label": "மொழியைத் தேர்ந்தெடுக்கவும்",
        "upload_label": "ஆய்வக அறிக்கையைப் பதிவேற்றவும் (PDF)",
        "upload_help": "டிஜிட்டல் ஆய்வக அறிக்கை PDF-ஐப் பதிவேற்றவும்.",
        "sample_header": "மாதிரி அறிக்கையை முயற்சிக்கவும் (1-கிளிக்)",
        "sample_cbc": "CBC & Lipid Panel",
        "sample_diabetes": "Diabetes & Thyroid",
        "safety_note": "**துல்லியம் & பாதுகாப்பு**\n\n- ஆய்வக எண்கள் Python-இல் படிக்கப்படுகின்றன (AI யூகிக்காது).\n- வரம்பு நிலை கணித ரீதியாகக் கணக்கிடப்படுகிறது.\n- ஒலி வடிவம் முதியவர்கள் மற்றும் பார்வைக் குறைபாடு உள்ளவர்களுக்கு உதவுகிறது.",
        "empty_prompt": "தொடங்க, பக்கவாட்டுப் பட்டியில் PDF-ஐப் பதிவேற்றவும் அல்லது **மாதிரி அறிக்கை** பொத்தானை அழுத்தவும்.",
        "report_heading": "அறிக்கை",
        "metric_total": "மொத்த பரிசோதனைகள்",
        "metric_normal": "சாதாரணம்",
        "metric_attention": "வரம்பிற்கு வெளியே / சரிபார்க்க",
        "table_heading": "1. சரிபார்க்கப்பட்ட ஆய்வக மதிப்புகள் அட்டவணை",
        "col_test": "பரிசோதனை பெயர்",
        "col_value": "உங்கள் மதிப்பு",
        "col_range": "குறிப்பிட்ட வரம்பு",
        "col_status": "நிலை",
        "col_source": "PDF மூல வரி",
        "not_specified": "குறிப்பிடப்படவில்லை",
        "status_normal": "சாதாரணம்",
        "status_high": "அதிகம்",
        "status_low": "குறைவு",
        "status_check": "மருத்துவரிடம் சரிபார்க்கவும்",
        "no_labs_warning": "இந்த PDF-இல் குறிப்பு வரம்புகளுடன் கூடிய ஆய்வக வரிசைகள் கண்டறியப்படவில்லை.",
        "summary_heading": "2. எளிய விளக்கம் & கேள்விகள்",
        "mode_gemini": "மேலே உள்ள சரிபார்க்கப்பட்ட அட்டவணையின் அடிப்படையில் Gemini (`gemini-3.8-flash`) மூலம் உருவாக்கப்பட்டது.",
        "mode_offline": "MediPlain ஆஃப்லைன் மருத்துவ அகராதி மூலம் உருவாக்கப்பட்டது (API விசை தேவையில்லை).",
        "audio_heading": "3. கேளுங்கள் (ஒலி வடிவம்)",
        "audio_unavailable": "ஒலி இயக்கம் தற்போது கிடைக்கவில்லை.",
        "raw_text_expander": "PDF-இல் இருந்து பிரித்தெடுக்கப்பட்ட மூல உரையைக் காண்க",
    },
    "Kannada": {
        "disclaimer": "ಕೇವಲ ಶೈಕ್ಷಣಿಕ ಸರಳ-ಭಾಷಾ ಸಾರಾಂಶ — ವೈದ್ಯಕೀಯ ಸಲಹೆಯಲ್ಲ. ಯಾವಾಗಲೂ ನಿಮ್ಮ ವರದಿಯನ್ನು ಪರವಾನಗಿ ಪಡೆದ ವೈದ್ಯರೊಂದಿಗೆ ಪರಿಶೀಲಿಸಿ.",
        "subtitle": "ಸುಲಭ ಮತ್ತು ನಿಖರವಾದ ಲ್ಯಾಬ್ ವರದಿ ಸರಳೀಕರಣ ಅಪ್ಲಿಕೇಶನ್. ಎಲ್ಲಾ ಸಂಖ್ಯೆಗಳು ಮತ್ತು ಸ್ಥಿತಿಗಳನ್ನು ಮೊದಲು Python ನಲ್ಲಿ ನಿಖರವಾಗಿ ಪಡೆಯಲಾಗುತ್ತದೆ.",
        "sidebar_header": "ಸೆಟ್ಟಿಂಗ್‌ಗಳು ಮತ್ತು ಇನ್‌ಪುಟ್",
        "language_label": "ಭಾಷೆಯನ್ನು ಆಯ್ಕೆಮಾಡಿ",
        "upload_label": "ಲ್ಯಾಬ್ ವರದಿ ಅಪ್‌ಲೋಡ್ ಮಾಡಿ (PDF)",
        "upload_help": "ಡಿಜಿಟಲ್ ಲ್ಯಾಬ್ ವರದಿ PDF ಅಪ್‌ಲೋಡ್ ಮಾಡಿ.",
        "sample_header": "ಮಾದರಿ ವರದಿಯನ್ನು ಪ್ರಯತ್ನಿಸಿ (1-ಕ್ಲಿಕ್)",
        "sample_cbc": "CBC & Lipid Panel",
        "sample_diabetes": "Diabetes & Thyroid",
        "safety_note": "**ನಿಖರತೆ ಮತ್ತು ಸುರಕ್ಷತೆ**\n\n- ಲ್ಯಾಬ್ ಸಂಖ್ಯೆಗಳನ್ನು Python ನಲ್ಲಿ ಓದಲಾಗುತ್ತದೆ (AI ಊಹಿಸುವುದಿಲ್ಲ).\n- ವ್ಯಾಪ್ತಿಯ ಸ್ಥಿತಿಯನ್ನು ಗಣಿತೀಯವಾಗಿ ಲೆಕ್ಕಹಾಕಲಾಗುತ್ತದೆ.\n- ಆಡಿಯೋ ಪ್ಲೇಬ್ಯಾಕ್ ಹಿರಿಯರು ಮತ್ತು ದೃಷ್ಟಿಹೀನ ಬಳಕೆದಾರರಿಗೆ ಸಹಾಯ ಮಾಡುತ್ತದೆ.",
        "empty_prompt": "ಪ್ರಾರಂಭಿಸಲು ಸೈಡ್‌ಬಾರ್‌ನಲ್ಲಿ ನಿಮ್ಮ PDF ಅಪ್‌ಲೋಡ್ ಮಾಡಿ ಅಥವಾ **ಮಾದರಿ ವರದಿ** ಬಟನ್ ಕ್ಲಿಕ್ ಮಾಡಿ.",
        "report_heading": "ವರದಿ",
        "metric_total": "ಒಟ್ಟು ಪರೀಕ್ಷೆಗಳು",
        "metric_normal": "ಸಾಮಾನ್ಯ",
        "metric_attention": "ವ್ಯಾಪ್ತಿಯ ಹೊರಗಿದೆ / ಪರಿಶೀಲಿಸಿ",
        "table_heading": "1. ಪರಿಶೀಲಿಸಿದ ಲ್ಯಾಬ್ ಮೌಲ್ಯಗಳ ಕೋಷ್ಟಕ",
        "col_test": "ಪರೀಕ್ಷೆಯ ಹೆಸರು",
        "col_value": "ನಿಮ್ಮ ಮೌಲ್ಯ",
        "col_range": "ಮುದ್ರಿತ ವ್ಯಾಪ್ತಿ",
        "col_status": "ಸ್ಥಿತಿ",
        "col_source": "PDF ಮೂಲ ಸಾಲು",
        "not_specified": "ನಮೂದಿಸಲಾಗಿಲ್ಲ",
        "status_normal": "ಸಾಮಾನ್ಯ",
        "status_high": "ಹೆಚ್ಚು",
        "status_low": "ಕಡಿಮೆ",
        "status_check": "ವೈದ್ಯರೊಂದಿಗೆ ಪರಿಶೀಲಿಸಿ",
        "no_labs_warning": "ಈ PDF ನಲ್ಲಿ ಉಲ್ಲೇಖ ವ್ಯಾಪ್ತಿಗಳೊಂದಿಗೆ ಯಾವುದೇ ಲ್ಯಾಬ್ ಸಾಲುಗಳು ಕಂಡುಬಂದಿಲ್ಲ.",
        "summary_heading": "2. ಸರಳ ಭಾಷಾ ವಿವರಣೆ ಮತ್ತು ಪ್ರಶ್ನೆಗಳು",
        "mode_gemini": "ಮೇಲಿನ ಪರಿಶೀಲಿಸಿದ ಕೋಷ್ಟಕದ ಆಧಾರದ ಮೇಲೆ Gemini (`gemini-3.8-flash`) ಮೂಲಕ ರಚಿಸಲಾಗಿದೆ.",
        "mode_offline": "MediPlain ಆಫ್‌ಲೈನ್ ವೈದ್ಯಕೀಯ ಪದಕೋಶದ ಮೂಲಕ ರಚಿಸಲಾಗಿದೆ (API ಕೀ ಅಗತ್ಯವಿಲ್ಲ).",
        "audio_heading": "3. ಆಲಿಸಿ (ಹ್ಯಾಂಡ್ಸ್-ಫ್ರೀ ಆಡಿಯೋ)",
        "audio_unavailable": "ಆಡಿಯೋ ಪ್ಲೇಬ್ಯಾಕ್ ಪ್ರಸ್ತುತ ಲಭ್ಯವಿಲ್ಲ.",
        "raw_text_expander": "PDF ನಿಂದ ತೆಗೆದ ಮೂಲ ಪಠ್ಯವನ್ನು ವೀಕ್ಷಿಸಿ",
    },
    "Bengali": {
        "disclaimer": "শুধুমাত্র শিক্ষামূলক সহজ ভাষার সারসংক্ষেপ — চিকিৎসা পরামর্শ নয়। সর্বদা আপনার রিপোর্ট একজন নিবন্ধিত ডাক্তারের সাথে পর্যালোচনা করুন।",
        "subtitle": "সহজলভ্য ও নির্ভুল ল্যাব রিপোর্ট সহজীকরণ অ্যাপ। সমস্ত সংখ্যা এবং অবস্থা প্রথমে Python-এ সঠিকভাবে নির্ণয় করা হয়।",
        "sidebar_header": "সেটিংস ও ইনপুট",
        "language_label": "ভাষা নির্বাচন করুন",
        "upload_label": "ল্যাব রিপোর্ট আপলোড করুন (PDF)",
        "upload_help": "ডিজিটাল ল্যাব রিপোর্ট PDF আপলোড করুন।",
        "sample_header": "নমুনা রিপোর্ট দেখুন (১-ক্লিক)",
        "sample_cbc": "CBC & Lipid Panel",
        "sample_diabetes": "Diabetes & Thyroid",
        "safety_note": "**নির্ভুলতা ও নিরাপত্তা**\n\n- ল্যাব সংখ্যা ও সীমা Python-এ পড়া হয় (AI অনুমান করে না)।\n- সীমার বাইরের অবস্থা গাণিতিকভাবে নির্ণয় করা হয়।\n- অডিও প্লেব্যাক বয়স্ক ও দৃষ্টিপ্রতিবন্ধী ব্যবহারকারীদের সাহায্য করে।",
        "empty_prompt": "শুরু করতে সাইডবারে আপনার PDF আপলোড করুন অথবা **নমুনা রিপোর্ট** বোতামে ক্লিক করুন।",
        "report_heading": "রিপোর্ট",
        "metric_total": "মোট পরীক্ষা",
        "metric_normal": "স্বাভাবিক",
        "metric_attention": "সীমার বাইরে / যাচাই",
        "table_heading": "1. যাচাইকৃত ল্যাব মানের সারণি",
        "col_test": "পরীক্ষার নাম",
        "col_value": "আপনার মান",
        "col_range": "নির্ধারিত সীমা",
        "col_status": "অবস্থা",
        "col_source": "PDF মূল লাইন",
        "not_specified": "উল্লেখ নেই",
        "status_normal": "স্বাভাবিক",
        "status_high": "বেশি",
        "status_low": "কম",
        "status_check": "ডাক্তারের সাথে দেখুন",
        "no_labs_warning": "এই PDF-এ রেফারেন্স সীমাসহ কোনো ল্যাব সারি পাওয়া যায়নি।",
        "summary_heading": "2. সহজ ভাষায় ব্যাখ্যা ও প্রশ্ন",
        "mode_gemini": "উপরের যাচাইকৃত সারণির ভিত্তিতে Gemini (`gemini-3.8-flash`) দ্বারা তৈরি।",
        "mode_offline": "MediPlain-এর অফলাইন মেডিকেল শব্দকোষ ব্যবহার করে তৈরি (API কী প্রয়োজন নেই)।",
        "audio_heading": "3. শুনুন (হ্যান্ডস-ফ্রি অডিও)",
        "audio_unavailable": "অডিও প্লেব্যাক বর্তমানে অনুপলব্ধ।",
        "raw_text_expander": "PDF থেকে প্রাপ্ত মূল লেখা দেখুন",
    },
    "Gujarati": {
        "disclaimer": "ફક્ત શૈક્ષણિક સરળ-ભાષા સારાંશ — તબીબી સલાહ નથી. હંમેશા તમારા રિપોર્ટની લાયકાત ધરાવતા ડૉક્ટર પાસે સમીક્ષા કરાવો.",
        "subtitle": "સુલભ અને ચોક્કસ લેબ રિપોર્ટ સરળીકરણ એપ. બધા આંકડા અને સ્થિતિ પહેલા Python દ્વારા ચોકસાઈથી કાઢવામાં આવે છે.",
        "sidebar_header": "સેટિંગ્સ અને ઇનપુટ",
        "language_label": "ભાષા પસંદ કરો",
        "upload_label": "લેબ રિપોર્ટ અપલોડ કરો (PDF)",
        "upload_help": "ડિજિટલ લેબ રિપોર્ટ PDF અપલોડ કરો.",
        "sample_header": "નમૂના રિપોર્ટ અજમાવો (1-ક્લિક)",
        "sample_cbc": "CBC & Lipid Panel",
        "sample_diabetes": "Diabetes & Thyroid",
        "safety_note": "**ચોકસાઈ અને સુરક્ષા**\n\n- લેબ આંકડા અને મર્યાદા Python માં વંચાય છે (AI અનુમાન નથી).\n- મર્યાદા બહારની સ્થિતિ ગણિતથી નક્કી થાય છે.\n- ઓડિયો પ્લેબેક વડીલો અને દૃષ્ટિહીન વપરાશકર્તાઓને મદદ કરે છે.",
        "empty_prompt": "શરૂ કરવા માટે સાઇડબારમાં તમારો PDF અપલોડ કરો અથવા **નમૂના રિપોર્ટ** બટન પર ક્લિક કરો.",
        "report_heading": "રિપોર્ટ",
        "metric_total": "કુલ તપાસ",
        "metric_normal": "સામાન્ય",
        "metric_attention": "મર્યાદા બહાર / તપાસો",
        "table_heading": "1. ચકાસાયેલ લેબ મૂલ્યોનું કોષ્ટક",
        "col_test": "તપાસનું નામ",
        "col_value": "તમારું મૂલ્ય",
        "col_range": "છાપેલી મર્યાદા",
        "col_status": "સ્થિતિ",
        "col_source": "PDF મૂળ લાઇન",
        "not_specified": "ઉલ્લેખ નથી",
        "status_normal": "સામાન્ય",
        "status_high": "વધારે",
        "status_low": "ઓછું",
        "status_check": "ડૉક્ટરને પૂછો",
        "no_labs_warning": "આ PDF માં સંદર્ભ મર્યાદા સાથે કોઈ લેબ પંક્તિ મળી નથી.",
        "summary_heading": "2. સરળ ભાષામાં સમજૂતી અને પ્રશ્નો",
        "mode_gemini": "ઉપરના ચકાસાયેલ કોષ્ટક પર આધારિત Gemini (`gemini-3.8-flash`) દ્વારા તૈયાર.",
        "mode_offline": "MediPlain ના ઓફલાઇન મેડિકલ શબ્દકોશ દ્વારા તૈયાર (API કી જરૂરી નથી).",
        "audio_heading": "3. સાંભળો (હેન્ડ્સ-ફ્રી ઓડિયો)",
        "audio_unavailable": "ઓડિયો પ્લેબેક હાલમાં ઉપલબ્ધ નથી.",
        "raw_text_expander": "PDF માંથી કાઢેલ મૂળ લખાણ જુઓ",
    },
}

_CUSTOM_CSS = """
<style>
.mp-hero {
    background: linear-gradient(135deg, #f0fdfa 0%, #eff6ff 100%);
    border-left: 6px solid #0d9488;
    border-radius: 12px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1rem;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
}
.mp-hero h1 {
    margin: 0 0 0.25rem 0;
    font-size: 2rem;
    color: #0f172a;
}
.mp-hero p {
    margin: 0;
    font-size: 1rem;
    color: #334155;
}
.mp-metric-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-top: 4px solid #0d9488;
    border-radius: 10px;
    padding: 0.9rem 1.1rem;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
}
.mp-metric-normal { border-top-color: #16a34a; }
.mp-metric-flagged { border-top-color: #dc2626; }
.mp-metric-label {
    font-size: 0.85rem;
    color: #475569;
    margin-bottom: 0.2rem;
}
.mp-metric-value {
    font-size: 1.75rem;
    font-weight: 700;
    color: #0f172a;
}
.mp-pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin: 0.5rem 0 1rem 0;
}
.mp-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.3rem 0.75rem;
    border-radius: 999px;
    font-size: 0.85rem;
    font-weight: 600;
}
.mp-pill-normal { background: #dcfce7; color: #166534; border: 1px solid #bbf7d0; }
.mp-pill-high { background: #fee2e2; color: #991b1b; border: 1px solid #fecaca; }
.mp-pill-low { background: #fef3c7; color: #92400e; border: 1px solid #fde68a; }
.mp-pill-check { background: #fef9c3; color: #854d0e; border: 1px solid #fef08a; }
.mp-summary-card {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 1.25rem 1.5rem;
    margin-top: 0.75rem;
}
</style>
"""

st.set_page_config(
    page_title="MediPlain — Lab Report Simplifier",
    page_icon="🩺",
    layout="wide",
)
st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)

if "active_pdf_bytes" not in st.session_state:
    st.session_state.active_pdf_bytes = None
if "active_pdf_name" not in st.session_state:
    st.session_state.active_pdf_name = None
if "selected_language" not in st.session_state:
    st.session_state.selected_language = "English"

with st.sidebar:
    current_canonical = normalize_language(st.session_state.selected_language)
    selected_display = st.selectbox(
        UI_TRANSLATIONS[current_canonical]["language_label"],
        options=list(LANGUAGE_OPTIONS.keys()),
        key="selected_language",
    )
    target_language = normalize_language(selected_display)
    ui = UI_TRANSLATIONS.get(target_language, UI_TRANSLATIONS["English"])

    st.header(ui["sidebar_header"])

    uploaded_file = st.file_uploader(
        ui["upload_label"],
        type=["pdf"],
        help=ui["upload_help"],
    )
    if uploaded_file is not None:
        st.session_state.active_pdf_bytes = uploaded_file.getvalue()
        st.session_state.active_pdf_name = uploaded_file.name

    st.divider()
    st.subheader(ui["sample_header"])
    for key_name, sample_path in SAMPLE_FILES.items():
        if st.button(f"📄 {ui[key_name]}", key=f"btn_{key_name}", width="stretch"):
            if sample_path.exists():
                st.session_state.active_pdf_bytes = sample_path.read_bytes()
                st.session_state.active_pdf_name = sample_path.name
            else:
                st.error(f"Sample file not found: {sample_path.name}")

    st.divider()
    st.info(ui["safety_note"])

# Sleek top hero header card + prominent disclaimer
st.markdown(
    f"""
    <div class="mp-hero">
        <h1>🩺 MediPlain</h1>
        <p>{html.escape(ui["subtitle"])}</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.warning(f"⚠️ **{ui['disclaimer']}**")

pdf_bytes = st.session_state.active_pdf_bytes
pdf_name = st.session_state.active_pdf_name

if not pdf_bytes:
    st.info(f"👈 {ui['empty_prompt']}")
    st.stop()

st.subheader(f"{ui['report_heading']}: `{pdf_name}`")

extracted_text = extract_pdf_text(pdf_bytes)
parsed_labs = parse_lab_results(extracted_text)

total_count = len(parsed_labs)
normal_count = sum(1 for item in parsed_labs if item["status"] == "Normal")
attention_count = total_count - normal_count

col1, col2, col3 = st.columns(3)
col1.markdown(
    f'<div class="mp-metric-card"><div class="mp-metric-label">{html.escape(ui["metric_total"])}</div>'
    f'<div class="mp-metric-value">{total_count}</div></div>',
    unsafe_allow_html=True,
)
col2.markdown(
    f'<div class="mp-metric-card mp-metric-normal"><div class="mp-metric-label">{html.escape(ui["metric_normal"])}</div>'
    f'<div class="mp-metric-value">{normal_count}</div></div>',
    unsafe_allow_html=True,
)
col3.markdown(
    f'<div class="mp-metric-card mp-metric-flagged"><div class="mp-metric-label">{html.escape(ui["metric_attention"])}</div>'
    f'<div class="mp-metric-value">{attention_count}</div></div>',
    unsafe_allow_html=True,
)

status_labels = {
    "Normal": ui["status_normal"],
    "High": ui["status_high"],
    "Low": ui["status_low"],
    "Check with Doctor": ui["status_check"],
}
status_css = {
    "Normal": "mp-pill-normal",
    "High": "mp-pill-high",
    "Low": "mp-pill-low",
    "Check with Doctor": "mp-pill-check",
}
status_badges = {
    "Normal": f"🟢 {ui['status_normal']}",
    "High": f"🔴 {ui['status_high']}",
    "Low": f"🟡 {ui['status_low']}",
    "Check with Doctor": f"🟡 {ui['status_check']}",
}

st.markdown(f"### {ui['table_heading']}")
if parsed_labs:
    pills_html = "".join(
        f'<span class="mp-pill {status_css.get(item["status"], "mp-pill-check")}">'
        f'{html.escape(get_localized_test_name(item["test_name"], target_language))}: '
        f'{html.escape(status_labels.get(item["status"], ui["status_check"]))}</span>'
        for item in parsed_labs
    )
    st.markdown(f'<div class="mp-pill-row">{pills_html}</div>', unsafe_allow_html=True)

    table_rows = [
        {
            ui["col_test"]: get_localized_test_name(item["test_name"], target_language),
            ui["col_value"]: f"{item['measured_value']:g} {item['unit']}".strip(),
            ui["col_range"]: item.get("printed_range") or ui["not_specified"],
            ui["col_status"]: status_badges.get(item["status"], ui["status_check"]),
            ui["col_source"]: item["source_line"],
        }
        for item in parsed_labs
    ]
    st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)
else:
    st.warning(ui["no_labs_warning"])

st.markdown('<div class="mp-summary-card">', unsafe_allow_html=True)
st.markdown(f"### {ui['summary_heading']} ({selected_display})")
summary_md, mode_used = simplify_report(
    text=extracted_text,
    parsed_labs=parsed_labs,
    target_language=target_language,
)
st.caption(ui["mode_gemini"] if mode_used == "gemini" else ui["mode_offline"])
st.markdown(summary_md)

st.markdown(f"### {ui['audio_heading']}")
audio_bytes = synthesize_audio(summary_md, language=target_language)
if audio_bytes:
    st.audio(audio_bytes, format="audio/mp3")
else:
    st.info(ui["audio_unavailable"])
st.markdown("</div>", unsafe_allow_html=True)

with st.expander(ui["raw_text_expander"]):
    st.text(extracted_text or "(No text extracted)")
