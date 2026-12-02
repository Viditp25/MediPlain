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
    "Kannada": "kn",
    "Bengali": "bn",
    "Gujarati": "gu",
}

LANGUAGE_OPTIONS: dict[str, str] = {
    "English": "English",
    "हिन्दी (Hindi)": "Hindi",
    "मराठी (Marathi)": "Marathi",
    "తెలుగు (Telugu)": "Telugu",
    "தமிழ் (Tamil)": "Tamil",
    "ಕನ್ನಡ (Kannada)": "Kannada",
    "বাংলা (Bengali)": "Bengali",
    "ગુજરાતી (Gujarati)": "Gujarati",
}


def normalize_language(language: str) -> str:
    """Resolve either a native-script display label or canonical name to a supported key."""
    if language in LANGUAGE_OPTIONS:
        return LANGUAGE_OPTIONS[language]
    if language in SUPPORTED_LANGUAGES:
        return language
    return "English"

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
        "Hindi": "लाल रक्त कोशिकाओं में मौजूद उस प्रोटीन को मापता है जो फेफड़ों से पूरे शरीर में ऑक्सीजन पहुंचाता है।",
        "Marathi": "लाल रक्तपेशींमधील प्रथिनाचे प्रमाण मोजते जे फुफ्फुसातून शरीराच्या सर्व भागांत ऑक्सिजन पोहोचवते.",
        "Telugu": "ఊపిరితిత్తుల నుండి శరీరంలోని అన్ని భాగాలకు ఆక్సిజన్‌ను తీసుకెళ్లే ఎర్ర రక్త కణాల ప్రోటీన్‌ను కొలుస్తుంది.",
        "Tamil": "நுரையீரலில் இருந்து உடலின் மற்ற பகுதிகளுக்கு ஆக்ஸிஜனை எடுத்துச் செல்லும் சிவப்பு இரத்த அணு புரதத்தை அளவிடுகிறது.",
        "Kannada": "ಶ್ವಾಸಕೋಶದಿಂದ ದೇಹದ ಎಲ್ಲಾ ಭಾಗಗಳಿಗೆ ಆಮ್ಲಜನಕವನ್ನು ಸಾಗಿಸುವ ಕೆಂಪು ರಕ್ತ ಕಣಗಳ ಪ್ರೋಟೀನ್ ಅನ್ನು ಅಳೆಯುತ್ತದೆ.",
        "Bengali": "লোহিত রক্তকণিকার সেই প্রোটিন মাপে যা ফুসফুস থেকে শরীরের সর্বত্র অক্সিজেন পৌঁছে দেয়।",
        "Gujarati": "લાલ રક્તકણોમાં રહેલા એ પ્રોટીનને માપે છે જે ફેફસાંથી શરીરના બાકીના ભાગોમાં ઓક્સિજન પહોંચાડે છે.",
    },
    "wbc": {
        "display": "White Blood Cell (WBC) Count",
        "plain": "Measures the immune cells in your blood that help your body respond to infections or inflammation.",
        "Hindi": "रक्त में उन प्रतिरक्षा कोशिकाओं को मापता है जो संक्रमण या सूजन से लड़ने में मदद करती हैं।",
        "Marathi": "रक्तातील अशा रोगप्रतिकारक पेशी मोजते ज्या संसर्ग किंवा सूज यापासून शरीराचे रक्षण करतात.",
        "Telugu": "ఇన్ఫెక్షన్లు లేదా వాపుతో పోరాడటానికి సహాయపడే రక్తంలోని రోగనిరోధక కణాలను కొలుస్తుంది.",
        "Tamil": "தொற்றுகள் அல்லது வீக்கத்தை எதிர்த்துப் போராட உதவும் இரத்த வெள்ளை அணுக்களை அளவிடுகிறது.",
        "Kannada": "ಸೋಂಕು ಅಥವಾ ಉರಿಯೂತದ ವಿರುದ್ಧ ಹೋರಾಡಲು ಸಹಾಯ ಮಾಡುವ ರಕ್ತದ ರೋಗನಿರೋಧಕ ಕಣಗಳನ್ನು ಅಳೆಯುತ್ತದೆ.",
        "Bengali": "রক্তের সেই রোগপ্রতিরোধক কোষ মাপে যা সংক্রমণ বা প্রদাহের বিরুদ্ধে লড়াই করতে সাহায্য করে।",
        "Gujarati": "લોહીમાંના એવા રોગપ્રતિકારક કોષોને માપે છે જે ચેપ અથવા સોજા સામે લડવામાં મદદ કરે છે.",
    },
    "platelet": {
        "display": "Platelet Count",
        "plain": "Measures tiny cell fragments in your blood that help form clots to stop bleeding.",
        "Hindi": "रक्त में मौजूद उन छोटे कणों को मापता है जो थक्का बनाकर रक्तस्राव रोकने में मदद करते हैं।",
        "Marathi": "रक्तातील असे सूक्ष्म घटक मोजते जे रक्तस्त्राव थांबवण्यासाठी गुठळी तयार करण्यास मदत करतात.",
        "Telugu": "రక్తస్రావాన్ని ఆపడానికి గడ్డకట్టడంలో సహాయపడే రక్తంలోని చిన్న కణాలను కొలుస్తుంది.",
        "Tamil": "இரத்தப்போக்கை நிறுத்த இரத்தம் உறைய உதவும் சிறிய அணுத் துகள்களை அளவிடுகிறது.",
        "Kannada": "ರಕ್ತಸ್ರಾವವನ್ನು ನಿಲ್ಲಿಸಲು ರಕ್ತ ಹೆಪ್ಪುಗಟ್ಟಲು ಸಹಾಯ ಮಾಡುವ ಸಣ್ಣ ಕಣಗಳನ್ನು ಅಳೆಯುತ್ತದೆ.",
        "Bengali": "রক্তের সেই ক্ষুদ্র কণাগুলো মাপে যা রক্তপাত বন্ধ করতে রক্ত জমাট বাঁধতে সাহায্য করে।",
        "Gujarati": "લોહીમાંના એ નાના કણોને માપે છે જે રક્તસ્રાવ રોકવા માટે ગંઠાઈ જવામાં મદદ કરે છે.",
    },
    "fasting glucose": {
        "display": "Fasting Glucose",
        "plain": "Measures the amount of sugar (glucose) in your blood after you have not eaten for several hours.",
        "Hindi": "कई घंटों तक बिना कुछ खाए रहने के बाद रक्त में शुगर (ग्लूकोज) की मात्रा को मापता है।",
        "Marathi": "काही तास काहीही न खाता रक्तातील साखरेचे (ग्लुकोज) प्रमाण मोजते.",
        "Telugu": "కొన్ని గంటలపాటు ఆహారం తీసుకోకుండా ఉన్న తర్వాత రక్తంలోని చక్కెర (గ్లూకోజ్) స్థాయిని కొలుస్తుంది.",
        "Tamil": "பல மணி நேரம் சாப்பிடாமல் இருந்த பிறகு இரத்தத்தில் உள்ள சர்க்கரை (குளுக்கோஸ்) அளவை அளவிடுகிறது.",
        "Kannada": "ಹಲವು ಗಂಟೆಗಳ ಕಾಲ ಆಹಾರ ಸೇವಿಸದ ನಂತರ ರಕ್ತದಲ್ಲಿನ ಸಕ್ಕರೆ (ಗ್ಲೂಕೋಸ್) ಪ್ರಮಾಣವನ್ನು ಅಳೆಯುತ್ತದೆ.",
        "Bengali": "কয়েক ঘণ্টা না খেয়ে থাকার পর রক্তে শর্করার (গ্লুকোজ) পরিমাণ মাপে।",
        "Gujarati": "થોડા કલાકો સુધી કંઈપણ ખાધા વિના લોહીમાં રહેલી ખાંડ (ગ્લુકોઝ) નું પ્રમાણ માપે છે.",
    },
    "glucose": {
        "display": "Blood Glucose",
        "plain": "Measures the amount of sugar in your blood, which is your body's main source of energy.",
        "Hindi": "रक्त में शुगर की मात्रा को मापता है, जो शरीर को ऊर्जा देने का मुख्य स्रोत है।",
        "Marathi": "रक्तातील साखरेचे प्रमाण मोजते, जी शरीराच्या ऊर्जेचा मुख्य स्रोत आहे.",
        "Telugu": "శరీరానికి ప్రధాన శక్తి వనరు అయిన రక్తంలోని చక్కెర స్థాయిని కొలుస్తుంది.",
        "Tamil": "உடலின் முக்கிய ஆற்றல் மூலமான இரத்த சர்க்கரை அளவை அளவிடுகிறது.",
        "Kannada": "ದೇಹದ ಪ್ರಮುಖ ಶಕ್ತಿಯ ಮೂಲವಾದ ರಕ್ತದಲ್ಲಿನ ಸಕ್ಕರೆ ಪ್ರಮಾಣವನ್ನು ಅಳೆಯುತ್ತದೆ.",
        "Bengali": "রক্তে শর্করার পরিমাণ মাপে, যা শরীরের শক্তির প্রধান উৎস।",
        "Gujarati": "લોહીમાં ખાંડનું પ્રમાણ માપે છે, જે શરીરની ઊર્જાનો મુખ્ય સ્ત્રોત છે.",
    },
    "hba1c": {
        "display": "HbA1c",
        "plain": "Shows your average blood sugar level over the past 2 to 3 months.",
        "Hindi": "पिछले 2 से 3 महीनों के दौरान आपके रक्त में शुगर का औसत स्तर दिखाता है।",
        "Marathi": "गेल्या 2 ते 3 महिन्यांतील तुमच्या रक्तातील साखरेची सरासरी पातळी दर्शवते.",
        "Telugu": "గత 2 నుండి 3 నెలలలో మీ సగటు రక్త చక్కెర స్థాయిని చూపుతుంది.",
        "Tamil": "கடந்த 2 முதல் 3 மாதங்களில் உங்கள் சராசரி இரத்த சர்க்கரை அளவைக் காட்டுகிறது.",
        "Kannada": "ಕಳೆದ 2 ರಿಂದ 3 ತಿಂಗಳುಗಳಲ್ಲಿ ನಿಮ್ಮ ಸರಾಸರಿ ರಕ್ತದ ಸಕ್ಕರೆ ಮಟ್ಟವನ್ನು ತೋರಿಸುತ್ತದೆ.",
        "Bengali": "গত ২ থেকে ৩ মাসে আপনার রক্তের গড় শর্করার মাত্রা দেখায়।",
        "Gujarati": "છેલ્લા 2 થી 3 મહિનામાં તમારા લોહીમાં ખાંડનું સરેરાશ સ્તર દર્શાવે છે.",
    },
    "total cholesterol": {
        "display": "Total Cholesterol",
        "plain": "Measures the overall amount of cholesterol (a waxy, fat-like substance) in your blood.",
        "Hindi": "रक्त में कोलेस्ट्रॉल (एक वसा जैसा पदार्थ) की कुल मात्रा को मापता है।",
        "Marathi": "रक्तातील एकूण कोलेस्टेरॉलचे (चरबीसारखा पदार्थ) प्रमाण मोजते.",
        "Telugu": "రక్తంలోని మొత్తం కొలెస్ట్రాల్ (కొవ్వు వంటి పదార్థం) పరిమాణాన్ని కొలుస్తుంది.",
        "Tamil": "இரத்தத்தில் உள்ள மொத்த கொலஸ்ட்ரால் (கொழுப்பு போன்ற பொருள்) அளவை அளவிடுகிறது.",
        "Kannada": "ರಕ್ತದಲ್ಲಿರುವ ಒಟ್ಟು ಕೊಲೆಸ್ಟ್ರಾಲ್ (ಕೊಬ್ಬಿನಂತಹ ಪದಾರ್ಥ) ಪ್ರಮಾಣವನ್ನು ಅಳೆಯುತ್ತದೆ.",
        "Bengali": "রক্তে মোট কোলেস্টেরলের (চর্বিজাতীয় পদার্থ) পরিমাণ মাপে।",
        "Gujarati": "લોહીમાં કુલ કોલેસ્ટ્રોલ (ચરબી જેવો પદાર્થ) નું પ્રમાણ માપે છે.",
    },
    "ldl": {
        "display": "LDL Cholesterol",
        "plain": "Often called 'bad' cholesterol because excess amounts can build up in blood vessel walls over time.",
        "Hindi": "इसे अक्सर 'खराब' कोलेस्ट्रॉल कहा जाता है क्योंकि इसकी अधिकता रक्त नलिकाओं की दीवारों में जमा हो सकती है।",
        "Marathi": "याला 'वाईट' कोलेस्टेरॉल म्हणतात कारण त्याचे जास्त प्रमाण रक्तवाहिन्यांत साचू शकते.",
        "Telugu": "దీనిని తరచుగా 'చెడు' కొలెస్ట్రాల్ అంటారు, ఎందుకంటే ఇది ఎక్కువైతే రక్తనాళాల్లో పేరుకుపోవచ్చు.",
        "Tamil": "இது அதிகமானால் இரத்தக் குழாய்களில் படியக்கூடும் என்பதால் 'கெட்ட' கொலஸ்ட்ரால் எனப்படுகிறது.",
        "Kannada": "ಇದು ಹೆಚ್ಚಾದರೆ ರಕ್ತನಾಳಗಳ ಗೋಡೆಗಳಲ್ಲಿ ಸಂಗ್ರಹವಾಗುವುದರಿಂದ ಇದನ್ನು 'ಕೆಟ್ಟ' ಕೊಲೆಸ್ಟ್ರಾಲ್ ಎನ್ನುತ್ತಾರೆ.",
        "Bengali": "একে প্রায়ই 'খারাপ' কোলেস্টেরল বলা হয় কারণ অতিরিক্ত মাত্রা রক্তনালীর দেয়ালে জমতে পারে।",
        "Gujarati": "તેને ઘણીવાર 'ખરાબ' કોલેસ્ટ્રોલ કહેવામાં આવે છે કારણ કે તેનું વધુ પ્રમાણ રક્તવાહિનીઓમાં જમા થઈ શકે છે.",
    },
    "hdl": {
        "display": "HDL Cholesterol",
        "plain": "Often called 'good' cholesterol because it helps carry extra cholesterol away from your blood vessels.",
        "Hindi": "इसे अक्सर 'अच्छा' कोलेस्ट्रॉल कहा जाता है क्योंकि यह अतिरिक्त कोलेस्ट्रॉल को रक्त नलिकाओं से बाहर ले जाने में मदद करता है।",
        "Marathi": "याला 'चांगले' कोलेस्टेरॉल म्हणतात कारण ते अतिरिक्त कोलेस्टेरॉल रक्तवाहिन्यांतून बाहेर काढण्यास मदत करते.",
        "Telugu": "దీనిని 'మంచి' కొలెస్ట్రాల్ అంటారు, ఎందుకంటే ఇది అదనపు కొలెస్ట్రాల్‌ను రక్తనాళాల నుండి తొలగించడంలో సహాయపడుతుంది.",
        "Tamil": "இது அதிகப்படியான கொலஸ்ட்ராலை இரத்தக் குழாய்களில் இருந்து அகற்ற உதவுவதால் 'நல்ல' கொலஸ்ட்ரால் எனப்படுகிறது.",
        "Kannada": "ಇದು ಹೆಚ್ಚುವರಿ ಕೊಲೆಸ್ಟ್ರಾಲ್ ಅನ್ನು ರಕ್ತನಾಳಗಳಿಂದ ಹೊರಹಾಕಲು ಸಹಾಯ ಮಾಡುವುದರಿಂದ 'ಒಳ್ಳೆಯ' ಕೊಲೆಸ್ಟ್ರಾಲ್ ಎನ್ನುತ್ತಾರೆ.",
        "Bengali": "একে 'ভালো' কোলেস্টেরল বলা হয় কারণ এটি রক্তনালী থেকে অতিরিক্ত কোলেস্টেরল সরিয়ে নিতে সাহায্য করে।",
        "Gujarati": "તેને 'સારું' કોલેસ્ટ્રોલ કહેવામાં આવે છે કારણ કે તે વધારાનું કોલેસ્ટ્રોલ રક્તવાહિનીઓમાંથી દૂર કરવામાં મદદ કરે છે.",
    },
    "triglycerides": {
        "display": "Triglycerides",
        "plain": "Measures a common type of fat in your blood that stores unused energy from food.",
        "Hindi": "रक्त में एक प्रकार की वसा को मापता है जो भोजन से मिली अतिरिक्त ऊर्जा को संचित करती है।",
        "Marathi": "रक्तातील एका प्रकारच्या चरबीचे प्रमाण मोजते जी अन्नातील अतिरिक्त ऊर्जा साठवते.",
        "Telugu": "ఆహారం నుండి వచ్చే అదనపు శక్తిని నిల్వ చేసే రక్తంలోని ఒక రకమైన కొవ్వును కొలుస్తుంది.",
        "Tamil": "உணவில் இருந்து வரும் கூடுதல் ஆற்றலைச் சேமிக்கும் இரத்தத்தில் உள்ள ஒரு வகை கொழுப்பை அளவிடுகிறது.",
        "Kannada": "ಆಹಾರದಿಂದ ಬರುವ ಹೆಚ್ಚುವರಿ ಶಕ್ತಿಯನ್ನು ಸಂಗ್ರಹಿಸುವ ರಕ್ತದಲ್ಲಿನ ಒಂದು ರೀತಿಯ ಕೊಬ್ಬನ್ನು ಅಳೆಯುತ್ತದೆ.",
        "Bengali": "রক্তের এক ধরনের চর্বি মাপে যা খাবার থেকে আসা অব্যবহৃত শক্তি সঞ্চয় করে।",
        "Gujarati": "લોહીમાં રહેલી એક પ્રકારની ચરબીને માપે છે જે ખોરાકમાંથી મળતી વધારાની ઊર્જાનો સંગ્રહ કરે છે.",
    },
    "tsh": {
        "display": "TSH (Thyroid-Stimulating Hormone)",
        "plain": "Measures a hormone from your brain's pituitary gland that signals how active your thyroid gland is.",
        "Hindi": "मस्तिष्क की पिट्यूटरी ग्रंथि से निकलने वाले हार्मोन को मापता है जो बताता है कि आपकी थायरॉयड ग्रंथि कितनी सक्रिय है।",
        "Marathi": "मेंदूतील पिट्यूटरी ग्रंथीचा संप्रेरक मोजते जो तुमची थायरॉईड ग्रंथी किती सक्रिय आहे हे दर्शवतो.",
        "Telugu": "మీ థైరాయిడ్ గ్రంథి ఎంత చురుకుగా ఉందో సూచించే పిట్యూటరీ గ్రంథి హార్మోన్‌ను కొలుస్తుంది.",
        "Tamil": "உங்கள் தைராய்டு சுரப்பி எவ்வளவு சுறுசுறுப்பாக உள்ளது என்பதைக் காட்டும் பிட்யூட்டரி ஹார்மோனை அளவிடுகிறது.",
        "Kannada": "ನಿಮ್ಮ ಥೈರಾಯ್ಡ್ ಗ್ರಂಥಿ ಎಷ್ಟು ಸಕ್ರಿಯವಾಗಿದೆ ಎಂಬುದನ್ನು ಸೂಚಿಸುವ ಪಿಟ್ಯುಟರಿ ಗ್ರಂಥಿಯ ಹಾರ್ಮೋನ್ ಅನ್ನು ಅಳೆಯುತ್ತದೆ.",
        "Bengali": "মস্তিষ্কের পিটুইটারি গ্রন্থির হরমোন মাপে যা আপনার থাইরয়েড গ্রন্থি কতটা সক্রিয় তা নির্দেশ করে।",
        "Gujarati": "મગજની પિટ્યુટરી ગ્રંથિના હોર્મોનને માપે છે જે દર્શાવે છે કે તમારી થાઇરોઇડ ગ્રંથિ કેટલી સક્રિય છે.",
    },
    "creatinine": {
        "display": "Creatinine",
        "plain": "Measures a normal waste product filtered by your kidneys, helping show how well your kidneys are filtering.",
        "Hindi": "यह गुर्दे (किडनी) द्वारा छाने जाने वाले एक सामान्य अपशिष्ट को मापता है, जिससे किडनी के कामकाज का अंदाजा मिलता है।",
        "Marathi": "मूत्रपिंडाद्वारे (किडनी) गाळला जाणारा एक सामान्य टाकाऊ घटक मोजते, ज्यामुळे किडनीचे कार्य समजते.",
        "Telugu": "మూత్రపిండాలు ఫిల్టర్ చేసే సాధారణ వ్యర్థ పదార్థాన్ని కొలుస్తుంది, ఇది మూత్రపిండాల పనితీరును చూపుతుంది.",
        "Tamil": "சிறுநீரகங்கள் வடிகட்டும் ஒரு சாதாரண கழிவுப் பொருளை அளவிட்டு, சிறுநீரக செயல்பாட்டைக் காட்டுகிறது.",
        "Kannada": "ಮೂತ್ರಪಿಂಡಗಳು ಶೋಧಿಸುವ ಸಾಮಾನ್ಯ ತ್ಯಾಜ್ಯವನ್ನು ಅಳೆಯುತ್ತದೆ, ಇದು ಮೂತ್ರಪಿಂಡಗಳ ಕಾರ್ಯಕ್ಷಮತೆಯನ್ನು ತೋರಿಸುತ್ತದೆ.",
        "Bengali": "কিডনি দ্বারা ছাঁকা হওয়া একটি সাধারণ বর্জ্য পদার্থ মাপে, যা কিডনির কার্যকারিতা বুঝতে সাহায্য করে।",
        "Gujarati": "કિડની દ્વારા ગાળવામાં આવતા સામાન્ય કચરાને માપે છે, જે કિડનીની કાર્યક્ષમતા દર્શાવે છે.",
    },
}

BIOMARKER_DISPLAY_NAMES: dict[str, dict[str, str]] = {
    "Hemoglobin": {
        "English": "Hemoglobin",
        "Hindi": "हीमोग्लोबिन",
        "Marathi": "हिमोग्लोबिन",
        "Telugu": "హిమోగ్లోబిన్",
        "Tamil": "ஹீமோகுளோபின்",
        "Kannada": "ಹಿಮೋಗ್ಲೋಬಿನ್",
        "Bengali": "হিমোগ্লোবিন",
        "Gujarati": "હિમોગ્લોબિન",
    },
    "WBC Count": {
        "English": "WBC Count",
        "Hindi": "श्वेत रक्त कोशिका (WBC) गणना",
        "Marathi": "पांढऱ्या रक्तपेशी (WBC) संख्या",
        "Telugu": "తెల్ల రక్త కణాల (WBC) సంఖ్య",
        "Tamil": "வெள்ளை இரத்த அணு (WBC) எண்ணிக்கை",
        "Kannada": "ಬಿಳಿ ರಕ್ತ ಕಣಗಳ (WBC) ಸಂಖ್ಯೆ",
        "Bengali": "শ্বেত রক্তকণিকা (WBC) গণনা",
        "Gujarati": "શ્વેત રક્તકણો (WBC) ની સંખ્યા",
    },
    "Platelet Count": {
        "English": "Platelet Count",
        "Hindi": "प्लेटलेट काउंट",
        "Marathi": "प्लेटलेट संख्या",
        "Telugu": "ప్లేట్‌లెట్ కౌంట్",
        "Tamil": "தட்டணு (பிளேட்லெட்) எண்ணிக்கை",
        "Kannada": "ಪ್ಲೇಟ್‌ಲೆಟ್ ಸಂಖ್ಯೆ",
        "Bengali": "প্লেটলেট গণনা",
        "Gujarati": "પ્લેટલેટ કાઉન્ટ",
    },
    "Fasting Blood Glucose": {
        "English": "Fasting Blood Glucose",
        "Hindi": "फास्टिंग ब्लड शुगर",
        "Marathi": "उपाशीपोटी रक्तातील साखर",
        "Telugu": "ఉపవాస రక్త చక్కెర",
        "Tamil": "உணவுக்கு முன் இரத்த சர்க்கரை",
        "Kannada": "ಉಪವಾಸದ ರಕ್ತದ ಸಕ್ಕರೆ",
        "Bengali": "খালি পেটে রক্তের শর্করা",
        "Gujarati": "ઉપવાસનું બ્લડ સુગર",
    },
    "HbA1c": {
        "English": "HbA1c",
        "Hindi": "HbA1c (औसत रक्त शर्करा)",
        "Marathi": "HbA1c (सरासरी रक्तातील साखर)",
        "Telugu": "HbA1c (సగటు రక్త చక్కెర)",
        "Tamil": "HbA1c (சராசரி இரத்த சர்க்கரை)",
        "Kannada": "HbA1c (ಸರಾಸರಿ ರಕ್ತದ ಸಕ್ಕರೆ)",
        "Bengali": "HbA1c (গড় রক্তের শর্করা)",
        "Gujarati": "HbA1c (સરેરાશ બ્લડ સુગર)",
    },
    "Serum Creatinine": {
        "English": "Serum Creatinine",
        "Hindi": "सीरम क्रिएटिनिन",
        "Marathi": "सीरम क्रिएटिनिन",
        "Telugu": "సీరం క్రియాటినిన్",
        "Tamil": "சீரம் கிரியேட்டினின்",
        "Kannada": "ಸೀರಮ್ ಕ್ರಿಯೇಟಿನಿನ್",
        "Bengali": "সিরাম ক্রিয়েটিনিন",
        "Gujarati": "સીરમ ક્રિએટિનિન",
    },
    "Total Cholesterol": {
        "English": "Total Cholesterol",
        "Hindi": "कुल कोलेस्ट्रॉल",
        "Marathi": "एकूण कोलेस्टेरॉल",
        "Telugu": "మొత్తం కొలెస్ట్రాల్",
        "Tamil": "மொத்த கொலஸ்ட்ரால்",
        "Kannada": "ಒಟ್ಟು ಕೊಲೆಸ್ಟ್ರಾಲ್",
        "Bengali": "মোট কোলেস্টেরল",
        "Gujarati": "કુલ કોલેસ્ટ્રોલ",
    },
    "LDL Cholesterol": {
        "English": "LDL Cholesterol",
        "Hindi": "एलडीएल (खराब) कोलेस्ट्रॉल",
        "Marathi": "एलडीएल (वाईट) कोलेस्टेरॉल",
        "Telugu": "ఎల్‌డీఎల్ (చెడు) కొలెస్ట్రాల్",
        "Tamil": "எல்.டி.எல் (கெட்ட) கொலஸ்ட்ரால்",
        "Kannada": "ಎಲ್‌ಡಿಎಲ್ (ಕೆಟ್ಟ) ಕೊಲೆಸ್ಟ್ರಾಲ್",
        "Bengali": "এলডিএল (খারাপ) কোলেস্টেরল",
        "Gujarati": "એલડીએલ (ખરાબ) કોલેસ્ટ્રોલ",
    },
    "HDL Cholesterol": {
        "English": "HDL Cholesterol",
        "Hindi": "एचडीएल (अच्छा) कोलेस्ट्रॉल",
        "Marathi": "एचडीएल (चांगले) कोलेस्टेरॉल",
        "Telugu": "హెచ్‌డీఎల్ (మంచి) కొలెస్ట్రాల్",
        "Tamil": "எச்.டி.எல் (நல்ல) கொலஸ்ட்ரால்",
        "Kannada": "ಎಚ್‌ಡಿಎಲ್ (ಒಳ್ಳೆಯ) ಕೊಲೆಸ್ಟ್ರಾಲ್",
        "Bengali": "এইচডিএল (ভালো) কোলেস্টেরল",
        "Gujarati": "એચડીએલ (સારું) કોલેસ્ટ્રોલ",
    },
    "Triglycerides": {
        "English": "Triglycerides",
        "Hindi": "ट्राइग्लिसराइड्स",
        "Marathi": "ट्रायग्लिसराईड्स",
        "Telugu": "ట్రైగ్లిజరైడ్స్",
        "Tamil": "ட்ரைகிளிசரைடுகள்",
        "Kannada": "ಟ್ರೈಗ್ಲಿಸರೈಡ್ಸ್",
        "Bengali": "ট্রাইগ্লিসারাইডস",
        "Gujarati": "ટ્રાઇગ્લિસરાઇડ્સ",
    },
    "TSH": {
        "English": "TSH",
        "Hindi": "टीएसएच (थायरॉयड हार्मोन)",
        "Marathi": "टीएसएच (थायरॉईड संप्रेरक)",
        "Telugu": "టీఎస్‌హెచ్ (థైరాయిడ్ హార్మోన్)",
        "Tamil": "டி.எஸ்.எச் (தைராய்டு ஹார்மோன்)",
        "Kannada": "ಟಿಎಸ್‌ಹೆಚ್ (ಥೈರಾಯ್ಡ್ ಹಾರ್ಮೋನ್)",
        "Bengali": "টিএসএইচ (থাইরয়েড হরমোন)",
        "Gujarati": "ટીએસએચ (થાઇરોઇડ હોર્મોન)",
    },
}

_BIOMARKER_MATCHERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Fasting Blood Glucose", ("fasting blood glucose", "fasting glucose", "fasting blood sugar")),
    ("HbA1c", ("hba1c", "glycated hemoglobin", "a1c")),
    ("Hemoglobin", ("hemoglobin", "haemoglobin")),
    ("WBC Count", ("wbc", "white blood cell", "total leukocyte", "tlc")),
    ("Platelet Count", ("platelet",)),
    ("Serum Creatinine", ("creatinine",)),
    ("Total Cholesterol", ("total cholesterol",)),
    ("LDL Cholesterol", ("ldl",)),
    ("HDL Cholesterol", ("hdl",)),
    ("Triglycerides", ("triglyceride",)),
    ("TSH", ("tsh", "thyroid stimulating hormone", "thyroid-stimulating hormone")),
)


def get_localized_test_name(test_name: str, target_language: str) -> str:
    """Return 'Localized Name (English Name)' for non-English languages when matched."""
    canonical_lang = normalize_language(target_language)
    if canonical_lang == "English":
        return test_name

    lower = test_name.lower()
    for canonical_test, aliases in _BIOMARKER_MATCHERS:
        if any(alias in lower for alias in aliases):
            localized = BIOMARKER_DISPLAY_NAMES.get(canonical_test, {}).get(canonical_lang)
            if localized:
                return f"{localized} ({test_name})"
    return test_name

_LANGUAGE_LABELS: dict[str, dict[str, str]] = {
    "English": {
        "summary_heading": "Plain-Language Summary",
        "questions_heading": "Questions to Ask Your Doctor",
        "range_label": "Printed range",
        "normal": "Normal (within the printed range)",
        "high": "High (above the printed range)",
        "low": "Low (below the printed range)",
        "check": "Check with Doctor (range could not be verified automatically)",
        "no_labs": "No structured lab values could be automatically matched from this report.",
        "default_desc": "Measures a specific marker from your lab report that your doctor uses alongside your symptoms and health history.",
        "q1": "Which of my out-of-range results are most important to focus on right now?",
        "q2": "Could any recent meals, hydration, stress, or current medications affect these numbers?",
        "q3": "Should any of these tests be repeated after some time to see if they change?",
        "q4": "What everyday habits or follow-up steps would you recommend based on my full health history?",
    },
    "Hindi": {
        "summary_heading": "सरल भाषा में सारांश",
        "questions_heading": "अपने डॉक्टर से पूछने के लिए सवाल",
        "range_label": "प्रिंटेड सीमा",
        "normal": "सामान्य (प्रिंटेड सीमा के भीतर)",
        "high": "अधिक (प्रिंटेड सीमा से ऊपर)",
        "low": "कम (प्रिंटेड सीमा से नीचे)",
        "check": "डॉक्टर से जांच कराएं",
        "no_labs": "इस रिपोर्ट से कोई लैब मान स्वचालित रूप से नहीं पढ़ा जा सका।",
        "default_desc": "यह आपकी लैब रिपोर्ट का एक जांच मान है, जिसे डॉक्टर आपके लक्षणों और सेहत के इतिहास के साथ देखते हैं।",
        "q1": "मेरी रिपोर्ट में सीमा से बाहर आए कौन से परिणाम अभी सबसे अधिक महत्वपूर्ण हैं?",
        "q2": "क्या भोजन, पानी की कमी, तनाव या चल रही दवाओं का इन संख्याओं पर असर पड़ सकता है?",
        "q3": "क्या इनमें से किसी जांच को कुछ समय बाद दोबारा कराने की जरूरत है?",
        "q4": "मेरी पूरी सेहत को देखते हुए आप कौन से अगले कदम सुझाएंगे?",
    },
    "Marathi": {
        "summary_heading": "सोप्या भाषेत सारांश",
        "questions_heading": "डॉक्टरांना विचारण्याचे प्रश्न",
        "range_label": "छापील मर्यादा",
        "normal": "सामान्य (छापील मर्यादेत)",
        "high": "जास्त (छापील मर्यादेपेक्षा जास्त)",
        "low": "कमी (छापील मर्यादेपेक्षा कमी)",
        "check": "डॉक्टरांचा सल्ला घ्या",
        "no_labs": "या अहवालातून कोणतीही चाचणी मूल्ये आपोआप वाचता आली नाहीत.",
        "default_desc": "हे तुमच्या लॅब अहवालातील एक तपासणी मूल्य आहे, जे डॉक्टर तुमच्या लक्षणांच्या आधारे तपासतात.",
        "q1": "मर्यादेबाहेर असलेल्या या निकालांपैकी कोणते निकाल सध्या सर्वात महत्त्वाचे आहेत?",
        "q2": "अलीकडील आहार, पाणी पिणे, ताण किंवा औषधांचा या आकड्यांवर परिणाम होऊ शकतो का?",
        "q3": "यातील कोणती चाचणी काही काळानंतर पुन्हा करण्याची गरज आहे का?",
        "q4": "माझ्या संपूर्ण आरोग्याचा विचार करता पुढे काय काळजी घ्यावी?",
    },
    "Telugu": {
        "summary_heading": "సులభమైన భాషలో సారాంశం",
        "questions_heading": "మీ డాక్టర్‌ను అడగవలసిన ప్రశ్నలు",
        "range_label": "సూచించిన పరిధి",
        "normal": "సాధారణం (సూచించిన పరిధిలో ఉంది)",
        "high": "ఎక్కువ (సూచించిన పరిధి కంటే ఎక్కువ)",
        "low": "తక్కువ (సూచించిన పరిధి కంటే తక్కువ)",
        "check": "డాక్టర్‌తో తనిఖీ చేయండి",
        "no_labs": "ఈ రిపోర్ట్ నుండి ల్యాబ్ విలువలను స్వయంచాలకంగా చదవడం సాధ్యం కాలేదు.",
        "default_desc": "ఇది మీ ల్యాబ్ రిపోర్ట్‌లోని ఒక పరీక్ష విలువ; డాక్టర్ దీనిని మీ ఆరోగ్య చరిత్రతో కలిపి పరిశీలిస్తారు.",
        "q1": "పరిధి దాటి ఉన్న ఫలితాలలో ఇప్పుడు ఏవి ఎక్కువ ముఖ్యమైనవి?",
        "q2": "ఆహారం, నీరు, ఒత్తిడి లేదా ప్రస్తుత మందులు ఈ విలువలపై ప్రభావం చూపవచ్చా?",
        "q3": "కొంతకాలం తర్వాత వీటిలో ఏవైనా పరీక్షలు మళ్లీ చేయించాలా?",
        "q4": "నా పూర్తి ఆరోగ్య చరిత్ర ఆధారంగా తదుపరి సూచనలు ఏమిటి?",
    },
    "Tamil": {
        "summary_heading": "எளிய மொழியில் சுருக்கம்",
        "questions_heading": "உங்கள் மருத்துவரிடம் கேட்க வேண்டிய கேள்விகள்",
        "range_label": "குறிப்பிட்ட வரம்பு",
        "normal": "சாதாரணம் (குறிப்பிட்ட வரம்பிற்குள் உள்ளது)",
        "high": "அதிகம் (குறிப்பிட்ட வரம்பை விட அதிகம்)",
        "low": "குறைவு (குறிப்பிட்ட வரம்பை விடக் குறைவு)",
        "check": "மருத்துவரிடம் சரிபார்க்கவும்",
        "no_labs": "இந்த அறிக்கையிலிருந்து ஆய்வக மதிப்புகளை தானாகப் படிக்க முடியவில்லை.",
        "default_desc": "இது உங்கள் ஆய்வக அறிக்கையின் ஒரு அளவீடு; மருத்துவர் உங்கள் உடல்நல வரலாற்றுடன் இதை மதிப்பிடுவார்.",
        "q1": "வரம்பிற்கு வெளியே உள்ள முடிவுகளில் இப்போது எது மிகவும் முக்கியமானது?",
        "q2": "உணவு, நீர்ச்சத்து, மன அழுத்தம் அல்லது மருந்துகள் இந்த எண்களை பாதித்திருக்கலாமா?",
        "q3": "சில காலத்திற்குப் பிறகு இந்தப் பரிசோதனைகளில் எதையாவது மீண்டும் செய்ய வேண்டுமா?",
        "q4": "என் முழு உடல்நல வரலாற்றின் அடிப்படையில் அடுத்த படிகள் என்ன?",
    },
    "Kannada": {
        "summary_heading": "ಸರಳ ಭಾಷೆಯಲ್ಲಿ ಸಾರಾಂಶ",
        "questions_heading": "ನಿಮ್ಮ ವೈದ್ಯರನ್ನು ಕೇಳಬೇಕಾದ ಪ್ರಶ್ನೆಗಳು",
        "range_label": "ಮುದ್ರಿತ ವ್ಯಾಪ್ತಿ",
        "normal": "ಸಾಮಾನ್ಯ (ಮುದ್ರಿತ ವ್ಯಾಪ್ತಿಯೊಳಗಿದೆ)",
        "high": "ಹೆಚ್ಚು (ಮುದ್ರಿತ ವ್ಯಾಪ್ತಿಗಿಂತ ಹೆಚ್ಚು)",
        "low": "ಕಡಿಮೆ (ಮುದ್ರಿತ ವ್ಯಾಪ್ತಿಗಿಂತ ಕಡಿಮೆ)",
        "check": "ವೈದ್ಯರೊಂದಿಗೆ ಪರಿಶೀಲಿಸಿ",
        "no_labs": "ಈ ವರದಿಯಿಂದ ಯಾವುದೇ ಲ್ಯಾಬ್ ಮೌಲ್ಯಗಳನ್ನು ಸ್ವಯಂಚಾಲಿತವಾಗಿ ಓದಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ.",
        "default_desc": "ಇದು ನಿಮ್ಮ ಲ್ಯಾಬ್ ವರದಿಯ ಒಂದು ಪರೀಕ್ಷಾ ಮೌಲ್ಯವಾಗಿದ್ದು, ವೈದ್ಯರು ನಿಮ್ಮ ಆರೋಗ್ಯ ಇತಿಹಾಸದೊಂದಿಗೆ ಇದನ್ನು ಪರಿಶೀಲಿಸುತ್ತಾರೆ.",
        "q1": "ವ್ಯಾಪ್ತಿಯ ಹೊರಗಿರುವ ಫಲಿತಾಂಶಗಳಲ್ಲಿ ಈಗ ಯಾವುದು ಅತ್ಯಂತ ಮುಖ್ಯವಾಗಿದೆ?",
        "q2": "ಇತ್ತೀಚಿನ ಆಹಾರ, ನೀರಿನ ಪ್ರಮಾಣ, ಒತ್ತಡ ಅಥವಾ ಔಷಧಿಗಳು ಈ ಸಂಖ್ಯೆಗಳ ಮೇಲೆ ಪರಿಣಾಮ ಬೀರಿರಬಹುದೇ?",
        "q3": "ಸ್ವಲ್ಪ ಸಮಯದ ನಂತರ ಈ ಪರೀಕ್ಷೆಗಳಲ್ಲಿ ಯಾವುದನ್ನಾದರೂ ಮತ್ತೆ ಮಾಡಿಸಬೇಕೇ?",
        "q4": "ನನ್ನ ಸಂಪೂರ್ಣ ಆರೋಗ್ಯ ಇತಿಹಾಸದ ಆಧಾರದ ಮೇಲೆ ಮುಂದಿನ ಕ್ರಮಗಳು ಏನು?",
    },
    "Bengali": {
        "summary_heading": "সহজ ভাষায় সারসংক্ষেপ",
        "questions_heading": "আপনার ডাক্তারকে জিজ্ঞাসা করার প্রশ্ন",
        "range_label": "নির্ধারিত সীমা",
        "normal": "স্বাভাবিক (নির্ধারিত সীমার মধ্যে)",
        "high": "বেশি (নির্ধারিত সীমার উপরে)",
        "low": "কম (নির্ধারিত সীমার নিচে)",
        "check": "ডাক্তারের সাথে পরামর্শ করুন",
        "no_labs": "এই রিপোর্ট থেকে কোনো ল্যাব মান স্বয়ংক্রিয়ভাবে পড়া যায়নি।",
        "default_desc": "এটি আপনার ল্যাব রিপোর্টের একটি পরীক্ষার মান, যা ডাক্তার আপনার স্বাস্থ্য ইতিহাসের সাথে মিলিয়ে দেখেন।",
        "q1": "সীমার বাইরে থাকা ফলাফলগুলোর মধ্যে এখন কোনটি সবচেয়ে গুরুত্বপূর্ণ?",
        "q2": "খাবার, পানিশূন্যতা, মানসিক চাপ বা চলমান ওষুধ কি এই মানগুলোতে প্রভাব ফেলতে পারে?",
        "q3": "কিছুদিন পর এই পরীক্ষাগুলোর কোনোটি আবার করার প্রয়োজন আছে কি?",
        "q4": "আমার সম্পূর্ণ স্বাস্থ্য ইতিহাস অনুযায়ী পরবর্তী করণীয় কী?",
    },
    "Gujarati": {
        "summary_heading": "સરળ ભાષામાં સારાંશ",
        "questions_heading": "તમારા ડૉક્ટરને પૂછવાના પ્રશ્નો",
        "range_label": "છાપેલી મર્યાદા",
        "normal": "સામાન્ય (છાપેલી મર્યાદામાં)",
        "high": "વધારે (છાપેલી મર્યાદાથી ઉપર)",
        "low": "ઓછું (છાપેલી મર્યાદાથી નીચે)",
        "check": "ડૉક્ટરની સલાહ લો",
        "no_labs": "આ રિપોર્ટમાંથી કોઈ લેબ મૂલ્યો આપમેળે વાંચી શકાયા નથી.",
        "default_desc": "આ તમારા લેબ રિપોર્ટનું એક પરીક્ષણ મૂલ્ય છે, જેને ડૉક્ટર તમારા સ્વાસ્થ્ય ઇતિહાસ સાથે તપાસે છે.",
        "q1": "મર્યાદા બહારના પરિણામોમાંથી અત્યારે કયું પરિણામ સૌથી વધુ મહત્વનું છે?",
        "q2": "શું ખોરાક, પાણીની કમી, તણાવ અથવા ચાલુ દવાઓની આ આંકડા પર અસર થઈ શકે છે?",
        "q3": "શું થોડા સમય પછી આમાંની કોઈ તપાસ ફરીથી કરાવવાની જરૂર છે?",
        "q4": "મારા સંપૂર્ણ સ્વાસ્થ્ય ઇતિહાસ મુજબ આગળનાં પગલાં શું હોવા જોઈએ?",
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


def _lookup_offline_test_info(test_name: str, target_language: str) -> dict[str, str]:
    lower = test_name.lower()
    labels = _LANGUAGE_LABELS.get(target_language, _LANGUAGE_LABELS["English"])
    lookup_name = "fasting glucose" if "fasting" in lower and "glucose" in lower else lower
    for key, info in _FALLBACK_TEST_INFO.items():
        if key in lookup_name:
            if target_language == "English":
                return info
            return {
                "display": info["display"],
                "plain": info.get(target_language, info["plain"]),
            }
    return {
        "display": test_name,
        "plain": labels["default_desc"],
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
            info = _lookup_offline_test_info(lab["test_name"], target_language)
            display_name = get_localized_test_name(lab["test_name"], target_language)
            val_str = f"{lab['measured_value']:g}"
            unit_str = f" {lab['unit']}" if lab.get("unit") else ""
            range_str = (
                f" ({labels['range_label']}: {lab['printed_range']})"
                if lab.get("printed_range")
                else ""
            )
            status_text = status_map.get(lab["status"], labels["check"])
            lines.append(
                f"- **{display_name}** — **{val_str}{unit_str}**{range_str} — *{status_text}*\n"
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
        display_name = get_localized_test_name(lab["test_name"], target_language)
        unit = f" {lab['unit']}" if lab.get("unit") else ""
        printed_range = lab.get("printed_range") or "Not specified"
        lab_lines.append(
            f"- {display_name}: {lab['measured_value']:g}{unit} | "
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
    target_language = normalize_language(target_language)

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

    canonical_lang = normalize_language(language)
    lang_code = SUPPORTED_LANGUAGES.get(canonical_lang, "en")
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
