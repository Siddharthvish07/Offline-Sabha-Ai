"""
Sabha AI - Hinglish glossary: Devanagari spelling of English words spoken inside Hindi sentences.

Whisper writes Hinglish speech as Hindi in Devanagari with the English words left in Latin
script ("आज हमारी meeting का purpose यह है"). The Hindi transcript rewrites those words in
Devanagari the way Hindi newspapers do ("आज हमारी मीटिंग का पर्पस यह है"). The spoken Hindi
words are never touched, so nothing can be lost or invented.

Lookup order: this built-in list -> words learned earlier (saved on disk) -> the local model
for words not seen before (see LocalLLMService._resolve_hindi_glossary).
"""

import json
import re
import threading
from pathlib import Path
from typing import Dict, Optional

# Short all-capital abbreviations stay in Latin script in Hindi text (ERP, GST, CRM, HR, KPIs)
ACRONYM_RE = re.compile(r"^[A-Z][A-Z0-9]{1,5}s?$")
LATIN_WORD_RE = re.compile(r"[A-Za-z]+(?:['’\-][A-Za-z]+)*")
_DEVANAGARI_ONLY_RE = re.compile(r"^[\u0900-\u097F\u200c\u200d\s\-]+$")
_DEVANAGARI_CONSONANT_RE = re.compile(r"[\u0915-\u0939\u0958-\u095F]$")

SEED_GLOSSARY: Dict[str, str] = {
    # --- function words heard inside English phrases ---
    "a": "ए", "an": "एन", "the": "द", "and": "एंड", "or": "ऑर", "of": "ऑफ", "to": "टू", "in": "इन",
    "on": "ऑन", "at": "एट", "by": "बाय", "for": "फॉर", "from": "फ्रॉम", "with": "विद", "is": "इज़",
    "are": "आर", "was": "वॉज़", "it": "इट", "this": "दिस", "that": "दैट", "so": "सो", "but": "बट",
    "if": "इफ", "then": "देन", "not": "नॉट", "no": "नो", "yes": "यस", "ok": "ओके", "okay": "ओके",
    "we": "वी", "you": "यू", "i": "आई", "all": "ऑल", "one": "वन", "two": "टू", "three": "थ्री",
    "first": "फर्स्ट", "second": "सेकंड", "third": "थर्ड", "fourth": "फोर्थ", "fifth": "फिफ्थ",
    "sixth": "सिक्स्थ", "last": "लास्ट", "next": "नेक्स्ट", "up": "अप", "down": "डाउन", "out": "आउट",
    "off": "ऑफ", "per": "पर", "also": "ऑल्सो", "only": "ओनली", "just": "जस्ट", "very": "वेरी",
    "more": "मोर", "less": "लेस", "new": "न्यू", "old": "ओल्ड", "good": "गुड", "best": "बेस्ट",
    "better": "बेटर", "example": "एग्ज़ाम्पल", "basically": "बेसिकली", "actually": "एक्चुअली",
    "exactly": "एग्ज़ैक्टली", "simply": "सिंपली", "directly": "डायरेक्टली", "already": "ऑलरेडी",
    "please": "प्लीज़", "sorry": "सॉरी", "thanks": "थैंक्स", "thank": "थैंक", "sir": "सर", "madam": "मैडम",
    "etc": "एटसेट्रा", "like": "लाइक", "about": "अबाउट", "after": "आफ्टर", "before": "बिफोर",
    "end-to-end": "एंड-टू-एंड", "end": "एंड", "start": "स्टार्ट", "stop": "स्टॉप", "final": "फाइनल",

    # --- meetings and office work ---
    "meeting": "मीटिंग", "meetings": "मीटिंग्स", "agenda": "एजेंडा", "purpose": "पर्पस", "point": "पॉइंट",
    "points": "पॉइंट्स", "discuss": "डिस्कस", "discussion": "डिस्कशन", "decision": "डिसीज़न",
    "decide": "डिसाइड", "action": "एक्शन", "task": "टास्क", "tasks": "टास्क्स", "deadline": "डेडलाइन",
    "deadlines": "डेडलाइन्स", "schedule": "शेड्यूल", "plan": "प्लान", "planning": "प्लानिंग",
    "update": "अपडेट", "updates": "अपडेट्स", "status": "स्टेटस", "review": "रिव्यू", "report": "रिपोर्ट",
    "reports": "रिपोर्ट्स", "reporting": "रिपोर्टिंग", "share": "शेयर", "send": "सेंड", "mail": "मेल",
    "email": "ईमेल", "call": "कॉल", "message": "मैसेज", "team": "टीम", "teams": "टीम्स", "member": "मेंबर",
    "members": "मेंबर्स", "manager": "मैनेजर", "management": "मैनेजमेंट", "manage": "मैनेज",
    "director": "डायरेक्टर", "directors": "डायरेक्टर्स", "officer": "ऑफिसर", "office": "ऑफिस",
    "department": "डिपार्टमेंट", "departments": "डिपार्टमेंट्स", "designation": "डेज़िग्नेशन",
    "employee": "एम्प्लॉई", "employees": "एम्प्लॉईज़", "staff": "स्टाफ", "client": "क्लाइंट",
    "clients": "क्लाइंट्स", "customer": "कस्टमर", "customers": "कस्टमर्स", "company": "कंपनी",
    "business": "बिज़नेस", "project": "प्रोजेक्ट", "projects": "प्रोजेक्ट्स", "work": "वर्क",
    "process": "प्रोसेस", "progress": "प्रोग्रेस", "priority": "प्रायोरिटी", "issue": "इश्यू",
    "issues": "इश्यूज़", "problem": "प्रॉब्लम", "solution": "सॉल्यूशन", "idea": "आइडिया",
    "suggestion": "सजेशन", "feedback": "फीडबैक", "approval": "अप्रूवल", "approve": "अप्रूव",
    "confirm": "कन्फर्म", "complete": "कम्प्लीट", "completed": "कम्प्लीटेड", "pending": "पेंडिंग",
    "ready": "रेडी", "done": "डन", "check": "चेक", "follow": "फॉलो", "follow-up": "फॉलो-अप",
    "assign": "असाइन", "track": "ट्रैक", "tracking": "ट्रैकिंग", "target": "टारगेट", "goal": "गोल",
    "result": "रिज़ल्ट", "quality": "क्वालिटी", "training": "ट्रेनिंग", "support": "सपोर्ट",
    "document": "डॉक्यूमेंट", "documents": "डॉक्यूमेंट्स", "documentation": "डॉक्यूमेंटेशन",
    "file": "फाइल", "files": "फाइल्स", "form": "फॉर्म", "format": "फॉर्मेट", "list": "लिस्ट",
    "detail": "डिटेल", "details": "डिटेल्स", "information": "इन्फॉर्मेशन", "record": "रिकॉर्ड",
    "records": "रिकॉर्ड्स", "note": "नोट", "notes": "नोट्स", "copy": "कॉपी", "proper": "प्रॉपर",
    "way": "वे", "type": "टाइप", "level": "लेवल", "stage": "स्टेज", "stages": "स्टेजेस", "step": "स्टेप",
    "phase": "फेज़", "part": "पार्ट", "time": "टाइम", "date": "डेट", "day": "डे", "week": "वीक",
    "month": "मंथ", "year": "ईयर", "today": "टुडे", "tomorrow": "टुमॉरो", "monday": "मंडे",
    "tuesday": "ट्यूज़डे", "wednesday": "वेडनेसडे", "thursday": "थर्सडे", "friday": "फ्राइडे",
    "saturday": "सैटरडे", "sunday": "संडे", "site": "साइट", "location": "लोकेशन", "live": "लाइव",
    "requirement": "रिक्वायरमेंट", "requirements": "रिक्वायरमेंट्स", "request": "रिक्वेस्ट",
    "specification": "स्पेसिफिकेशन", "specifications": "स्पेसिफिकेशन्स", "feature": "फीचर",
    "features": "फीचर्स", "overview": "ओवरव्यू", "total": "टोटल", "available": "अवेलेबल",
    "remain": "रिमेन", "remaining": "रिमेनिंग", "centralized": "सेंट्रलाइज़्ड", "latest": "लेटेस्ट",

    # --- money and accounts ---
    "payment": "पेमेंट", "payments": "पेमेंट्स", "cost": "कॉस्ट", "price": "प्राइस", "budget": "बजट",
    "amount": "अमाउंट", "advance": "एडवांस", "balance": "बैलेंस", "bill": "बिल", "billing": "बिलिंग",
    "invoice": "इनवॉइस", "invoices": "इनवॉइसेस", "tax": "टैक्स", "account": "अकाउंट",
    "accounts": "अकाउंट्स", "accounting": "अकाउंटिंग", "finance": "फाइनेंस", "income": "इनकम",
    "expense": "एक्सपेंस", "expenses": "एक्सपेंसेस", "profit": "प्रॉफिट", "loss": "लॉस",
    "salary": "सैलरी", "payroll": "पेरोल", "percent": "परसेंट", "discount": "डिस्काउंट",
    "sales": "सेल्स", "sale": "सेल", "purchase": "परचेज़", "order": "ऑर्डर", "orders": "ऑर्डर्स",
    "quotation": "कोटेशन", "vendor": "वेंडर", "vendors": "वेंडर्स", "supplier": "सप्लायर",
    "suppliers": "सप्लायर्स", "stock": "स्टॉक", "inventory": "इन्वेंटरी", "product": "प्रोडक्ट",
    "products": "प्रोडक्ट्स", "production": "प्रोडक्शन", "material": "मटेरियल", "raw": "रॉ",
    "item": "आइटम", "items": "आइटम्स", "entry": "एंट्री", "exit": "एग्ज़िट", "service": "सर्विस",
    "services": "सर्विसेस", "warehouse": "वेयरहाउस", "house": "हाउस", "machine": "मशीन",
    "lead": "लीड", "leads": "लीड्स", "market": "मार्केट", "marketing": "मार्केटिंग",
    "contract": "कॉन्ट्रैक्ट", "agreement": "एग्रीमेंट", "delivery": "डिलीवरी", "attendance": "अटेंडेंस",
    "leave": "लीव", "leaves": "लीव्स", "joining": "जॉइनिंग", "profile": "प्रोफाइल", "profiles": "प्रोफाइल्स",

    # --- software and technology ---
    "software": "सॉफ्टवेयर", "hardware": "हार्डवेयर", "system": "सिस्टम", "systems": "सिस्टम्स",
    "module": "मॉड्यूल", "modules": "मॉड्यूल्स", "application": "एप्लिकेशन", "app": "ऐप",
    "website": "वेबसाइट", "web": "वेब", "mobile": "मोबाइल", "online": "ऑनलाइन", "offline": "ऑफलाइन",
    "internet": "इंटरनेट", "network": "नेटवर्क", "server": "सर्वर", "database": "डेटाबेस", "data": "डेटा",
    "backup": "बैकअप", "cloud": "क्लाउड", "computer": "कंप्यूटर", "laptop": "लैपटॉप", "login": "लॉगिन",
    "logout": "लॉगआउट", "password": "पासवर्ड", "admin": "एडमिन", "user": "यूज़र", "users": "यूज़र्स",
    "role": "रोल", "roles": "रोल्स", "permission": "परमिशन", "permissions": "परमिशन्स",
    "setting": "सेटिंग", "settings": "सेटिंग्स", "dashboard": "डैशबोर्ड", "screen": "स्क्रीन",
    "page": "पेज", "button": "बटन", "click": "क्लिक", "option": "ऑप्शन", "options": "ऑप्शन्स",
    "search": "सर्च", "filter": "फ़िल्टर", "alert": "अलर्ट", "notification": "नोटिफिकेशन",
    "technology": "टेक्नोलॉजी", "technical": "टेक्निकल", "design": "डिज़ाइन", "development": "डेवलपमेंट",
    "developer": "डेवलपर", "testing": "टेस्टिंग", "test": "टेस्ट", "bug": "बग", "bugs": "बग्स",
    "code": "कोड", "version": "वर्ज़न", "release": "रिलीज़", "launch": "लॉन्च", "deploy": "डिप्लॉय",
    "deployment": "डिप्लॉयमेंट", "integration": "इंटीग्रेशन", "security": "सिक्योरिटी",
    "create": "क्रिएट", "delete": "डिलीट", "edit": "एडिट", "add": "ऐड", "remove": "रिमूव",
    "save": "सेव", "upload": "अपलोड", "download": "डाउनलोड", "export": "एक्सपोर्ट", "import": "इम्पोर्ट",
    "print": "प्रिंट", "enroll": "एनरोल", "register": "रजिस्टर", "use": "यूज़", "analytics": "एनालिटिक्स",
    "performance": "परफॉर्मेंस", "audio": "ऑडियो", "video": "वीडियो", "recording": "रिकॉर्डिंग",
    "transcript": "ट्रांसक्रिप्ट", "summary": "समरी", "model": "मॉडल", "branch": "ब्रांच",
    "branches": "ब्रांचेस", "utilization": "यूटिलाइज़ेशन", "consumption": "कंज़म्पशन",
}

# One accidental non-Devanagari letter would poison every Hindi transcript: verify at import.
SEED_GLOSSARY = {k: v for k, v in SEED_GLOSSARY.items() if _DEVANAGARI_ONLY_RE.match(v)}


def is_valid_transliteration(english: str, devanagari: str) -> bool:
    """A usable Devanagari spelling: Devanagari letters only, and of a plausible length."""
    value = (devanagari or "").strip()
    if not value or not _DEVANAGARI_ONLY_RE.match(value):
        return False
    return len(value) <= 4 * len(english) + 4


def pluralize(devanagari_singular: str) -> str:
    """English plural -s on a transliterated word: मॉड्यूल -> मॉड्यूल्स, कंपनी -> कंपनीज़."""
    if _DEVANAGARI_CONSONANT_RE.search(devanagari_singular):
        return devanagari_singular + "्स"
    return devanagari_singular + "ज़"


class LearnedGlossary:
    """Transliterations produced by the local model, kept on disk so each word is asked only once."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self._words: Optional[Dict[str, str]] = None

    def _load(self) -> Dict[str, str]:
        if self._words is None:
            words: Dict[str, str] = {}
            try:
                if self.path.is_file():
                    raw = json.loads(self.path.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        words = {
                            str(k).lower(): str(v) for k, v in raw.items()
                            if is_valid_transliteration(str(k), str(v))
                        }
            except Exception:
                words = {}
            self._words = words
        return self._words

    def get(self, word: str) -> Optional[str]:
        with self._lock:
            return self._load().get(word.lower())

    def add_many(self, pairs: Dict[str, str]) -> None:
        if not pairs:
            return
        with self._lock:
            words = self._load()
            words.update({k.lower(): v for k, v in pairs.items()})
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.path.with_suffix(".tmp")
                tmp.write_text(json.dumps(words, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
                tmp.replace(self.path)
            except Exception as e:
                print(f"[Glossary] Could not save learned transliterations: {e}")


def lookup(word: str, learned: Optional[LearnedGlossary] = None) -> Optional[str]:
    """Devanagari spelling of an English word from the built-in and learned lists, else None."""
    low = word.lower().replace("’", "'")
    hit = SEED_GLOSSARY.get(low) or (learned.get(low) if learned else None)
    if hit:
        return hit
    if "-" in low:
        parts = [lookup(p, learned) for p in low.split("-")]
        if all(parts):
            return "-".join(parts)
    if low.endswith("'s") and len(low) > 3:
        base = lookup(low[:-2], learned)
        if base:
            return pluralize(base)
    if low.endswith("s") and not low.endswith("ss") and len(low) > 3:
        base = SEED_GLOSSARY.get(low[:-1]) or (learned.get(low[:-1]) if learned else None)
        if base:
            return pluralize(base)
    return None
