from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

from anaram.config import DEFAULT_DATA_DIR
from anaram.en_fa import get_name_index, translate

from anaram.normalize import FA_LETTERS, fa_word_regex, normalize_dari, shamsi_range

# Persian/Arabic-Indic digit normalization to ASCII for reliable date parsing
_DIGIT_TRANS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")

_MONTH_PATTERNS: List[Tuple[int, str, str, Tuple[str, ...]]] = [
    (1, "January", "جنوری", ("january", "jan", "جنوری", "ژانویه")),
    (2, "February", "فبروری", ("february", "feb", "فبروری", "فوریه")),
    (3, "March", "مارچ", ("march", "mar", "مارچ", "مارس")),
    (4, "April", "اپریل", ("april", "apr", "اپریل", "آوریل")),
    (5, "May", "می", ("may", "می", "مه")),
    (6, "June", "جون", ("june", "jun", "جون", "ژوئن")),
    (7, "July", "جولای", ("july", "jul", "جولای", "ژوئیه")),
    (8, "August", "اگست", ("august", "aug", "اگست", "آگست", "اوت")),
    (9, "September", "سپتمبر", ("september", "sep", "sept", "سپتمبر", "سپتامبر")),
    (10, "October", "اکتوبر", ("october", "oct", "اکتوبر", "اکتبر")),
    (11, "November", "نومبر", ("november", "nov", "نومبر", "نوامبر")),
    (12, "December", "دسمبر", ("december", "dec", "دسمبر", "دسامبر")),
]

_DAYS_IN_MONTH = {1: 31, 2: 29, 3: 31, 4: 30, 5: 31, 6: 30, 7: 31, 8: 31, 9: 30, 10: 31, 11: 30, 12: 31}

# Forms that mean the same thing. Used for COUNTING, so nothing related-but-different belongs here
# («انفجار» is not «حمله»; «زنان» is not «دختران»).
TERM_FORMS: Dict[str, List[str]] = {
    "انتحاری": ["انتحاری"],
    "حمله": ["حمله", "حملات"],
    "انفجار": ["انفجار", "انفجارات"],
    "ترور": ["ترور", "ترورهای هدفمند", "قتل‌های هدفمند"],
    "پروژه": ["پروژه", "پروژه‌های انکشافی"],
    "وزارت مالیه": ["وزارت مالیه"],
    "تحصیل دختران": ["تحصیل دختران", "آموزش دختران", "تعلیم دختران", "مکاتب دخترانه", "مکتب دخترانه", "مکاتب دختران", "مکتب دختران"],
    "پوهنتون": ["پوهنتون", "دانشگاه"],
    "مکتب": ["مکتب", "مکاتب"],
    "معارف": ["معارف", "آموزش", "تعلیم و تربیه"],
    "خشکسالی": ["خشکسالی", "خشک‌سالی"],
    "زلزله": ["زلزله", "زمین‌لرزه"],
    "سیلاب": ["سیلاب", "سیل"],
    "مهاجرین": ["مهاجرین", "مهاجران", "پناهجویان", "پناه‌جویان", "پناهندگان"],
    "اقتصاد": ["اقتصاد", "اقتصادی"],
    "صلح": ["صلح"],
    "مذاکرات صلح": ["مذاکرات صلح", "گفتگوهای صلح", "گفت‌وگوهای صلح", "روند صلح", "پروسه صلح"],
    "انتخابات": ["انتخابات"],
    "خبرنگاران": ["خبرنگار", "خبرنگاران", "ژورنالیست", "ژورنالیستان"],
    "تظاهرات": ["تظاهرات", "مظاهره", "راهپیمایی"],
    "صحت": ["صحت", "صحی"],
    "کرونا": ["کرونا", "کووید"],
    "پولیو": ["پولیو"],
    "داعش": ["داعش"],
    "تلفات": ["تلفات"],
    "فساد": ["فساد"],
    "مواد مخدر": ["مواد مخدر"],
}


def term_forms(term: str) -> List[str]:
    """Equivalent spellings/synonyms of a term for counting."""
    norm = normalize_dari(term or "").strip()
    if not norm:
        return []
    if norm in TERM_FORMS:
        return list(TERM_FORMS[norm])
    for forms in TERM_FORMS.values():
        if norm in forms:
            return list(forms)
    return [norm]


EN_TO_AFGHAN_PERSIAN: Dict[str, str] = {
    # Multi-word phrases first (highest specificity)
    "suicide attacks": "انتحاری",
    "suicide attack": "انتحاری",
    "sucide attacks": "انتحاری",
    "sucide attack": "انتحاری",
    "suicide bombings": "انتحاری",
    "suicide bombing": "انتحاری",
    "sucide bombings": "انتحاری",
    "sucide bombing": "انتحاری",
    "weekly cabinet": "کابینه",
    "cabinet meeting": "کابینه",
    "ministry of finance": "وزارت مالیه",
        "development projects": "پروژه",
    "development project": "پروژه",
    "high peace council": "شورای عالی صلح",
    "hezb-e islami": "حزب اسلامی",
    "hezb islami": "حزب اسلامی",
    "girls education": "تحصیل دختران",
    "girls' education": "تحصیل دختران",
    "girl education": "تحصیل دختران",
    "female education": "تحصیل دختران",
    "girls school": "تحصیل دختران",
    "girls schools": "تحصیل دختران",
    "female journalists": "خبرنگاران زن",
    "food rations": "اعاشه",
    "student food": "اعاشه",
    "dengue fever": "تب دنگی",
    "gas company": "شرکت گاز",
    "women rights": "حقوق زنان",
    "women's rights": "حقوق زنان",
    "press freedom": "آزادی بیان",
    "humanitarian crisis": "بشردوستانه",
    "humanitarian aid": "بشردوستانه",
    "peace negotiation": "مذاکرات صلح",
    "peace negotiations": "مذاکرات صلح",
    "peace agreement": "توافقنامه صلح",
    "peace talks": "مذاکرات صلح",
    "terrorist attack": "حمله",
    "terrorist attacks": "حمله",
    "targeted killings": "ترور",
    "targeted killing": "ترور",
    # Single words (singular + plural + common typos)
    "suicide": "انتحاری",
    "sucide": "انتحاری",
    "cabinet": "کابینه",
    "projects": "پروژه",
    "project": "پروژه",
    "attacks": "حمله",
    "attack": "حمله",
    "explosions": "انفجار",
    "explosion": "انفجار",
    "bombings": "انفجار",
    "bombing": "انفجار",
    "blasts": "انفجار",
    "blast": "انفجار",
    "assassinations": "ترور",
    "assassination": "ترور",
    "killings": "ترور",
    "killing": "ترور",
    "casualties": "تلفات",
    "droughts": "خشکسالی",
    "drought": "خشکسالی",
    "earthquakes": "زلزله",
    "earthquake": "زلزله",
    "floods": "سیلاب",
    "flood": "سیلاب",
    "education": "معارف",
    "universities": "پوهنتون",
    "university": "پوهنتون",
    "schools": "مکتب",
    "school": "مکتب",
    "women": "زنان",
    "girls": "دختران",
    "economy": "اقتصاد",
    "economic": "اقتصاد",
    "poverty": "فقر",
    "refugees": "مهاجرین",
    "refugee": "مهاجرین",
    "migrants": "مهاجرین",
    "migrant": "مهاجرین",
    "migration": "مهاجرین",
    "deportation": "اخراج مهاجران",
    "peace": "صلح",
    "elections": "انتخابات",
    "election": "انتخابات",
    "health": "صحت",
    "humanitarian": "بشردوستانه",
    "taliban": "طالبان",
    "isis": "داعش",
    "daesh": "داعش",
    "iskp": "داعش",
    "journalists": "خبرنگاران",
    "journalist": "خبرنگاران",
    "protests": "تظاهرات",
    "protest": "تظاهرات",
    "banking": "بانک",
    "currency": "افغانی",
    "pakistan": "پاکستان",
    "iran": "ایران",
    # High-signal Afghan actors & entities for English->Persian FTS/dense recall
    "ghani": "غنی",
    "hekmatyar": "حکمتیار",
    "karzai": "کرزی",
    "alipour": "علی‌پور",
    "cricket": "کریکت",
    "japan": "جاپان",
    "japanese": "جاپان",
    "dengue": "دنگی",
    "fire": "آتش‌سوزی",
    "gas": "گاز",
    "beard": "ریش",
    "rations": "اعاشه",
    "arresting": "بازداشت",
    "arrest": "بازداشت",
    "ambassador": "سفیر",
}

_FOREIGN_QUERY_CUES = (
    "trump", "iran", "gaza", "israel", "palestine", "ukraine", "russia", "middle east",
    "syria", "lebanon", "yemen", "sudan", "china", "europe", "united states", "us election",
    "ترامپ", "ایران", "غزه", "اسرائیل", "فلسطین", "اوکراین", "روسیه", "خاورمیانه", "سوریه", "لبنان",
)

_AFGHAN_GEO_QUERY_CUES = (
    "afghanistan", "afghainstan", "afghan", "kabul", "herat", "kandahar", "qandahar", "balkh", "mazar",
    "nangarhar", "jalalabad", "bamyan", "ghazni", "helmand", "kunduz", "badakhshan", "ghor", "panjshir",
    "daikundi", "daykundi", "nuristan", "nooristan", "khost", "paktia", "paktika", "baghlan", "takhar",
    "افغانستان", "کابل", "هرات", "کندهار", "قندهار", "بلخ", "مزار", "ننگرهار", "بامیان", "غزنی",
    "هلمند", "کندز", "قندوز", "بدخشان", "غور", "پنجشیر", "دایکندی", "نورستان", "پکتیا", "پکتیکا", "خوست",
)

# Core Afghan location pattern used to exclude unrelated world-news articles when user asks about Afghanistan
AFGHAN_SCOPE_REGEX = fa_word_regex(
    r"(?:افغانستان|کابل|هرات|کندهار|قندهار|بلخ|مزارشریف|ننگرهار|جلال‌آباد|بامیان|غزنی|"
    r"هلمند|کندز|قندوز|بدخشان|غور|پنجشیر|پکتیا|پکتیکا|خوست|لوگر|میدان وردک|پروان|کاپیسا|"
    r"لغمان|کنر|نورستان|تخار|بغلان|سمنگان|جوزجان|سرپل|فاریاب|بادغیس|فراه|نیمروز|ارزگان|"
    r"زابل|دایکندی|طالبان|پوهنتون|ولسوالی|ولایت)"
)

_OUTLET_PATTERNS: Dict[str, Tuple[str, ...]] = {
    "etilaatroz": ("etilaatroz", "اطلاعات روز"),
    "hashte_subh": ("8am", "hasht-e subh", "hashte subh", "hasht e subh", "8صبح", "8 صبح", "هشت صبح"),
    "pajhwok_dari": ("pajhwok", "پژواک"),
    "azadi_radio": ("radio azadi", "azadi radio", "رادیو آزادی"),
    "bbc_dari": ("bbc persian", "bbc", "بی‌بی‌سی", "بی بی سی"),
    "tolonews_dari": ("tolonews", "tolo news", "طلوع‌نیوز", "طلوع نیوز"),
    "afghanistan_intl": ("afghanistan international", "afintl", "افغانستان اینترنشنال"),
}

_PROVINCE_PATTERNS: List[Tuple[str, str, Tuple[str, ...]]] = [
    ("Kabul", "کابل", ("kabul", "کابل")),
    ("Herat", "هرات", ("herat", "hirat", "هرات")),
    ("Kandahar", "قندهار", ("kandahar", "qandahar", "kandhar", "قندهار", "کندهار")),
    ("Balkh", "بلخ", ("balkh", "mazar", "mazar-e-sharif", "mazar-i-sharif", "mazar e sharif", "بلخ", "مزارشریف", "مزار شریف")),
    ("Nangarhar", "ننگرهار", ("nangarhar", "ningarhar", "nangrahar", "jalalabad", "ننگرهار", "جلال‌آباد", "جلال آباد")),
    ("Bamyan", "بامیان", ("bamyan", "bamiyan", "bamian", "بامیان")),
    ("Ghor", "غور", ("ghor", "ghowr", "غور")),
    ("Daikundi", "دایکندی", ("daikundi", "daykundi", "dai kundi", "daikondi", "دایکندی")),
    ("Badakhshan", "بدخشان", ("badakhshan", "badakshan", "بدخشان")),
    ("Ghazni", "غزنی", ("ghazni", "ghazna", "غزنی")),
    ("Helmand", "هلمند", ("helmand", "hilmand", "helmund", "هلمند")),
    ("Kunduz", "کندز", ("kunduz", "qonduz", "qondoz", "konduz", "kundoz", "qunduz", "کندز", "قندوز", "کندوز")),
    ("Panjshir", "پنجشیر", ("panjshir", "پنجشیر")),
    ("Nuristan", "نورستان", ("nuristan", "nooristan", "نورستان")),
    ("Baghlan", "بغلان", ("baghlan", "بغلان")),
    ("Takhar", "تخار", ("takhar", "تخار")),
    ("Farah", "فراه", ("farah", "فراه")),
    ("Khost", "خوست", ("khost", "خوست")),
    ("Paktia", "پکتیا", ("paktia", "paktya", "پکتیا")),
    ("Paktika", "پکتیکا", ("paktika", "پکتیکا")),
    ("Faryab", "فاریاب", ("faryab", "فاریاب")),
    ("Badghis", "بادغیس", ("badghis", "بادغیس")),
    ("Nimroz", "نیمروز", ("nimroz", "nimruz", "نیمروز")),
    ("Parwan", "پروان", ("parwan", "parvan", "پروان")),
    ("Logar", "لوگر", ("logar", "لوگر")),
    ("Wardak", "میدان وردک", ("wardak", "maidan wardak", "میدان وردک", "وردک")),
    ("Kunar", "کنر", ("kunar", "کنر")),
    ("Laghman", "لغمان", ("laghman", "لغمان")),
    ("Kapisa", "کاپیسا", ("kapisa", "کاپیسا")),
    ("Jowzjan", "جوزجان", ("jowzjan", "jawzjan", "jozjan", "جوزجان")),
    ("Samangan", "سمنگان", ("samangan", "سمنگان")),
    ("Sar-e Pol", "سرپل", ("sar-e pol", "sari pul", "sar-i-pul", "saripul", "سرپل")),
    ("Uruzgan", "ارزگان", ("uruzgan", "oruzgan", "urozgan", "ارزگان")),
    ("Zabul", "زابل", ("zabul", "زابل")),
]


def normalize_digits(text: str) -> str:
    return (text or "").translate(_DIGIT_TRANS)


def _has_word(text: str, low: str, alias: str) -> bool:
    if alias.isascii():
        return re.search(rf"(?<![a-z]){re.escape(alias)}(?![a-z])", low) is not None
    return re.search(fa_word_regex(re.escape(alias)), text) is not None


def find_outlets(question: str) -> List[str]:
    q = normalize_dari(question or "")
    return [k for k, al in _OUTLET_PATTERNS.items() if any(_has_word(q, q.lower(), a) for a in al)]


def extract_outlet_filter(question: str) -> Optional[str]:
    """Return single outlet key if the question explicitly names exactly one outlet."""
    found = find_outlets(question)
    return found[0] if len(found) == 1 else None


def find_provinces(question: str) -> List[Tuple[str, str]]:
    q = normalize_dari(question or "")
    return [(en, fa) for en, fa, al in _PROVINCE_PATTERNS if any(_has_word(q, q.lower(), a) for a in al)]


def extract_province_filter(question: str) -> Optional[Tuple[str, str]]:
    """Return (en_name, fa_name) when the question specifically targets a single Afghan province."""
    found = find_provinces(question)
    return found[0] if len(found) == 1 else None


# Shamsi months. Several are everyday words («اسد», «میزان», «سرطان»=cancer), so they only count next to a year or «ماه/برج».
_SHAMSI_MONTHS: List[Tuple[int, Tuple[str, ...]]] = [
    (1, ("حمل", "hamal", "فروردین")), (2, ("ثور", "sawr", "saur", "اردیبهشت")), (3, ("جوزا", "jawza", "خرداد")), (4, ("سرطان", "saratan", "تیر")),
    (5, ("اسد", "asad", "مرداد")), (6, ("سنبله", "sunbula", "شهریور")), (7, ("میزان", "mizan", "مهر")), (8, ("عقرب", "aqrab", "آبان")),
    (9, ("قوس", "qaws", "آذر")), (10, ("جدی", "jadi", "دی")), (11, ("دلو", "dalw", "بهمن")), (12, ("حوت", "hut", "اسفند")),
]


def _shamsi_filter(q: str) -> Optional[Dict[str, Any]]:
    ys = [int(y) for y in re.findall(r"(?<!\d)(13[89]\d|140\d|141\d)(?!\d)", q)]
    if not ys:
        return None
    low = q.lower()
    for num, names in _SHAMSI_MONTHS:
        for nm in names:
            if re.search(rf"(?:^|[^{FA_LETTERS}a-z]){nm}(?:[\s‌]*(?:ماه|سال))*\s*,?\s*{ys[0]}", low):
                s, e = shamsi_range(ys[0], num, num)
                return _range(s, e, f"{_SHAMSI_MONTHS[num-1][1][0]} {ys[0]}", month=True)
    y1, y2 = min(ys[:2]), max(ys[:2])
    s, e = shamsi_range(y1)[0], shamsi_range(y2)[1]
    return _range(s, e, str(y1) if y1 == y2 else f"{y1}–{y2}")


def _day_filter(q: str, low: str) -> Optional[Dict[str, Any]]:
    """One exact day: «۲ نوامبر ۲۰۲۶», "November 2, 2026", "2026-11-02", «۱۵ اسد ۱۴۰۰», "1400/5/24"."""
    import datetime as dt

    from anaram.normalize import shamsi_to_gregorian

    def one(d: "dt.date", label: str) -> Dict[str, Any]:
        out = _range(d, d, label, month=True)
        out.update(day=True, year=d.year)
        return out

    try:
        m = re.search(r"(?<!\d)(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?!\d)", q)
        if m:
            y, mo, d = map(int, m.groups())
            return one(dt.date(y, mo, d) if y > 1700 else shamsi_to_gregorian(y, mo, d), m.group(0))
        # Day first, as written in Afghanistan and Europe: 2.11.2017, 2/11/2017, ۲-۱۱-۲۰۱۷, 24/5/1400. Month first only when nothing else fits (11/23/2017).
        m = re.search(r"(?<![\d.])(\d{1,2})\s?[-/.]\s?(\d{1,2})\s?[-/.]\s?(\d{4})(?!\d)", q)
        if m:
            d, mo, y = map(int, m.groups())
            if mo > 12 >= d:
                d, mo = mo, d
            if y > 1700:
                label = f"{d} {next(fa for num, _, fa, _ in _MONTH_PATTERNS if num == mo)} {y}" if 1 <= mo <= 12 else m.group(0)
                return one(dt.date(y, mo, d), label)
            if 1300 <= y <= 1450:
                return one(shamsi_to_gregorian(y, mo, d), f"{d} {_SHAMSI_MONTHS[mo - 1][1][0]} {y}" if 1 <= mo <= 12 else m.group(0))
        for num, en, fa, aliases in _MONTH_PATTERNS:
            for al in aliases:
                a = re.escape(al)
                m = re.search(rf"(?<!\d)(\d{{1,2}})(?:st|nd|rd|th|م|ام)?\s+(?:of\s+|ماه\s+)?{a}\s*(?:ماه|سال|,|،)*\s*(\d{{4}})(?!\d)", low) or (
                    re.search(rf"\b{a}\s+(\d{{1,2}})(?:st|nd|rd|th)?\s*,?\s+(\d{{4}})(?!\d)", low) if al.isascii() else None)
                if m:
                    d = dt.date(int(m.group(2)), num, int(m.group(1)))
                    return one(d, f"{d.day} {fa} {d.year}")
        for num, names in _SHAMSI_MONTHS:
            for nm in names:
                m = re.search(rf"(?<!\d)(\d{{1,2}})(?:م|ام)?\s+(?:ماه\s+)?{nm}\s*(?:ماه|سال|,|،)*\s*(1[34]\d\d)(?!\d)", low)
                if m:
                    return one(shamsi_to_gregorian(int(m.group(2)), num, int(m.group(1))), f"{m.group(1)} {_SHAMSI_MONTHS[num - 1][1][0]} {m.group(2)}")
    except ValueError:  # 31 November and the like
        return None
    return None


_COUNT_WORDS = {w: i for i, w in enumerate("one two three four five six seven eight nine ten eleven twelve".split(), 1)}
_COUNT_WORDS.update({w: i for i, w in enumerate("یک دو سه چهار پنج شش هفت هشت نه ده یازده دوازده".split(), 1)}, few=3, several=3, couple=2, چند=3)
_N = "|".join(sorted(_COUNT_WORDS, key=len, reverse=True))


def _span_filter(low: str) -> Optional[Dict[str, Any]]:
    """Periods that end today: "the past five years", «در سه سال اخیر», "since the fall of the republic", "currently"."""
    import datetime as dt

    today = dt.date.today()

    def back(n: int, unit: str) -> "dt.date":
        if unit == "y":
            return today.replace(year=today.year - n, day=min(today.day, 28))
        return today - dt.timedelta(days=n * {"m": 30, "w": 7, "d": 1}[unit])

    m = re.search(rf"\b(?:last|past|previous|recent)\s+(?:a\s+)?(\d{{1,2}}|{_N})\s+(?:of\s+)?(year|month|week|day|decade)s?\b", low)
    unit = m.group(2) if m else None
    if not m:
        m = re.search(rf"(?<![{FA_LETTERS}\d])(\d{{1,2}}|{_N})\s*(سال|ماه|هفته|روز|دهه)\s*(?:ی\s*)?(?:گذشته|اخیر|پسین|پیش تا)", low)
        unit = {"سال": "year", "ماه": "month", "هفته": "week", "روز": "day", "دهه": "decade"}[m.group(2)] if m else None
    if m:
        n = int(m.group(1)) if m.group(1).isdigit() else _COUNT_WORDS[m.group(1)]
        if unit == "decade":
            n, unit = n * 10, "year"
        fa = {"year": "سال", "month": "ماه", "week": "هفته", "day": "روز"}[unit]
        if 0 < n <= 40:
            return _range(back(n, unit[0]), today, f"{n} {fa} گذشته", month=unit != "year")
    if re.search(r"\b(last|past) decade\b|دهه (گذشته|اخیر)", low):
        return _range(back(10, "y"), today, "ده سال گذشته")
    if re.search(r"\b(in |over )?(the )?(recent|last few|past few) years\b|سال[\u200c ]?های (اخیر|پسین|گذشته)", low):
        return _range(back(3, "y"), today, "سال‌های اخیر")
    if re.search(r"\b(since|after|following|under)\b.{0,40}\b(fall|collapse) of (the )?(republic|kabul|government)|\b(since|after|following)\b.{0,25}\btaliban('s)?\b.{0,25}\b(takeover|return|came|took|rule|seized)|\bunder (the )?taliban( rule|'s rule)?\b"
                 r"|(پس از|بعد از|از زمان|زیر|تحت|در) .{0,25}(سقوط (جمهوری|جمهوریت|نظام|کابل|حکومت)|(بازگشت|تسلط|روی کار آمدن|به قدرت رسیدن|حاکمیت|حکومت|سلطه|کنترل) (دوباره )?(گروه )?طالبان)", low):
        return _range(dt.date(2021, 8, 15), today, "پس از ۲۴ اسد ۱۴۰۰")
    if re.search(r"\b(currently|nowadays|these days|at present|at the moment|right now|current (situation|state|condition|status))\b|در حال حاضر|هم[\u200c ]?اکنون|اکنون|این روزها|وضعیت (فعلی|کنونی)|شرایط (فعلی|کنونی)|\b(recently|lately)\b|اخیرا", low):
        return {**_range(back(2, "y"), today, "دو سال گذشته"), "now": True}
    return None


_CHANGE_RE = re.compile(
    r"\bhow (has|have|had|did|is|are)\b.{0,160}\b(develop|chang|evolv|improv|worsen|deteriorat|progress|shift)"
    r"|\b(development|evolution|changes?) (of|in|to)\b.{0,120}\b(over|since|during|past|last|between|years)\b"
    r"|(چگونه|چطور|چه|چقدر).{0,80}(تغییر|تحول|دگرگون|انکشاف|پیشرفت|بهتر شده|بدتر شده)|(تحول|تغییر|تغییرات|سیر|انکشاف|دگرگونی).{0,90}(چگونه|چطور|چه)", re.I)


def asks_about_change(question: str) -> bool:
    """"How has X developed over the past five years?" needs reports from the whole period, not the five closest ones."""
    return bool(_CHANGE_RE.search(re.sub(r"(?i)climate changes?|(تغییرات?|دگرگونی) (اقلیم|آب و هوا)\w*", " ", normalize_dari(question or ""))))


_PERIOD_WORDS = re.compile(
    rf"(?i)\b(over|in|during|within|for|throughout|across)?\s*(the\s+)?(last|past|previous|recent)\s+(a\s+)?((\d{{1,2}}|{_N})\s+)?(years?|months?|weeks?|days?|decades?)\b"
    r"|(پس از|بعد از|از زمان)\s+(سقوط|بازگشت|تسلط|حاکمیت)\s+(دوباره\s+)?(جمهوریت|جمهوری|نظام|کابل|حکومت|طالبان)"
    r"|\b(since|between|from|after|before|until|in)\s+((19|20)\d\d)(\s*(and|to|until|-|–)\s*((19|20)\d\d|today|now))?|\bsince\s+(the\s+)?(fall|collapse|return|takeover)\b.*"
    rf"|(در|طی|در طول|در جریان)?\s*((\d{{1,2}}|{_N})\s*(سال|ماه|هفته|دهه)\s*(گذشته|اخیر|پسین))|(در|طی)?\s*سال[‌ ]?های (اخیر|گذشته|پسین)|(از|پس از|بعد از)\s+(سال\s+)?(1[34]|20)\d\d(\s*(تا|به)\s*(سال\s+)?((1[34]|20)\d\d|امروز|اکنون|این سو|بعد))?")
_CHANGE_WORDS = re.compile(
    r"(?i)^\s*how\s+(much\s+)?(has|have|had|did|is|are)\b|\b(been\s+)?(develop|chang|evolv|improv|worsen|deteriorat|progress|shift)(e|ed|ing|es|s)?\b"
    r"|(چگونه|چطور|چقدر|چه)(\s+(تغییری|تغییراتی|تحولی|تغییر|تحول))?|(تغییر|تحول|دگرگون|انکشاف|پیشرفت)(\s+(کرده|کرد|یافته|یافت|نموده|داشته|شده))?|(?<![ء-ی])(است|اند|کرده‌اند|کرده|کرد|داشته)(?![ء-ی])")


def topic_of_change(question: str) -> str:
    """"How did poppy cultivation change over the last decade?" -> "poppy cultivation"; the rest only confuses the ranking."""
    q = normalize_digits(normalize_dari(question or ""))
    topic = re.sub(r"\s+", " ", _CHANGE_WORDS.sub(" ", _PERIOD_WORDS.sub(" ", q))).strip(" ?؟.,،")
    return topic if len(topic) >= 4 else question


def _relative_filter(low: str) -> Optional[Dict[str, Any]]:
    """Dates relative to today. A future period yields a window with no articles, so the caller says so."""
    import datetime as dt

    today = dt.date.today()
    first = today.replace(day=1)
    prev_last = first - dt.timedelta(days=1)
    rules = [
        (r"\b(tomorrow|next (week|month|year))\b|فردا|(هفته|ماه|سال) (آینده|بعد)", today + dt.timedelta(days=1), today + dt.timedelta(days=366), "آینده"),
        (r"\byesterday\b|دیروز", today - dt.timedelta(days=1), today - dt.timedelta(days=1), "دیروز"),
        (r"\b(last|past|this) week\b|هفته (گذشته|پیش|اخیر)|این هفته", today - dt.timedelta(days=7), today, "هفته گذشته"),
        (r"\blast month\b|ماه (گذشته|پیش)", prev_last.replace(day=1), prev_last, "ماه گذشته"),
        (r"\bthis month\b|این ماه", first, today, "این ماه"),
        (r"\blast year\b|سال (گذشته|پیش|پار)(?! ها)", dt.date(today.year - 1, 1, 1), dt.date(today.year - 1, 12, 31), "سال گذشته"),
        (r"\btoday\b|(?<![\w])امروز", today, today, "امروز"),
    ]
    for pat, s, e, label in rules:
        if re.search(pat, low):
            return _range(s, e, label, month=True)
    return None


def _range(s, e, label: str, month: bool = False) -> Dict[str, Any]:
    return {"year": None, "month": None, "date_prefix": None, "start_date": s.isoformat(), "end_date": e.isoformat(), "start_year": s.year, "end_year": e.year,
            "period_label_en": label, "period_label_fa": label, "shamsi": True, "narrow": month}


def _find_months_in_text(q: str, q_low: str) -> List[Tuple[int, str, str]]:
    found: List[Tuple[int, int, str, str]] = []
    for month_num, m_en, m_fa, aliases in _MONTH_PATTERNS:
        for alias in aliases:
            if alias.isascii():
                pat, hay = rf"\b{re.escape(alias)}\b", q_low
                if alias in ("may", "mar", "sep", "dec", "jan"):  # "may" is also a verb: needs a year next to it or a range
                    pat = rf"\b{alias}\b(?=\s*(?:of\s*)?(?:,\s*)?(?:19|20)\d\d|\s*(?:-|–|to|and|until)\s)|(?<=in ){alias}\b|(?<=- ){alias}\b|(?<=to ){alias}\b"
            elif alias in ("می", "مه"):  # also a verb prefix / "fog"
                pat, hay = rf"(?:ماه\s+{alias}(?![{FA_LETTERS}‌]))|(?:(?:^|\s){alias}(?=\s+(?:سال\s+)?(?:19|20)\d\d))", q
            else:
                pat, hay = fa_word_regex(re.escape(alias), suffixes=False), q
            m = re.search(pat, hay)
            if m:
                found.append((m.start(), month_num, m_en, m_fa))
                break
    found.sort(key=lambda x: x[0])
    return [(num, en, fa) for _, num, en, fa in found]


def extract_temporal_filter(question: str) -> Dict[str, Any]:
    """Parse exact month+year ('December of 2020'), month ranges ('May - August 2018'), year ranges, or any year (1990-2030)."""
    q = _ordinal_days(normalize_digits(normalize_dari(question or "")))
    q_low = q.lower()
    day = _day_filter(q, q_low)
    if day:
        return day
    years_found = [int(y) for y in re.findall(r"(?<!\d)(199\d|20[0-4]\d)(?!\d)", q)]
    if not years_found:
        sh = _shamsi_filter(q)
        if sh:
            return sh
        rel = _span_filter(q_low) or _relative_filter(q_low)
        if rel:
            return rel

    # 1. Explicit ISO YYYY-MM (e.g. 2020-12 or 2020/12)
    m_iso = re.search(r"\b(199\d|20[0-4]\d)[-/.](0?[1-9]|1[0-2])\b", q)
    if m_iso:
        year = int(m_iso.group(1))
        month = int(m_iso.group(2))
        m_en, m_fa = next((en, fa) for num, en, fa, _ in _MONTH_PATTERNS if num == month)
        prefix = f"{year:04d}-{month:02d}"
        last_day = _DAYS_IN_MONTH.get(month, 31)
        return {
            "year": year,
            "month": month,
            "date_prefix": prefix,
            "start_date": f"{prefix}-01",
            "end_date": f"{prefix}-{last_day:02d}",
            "start_year": year,
            "end_year": year,
            "period_label_en": f"{m_en} {year}",
            "period_label_fa": f"{m_fa} {year}",
        }

    # 2. Month range within a year (e.g. "summer of 2018 (may - august)", "March to June 2020")
    months_found = _find_months_in_text(q, q_low)
    if len(months_found) >= 2 and years_found:
        year = years_found[0]
        m1, en1, fa1 = months_found[0]
        m2, en2, fa2 = months_found[1]
        if m1 <= m2:
            last_day = _DAYS_IN_MONTH.get(m2, 31)
            return {
                "year": year,
                "month": None,
                "date_prefix": None,
                "start_date": f"{year:04d}-{m1:02d}-01",
                "end_date": f"{year:04d}-{m2:02d}-{last_day:02d}",
                "start_year": year,
                "end_year": year,
                "period_label_en": f"{en1}–{en2} {year}",
                "period_label_fa": f"{fa1} تا {fa2} {year}",
            }

    # 3. Single Month + Year (e.g. "December of 2020", "July 2019", "March 2016", "دسمبر ۲۰۲۰")
    if len(months_found) == 1 and years_found:
        year = years_found[0]
        month_num, m_en, m_fa = months_found[0]
        prefix = f"{year:04d}-{month_num:02d}"
        last_day = _DAYS_IN_MONTH.get(month_num, 31)
        return {
            "year": year,
            "month": month_num,
            "date_prefix": prefix,
            "start_date": f"{prefix}-01",
            "end_date": f"{prefix}-{last_day:02d}",
            "start_year": year,
            "end_year": year,
            "period_label_en": f"{m_en} {year}",
            "period_label_fa": f"{m_fa} {year}",
        }

    # 4. Year range (e.g. "2018 - 2021", "2018 to 2021", "از 2018 تا 2021")
    if len(years_found) >= 2:
        y1, y2 = min(years_found[0], years_found[1]), max(years_found[0], years_found[1])
        return {
            "year": None,
            "month": None,
            "date_prefix": None,
            "start_date": f"{y1:04d}-01-01",
            "end_date": f"{y2:04d}-12-31",
            "start_year": y1,
            "end_year": y2,
            "period_label_en": f"{y1}–{y2}",
            "period_label_fa": f"{y1}–{y2}",
        }

    # 5. Single year (including out-of-range years like 2001 or 2005!)
    if len(years_found) == 1:
        y = years_found[0]
        # "the 2004 constitution" names a thing; the question is not about news of 2004, which the archive does not have
        if y < 2014 and re.search(rf"\bthe {y} (?:\w+ ){{0,2}}(?:constitution|agreement|accords?|treaty|law|convention|conference)|(?:قانون|توافق|توافق‌نامه|موافقت‌نامه|پیمان|معاهده|کنفرانس|کنوانسیون)\S*(?: \S+){{0,2}} (?:سال )?{y}", q, re.I):
            return {"year": None, "month": None, "date_prefix": None, "start_date": None, "end_date": None, "start_year": None, "end_year": None}
        if any(k in q_low or k in q for k in ("before and after", "پیش و پس از", "قبل و بعد")):
            return {"year": None, "month": None, "date_prefix": None, "start_date": None, "end_date": None, "start_year": 2014, "end_year": 2026}
        if any(k in q_low or k in q for k in (f"since {y}", f"after {y}", f"از {y}", f"پس از {y}", f"بعد از {y}")):
            return {
                "year": None,
                "month": None,
                "date_prefix": None,
                "start_date": f"{y:04d}-01-01",
                "end_date": "2026-12-31",
                "start_year": y,
                "end_year": 2026,
                "period_label_en": f"{y}–2026",
                "period_label_fa": f"{y}–۲۰۲۶",
            }
        if any(k in q_low or k in q for k in (f"before {y}", f"until {y}", f"پیش از {y}", f"قبل از {y}", f"تا {y}")):
            return {
                "year": None,
                "month": None,
                "date_prefix": None,
                "start_date": "2000-01-01",
                "end_date": f"{y:04d}-12-31",
                "start_year": 2000,
                "end_year": y,
                "period_label_en": f"2014–{y}",
                "period_label_fa": f"۲۰۱۴–{y}",
            }
        return {
            "year": y,
            "month": None,
            "date_prefix": f"{y:04d}",
            "start_date": f"{y:04d}-01-01",
            "end_date": f"{y:04d}-12-31",
            "start_year": y,
            "end_year": y,
            "period_label_en": str(y),
            "period_label_fa": str(y),
        }

    return {"year": None, "month": None, "date_prefix": None, "start_date": None, "end_date": None, "start_year": None, "end_year": None}


def requires_afghanistan_scope(question: str) -> bool:
    """Return True when the user specifically asks about Afghanistan and NOT about foreign news (Iran/Trump/Gaza)."""
    q = normalize_dari(question or "")
    q_low = q.lower()
    if any(_has_word(q, q_low, k) for k in _FOREIGN_QUERY_CUES):
        return False
    return any(k in q_low or k in q for k in _AFGHAN_GEO_QUERY_CUES)


_FA_STOP = set("""در از به با برای که این آن را و یا تا بر هم نیز اما اگر چه چی چرا چگونه چطور کدام کی کجا چند چقدر چیست کیست کدام‌اند چه‌گونه است بود بودند شد شدند شده شده‌اند شده‌است
می‌شود می‌شوند می‌کند می‌کنند کرد کردند کرده کرده‌اند گفت گفتند گفته گفته‌اند می‌گوید می‌گویند دارد دارند داشت داشتند باشد خواهد هست هستند نیست رخ داد دادند داده می‌دهد می‌دهند خواست خواستند
من ما شما او آنان آنها آن‌ها خود یک دو همه هر هیچ بسیار خیلی پس پیش قبل بعد بین میان درباره مورد دربارهٔ طبق گزارش گزارش‌ها گزارش‌های خبر خبرها خبرهای اخبار رسانه رسانه‌ها رسانه‌های
روزنامه مقاله مقالات پوشش پوشش‌ها آرشیف افغانستان ولایت ولایت‌ها سال سال‌های ماه روز هفته امروز دیروز دوره زمان مهم مهم‌ترین اصلی رویداد رویدادها رویدادهای اتفاق اتفاقات وضعیت بیشتر بیشترین مهمی تاریخ رخدادها رخدادهای رخداد حوادث حادثه‌ها حادثه‌های وقایع واقعه گذشته اخیر آینده امروز دیروز روی افتاده افتاد رخ‌داده رخداده تازه تازه‌ترین جدید جدیدترین کشور داخل طول جریان کل تمام تمامی لیست فهرست کن کنید لطفا لطفاً بگو بگویید
نشان بده بدهید بنویس بنویسید خلاصه جزئیات نام نوشته‌اند نوشته نوشت خبری روند نمودار مقایسه تفاوت تعداد آمار بعدی تحلیلی یادداشت سیاستی جامع رسانه‌ای حمل ثور جوزا سنبله میزان عقرب قوس جدی دلو حوت""".split())


# Words that only ask for "the news of that time"; they stay searchable, but they are not a topic
_GENERIC_ASK = set("""اتفاقی اتفاقاتی اتفاق‌ها اتفاق‌های اتفاق‌هایی رویدادی رویدادهایی حادثه حادثه‌ای حوادثی واقعه‌ای رخدادی خبرهایی اخباری خبرهایش می‌افتاد می‌افتد بیفتد افتاده‌است رخ‌دادند رخ‌داده‌اند گذشت می‌گذشت پیش‌آمد آمد آمده نشر منتشر می‌دانید می‌دانی میدانی داری دارید بدهی بده معلومات اطلاعات مطلب مطالب موضوع موضوعات مهمترین مهم‌ترین‌ها بزرگ بزرگ‌ترین عمده عمده‌ترین داغ داغ‌ترین اصلی‌ترین کدام‌ها چی‌ها میان همان همین آنروز آن‌روز روزی شب صبح مورخ بتاریخ به‌تاریخ سرخط سرخط‌ها سرخط‌های تیتر تیترها تیترهای گپ گپ‌ها خبرهایی headline headlines biggest largest major key stories top latest took place going""".split())
_FA_ORDINALS = dict(zip("یکم دوم سوم چهارم پنجم ششم هفتم هشتم نهم دهم یازدهم دوازدهم سیزدهم چهاردهم پانزدهم شانزدهم هفدهم هجدهم نوزدهم بیستم بیست‌ویکم بیست‌ودوم بیست‌وسوم بیست‌وچهارم بیست‌وپنجم بیست‌وششم بیست‌وهفتم بیست‌وهشتم بیست‌ونهم سی‌ام سی‌ویکم".split(), range(1, 32)))
_FA_ORDINALS["اول"] = 1


def _ordinal_days(q: str) -> str:
    """«دوم نوامبر ۲۰۱۷» -> "2 نوامبر 2017" (only right before a month name)."""
    months = "|".join(re.escape(a) for a in [x for *_, al in _MONTH_PATTERNS for x in al if not x.isascii()] + [n for _, ns in _SHAMSI_MONTHS for n in ns if not n.isascii()])
    q = re.sub(r"(بیست|سی)[\s\u200c]*و[\s\u200c]*(?=[یدسچپشهن])", "\\1\u200cو", q)
    return re.sub(rf"(?<![{FA_LETTERS}\u200c])({'|'.join(sorted(_FA_ORDINALS, key=len, reverse=True))})\s+(?:ماه\s+)?(?=(?:{months})(?![{FA_LETTERS}]))", lambda m: f"{_FA_ORDINALS[m.group(1)]} ", q)


def _strip_scope(question: str) -> str:
    """Remove provinces, outlets, months and digits: what is left is what the question is about."""
    q = normalize_digits(normalize_dari(question or ""))
    for al in [a for _, _, x in _PROVINCE_PATTERNS for a in x] + [a for x in _OUTLET_PATTERNS.values() for a in x] + [a for *_, x in _MONTH_PATTERNS for a in x if a not in ("می", "مه")]:
        if al.isascii():
            q = re.sub(rf"(?i)(?<![a-z]){re.escape(al)}(?![a-z])", " ", q)
        else:
            q = re.sub(fa_word_regex(re.escape(al)), " ", q)
    q = re.sub(rf"(?<!\d)\d{{1,2}}\s+(?:{'|'.join(n for _, ns in _SHAMSI_MONTHS for n in ns)})(?=\s)", " ", q)
    return re.sub(r"\d+", " ", q)


def content_terms(question: str, data_dir: Optional[Path] = None) -> Dict[str, Any]:
    """The meaningful words of a question, as Persian search terms.

    persian: words already in Persian; translated: [(english, [persian forms])]; unresolved: English words with no match.
    """
    rest = _strip_scope(question)
    fa = [w for w in re.findall(rf"[{FA_LETTERS}\u200c]+", rest) if len(w) > 1 and w not in _FA_STOP]
    tr = translate(rest, get_name_index(data_dir or DEFAULT_DATA_DIR))
    return {"persian": fa, "translated": tr.content, "unresolved": tr.unresolved}


def is_broad_question(question: str) -> bool:
    """Only a place/period/outlet, no specific topic: «کندهار در سال ۲۰۱۹ چه خبر بود؟»"""
    c = content_terms(_ordinal_days(normalize_digits(normalize_dari(question or ""))))
    return not ([w for w in c["persian"] if w not in _GENERIC_ASK] or [w for w, _ in c["translated"] if w not in _GENERIC_ASK] or [w for w in c["unresolved"] if w not in _GENERIC_ASK])


@lru_cache(maxsize=2048)
def english_search_terms(text: str) -> List[Tuple[str, List[str]]]:
    """"girls education" -> [("girls", [دختران, دختر]), ("education", [آموزش, ...])]: an article must use one form of each. Empty for Persian text."""
    q = normalize_digits(normalize_dari(text or ""))
    if not re.search(r"[A-Za-z]{2,}", q):
        return []
    places = find_provinces(q)
    skip = {w for _, _, al in _PROVINCE_PATTERNS for a in al if a.isascii() for w in re.split(r"[\s-]", a)} if places else set()
    tr = translate(q, get_name_index(DEFAULT_DATA_DIR), skip=skip)
    out = [(en, [fa]) for en, fa in places]
    out += [(en, list(dict.fromkeys(f for form in forms for f in term_forms(form)))) for en, forms in tr.content if not (places and forms[0] == "افغانستان")]
    out += [(w, [w]) for w in re.findall(rf"[{FA_LETTERS}\u200c]{{2,}}", q)]
    out += [(w, [w]) for w in tr.unresolved]  # no Persian word known: look for it as it is
    return out or ([("Afghanistan", ["افغانستان"])] if re.search(r"(?i)afghan", q) else [])


def translate_query_to_afghan_persian(question: str) -> str:
    """Persian search text for a question in either language (archive vocabulary, no language model)."""
    q = normalize_digits(normalize_dari(question or ""))
    if not re.search(r"[A-Za-z]{2,}", q):
        return q
    persian = " ".join(re.findall(rf"[{FA_LETTERS}\u200c]+", q))
    places = [fa for _, fa in find_provinces(q)]
    if re.search(r"(?i)afgh", q):
        places.append("افغانستان")
    skip = {w for _, _, al in _PROVINCE_PATTERNS for a in al if a.isascii() for w in re.split(r"[\s-]", a)}
    tr = translate(q, get_name_index(DEFAULT_DATA_DIR), skip=skip)
    return " ".join(dict.fromkeys([x for x in [persian, *tr.primary, *places, *tr.alternates] if x])) or q
