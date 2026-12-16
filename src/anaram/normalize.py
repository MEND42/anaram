from __future__ import annotations

import datetime as dt
import hashlib
import re
from typing import Optional, Set

# Character normalization maps for Afghan Persian / Persian
_CHAR_MAP = str.maketrans(
    {
        "\u064a": "\u06cc",  # Arabic Yeh ي -> Persian Yeh ی
        "\u0649": "\u06cc",  # Alef Maksura ى -> ی
        "\u0643": "\u06a9",  # Arabic Kaf ك -> Persian Kaf ک
        "\u06c0": "\u0647\u200c\u06cc",  # Heh with Yeh above ۀ -> ه‌ی
        "\u0629": "\u0647",  # Teh Marbuta ة -> ه
        "\u0623": "\u0627",  # Alef with Hamza above أ -> ا
        "\u0625": "\u0627",  # Alef with Hamza below إ -> ا
        "\u0624": "\u0648",  # Waw with Hamza ؤ -> و
        "\u0640": "",        # Kashida / Tatweel ـ -> remove
        "\u200f": "",        # RLM
        "\u200e": "",        # LRM
        "\ufeff": "",        # BOM
        "\u00a0": " ",       # NBSP -> space
    }
)

_DIGIT_MAP = str.maketrans(
    "۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩",
    "01234567890123456789",
)

# Diacritics (Tashkeel) often inconsistent across web scrapes
_DIACRITICS_RE = re.compile(r"[\u064b-\u065f\u0670]")
_MULTI_ZWNJ_RE = re.compile(r"\u200c{2,}")
_SPACE_AROUND_ZWNJ_RE = re.compile(r"\s*\u200c\s*")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_PERSIAN_LETTER_RE = re.compile(r"[\u0600-\u06ff]")
_ASCII_LETTER_RE = re.compile(r"[A-Za-z]")
# Pashto-specific letters rarely/never used in Afghan Persian
_PASHTO_SPECIFIC_RE = re.compile(r"[ټډړږښګڼېۍځڅ]")

# Afghan Shamsi (Solar Hijri) months -> month number
AFGHAN_SHAMSI_MONTHS = {
    "حمل": 1,
    "ثور": 2,
    "جوزا": 3,
    "سرطان": 4,
    "اسد": 5,
    "سنبله": 6,
    "میزان": 7,
    "عقرب": 8,
    "قوس": 9,
    "جدی": 10,
    "دلو": 11,
    "حوت": 12,
    # Iranian Persian month names (for BBC Persian compatibility)
    "فروردین": 1,
    "اردیبهشت": 2,
    "خرداد": 3,
    "تیر": 4,
    "مرداد": 5,
    "شهریور": 6,
    "مهر": 7,
    "آبان": 8,
    "آذر": 9,
    "دی": 10,
    "بهمن": 11,
    "اسفند": 12,
}

AFGHAN_SHAMSI_NAMES = [
    "",
    "حمل",
    "ثور",
    "جوزا",
    "سرطان",
    "اسد",
    "سنبله",
    "میزان",
    "عقرب",
    "قوس",
    "جدی",
    "دلو",
    "حوت",
]


def normalize_digits(text: str) -> str:
    """Convert Persian and Arabic-Indic digits to ASCII digits."""
    return text.translate(_DIGIT_MAP)


def normalize_dari(text: str, ascii_digits: bool = True) -> str:
    """Normalize Afghan Persian text for clean NLP, deduplication, and model training."""
    if not text:
        return ""
    out = text.translate(_CHAR_MAP)
    out = _DIACRITICS_RE.sub("", out)
    if ascii_digits:
        out = out.translate(_DIGIT_MAP)
    out = out.replace("\r\n", "\n").replace("\r", "\n")
    out = _MULTI_ZWNJ_RE.sub("\u200c", out)
    # Remove stray ZWNJ directly adjacent to whitespace
    out = re.sub(r"(\s)\u200c+", r"\1", out)
    out = re.sub(r"\u200c+(\s)", r"\1", out)
    # Collapse spaces per line while preserving paragraph breaks
    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in out.split("\n")]
    out = "\n".join(lines)
    out = _MULTI_NEWLINE_RE.sub("\n\n", out)
    return out.strip()


def persian_script_ratio(text: str) -> float:
    """Return ratio of Perso-Arabic script characters among all alphabetic characters."""
    if not text:
        return 0.0
    fa = len(_PERSIAN_LETTER_RE.findall(text))
    en = len(_ASCII_LETTER_RE.findall(text))
    total = fa + en
    if total == 0:
        return 0.0
    return fa / total


def pashto_char_ratio(text: str) -> float:
    """Return ratio of Pashto-exclusive characters among Perso-Arabic characters."""
    if not text:
        return 0.0
    fa = len(_PERSIAN_LETTER_RE.findall(text))
    if fa == 0:
        return 0.0
    ps = len(_PASHTO_SPECIFIC_RE.findall(text))
    return ps / fa


def is_clean_dari(text: str, min_words: int = 35) -> bool:
    """Check whether extracted text is substantial, genuine Afghan Persian (not English/Pashto/junk)."""
    if not text:
        return False
    words = text.split()
    if len(words) < min_words:
        return False
    if persian_script_ratio(text) < 0.70:
        return False
    # Filter out Pashto articles (typically >2% Pashto-exclusive letters)
    if pashto_char_ratio(text) > 0.015:
        return False
    return True


def exact_content_hash(title: str, body: str) -> str:
    """Compute canonical SHA-256 fingerprint for exact deduplication."""
    canonical = re.sub(r"\s+", " ", f"{title} {body}").strip()
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def word_shingles(text: str, k: int = 3) -> Set[str]:
    """Return word k-shingles for near-duplicate and cross-outlet story clustering."""
    tokens = re.findall(r"[\u0600-\u06ff0-9]+", normalize_dari(text))
    if len(tokens) < k:
        return set(tokens)
    return {" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


def gregorian_to_shamsi(date_obj: dt.date) -> str:
    """Convert a Gregorian date to Afghan Shamsi (YYYY-MM-DD, e.g. 1396-03-10)."""
    gy, gm, gd = date_obj.year, date_obj.month, date_obj.day
    g_d_m = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]
    gy2 = gy + 1 if gm > 2 else gy
    days = (
        355666
        + (365 * gy)
        + ((gy2 + 3) // 4)
        - ((gy2 + 99) // 100)
        + ((gy2 + 399) // 400)
        + gd
        + g_d_m[gm - 1]
    )
    jy = -1595 + (33 * (days // 12053))
    days %= 12053
    jy += 4 * (days // 1461)
    days %= 1461
    if days > 365:
        jy += (days - 1) // 365
        days = (days - 1) % 365
    if days < 186:
        jm = 1 + (days // 31)
        jd = 1 + (days % 31)
    else:
        jm = 7 + ((days - 186) // 30)
        jd = 1 + ((days - 186) % 30)
    return f"{jy:04d}-{jm:02d}-{jd:02d}"


def parse_iso_date(value: Optional[str]) -> Optional[dt.date]:
    """Parse YYYY-MM-DD or YYYYMMDD timestamps into a date object."""
    if not value:
        return None
    clean = value.strip()
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})", clean)
    if m:
        try:
            return dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
    m = re.match(r"^(\d{4})(\d{2})(\d{2})", clean)
    if m:
        try:
            return dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
    return None


# --------------------------------------------------------------------------- whole-word matching
# Raw substring search counts «هرات» inside «تظاهرات», «سیل» inside «وسیله» and «ماین» inside «نماینده».
# Both Python `re` and DuckDB (RE2) accept the patterns below.
FA_LETTERS = "\u0621-\u064a\u066e-\u06d3\u06d5"
_FA_SUFFIX = "(?:\u200c?(?:هایی|های|ها|ای|ی|ان|گان|گی))?"


def fa_word_regex(pattern: str, suffixes: bool = True) -> str:
    """Wrap a regex so it only matches whole Persian words (plural and «ی» endings allowed)."""
    return f"(?:^|[^{FA_LETTERS}])(?:{pattern}){_FA_SUFFIX if suffixes else ''}(?:$|[^{FA_LETTERS}])"


def term_regex(*terms: str) -> str:
    """Whole-word regex for literal terms; spaces and half-spaces are interchangeable."""
    alts = []
    for term in terms:
        words = [re.escape(w) for w in re.split(r"[\s\u200c]+", normalize_dari(term)) if w]
        if words:
            alts.append("[\\s\u200c]*".join(words))
    return fa_word_regex("|".join(dict.fromkeys(alts)))


def sql_term_match(term: "str | list", *columns: str) -> str:
    """DuckDB condition: the term (or any form in a list) occurs as a whole word in any of `columns`."""
    forms = [term] if isinstance(term, str) else list(term)
    rx = term_regex(*forms).replace("'", "''")
    return "(" + " OR ".join(f"regexp_matches({c}, '{rx}')" for c in columns) + ")"


def shamsi_to_gregorian(year: int, month: int, day: int) -> dt.date:
    """Exact inverse of gregorian_to_shamsi."""
    target = f"{year:04d}-{month:02d}-{day:02d}"
    guess = dt.date(year + 621, 3, 21) + dt.timedelta(days=(month - 1) * 31 - max(0, month - 7) + day - 1)
    for delta in (0, -1, 1, -2, 2, -3, 3):
        d = guess + dt.timedelta(days=delta)
        if gregorian_to_shamsi(d) == target:
            return d
    raise ValueError(f"invalid Shamsi date {target}")


def shamsi_range(year: int, first_month: int = 1, last_month: int = 12) -> "tuple[dt.date, dt.date]":
    """First and last Gregorian day of a span of Shamsi months."""
    start = shamsi_to_gregorian(year, first_month, 1)
    nxt = shamsi_to_gregorian(year + 1, 1, 1) if last_month == 12 else shamsi_to_gregorian(year, last_month + 1, 1)
    return start, nxt - dt.timedelta(days=1)
