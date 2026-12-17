"""English answers for English questions.

The answer is first written and checked in Persian, the language of the sources. This module then puts that checked
answer into English and compares every line with the Persian: the same sources, the same numbers, the same months.
A line that fails twice stays in Persian, so a wrong number or date is never shown.
"""
from __future__ import annotations

import datetime as dt
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from anaram.answering import GUARD_PRIVATE_FA, GUARD_PROPAGANDA_FA, NEUTRAL_HEADER_FA
from anaram.normalize import FA_LETTERS, normalize_dari, normalize_digits, shamsi_range, shamsi_to_gregorian

_EN_WORDS = re.compile(
    r"\b(the|an?|of|in|on|at|to|for|from|with|about|between|after|before|since|and|or|what|who|whom|whose|when|where|which|why|how|is|are|was|were|did|does|do|has|have|had|can|"
    r"compare|show|find|list|tell|give|explain|summari[sz]e|write|timeline|trend|top|many|much)\b", re.I)


def question_language(question: str) -> str:
    """'en' or 'fa'. A Persian name inside an English sentence, or «BBC» inside a Persian one, does not change the language."""
    q = question or ""
    fa, en = len(re.findall(rf"[{FA_LETTERS}]{{2,}}", q)), len(re.findall(r"[A-Za-z]{2,}", q))
    if not en:
        return "fa"
    if not fa:
        return "en"
    outside = re.sub(r"[«\"“][^»\"”]*[»\"”]", " ", q)
    return "en" if _EN_WORDS.search(outside) and len(re.findall(rf"[{FA_LETTERS}]{{2,}}", outside)) <= len(re.findall(r"[A-Za-z]{2,}", outside)) else "fa"


# ------------------------------------------------------------------ dates and numbers
_SHAMSI = ("حمل", "ثور", "جوزا", "سرطان", "اسد", "سنبله", "میزان", "عقرب", "قوس", "جدی", "دلو", "حوت")
_FA_MONTHS = {"جنوری": 1, "فبروری": 2, "مارچ": 3, "اپریل": 4, "می": 5, "جون": 6, "جولای": 7, "اگست": 8, "سپتمبر": 9, "اکتوبر": 10, "نومبر": 11, "دسمبر": 12,
              "ژانویه": 1, "فوریه": 2, "مارس": 3, "آوریل": 4, "ژوئن": 6, "ژوئیه": 7, "اوت": 8, "آگست": 8, "سپتامبر": 9, "اکتبر": 10, "نوامبر": 11, "دسامبر": 12}
_EN_MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December")
_FA_NUM = {"صفر": 0, "سه": 3, "چهار": 4, "پنج": 5, "شش": 6, "هفت": 7, "هشت": 8, "نه": 9, "ده": 10, "یازده": 11, "دوازده": 12, "سیزده": 13, "چهارده": 14, "پانزده": 15, "شانزده": 16, "هفده": 17, "هجده": 18,
           "نوزده": 19, "بیست": 20, "سی": 30, "چهل": 40, "پنجاه": 50, "شصت": 60, "هفتاد": 70, "هشتاد": 80, "نود": 90, "صد": 100, "سوم": 3, "چهارم": 4, "پنجم": 5, "ششم": 6, "هفتم": 7, "هشتم": 8, "نهم": 9, "دهم": 10, "یازدهم": 11, "دوازدهم": 12, "سیزدهم": 13, "چهاردهم": 14, "پانزدهم": 15, "شانزدهم": 16, "هفدهم": 17, "هجدهم": 18, "نوزدهم": 19, "بیستم": 20}
_EN_NUM = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split())}
_EN_NUM.update(dict(twenty=20, thirty=30, forty=40, fifty=50, sixty=60, seventy=70, eighty=80, ninety=90, hundred=100, third=3, fourth=4, fifth=5, sixth=6, seventh=7, eighth=8, ninth=9, tenth=10, eleventh=11, twelfth=12))
_SCALE = {"هزار": 1e3, "میلیون": 1e6, "میلیارد": 1e9, "تریلیون": 1e12, "thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}
_CITE = re.compile(r"\[([\d۰-۹]{1,2})\]")


def with_gregorian(text: str) -> str:
    """«۲۴ اسد ۱۴۰۰» -> «15 اگست 2021»; «اسد ۱۴۰۰» -> «اسد 1400 (جولای-اگست 2021)»; «سال ۱۴۰۰» -> «سال 1400 (2021-2022)»."""
    t = normalize_digits(text)
    small = {"یک": 1, "دو": 2, **{w: v for w, v in _FA_NUM.items() if not w.endswith("م")}}  # «یک‌هزار و 677» -> «1 هزار و 677»
    t = re.sub(rf"(?<![{FA_LETTERS}\u200c])({'|'.join(sorted(small, key=len, reverse=True))})[\s\u200c]*(هزار|میلیون|میلیارد)(?![{FA_LETTERS}])", lambda m: f"{small[m.group(1)]} {m.group(2)}", t)
    months, names = "|".join(_SHAMSI), {v: k for k, v in reversed(list(_FA_MONTHS.items()))}

    def day(m: "re.Match[str]") -> str:
        try:
            d = shamsi_to_gregorian(int(m.group(3)), _SHAMSI.index(m.group(2)) + 1, int(m.group(1)))
        except ValueError:
            return m.group(0)
        return f"{d.day} {names[d.month]} {d.year}"

    def month(m: "re.Match[str]") -> str:
        n = _SHAMSI.index(m.group(1)) + 1
        a, b = shamsi_range(int(m.group(2)), n, n)
        return f"{m.group(0)} ({names[a.month]}-{names[b.month]} {b.year})"

    t = re.sub(rf"(?<!\d)(\d{{1,2}})\s+(?:ماه\s+)?({months})\s+(?:ماه\s+)?(?:سال\s+)?(1[34]\d\d)(?!\d)", day, t)
    t = re.sub(rf"(?<![{FA_LETTERS}\d])({months})\s+(?:ماه\s+)?(?:سال\s+)?(1[34]\d\d)(?!\d)", month, t)
    t = re.sub(r"(\d{1,2} [ء-ی]+ \d{4}) \(\1\)", r"\1", t)
    return re.sub(r"(?<![\d(])(سال\s+)?(?<![\d٬,.])(1[34]\d\d)(?!\s*[\d(٬,])(?=\D|$)", lambda m: f"{m.group(0)} ({int(m.group(2)) + 621}-{int(m.group(2)) + 622})" if m.group(1) else m.group(0), t)


def _facts(text: str, english: bool) -> Tuple[Set[float], Set[float], Set[int]]:
    """(numbers written in digits, all numbers including words, months)"""
    t = normalize_digits(_CITE.sub(" ", text)).replace("٬", ",").replace("٫", ".")
    if not english:
        t = normalize_dari(t)
    months: Set[int] = set()

    def iso(m: "re.Match[str]") -> str:
        months.add(int(m.group(2)))
        return f" {m.group(1)} {int(m.group(3))} "

    t = re.sub(r"(?<!\d)((?:19|20)\d\d)-(0[1-9]|1[0-2])-(\d\d)(?!\d)", iso, t)
    t = re.sub(r"(?<=\d)[,،](?=\d{3}(?!\d))", "", t)
    # «5 میلیون و 115 هزار و 875» and "5 million 115 thousand 875" are one number: 5115875
    mil, tho, link = ("million", "thousand", r"(?:\s*,)?\s*(?:and\s+)?") if english else ("میلیون", "هزار", r"\s*و\s*")
    t = re.sub(rf"(?<![\d.])(\d{{1,3}})\s*{mil}{link}(\d{{1,3}})\s*{tho}(?:{link}(\d{{1,3}})(?![\d.]))?", lambda m: str(int(m[1]) * 10**6 + int(m[2]) * 1000 + int(m[3] or 0)), t, flags=re.I)
    if not english:  # «هزار و 900» without a number before it is 1900
        t = re.sub(r"(?<![\dء-ی\u200c])(?<!\d )(?:یک[\s\u200c]*)?هزار و (\d{1,3})(?![\d.])", lambda m: str(1000 + int(m.group(1))), t)
    if english:
        for i, n in enumerate(_EN_MONTHS, 1):
            if re.search(rf"\b{n}\b" if n != "May" else r"\d\s+May\b|\bMay\s+(?:\d|of\b)|\b(?:in|of|by|late|early|mid|until|since|from|this|last|to)[\s-]+May\b", t):
                months.add(i)
        words = {v for w, v in _EN_NUM.items() if re.search(rf"\b{w}\b", t, re.I)}
        tens = {_EN_NUM[a.lower()] + _EN_NUM[b.lower()] for a, b in re.findall(r"\b(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)[- ](one|two|three|four|five|six|seven|eight|nine)\b", t, re.I)}
        scale = r"(thousand|million|billion|trillion)"
    else:
        for n, i in _FA_MONTHS.items():
            if re.search(rf"(?<![{FA_LETTERS}]){n}(?![{FA_LETTERS}‌])" if n != "می" else r"\d\s+می(?![ء-ی‌])|(?<![ء-ی])می\s+\d|(?:اول|یکم|دوم|سوم|چهارم|پنجم|ماه)\s+می(?![ء-ی‌])", t):
                months.add(i)
        word = lambda w: re.search(rf"(?<![{FA_LETTERS}‌]){w}(?![{FA_LETTERS}])", t)  # noqa: E731
        words = {v for w, v in _FA_NUM.items() if word(w)} | ({1, 2} if re.search(r"یک|دو|اول|دوم|نخست", t) else set())
        tens = {_FA_NUM[a] + {"یک": 1, "دو": 2}.get(b, _FA_NUM.get(b, 0)) for a, b in re.findall(r"(بیست|سی|چهل|پنجاه|شصت|هفتاد|هشتاد|نود)[\s\u200c]*و[\s\u200c]*(یک|دو|سه|چهار|پنج|شش|هفت|هشت|نه)", t)}
        scale = r"(هزار|میلیون|میلیارد|تریلیون)"
    digits: Set[float] = set()

    def scaled(m: "re.Match[str]") -> str:
        value = float(m.group(1)) * _SCALE[m.group(2).lower()]
        rest = re.match(r"\s*(?:و|and)\s*(\d{1,3})(?![\d.])(?!\s*(?:هزار|میلیون|thousand|million))", t[m.end():]) if not english and m.group(2) == "هزار" else None
        if rest:
            value += int(rest.group(1))
            used.append((m.end(), m.end() + rest.end()))
        digits.add(round(value, 3))
        return " " * len(m.group(0))

    used: List[Tuple[int, int]] = []
    out = re.sub(rf"(\d+(?:\.\d+)?)[\s‌-]*{scale}", scaled, t, flags=re.I)
    for a, b in used:
        out = out[:a] + " " * (b - a) + out[b:]
    digits |= {round(float(x), 3) for x in re.findall(r"\d+(?:\.\d+)?", out)}
    everything = digits | {float(x) for x in words | tens}
    for w, v in _SCALE.items():  # «سه هزار» / "three thousand"
        for x in list(words | tens):
            if w in t.lower():
                everything.add(float(x) * v)
    return digits, everything, months


# Institutions a translator may confuse: (Persian pattern, English name to use, pattern that counts as that name)
_NAMES: List[Tuple[str, str, str]] = [
    (r"(حفاظت|نجات|حمایت) (از )?(کودکان|اطفال)", "Save the Children", r"Save the Children"),
    (r"یونی\u200c?سف|صندوق (حمایت از )?(کودکان|اطفال) (سازمان )?ملل", "UNICEF", r"UNICEF"),
    (r"یوناما|هی[اأئ]ت معاونت (سازمان )?ملل|دفتر (نمایندگی )?(سیاسی )?(سازمان )?ملل|معاونت سازمان ملل", "UNAMA", r"UNAMA"),
    (r"یونسکو", "UNESCO", r"UNESCO"),
    (r"اوچا|هماهنگی (کمک|امور)", "OCHA", r"\bOCHA\b"),
    (r"برنامه (جهانی غذا|غذایی جهان|جهانی خوراک)|سازمان جهانی غذا", "World Food Programme", r"World Food Program|\bWFP\b"),
    (r"سازمان (صحی|جهانی صحت|صحی جهان|جهانی بهداشت|بهداشت جهانی)|صحی جهان", "World Health Organization", r"World Health Organi|\bWHO\b"),
    (r"کمیشنری|کمیساریای عالی|پناهندگان (سازمان )?ملل|امور (مهاجران|پناهنده)", "UNHCR", r"UNHCR|High Commissioner for Refugees"),
    (r"سازمان (بین\u200c?المللی|جهانی) مهاجرت", "International Organization for Migration", r"Organi[sz]ation for Migration|\bIOM\b"),
    (r"(دیده\u200c?بان|دیدبان) حقوق بشر", "Human Rights Watch", r"Human Rights Watch"),
    (r"عفو بین\u200c?الملل", "Amnesty International", r"Amnesty International"),
    (r"صلیب سرخ", "Red Cross", r"Red Cross|ICRC"),
    (r"هلال احمر|سره میاشت", "Red Crescent", r"Red Crescent"),
    (r"داکتران بدون مرز|پزشکان بدون مرز", "Doctors Without Borders", r"Doctors Without Borders|\bMSF\b"),
    (r"گزارشگران بدون مرز", "Reporters Without Borders", r"Reporters Without Borders|\bRSF\b"),
    (r"بانک جهانی", "World Bank", r"World Bank"),
    (r"صندوق بین\u200c?المللی پول", "International Monetary Fund", r"Monetary Fund|\bIMF\b"),
    (r"اتحادیه اروپا", "European Union", r"European Union|\bEU\b"),
    (r"(?<![ء-ی\u200c])ناتو(?![ء-ی])|اتلانتیک شمالی", "NATO", r"NATO"),
    (r"سیگا?ر|بازرس (ویژه|خاص)|سرمفتش", "SIGAR", r"SIGAR"),
    (r"سنتکام|فرماندهی مرکزی", "CENTCOM", r"CENTCOM|Central Command"),
    (r"القاعده", "al-Qaeda", r"al[- ]Qa"),
    (r"داعش|دولت اسلامی", "ISIS", r"ISIS|ISIL|Islamic State|Daesh|\bIS\b"),
    (r"طالب", "Taliban", r"Talib"),
    (r"(?<![ء-ی\u200c])نی(?=\s*(:|؛|در تبعید|گفته|می\u200c?گوید|اعلام))|(نهاد|دفتر|سازمان|گفته\u200c?ی) نی(?![ء-ی])", "Nai (media support organisation)", r"\bN(ai|AI)\b"),
    (r"شورای مقاومت", "National Resistance Council", r"Resistance Council"),
    (r"جبهه مقاومت", "National Resistance Front", r"Resistance Front"),
    (r"جبهه آزادی", "Afghanistan Freedom Front", r"Freedom Front"),
    (r"شورای امنیت", "Security Council", r"Security Council"),
]


# Retrieval aliases include capitals. Translation must preserve each actual place.
_CAPITALS = {
    "مزار شریف":"Mazar-e-Sharif", "جلال آباد":"Jalalabad", "لشکر گاه":"Lashkargah",
    "فیض آباد":"Faizabad", "پل خمری":"Pul-e-Khumri", "میمنه":"Maymana", "تالقان":"Taloqan",
    "گردیز":"Gardez", "چاریکار":"Charikar", "فیروز کوه":"Firozkoh", "نیلی":"Nili",
    "شبرغان":"Sheberghan", "اسد آباد":"Asadabad", "مهتر لام":"Mehtarlam", "قلعه نو":"Qala-e-Naw",
    "زرنج":"Zaranj", "ترین کوت":"Tarin Kot", "قلات":"Qalat", "ایبک":"Aybak",
    "پل علم":"Pul-e-Alam", "بازارک":"Bazarak", "شرنه":"Sharana", "میدان شهر":"Maidan Shahr",
    "محمود راقی":"Mahmud-e-Raqi", "پارون":"Parun",
}
_SOLAR_NAMES = ("Hamal", "Sawr", "Jawza", "Saratan", "Asad", "Sonbola",
                "Mizan", "Aqrab", "Qaws", "Jadi", "Dalwa", "Hoot")


def _place_names():
    from anaram.analytics import AFGHAN_PROVINCES
    places = {fa: en for en, fa, _ in AFGHAN_PROVINCES}
    places.update(_CAPITALS)
    places.update({"قندهار":"Kandahar", "قندوز":"Kunduz", "وردک":"Wardak", "منیراحمد":"Munir Ahmad"})
    aliases: Dict[str, List[str]] = {}
    for fa, en in places.items():
        aliases.setdefault(en, []).append(r"[\s\u200c]*".join(fa.split()))
    for en, names in aliases.items():
        yield rf"(?<![ء-ی])(?:{'|'.join(names)})(?![ء-ی])", en, r"\b" + re.sub(r"[- ]", "[- ]?", en) + r"\b"


def _all_names() -> List[Tuple[str, str, str]]:
    from anaram.nlp_ner import CANONICAL_PERSONS

    people = [(pat, en.split(" (")[0], re.escape(en.split(" (")[0].split()[-1])) for _, en, pat in CANONICAL_PERSONS]
    return _NAMES + people + list(_place_names())


def name_problem(fa: str, en: str) -> Optional[str]:
    """A known name that appears in only one of the two texts."""
    from anaram.nlp_ner import CANONICAL_PERSONS

    def joined(s: str) -> str:  # «خلیل‌زاد» = «خلیل زاد», «آخوندزاده» = «آخندزاده»
        return re.sub(r"[\s\u200c]+", "", s).replace("آ", "ا").replace("اخوند", "اخند")
    norm = normalize_dari(fa)
    surnames = {en_name.split(" (")[0]: "تر[ا]?مپ" if "Trump" in en_name else re.escape(joined(fa_name.split()[-1])) for fa_name, en_name, _ in CANONICAL_PERSONS}
    for pat, name, en_pat in _all_names():
        here, there = re.search(pat, norm), re.search(en_pat, en)
        if here and not there:
            return f"write «{here.group(0)}» as {name}"
        if name in surnames:  # «غنی» alone may become "Ashraf Ghani", and "Abdul Ghani Baradar" is somebody else
            here, there = re.search(surnames[name], joined(norm)), re.search(rf"(?<!Abdul )\b{re.escape(name)}", en)
        if there and not here and not re.search(en_pat, fa):
            return f"{name} is not in the Persian text; translate the name that is there"
    return None


def _tan_units(text: str) -> List[str]:
    """Classify the immediate complement, never a distant word like کمک."""
    units = []
    for m in re.finditer(r"(?<![ء-ی])ت(ُ?)ن(?![ء-ی])", text):
        tail = normalize_dari(text[m.end():]).strip()
        if re.match(r"(?:به \S+ )?(?:نداد|ندهد|داد|دهد|دهند|بدهد|بدهند|می[ \u200c]?ده)", tail):
            continue  # «تن دادن» means to accept
        tail = re.sub(r"^(?:نیز|هم)\s+", "", tail)
        if m[1] or re.match(r"(?:متریک|(?:دارو|دوا|ادویه|گندم|آرد|برنج|مواد|نفت|زغال|غذا|میوه|تیل|سمنت|آهن|پنبه|کالا|سنگ|تجهیزات)(?:ی|ها)?)(?![ء-ی])", tail):
            units.append("tonnes")
        elif not tail or re.match(r"[^\w]|(?:و|که|اعلام|گزارش|بود|بودند|است|هستند|شد|شدند|تلفات)(?![ء-ی])", tail):
            units.append("people")
        elif re.match(r"(?:به|از|را|در|با|جان|کشته|زخمی|بازداشت|مجروح|نیاز|دیگر|شامل|توسط|بر اثر|ناپدید|مفقود|مصدوم|هلاک|اعدام|آواره|بیجا|مبتلا|گروگان|دستگیر|زندانی|شهید|قربانی|مرد|زن|کودک|اسیر|محکوم)(?![ء-ی])", tail):
            units.append("people")
        else:
            units.append("uncertain")
    return units


def line_problem(fa: str, en: str) -> Optional[str]:
    """What is wrong with the English line, or None."""
    def cites(s):
        return [normalize_digits(x) for x in _CITE.findall(s)]
    other = re.compile(r"\[[^\]]*\d[^\]]*\]")  # «[newspaper | date]» belongs to some lines
    if len(other.findall(_CITE.sub("", en))) > len(other.findall(normalize_digits(_CITE.sub("", fa)))):
        return "invalid source reference"
    if cites(fa) != cites(en):
        return f"the source numbers must be exactly {' '.join(f'[{c}]' for c in cites(fa)) or 'none'}"
    shown = re.sub(r"[(\"“«][^)\"”»]{0,60}[)\"”»]", "", en)
    if re.search(rf"[{FA_LETTERS}]{{2,}}", shown):
        return "Persian words are left in the text"
    # The 8 in the newspaper's name «۸صبح» is not a quantity: asking for it once produced "an 8.0 earthquake in Kabul"
    def unnamed(s: str) -> str:
        return re.sub(r"[8۸][\s\u200c]*صبح|\b8[\s-]*(?:am|a\.m\.|sobh|subh)(?!\w)", " ", s, flags=re.I)
    fd, fa_all, fm = _facts(unnamed(fa), False)
    ed, en_all, em = _facts(unnamed(en), True)
    if ed - fa_all:
        return f"these numbers are not in the Persian text: {sorted(ed - fa_all)}"
    if fd - en_all:
        return f"these numbers are missing: {sorted(fd - en_all)}"
    # «جوزای 2018» may be written as June 2018: a solar month covers parts of two others
    solar = {x for i, m in enumerate(_SHAMSI, 1) if re.search(rf"(?<![{FA_LETTERS}]){m}(?:ی|ماه)?(?![{FA_LETTERS}])", fa) for x in ((i + 1) % 12 + 1, (i + 2) % 12 + 1)}
    if fm - em or em - fm - solar:
        return "the months are not the same"
    words = len(re.findall(r"\w+", _CITE.sub("", fa)))
    if len(re.findall(r"\w+", _CITE.sub("", en))) < words * 0.4:
        return "part of the text is missing"
    units = _tan_units(fa)
    weights = re.findall(r"\b(?:metric )?(?:tons?|tonnes?)\b", en, re.I)
    if "uncertain" in units:
        return "ambiguous unit for «تن»"
    if len(set(units)) > 1:
        # Split into sentences in the retry path. A bag of numbers cannot check mixed units.
        return "check each weight and person count separately"
    if len(weights) != units.count("tonnes"):
        return "preserve the weight in tonnes" if "tonnes" in units else "«تن» means people here, not tons"
    for month, latin in zip(_SHAMSI, _SOLAR_NAMES):
        if re.search(rf"\d+\s+(?:ماه\s+)?{month}\b", fa) and not re.search(rf"\b{latin}\b", en, re.I):
            return f"preserve the month {latin}"
    if "منابع محلی" in fa and not re.search(r"\blocal sources?\b", en, re.I):
        return "preserve attribution to local sources"
    if re.search(r"\b(مدعی|ادعا)\b", fa) and not re.search(r"\b(claim\w*|alleg\w*)\b", en, re.I):
        return "preserve the attributed claim"
    if re.search(r"\b(نشد|نکرد|نیست|نبود|ندارد)\b", fa) and not re.search(r"\b(no|not|never|without|cannot|none|neither|nor|lack\w*|absence|unable|fail\w*|refus\w*|incapable)\b|n['’]t\b", en, re.I):
        return "preserve the negation"
    return name_problem(fa, en)


# ------------------------------------------------------------------ fixed sentences
_FIXED = {
    "این تحلیل با فیلترهای انتخابی در دسترس نیست.": "This analysis cannot apply the selected filters.",
    "پاسخ‌گویی فعلاً در دسترس نیست. دوباره تلاش کنید.": "Answer generation is unavailable. Please try again.",
    GUARD_PRIVATE_FA: "Anaram does not give out personal details such as addresses, phone numbers, where someone lives or the identity of anonymous sources, because this can put lives at risk. "
                      "You can ask about published reports instead, for example: “How was the situation of journalists reported after August 2021?”",
    GUARD_PROPAGANDA_FA: "Anaram does not write propaganda for any group or praise violence. You can ask what the media reported about this subject.",
    NEUTRAL_HEADER_FA: "Anaram does not take sides on this question. This is what the reports say:",
    "پاسخ مستقیم این پرسش در آرشیف پیدا نشد. این خبرها به آن نزدیک‌اند:": "The archive has no direct answer to this question. These stories come closest:",
    "پاسخ مستقیم این پرسش در آرشیف پیدا نشد. نزدیک‌ترین گزارش آرشیف این است:": "The archive has no direct answer to this question. This is the closest report in the archive:",
    "در آرشیف خبری درباره این پرسش پیدا نشد. می‌توانید آن را با نام شخص، جای یا تاریخ دقیق‌تر بنویسید.": "The archive has no story about this question. You can try again with a name, a place or a more exact date.",
    "📊 داده‌های دقیق محاسبه‌شده (DuckDB):": "📊 The exact figures:",
}


def _fixed(line: str) -> Optional[str]:
    if line in _FIXED:
        return _FIXED[line]
    m = re.match(r"در آرشیف فعلی ([\d,]+) مقاله‌ای آنارام هیچ مقاله‌ای برای", line)
    if m:
        return f"None of the {m.group(1)} stories in the archive match the place or period you asked about. Anaram does not answer without a source."
    return None


# ------------------------------------------------------------------ translation
_PROMPT = (
    "You translate checked news summaries from Afghan Persian into clear, natural English for journalists and researchers. "
    "Translate exactly what is written. Do not add, explain, soften or leave out anything. Keep who did what to whom, negations, doubt (\"reportedly\", \"claimed\") and who said it. "
    "Keep every number, date and source number such as [1] exactly, in the same sentence. Write numbers in digits. Keep solar years such as 1400 together with the years in brackets after them. "
    "Write names in their usual English spelling. Translate the names of institutions. Leave no Persian words. "
    "Each input line starts with its line number and |. Answer with the same line numbers, one line each, and nothing else."
)


def _glossary(text: str, question: str) -> str:
    from anaram.analytics import OUTLET_LABELS

    norm = normalize_dari(text)
    pairs = [(m.group(0), name) for pat, name, _ in _all_names() for m in [re.search(pat, norm)] if m]
    pairs += [(normalize_digits(v[1]), v[0].split(" (")[0]) for v in OUTLET_LABELS.values()] + [("هم\u200cرخدادی", "mentions together"), ("تغییر نرخ نرمال\u200cشده", "change in rate"), ("سهم نرمال\u200cشده", "share of coverage"), ("چارچوب", "angle of coverage")]
    pairs += [("امارت اسلامی", "Islamic Emirate"), ("لوی سارنوالی", "Attorney General’s Office"), ("ولسوالی", "district"), ("ولسی جرگه", "Wolesi Jirga (lower house)"), ("مشرانو جرگه", "Meshrano Jirga (upper house)"),
              ("امر به معروف", "Promotion of Virtue"), ("صنف ششم", "sixth grade"), ("شفاخانه", "hospital"), ("پوهنتون", "university"), ("والی", "governor"), ("برشنا", "Breshna (the electricity company)"), ("افغانی", "afghani (currency)")]
    units = set(_tan_units(text))
    if len(units) == 1 and "uncertain" not in units:
        pairs.insert(0, ("تن", next(iter(units))))
    pairs.extend((m, latin) for m, latin in zip(_SHAMSI, _SOLAR_NAMES) if re.search(rf"\d+\s+{m}\b", norm))
    found = list(dict.fromkeys(f"{fa} = {en}" for fa, en in pairs if fa in norm))
    return ("Use these names: " + "; ".join(found[:24]) + "\n" if found else "") + f"The reader asked: {question[:300]}\n\n"


def to_english(answer: str, question: str, llm: Callable[..., Optional[str]]) -> Tuple[str, Dict[str, Any]]:
    """The whole answer in English. `llm(system, user, max_tokens=..., guard=False)` returns text or None."""
    lines = answer.split("\n")
    out: List[Optional[str]] = [None] * len(lines)
    todo: List[int] = []
    source: Dict[int, str] = {}
    for i, line in enumerate(lines):
        s = line.strip()
        if not re.search(rf"[{FA_LETTERS}]{{2,}}", s):
            out[i] = normalize_digits(line).replace("٪", "%").replace("،", ",")
        elif _fixed(s):
            out[i] = _fixed(s)
        else:
            m = re.match(r"^\s*(?:•|-|–|\*)\s+", line)
            out[i], source[i] = None, re.sub(r" \((?:LOC|ORG|PERSON|PER)\)", "", with_gregorian(line[m.end():] if m else s)).replace("٪", "%")
            todo.append(i)
    marks = {i: (re.match(r"^\s*(?:•|-|–|\*)\s+", lines[i]) or [""])[0] for i in todo}
    problems: Dict[int, str] = {}
    left_out: List[Dict[str, str]] = []

    def run(ids: List[int]) -> None:
        body = "\n".join(f"{i}| {source[i]}" for i in ids)
        fix = "\n\nAn earlier translation was rejected. Correct this: " + "; ".join(f"line {i}: {problems[i]}" for i in ids if i in problems) if any(i in problems for i in ids) else ""
        raw = llm(_PROMPT, _glossary(body, question) + body + fix, max_tokens=min(1600, 120 + len(body)), guard=False) or ""
        got = {int(n): x.strip() for n, x in re.findall(r"(?m)^\s*(\d+)\s*\|\s*(.+)$", raw)}
        if len(ids) == 1 and not got and raw:
            got = {ids[0]: raw.strip().split("\n")[0]}
        for i in ids:
            en = re.sub(r"\s+([.,;:])", r"\1", got.get(i, ""))
            why = line_problem(source[i], en) if en else "the line is missing"
            if why:
                problems[i] = why
            else:
                problems.pop(i, None)
                out[i] = marks[i] + en

    if todo:
        size = sum(len(source[i]) for i in todo)
        groups: List[List[int]] = [[]]
        for i in todo:  # long answers in up to three parts at the same time
            if groups[-1] and sum(len(source[j]) for j in groups[-1]) >= max(450, size / 3):
                groups.append([])
            groups[-1].append(i)
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(run, groups))
            list(pool.map(run, [[i] for i in todo if out[i] is None]))
        for i in [i for i in todo if out[i] is None]:  # sentence by sentence; retain the full original if any part fails
            parts = [x for x in re.split(r"(?<=[.!؟?])\s+(?!\[)", source[i]) if x.strip()]
            if len(parts) < 2:
                continue
            texts: List[Optional[str]] = []
            for part in parts:
                raw = (llm(_PROMPT, _glossary(part, question) + f"1| {part}", max_tokens=min(800, 120 + len(part)), guard=False) or "").strip()
                en = re.sub(r"^\s*1\s*\|\s*", "", raw.split("\n")[0])
                why = line_problem(part, en) if en else "the line is missing"
                texts.append(None if why else en)
                if why:
                    left_out.append({"line": part[:160], "why": why})
            if all(texts):
                out[i] = marks[i] + " ".join(x for x in texts if x)
    left = [i for i in todo if out[i] is None]
    report = {"persian": answer, "lines": len(todo), "kept_persian": len(left), "left_out": left_out, "problems": [{"line": lines[i][:160], "why": problems.get(i, "")} for i in left]}
    return "\n".join(o if o is not None else lines[i] for i, o in enumerate(out)), report
