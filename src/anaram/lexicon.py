from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

import duckdb

from anaram.analytics import CHART_COLORS, OUTLET_LABELS, _dedup_articles_sql
from anaram.config import DEFAULT_DATA_DIR
from anaram.normalize import normalize_dari


@dataclass(frozen=True)
class LexicalPair:
    iranian: str
    afghan: str
    category: str  # calendar | education | governance | health | transport | media_tech | daily
    gloss_en: str
    strict_check: bool = True  # whether safe to flag unambiguously in dialect critic


# Comprehensive 88-pair Afghan Persian vs. Iranian Persian comparative lexicon.
# strict_check=False marks polysemous Iranian forms (e.g., "تیر"=bullet/month, "مهر"=seal/month, "دی"=yesterday/month)
# so dialect checking avoids false positives while corpus analytics tracks unambiguous pairs accurately.
LEXICAL_PAIRS: Tuple[LexicalPair, ...] = (
    # Shamsi Calendar Months
    LexicalPair("فروردین", "حمل", "calendar", "1st Solar month (Hamal)", True),
    LexicalPair("اردیبهشت", "ثور", "calendar", "2nd Solar month (Sawr)", True),
    LexicalPair("خرداد", "جوزا", "calendar", "3rd Solar month (Jawza)", True),
    LexicalPair("مرداد", "اسد", "calendar", "5th Solar month (Asad)", True),
    LexicalPair("شهریور", "سنبله", "calendar", "6th Solar month (Sunbula)", True),
    LexicalPair("آبان", "عقرب", "calendar", "8th Solar month (Aqrab)", True),
    LexicalPair("آذر", "قوس", "calendar", "9th Solar month (Qaws)", True),
    LexicalPair("بهمن", "دلو", "calendar", "11th Solar month (Dalw)", True),
    LexicalPair("اسفند", "حوت", "calendar", "12th Solar month (Hut)", True),
    # Education & Academia
    LexicalPair("دانشگاه", "پوهنتون", "education", "University", True),
    LexicalPair("دانشگاه‌ها", "پوهنتون‌ها", "education", "Universities", True),
    LexicalPair("دانشجو", "محصل", "education", "University student", True),
    LexicalPair("دانشجویان", "محصلان", "education", "University students", True),
    LexicalPair("دانشکده", "پوهنځی", "education", "Faculty / College", True),
    LexicalPair("دانش‌آموز", "متعلم", "education", "School pupil", True),
    LexicalPair("دانش‌آموزان", "متعلمان", "education", "School pupils", True),
    LexicalPair("دبیرستان", "لیسه", "education", "High school", True),
    LexicalPair("دبستان", "مکتب ابتدایی", "education", "Primary school", True),
    LexicalPair("آموزش‌وپرورش", "معارف", "education", "Ministry of Education", True),
    LexicalPair("آموزش و پرورش", "معارف", "education", "Public education", True),
    LexicalPair("کنکور", "کانکور", "education", "University entrance exam", True),
    LexicalPair("کارشناسی ارشد", "ماستری", "education", "Master's degree", True),
    LexicalPair("استادیار", "پوهنمل", "education", "Assistant professor", True),
    LexicalPair("دانشیار", "پوهندوی", "education", "Associate professor", True),
    LexicalPair("بورس تحصیلی", "بورسیه", "education", "Scholarship", True),
    LexicalPair("خوابگاه", "لیلیه", "education", "Dormitory", True),
    LexicalPair("کلاس درس", "صنف درسی", "education", "Classroom", True),
    LexicalPair("کارنامه", "اطلاع‌نامه", "education", "Report card", False),
    # Administration, Governance, Security & Law
    LexicalPair("استان", "ولایت", "governance", "Province", True),
    LexicalPair("استان‌ها", "ولایت‌ها", "governance", "Provinces", True),
    LexicalPair("استاندار", "والی", "governance", "Provincial governor", True),
    LexicalPair("استانداری", "مقام ولایت", "governance", "Governor's office", True),
    LexicalPair("شهرستان", "ولسوالی", "governance", "District", True),
    LexicalPair("فرماندار", "ولسوال", "governance", "District governor", True),
    LexicalPair("شهردار", "شاروال", "governance", "Mayor", True),
    LexicalPair("شهرداری", "شاروالی", "governance", "Municipality", True),
    LexicalPair("دادگاه", "محکمه", "governance", "Court of law", True),
    LexicalPair("دادستان", "سارنوال", "governance", "Prosecutor", True),
    LexicalPair("دادستانی", "سارنوالی", "governance", "Attorney / Prosecutor office", True),
    LexicalPair("دادسرا", "لوی سارنوالی", "governance", "Public prosecutor's office", True),
    LexicalPair("یارانه", "سبسایدی", "governance", "Subsidy", True),
    LexicalPair("شناسنامه", "تذکره", "governance", "National ID card", True),
    LexicalPair("گذرنامه", "پاسپورت", "governance", "Passport", True),
    LexicalPair("نیروی انتظامی", "پولیس ملی", "governance", "National police", True),
    LexicalPair("کلانتری", "حوزه امنیتی", "governance", "Police precinct", True),
    LexicalPair("پاسگاه", "پوسته امنیتی", "governance", "Security outpost", True),
    LexicalPair("بازداشتگاه", "توقیف‌خانه", "governance", "Detention center", True),
    LexicalPair("دادخواست", "عریضه", "governance", "Legal petition", True),
    LexicalPair("اسکناس", "بانکنوت", "governance", "Banknote", True),
    LexicalPair("دلار", "دالر", "governance", "Dollar", True),
    LexicalPair("اتاق بازرگانی", "اتاق تجارت", "governance", "Chamber of Commerce", True),
    LexicalPair("پدافند", "دفاع هوایی", "governance", "Air defense", True),
    LexicalPair("بمب‌گذاری", "ماین‌گذاری", "governance", "Mine / IED planting", True),
    LexicalPair("آوارگان", "بی‌جاشدگان", "governance", "Displaced persons", True),
    LexicalPair("پناهندگان", "پناهجویان", "governance", "Refugees / Asylum seekers", False),
    # Health & Medicine
    LexicalPair("بیمارستان", "شفاخانه", "health", "Hospital", True),
    LexicalPair("بیمارستان‌ها", "شفاخانه‌ها", "health", "Hospitals", True),
    LexicalPair("پزشک", "داکتر", "health", "Doctor / Physician", True),
    LexicalPair("پزشکان", "داکتران", "health", "Doctors", True),
    LexicalPair("پرستار", "نرس", "health", "Nurse", True),
    LexicalPair("داروخانه", "درملتون", "health", "Pharmacy", True),
    LexicalPair("واکسن", "واکسین", "health", "Vaccine", True),
    LexicalPair("اورژانس", "عاجل", "health", "Emergency ward", True),
    LexicalPair("بیماری همه‌گیر", "مرض ساری", "health", "Epidemic disease", True),
    LexicalPair("درمانگاه", "کلینیک", "health", "Clinic", True),
    # Transport, Aviation & Urban
    LexicalPair("خیابان", "سرک", "transport", "Road / Street", True),
    LexicalPair("خیابان‌ها", "سرک‌ها", "transport", "Roads / Streets", True),
    LexicalPair("بزرگراه", "شاهراه", "transport", "Highway", True),
    LexicalPair("خودرو", "موتر", "transport", "Automobile / Car", True),
    LexicalPair("ماشین", "موتر", "transport", "Car / Vehicle", True),
    LexicalPair("کامیون", "لاری", "transport", "Truck", True),
    LexicalPair("اتوبوس", "ملی‌بس", "transport", "Bus", True),
    LexicalPair("دوچرخه", "بایسکل", "transport", "Bicycle", True),
    LexicalPair("هواپیما", "طیاره", "transport", "Airplane", True),
    LexicalPair("بالگرد", "چرخبال", "transport", "Helicopter", True),
    LexicalPair("پهپاد", "طیاره بی‌سرنشین", "transport", "Drone / UAV", True),
    LexicalPair("فرودگاه", "میدان هوایی", "transport", "Airport", True),
    LexicalPair("گواهینامه رانندگی", "جواز رانندگی", "transport", "Driver's license", True),
    # Media, Tech & Everyday Lexicon
    LexicalPair("رایانه", "کمپیوتر", "media_tech", "Computer", True),
    LexicalPair("تلفن همراه", "مبایل", "media_tech", "Mobile phone", True),
    LexicalPair("پیامک", "پیام کوتاه", "media_tech", "SMS / Text message", True),
    LexicalPair("نرم‌افزار", "سافت‌ویر", "media_tech", "Software", False),
    LexicalPair("وبگاه", "وب‌سایت", "media_tech", "Website", True),
    LexicalPair("خبرگزاری", "آژانس خبری", "media_tech", "News agency", False),
    LexicalPair("فروشگاه", "دکان", "daily", "Shop / Store", True),
    LexicalPair("رستوران", "رستورانت", "daily", "Restaurant", True),
    LexicalPair("هتل", "هوتل", "daily", "Hotel", True),
    LexicalPair("بلیت", "تکت", "daily", "Ticket", True),
    LexicalPair("کودکان", "اطفال", "daily", "Children", False),
    LexicalPair("بهداشت", "صحت عامه", "health", "Public health", False),
)

# Pashto & Afghan administrative loanwords naturally integrated into Afghan Persian journalism
PASHTO_LOANWORDS: Tuple[Tuple[str, str, str], ...] = (
    ("پوهنتون", "University", "education"),
    ("پوهنځی", "Faculty / College", "education"),
    ("پوهنمل", "Assistant Professor", "education"),
    ("پوهندوی", "Associate Professor", "education"),
    ("پوهاند", "Full Professor", "education"),
    ("ولسوالی", "District", "governance"),
    ("ولسوال", "District Governor", "governance"),
    ("لویه جرگه", "Grand Assembly (Loya Jirga)", "governance"),
    ("ولسی جرگه", "House of the People (Lower House)", "governance"),
    ("مشرانو جرگه", "House of Elders (Upper House)", "governance"),
    ("جرگه", "Council / Assembly", "governance"),
    ("سارنوال", "Prosecutor", "governance"),
    ("سارنوالی", "Prosecutor's Office", "governance"),
    ("لوی سارنوالی", "Attorney General's Office", "governance"),
    ("شاروال", "Mayor", "governance"),
    ("شاروالی", "Municipality", "governance"),
    ("درملتون", "Pharmacy", "health"),
    ("سره میاشت", "Afghan Red Crescent", "humanitarian"),
    ("مرستون", "Welfare Shelter", "humanitarian"),
    ("د افغانستان بانک", "Central Bank of Afghanistan", "economy"),
    ("ملی بس", "Public Bus Transit", "transport"),
    ("پوسته", "Outpost / Checkpoint", "security"),
    ("اربکی", "Local Militia (Arbaki)", "security"),
    ("څارندوی", "Gendarmerie / Civil Guard", "security"),
    ("پښتونوالی", "Pashtunwali code", "culture"),
    ("اتن", "Attan (national dance)", "culture"),
    ("ملنگ", "Ascetic / Dervish", "culture"),
    ("کوچی", "Nomadic pastoralist (Kuchi)", "society"),
    ("کوچی‌ها", "Nomadic communities", "society"),
    ("دربار", "Court / Assembly", "governance"),
    ("پوهنه", "Education / Knowledge", "education"),
    ("تذکره", "National ID of Afghanistan", "governance"),
    ("سرک", "Road / Street", "transport"),
    ("چوک", "City Square / Plaza", "transport"),
    ("لاری", "Cargo Truck", "transport"),
)

# High-precision map for dialect drift checking (strict_check=True only)
IRANIAN_TO_AFGHAN_MAP: Dict[str, str] = {
    pair.iranian: pair.afghan for pair in LEXICAL_PAIRS if pair.strict_check
}
# Legacy alias preserved for backwards compatibility with existing imports
IRANIAN_TO_AFGHAN_DARI_MAP = IRANIAN_TO_AFGHAN_MAP


def _compile_word_patterns(terms: List[str]) -> Dict[str, re.Pattern]:
    return {
        term: re.compile(rf"(?<![\u0600-\u06ff]){re.escape(term)}(?![\u0600-\u06ff])")
        for term in terms
    }


def compute_lexicon_analysis(
    data_dir: Path = DEFAULT_DATA_DIR,
    start_year: int = 2014,
    end_year: int = 2026,
    outlet: Optional[str] = None,
) -> Dict[str, Any]:
    """Measure Afghan Persian vs. Iranian Persian lexical shift and Pashto loanword density by outlet and year."""
    con = duckdb.connect()
    cte = _dedup_articles_sql(data_dir)
    where_parts = [f"year BETWEEN {int(start_year)} AND {int(end_year)}"]
    if outlet:
        safe_o = outlet.replace("'", "''")
        where_parts.append(f"outlet = '{safe_o}'")
    where_sql = " AND ".join(where_parts)

    rows = con.execute(
        f"""
        WITH dedup AS ({cte})
        SELECT outlet, year, published_date_gregorian, word_count, title_norm || ' ' || body_norm AS full_text
        FROM dedup
        WHERE {where_sql}
        """
    ).fetchall()

    # Compile unique terms once for fast single-pass counting using a combined regex per group
    afghan_terms = sorted({p.afghan for p in LEXICAL_PAIRS}, key=len, reverse=True)
    iranian_terms = sorted({p.iranian for p in LEXICAL_PAIRS if p.strict_check}, key=len, reverse=True)
    pashto_terms = sorted({w for w, _, _ in PASHTO_LOANWORDS}, key=len, reverse=True)

    af_re = re.compile(r"(?<![\u0600-\u06ff])(" + "|".join(re.escape(t) for t in afghan_terms) + r")(?![\u0600-\u06ff])")
    ir_re = re.compile(r"(?<![\u0600-\u06ff])(" + "|".join(re.escape(t) for t in iranian_terms) + r")(?![\u0600-\u06ff])")
    ps_re = re.compile(r"(?<![\u0600-\u06ff])(" + "|".join(re.escape(t) for t in pashto_terms) + r")(?![\u0600-\u06ff])")

    outlet_stats: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {"articles": 0, "words": 0, "af_hits": 0, "ir_hits": 0, "ps_hits": 0, "pre_af": 0, "pre_ir": 0, "post_af": 0, "post_ir": 0}
    )
    year_stats: Dict[int, Dict[str, int]] = defaultdict(
        lambda: {"articles": 0, "words": 0, "af_hits": 0, "ir_hits": 0, "ps_hits": 0}
    )
    term_counts_af: Dict[str, int] = defaultdict(int)
    term_counts_ir: Dict[str, int] = defaultdict(int)
    term_counts_ps: Dict[str, int] = defaultdict(int)
    pair_by_outlet: Dict[str, Dict[str, Dict[str, int]]] = defaultdict(lambda: defaultdict(lambda: {"af": 0, "ir": 0}))

    total_words = 0
    for r_outlet, r_year, pub_date, wcount, text in rows:
        if not text:
            continue
        wc = int(wcount or len(text.split()))
        total_words += wc
        is_post = bool(pub_date and str(pub_date) >= "2021-08-15") or int(r_year) >= 2022

        af_matches = af_re.findall(text)
        ir_matches = ir_re.findall(text)
        ps_matches = ps_re.findall(text)

        os_d = outlet_stats[r_outlet]
        os_d["articles"] += 1
        os_d["words"] += wc
        os_d["af_hits"] += len(af_matches)
        os_d["ir_hits"] += len(ir_matches)
        os_d["ps_hits"] += len(ps_matches)
        if is_post:
            os_d["post_af"] += len(af_matches)
            os_d["post_ir"] += len(ir_matches)
        else:
            os_d["pre_af"] += len(af_matches)
            os_d["pre_ir"] += len(ir_matches)

        ys_d = year_stats[int(r_year)]
        ys_d["articles"] += 1
        ys_d["words"] += wc
        ys_d["af_hits"] += len(af_matches)
        ys_d["ir_hits"] += len(ir_matches)
        ys_d["ps_hits"] += len(ps_matches)

        for m in af_matches:
            term_counts_af[m] += 1
            pair_by_outlet[m][r_outlet]["af"] += 1
        for m in ir_matches:
            term_counts_ir[m] += 1
            pair_by_outlet[m][r_outlet]["ir"] += 1
        for m in ps_matches:
            term_counts_ps[m] += 1

    # Outlet breakdown
    outlets_out = []
    for o_key, st in sorted(outlet_stats.items(), key=lambda kv: kv[1]["articles"], reverse=True):
        denom = max(1, st["af_hits"] + st["ir_hits"])
        pre_denom = max(1, st["pre_af"] + st["pre_ir"])
        post_denom = max(1, st["post_af"] + st["post_ir"])
        af_pct = round(100.0 * st["af_hits"] / denom, 1)
        pre_pct = round(100.0 * st["pre_af"] / pre_denom, 1) if (st["pre_af"] + st["pre_ir"]) > 0 else None
        post_pct = round(100.0 * st["post_af"] / post_denom, 1) if (st["post_af"] + st["post_ir"]) > 0 else None
        ps_per_10k = round(10000.0 * st["ps_hits"] / max(1, st["words"]), 2)
        outlets_out.append(
            {
                "outlet": o_key,
                "label_en": OUTLET_LABELS.get(o_key, (o_key, o_key))[0],
                "label_fa": OUTLET_LABELS.get(o_key, (o_key, o_key))[1],
                "articles": st["articles"],
                "words": st["words"],
                "afghan_hits": st["af_hits"],
                "iranian_hits": st["ir_hits"],
                "afghan_authenticity_pct": af_pct,
                "pre_2021_authenticity_pct": pre_pct,
                "post_2021_authenticity_pct": post_pct,
                "pashto_loanword_hits": st["ps_hits"],
                "pashto_per_10k_words": ps_per_10k,
            }
        )

    # Yearly trajectory
    years_sorted = sorted(year_stats.keys())
    yearly_out = []
    for y in years_sorted:
        st = year_stats[y]
        denom = max(1, st["af_hits"] + st["ir_hits"])
        yearly_out.append(
            {
                "year": y,
                "articles": st["articles"],
                "afghan_hits": st["af_hits"],
                "iranian_hits": st["ir_hits"],
                "afghan_authenticity_pct": round(100.0 * st["af_hits"] / denom, 1),
                "pashto_per_10k_words": round(10000.0 * st["ps_hits"] / max(1, st["words"]), 2),
            }
        )

    # Pair comparison leaderboard (deduplicated by (afghan, iranian))
    pairs_out = []
    for p in LEXICAL_PAIRS:
        if not p.strict_check:
            continue
        af_c = term_counts_af.get(p.afghan, 0)
        ir_c = term_counts_ir.get(p.iranian, 0)
        total_p = af_c + ir_c
        if total_p == 0:
            continue
        pairs_out.append(
            {
                "afghan": p.afghan,
                "iranian": p.iranian,
                "category": p.category,
                "gloss_en": p.gloss_en,
                "afghan_count": af_c,
                "iranian_count": ir_c,
                "total": total_p,
                "afghan_share_pct": round(100.0 * af_c / total_p, 1),
            }
        )
    pairs_out.sort(key=lambda x: x["total"], reverse=True)

    pashto_out = [
        {
            "term": term,
            "gloss_en": gloss,
            "category": cat,
            "count": term_counts_ps.get(term, 0),
            "per_10k_words": round(10000.0 * term_counts_ps.get(term, 0) / max(1, total_words), 3),
        }
        for term, gloss, cat in PASHTO_LOANWORDS
        if term_counts_ps.get(term, 0) > 0
    ]
    pashto_out.sort(key=lambda x: x["count"], reverse=True)

    return {
        "lexicon_size": len(LEXICAL_PAIRS),
        "strict_pairs_count": len(IRANIAN_TO_AFGHAN_MAP),
        "pashto_lexicon_size": len(PASHTO_LOANWORDS),
        "articles_analyzed": len(rows),
        "total_words": total_words,
        "by_outlet": outlets_out,
        "by_year": yearly_out,
        "top_pairs": pairs_out[:40],
        "top_pashto_loanwords": pashto_out[:25],
        "chart_outlet_authenticity": {
            "type": "bar",
            "title": "Share of Persian forms used in Afghanistan by outlet (%)",
            "title_fa": "اصالت واژگانی فارسی افغانستان به تفکیک رسانه (٪)",
            "labels": [o["label_fa"] for o in outlets_out],
            "datasets": [
                {
                    "label": "Persian (Afghanistan) %",
                    "data": [o["afghan_authenticity_pct"] for o in outlets_out],
                    "backgroundColor": CHART_COLORS[: len(outlets_out)],
                }
            ],
        },
        "chart_yearly_shift": {
            "type": "line",
            "title": "Persian Usage in Afghanistan and Pashto Loanword Density (2014–2026)",
            "title_fa": "روند اصالت واژگانی فارسی افغانستان و بسامد وام‌واژه‌های پشتو (۲۰۱۴–۲۰۲۶)",
            "labels": [str(y["year"]) for y in yearly_out],
            "datasets": [
                {
                    "label": "Persian (Afghanistan) share (%)",
                    "data": [y["afghan_authenticity_pct"] for y in yearly_out],
                    "borderColor": "#B46A72",
                    "backgroundColor": "rgba(180,106,114,0.14)",
                    "fill": True,
                    "tension": 0.3,
                },
                {
                    "label": "Pashto Loanwords / 10k Words",
                    "data": [y["pashto_per_10k_words"] for y in yearly_out],
                    "borderColor": "#2D3A47",
                    "backgroundColor": "transparent",
                    "tension": 0.3,
                },
            ],
        },
    }
