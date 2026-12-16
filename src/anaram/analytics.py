from __future__ import annotations

import csv
import io
import json
import logging
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

import duckdb

from anaram.config import DEFAULT_DATA_DIR
from anaram.normalize import fa_word_regex, normalize_dari, sql_term_match
from anaram.query_parser import english_search_terms, term_forms

logger = logging.getLogger(__name__)

# Anaram (آنارام) Signature Editorial Palette
ANARAM_PALETTE = {
    "vanilla_cream": "#FFF7E6",
    "blush_petal": "#F7C8D3",
    "rosewood": "#B46A72",
    "sage_leaf": "#A8B58A",
    "misty_sky": "#A9B7C6",
    "midnight_lagoon": "#2D3A47",
}

CHART_COLORS = [
    "#B46A72",  # Rosewood
    "#2D3A47",  # Midnight Lagoon
    "#A8B58A",  # Sage Leaf
    "#A9B7C6",  # Misty Sky
    "#E39AA8",  # Deep Blush
    "#8E5159",  # Dark Rosewood
    "#7C8F67",  # Deep Sage
    "#6B7F94",  # Slate Sky
]

# 8 canonical Afghan Persian media topic domains (label_en, label_fa, regex_pattern)
TOPIC_DEFINITIONS: List[Tuple[str, str, str]] = [
    (
        "Security & Conflict",
        "امنیت و درگیری",
        r"(انفجار|حمله|انتحاری|طالبان|داعش|جنگ|درگیری|تلفات|کشته|زخمی|ماین|عملیات نظامی|نیروهای امنیتی|تروریستی|اختطاف|ترور)",
    ),
    (
        "Politics & Governance",
        "سیاست و حکومتداری",
        r"(رئیس‌جمهور|رییس‌جمهور|حکومت|دولت|پارلمان|ولسی جرگه|انتخابات|کابینه|وزارت|وزیر|صلح|مذاکرات|آتش‌بس|قانون اساسی|سیاسی|ارگ)",
    ),
    (
        "Economy & Trade",
        "اقتصاد و تجارت",
        r"(اقتصاد|اقتصادی|تجارت|صادرات|واردات|بانک|افغانی|دالر|بازار|قیمت|بودجه|مالیات|سرمایه‌گذاری|گمرک|فقر|بیکاری|معادن|زراعت)",
    ),
    (
        "Diplomacy & Diaspora",
        "روابط بین‌الملل و مهاجرت",
        r"(سازمان ملل|امریکا|آمریکا|پاکستان|ایران|روسیه|چین|اروپا|سفارت|دیپلمات|پناهجویان|پناهندگان|مهاجران|مهاجرین|ویزا|مرز|شورای امنیت)",
    ),
    (
        "Education & Women",
        "معارف، تحصیلات و زنان",
        r"(پوهنتون|دانشگاه|مکتب|مکاتب|معارف|تحصیل|تحصیلات|آموزش|محصلان|دانش‌آموزان|دختران|زنان|حقوق زن|آپارتاید جنسیتی|بانوان)",
    ),
    (
        "Human Rights & Society",
        "جامعه، رسانه و حقوق بشر",
        r"(حقوق بشر|آزادی بیان|خبرنگاران|رسانه‌ها|جامعه مدنی|محکمه|عدالت|زندان|بازداشت|شکنجه|تظاهرات|اعتراضات|بی‌جاشدگان)",
    ),
    (
        "Health & Humanitarian",
        "صحت، کمک‌های بشری و محیط زیست",
        r"(صحت|شفاخانه|بیماری|کرونا|واکسین|کمک‌های بشردوستانه|قحطی|خشکسالی|سیلاب|زلزله|محیط زیست|آلودگی هوا|اطفال|سوءتغذیه)",
    ),
    (
        "Culture, History & Sports",
        "فرهنگ، هنر و ورزش",
        r"(فرهنگ|فرهنگی|ادبیات|شعر|کتاب|سینما|موسیقی|میراث فرهنگی|باستانی|بامیان|گردشگری|ورزش|فوتبال|کریکت|المپیک|مسابقه)",
    ),
]

# 34 Afghan Provinces gazetteer (canonical_en, canonical_fa, regex)
AFGHAN_PROVINCES: List[Tuple[str, str, str]] = [
    ("Kabul", "کابل", r"کابل"),
    ("Herat", "هرات", r"هرات"),
    ("Kandahar", "کندهار", r"(کندهار|قندهار)"),
    ("Balkh", "بلخ", r"(بلخ|مزار\s*شریف|مزارشریف)"),
    ("Nangarhar", "ننگرهار", r"(ننگرهار|جلال\s*آباد|جلال‌آباد)"),
    ("Helmand", "هلمند", r"(هلمند|لشکرگاه)"),
    ("Ghazni", "غزنی", r"غزنی"),
    ("Kunduz", "کندز", r"(کندز|قندوز)"),
    ("Badakhshan", "بدخشان", r"(بدخشان|فیض‌آباد)"),
    ("Baghlan", "بغلان", r"(بغلان|پلخمری)"),
    ("Bamyan", "بامیان", r"بامیان"),
    ("Farah", "فراه", r"فراه"),
    ("Faryab", "فاریاب", r"(فاریاب|میمنه)"),
    ("Takhar", "تخار", r"(تخار|تالقان)"),
    ("Paktia", "پکتیا", r"(پکتیا|گردیز)"),
    ("Khost", "خوست", r"خوست"),
    ("Parwan", "پروان", r"(پروان|چاریکار)"),
    ("Logar", "لوگر", r"لوگر"),
    ("Ghor", "غور", r"(غور|فیروزکوه)"),
    ("Panjshir", "پنجشیر", r"پنجشیر"),
    ("Daykundi", "دایکندی", r"(دایکندی|نیلی)"),
    ("Jawzjan", "جوزجان", r"(جوزجان|شبرغان)"),
    ("Paktika", "پکتیکا", r"پکتیکا"),
    ("Wardak", "میدان وردک", r"(میدان\s*وردک|وردک)"),
    ("Kunar", "کنر", r"(کنر|اسدآباد)"),
    ("Laghman", "لغمان", r"(لغمان|مهترلام)"),
    ("Badghis", "بادغیس", r"(بادغیس|قلعه‌نو)"),
    ("Nimroz", "نیمروز", r"(نیمروز|زرنج)"),
    ("Uruzgan", "ارزگان", r"(ارزگان|ترینکوت)"),
    ("Zabul", "زابل", r"(زابل|قلات)"),
    ("Samangan", "سمنگان", r"(سمنگان|ایبک)"),
    ("Sar-e Pol", "سرپل", r"سرپل"),
    ("Kapisa", "کاپیسا", r"کاپیسا"),
    ("Nuristan", "نورستان", r"نورستان"),
]

# Whole-word matching for every consumer (map, dossiers, NER, events): «فراه» must not match «فراهم»
AFGHAN_PROVINCES_CORE = AFGHAN_PROVINCES  # bare patterns, for modules that add their own word boundaries
AFGHAN_PROVINCES = [(en, fa, fa_word_regex(pat)) for en, fa, pat in AFGHAN_PROVINCES_CORE]
TOPIC_DEFINITIONS = [(en, fa, fa_word_regex(pat)) for en, fa, pat in TOPIC_DEFINITIONS]

PROVINCE_LOOKUP: Dict[str, Tuple[str, str, str]] = {
    en.lower(): (en, fa, pat) for en, fa, pat in AFGHAN_PROVINCES
}
for _en, _fa, _pat in AFGHAN_PROVINCES:
    PROVINCE_LOOKUP[_fa] = (_en, _fa, _pat)

OUTLET_LABELS: Dict[str, Tuple[str, str]] = {
    "etilaatroz": ("Etilaatroz", "اطلاعات روز"),
    "hashte_subh": ("Hasht-e Subh (8am)", "روزنامه ۸صبح"),
    "pajhwok_dari": ("Pajhwok News", "پژواک"),
    "azadi_radio": ("Radio Azadi", "رادیو آزادی"),
    "bbc_dari": ("BBC Persian (AF)", "بی‌بی‌سی فارسی"),
    "tolonews_dari": ("TOLOnews", "طلوع‌نیوز"),
    "afghanistan_intl": ("Afghanistan Intl", "افغانستان اینترنشنال"),
}



# ---------------------------------------------------------------------------
# Data-driven corpus profile (never hard-code outlet counts or article totals in user-facing text)
# ---------------------------------------------------------------------------
_CORPUS_PROFILE_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}
MAIN_OUTLET_MIN_SHARE_PCT = 5.0


def _join_names(names: List[str], lang: str) -> str:
    if not names:
        return ""
    if len(names) == 1:
        return names[0]
    conj = " and " if lang == "en" else " و "
    if len(names) == 2:
        return names[0] + conj + names[1]
    sep = ", " if lang == "en" else "، "
    return sep.join(names[:-1]) + conj + names[-1]


def get_corpus_profile(data_dir: Path = DEFAULT_DATA_DIR) -> Dict[str, Any]:
    """Compute total articles and per-outlet shares from the archive itself (cached until files change)."""
    files = list((data_dir / "articles").glob("**/*.parquet"))
    stamp = sum(f.stat().st_mtime for f in files) + len(files)
    cached = _CORPUS_PROFILE_CACHE.get(str(data_dir))
    if cached and cached[0] == stamp:
        return cached[1]

    outlets: List[Dict[str, Any]] = []
    total = 0
    year_start, year_end = 2014, 2026
    if files:
        con = duckdb.connect()
        rows = con.execute(
            f"WITH dedup AS ({_dedup_articles_sql(data_dir)}) "
            "SELECT outlet, COUNT(*) AS n, MAX(year) AS y1, MIN(year) FILTER (WHERE year >= 2014) AS y0 FROM dedup GROUP BY outlet ORDER BY n DESC"
        ).fetchall()
        total = int(sum(r[1] for r in rows))
        year_end = int(max((r[2] for r in rows if r[2] is not None), default=2026))
        # pages without a date are stored as 2000-01-01; they do not move the start of the archive
        year_start = int(min((r[3] for r in rows if r[3] is not None), default=2014))
        for outlet, n, _, _ in rows:
            en, fa = OUTLET_LABELS.get(outlet, (outlet, outlet))
            outlets.append(
                {
                    "outlet": outlet,
                    "label_en": en,
                    "label_fa": fa,
                    "articles": int(n),
                    "share_pct": round(100.0 * n / total, 2) if total else 0.0,
                }
            )
    main = [o for o in outlets if o["share_pct"] >= MAIN_OUTLET_MIN_SHARE_PCT]
    minor = [o for o in outlets if o["share_pct"] < MAIN_OUTLET_MIN_SHARE_PCT]
    profile = {
        "total_articles": total,
        "year_start": year_start,
        "year_end": year_end,
        "outlets": outlets,
        "main_outlets": main,
        "main_share_pct": round(sum(o["share_pct"] for o in main), 1),
        "minor_outlets_n": len(minor),
        "minor_share_pct": round(sum(o["share_pct"] for o in minor), 1),
    }
    _CORPUS_PROFILE_CACHE[str(data_dir)] = (stamp, profile)
    return profile


def corpus_total(data_dir: Path = DEFAULT_DATA_DIR) -> int:
    return int(get_corpus_profile(data_dir)["total_articles"])


def _main_names(prof: Dict[str, Any], lang: str) -> str:
    key = "label_en" if lang == "en" else "label_fa"
    return _join_names([o[key] for o in prof["main_outlets"]], lang)


def corpus_outlets_scope(data_dir: Path = DEFAULT_DATA_DIR, lang: str = "en") -> str:
    """Short, truthful replacement for 'All 7 outlets' in scope strings."""
    prof = get_corpus_profile(data_dir)
    names = _main_names(prof, lang)
    if lang == "en":
        return f"All archived outlets (mainly {names})" if names else "All archived outlets"
    return f"همه رسانه‌های آرشیف (عمدتاً {names})" if names else "همه رسانه‌های آرشیف"


def corpus_short(data_dir: Path = DEFAULT_DATA_DIR, lang: str = "en") -> str:
    prof = get_corpus_profile(data_dir)
    names = _main_names(prof, lang)
    span = f"{prof['year_start']}–{prof['year_end']}"
    if lang == "en":
        return f"{prof['total_articles']:,} archived articles on domestic news in Afghanistan (mainly {names}, {span})"
    return f"{prof['total_articles']:,} مقاله آرشیف‌شده (عمدتاً از {names}، {span})"


def sample_disclaimer(data_dir: Path = DEFAULT_DATA_DIR, lang: str = "en") -> str:
    prof = get_corpus_profile(data_dir)
    names = _main_names(prof, lang)
    span = f"{prof['year_start']}–{prof['year_end']}"
    if lang == "en":
        return f"{prof['total_articles']:,} articles, mainly {names} ({span})."
    return f"{prof['total_articles']:,} مقاله، عمدتاً از {names} ({span})."
    txt = (
        f"بر اساس {prof['total_articles']:,} مقاله آرشیف‌شده، {prof['main_share_pct']}٪ از {names} "
        f"({span}؛ نمونه گردآوری‌شده، نه کل انتشارات رسانه‌ها)."
    )
    if prof["minor_outlets_n"]:
        txt += f" {prof['minor_outlets_n']} رسانه دیگر تنها {prof['minor_share_pct']}٪ را تشکیل می‌دهند؛ بنابراین نتایج عمدتاً درباره همین رسانه‌های اصلی است."
    return txt


def make_chart_methodology(
    tool: str,
    formula: str,
    scope: str,
    total_sample: int,
    matched_count: Optional[int] = None,
) -> Dict[str, Any]:
    """Attach transparent 'How was this computed?' metadata to every chart."""
    return {
        "tool": tool,
        "formula": formula,
        "scope": scope,
        "total_sample_articles": int(total_sample),
        "matched_articles": int(matched_count) if matched_count is not None else None,
        "sampling_limits": (
            "Counts are archived articles only (a collected sample, not every article each outlet published). "
            "Etilaatroz and Hasht-e Subh make up almost the whole archive; other outlets have very few articles, so cross-outlet "
            "comparisons beyond these two are not reliable. Daily coverage varies and some days have few or no archived articles. "
            "Longitudinal charts normalize to % share of archived articles in that slice rather than raw counts."
        ),
        "disclaimer_en": sample_disclaimer(DEFAULT_DATA_DIR, "en"),
        "disclaimer_fa": sample_disclaimer(DEFAULT_DATA_DIR, "fa"),
    }


def compute_corpus_denominators(
    con: duckdb.DuckDBPyConnection,
    cte: str,
    start_year: int = 2014,
    end_year: int = 2026,
    outlet: Optional[str] = None,
) -> Dict[str, Any]:
    """Return total deduplicated archived articles per year and per era for share normalization."""
    parts = [f"year BETWEEN {int(start_year)} AND {int(end_year)}"]
    if outlet:
        parts.append(f"outlet = '{outlet.replace(chr(39), chr(39)*2)}'")
    w = " AND ".join(parts)

    by_y = con.execute(
        f"WITH dedup AS ({cte}) SELECT year, COUNT(*) FROM dedup WHERE {w} GROUP BY year"
    ).fetchall()
    era_row = con.execute(
        f"""
        WITH dedup AS ({cte})
        SELECT
            COUNT(*),
            SUM(CASE WHEN published_date_gregorian < '2021-08-15' THEN 1 ELSE 0 END),
            SUM(CASE WHEN published_date_gregorian >= '2021-08-15' THEN 1 ELSE 0 END)
        FROM dedup WHERE {w}
        """
    ).fetchone()
    return {
        "by_year": {int(r[0]): int(r[1]) for r in by_y},
        "total": int(era_row[0] or 0),
        "pre_2021": int(era_row[1] or 0),
        "post_2021": int(era_row[2] or 0),
    }


def _dedup_articles_sql(data_dir: Path) -> str:
    articles_glob = str(data_dir / "articles" / "**" / "*.parquet")
    return f"""
        SELECT
            article_id,
            outlet,
            year,
            published_date_gregorian,
            published_date_shamsi,
            title_norm,
            body_norm,
            word_count,
            wayback_url,
            original_url
        FROM read_parquet('{articles_glob}', union_by_name=true, hive_partitioning=false)
        QUALIFY ROW_NUMBER() OVER (PARTITION BY original_url ORDER BY wayback_timestamp ASC) = 1
            AND ROW_NUMBER() OVER (PARTITION BY content_hash ORDER BY wayback_timestamp ASC) = 1
    """


def _build_where_clause(
    start_year: int = 2014,
    end_year: int = 2026,
    outlet: Optional[str] = None,
    province: Optional[str] = None,
    topic_index: Optional[int] = None,
    keyword: Optional[str] = None,
) -> str:
    parts = [f"year BETWEEN {int(start_year)} AND {int(end_year)}"]
    if outlet:
        safe_outlet = outlet.replace("'", "''")
        parts.append(f"outlet = '{safe_outlet}'")
    if province:
        prov_entry = PROVINCE_LOOKUP.get(province.strip().lower()) or PROVINCE_LOOKUP.get(province.strip())
        if prov_entry:
            safe_pat = prov_entry[2].replace("'", "''")
            parts.append(f"regexp_matches(title_norm || ' ' || body_norm, '{safe_pat}')")
    if topic_index is not None and 0 <= int(topic_index) < len(TOPIC_DEFINITIONS):
        safe_tpat = TOPIC_DEFINITIONS[int(topic_index)][2].replace("'", "''")
        parts.append(f"regexp_matches(title_norm || ' ' || substr(body_norm, 1, 1400), '{safe_tpat}')")
    if keyword:
        norm_kw = normalize_dari(keyword).strip()
        if norm_kw:
            parts += [sql_term_match(forms, "title_norm", "body_norm") for forms in keyword_groups(norm_kw)]
    return " AND ".join(parts)


def compute_corpus_overview(data_dir: Path = DEFAULT_DATA_DIR) -> Dict[str, Any]:
    """Return high-level metrics, outlet breakdown, yearly distribution, and training stats."""
    con = duckdb.connect()
    cte = _dedup_articles_sql(data_dir)

    totals = con.execute(
        f"WITH dedup AS ({cte}) SELECT COUNT(*), COALESCE(SUM(word_count), 0), MIN(year), MAX(year) FROM dedup"
    ).fetchone()

    by_outlet = con.execute(
        f"""
        WITH dedup AS ({cte})
        SELECT outlet, COUNT(*) AS articles, SUM(word_count) AS words, MIN(year), MAX(year)
        FROM dedup
        GROUP BY outlet
        ORDER BY articles DESC
        """
    ).fetchall()

    by_year = con.execute(
        f"""
        WITH dedup AS ({cte})
        SELECT year, COUNT(*) AS articles
        FROM dedup
        WHERE year BETWEEN 2014 AND 2026
        GROUP BY year
        ORDER BY year
        """
    ).fetchall()

    rag_meta: Dict[str, Any] = {}
    rag_meta_path = data_dir / "rag" / "index_meta.json"
    if rag_meta_path.exists():
        rag_meta = json.loads(rag_meta_path.read_text(encoding="utf-8"))

    train_meta: Dict[str, Any] = {}
    train_meta_path = data_dir / "training" / "dataset_summary.json"
    if train_meta_path.exists():
        train_meta = json.loads(train_meta_path.read_text(encoding="utf-8"))

    return {
        "total_articles": int(totals[0]),
        "total_words": int(totals[1]),
        "min_year": int(totals[2] or 2014),
        "max_year": int(totals[3] or 2026),
        "topics_catalog": [
            {"index": i, "label_en": en, "label_fa": fa}
            for i, (en, fa, _) in enumerate(TOPIC_DEFINITIONS)
        ],
        "outlets": [
            {
                "outlet": r[0],
                "label_en": OUTLET_LABELS.get(r[0], (r[0], r[0]))[0],
                "label_fa": OUTLET_LABELS.get(r[0], (r[0], r[0]))[1],
                "articles": int(r[1]),
                "words": int(r[2]),
                "min_year": int(r[3]),
                "max_year": int(r[4]),
            }
            for r in by_outlet
        ],
        "yearly_chart": {
            "type": "bar",
            "title": "Archived Persian-language Articles from Afghanistan by Year (2014–2026)",
            "title_fa": "تعداد مقالات فارسی افغانستان به تفکیک سال (۲۰۱۴ تا ۲۰۲۶)",
            "labels": [str(r[0]) for r in by_year],
            "datasets": [
                {
                    "label": "Articles / مقالات",
                    "data": [int(r[1]) for r in by_year],
                    "backgroundColor": ANARAM_PALETTE["rosewood"],
                }
            ],
        },
        "rag_index": rag_meta,
        "training_sets": train_meta,
    }


def compute_province_map_matrix(
    data_dir: Path = DEFAULT_DATA_DIR,
    topic_index: Optional[int] = None,
    start_year: int = 2014,
    end_year: int = 2026,
    outlet: Optional[str] = None,
    keyword: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute live choropleth counts + pre/post-2021 era shift for all 34 provinces of Afghanistan."""
    con = duckdb.connect()
    cte = _dedup_articles_sql(data_dir)
    where_sql = _build_where_clause(
        start_year=start_year,
        end_year=end_year,
        outlet=outlet,
        topic_index=topic_index,
        keyword=keyword,
    )

    exprs = []
    for i, (_, _, pat) in enumerate(AFGHAN_PROVINCES):
        safe_pat = pat.replace("'", "''")
        cond = f"regexp_matches(title_norm || ' ' || body_norm, '{safe_pat}')"
        exprs.append(f"SUM(CASE WHEN {cond} THEN 1 ELSE 0 END) AS p_{i}_all")
        exprs.append(f"SUM(CASE WHEN {cond} AND published_date_gregorian < '2021-08-15' THEN 1 ELSE 0 END) AS p_{i}_pre")
        exprs.append(f"SUM(CASE WHEN {cond} AND published_date_gregorian >= '2021-08-15' THEN 1 ELSE 0 END) AS p_{i}_post")

    row = con.execute(
        f"WITH dedup AS ({cte}) SELECT COUNT(*), {', '.join(exprs)} FROM dedup WHERE {where_sql}"
    ).fetchone()

    total_filtered = int(row[0] or 0)
    provinces: List[Dict[str, Any]] = []
    max_articles = 1

    for i, (en, fa, _) in enumerate(AFGHAN_PROVINCES):
        all_cnt = int(row[1 + i * 3] or 0)
        pre_cnt = int(row[2 + i * 3] or 0)
        post_cnt = int(row[3 + i * 3] or 0)
        max_articles = max(max_articles, all_cnt)
        # Normalized per-year rate shift: 2014–Aug 2021 (~7.62 yrs) vs Aug 2021–Dec 2026 (~5.38 yrs)
        pre_rate = pre_cnt / 7.62
        post_rate = post_cnt / 5.38
        shift_pct = round(((post_rate - pre_rate) / pre_rate) * 100.0, 1) if pre_rate > 0 else (100.0 if post_cnt > 0 else 0.0)
        provinces.append(
            {
                "province_en": en,
                "province_fa": fa,
                "articles": all_cnt,
                "share_pct": round((100.0 * all_cnt / total_filtered), 1) if total_filtered else 0.0,
                "pre_2021": pre_cnt,
                "post_2021": post_cnt,
                "era_rate_shift_pct": shift_pct,
            }
        )

    provinces_sorted = sorted(provinces, key=lambda x: x["articles"], reverse=True)
    topic_label = (
        {"index": topic_index, "label_en": TOPIC_DEFINITIONS[topic_index][0], "label_fa": TOPIC_DEFINITIONS[topic_index][1]}
        if topic_index is not None and 0 <= topic_index < len(TOPIC_DEFINITIONS)
        else {"index": None, "label_en": "All Topics", "label_fa": "همه موضوعات"}
    )

    return {
        "total_filtered_articles": total_filtered,
        "max_province_articles": max_articles,
        "topic": topic_label,
        "start_year": start_year,
        "end_year": end_year,
        "provinces": provinces_sorted,
        "by_name": {p["province_en"]: p for p in provinces},
    }


def compute_province_dossier(
    province: str,
    data_dir: Path = DEFAULT_DATA_DIR,
    topic_index: Optional[int] = None,
    start_year: int = 2014,
    end_year: int = 2026,
    outlet: Optional[str] = None,
    keyword: Optional[str] = None,
    limit: int = 18,
) -> Dict[str, Any]:
    """Build a deep investigative dossier for a single selected Afghan province."""
    entry = PROVINCE_LOOKUP.get(province.strip().lower()) or PROVINCE_LOOKUP.get(province.strip())
    if not entry:
        raise ValueError(f"Unknown province in Afghanistan: {province}")
    prov_en, prov_fa, _ = entry

    con = duckdb.connect()
    cte = _dedup_articles_sql(data_dir)
    where_sql = _build_where_clause(
        start_year=start_year,
        end_year=end_year,
        outlet=outlet,
        province=prov_en,
        topic_index=topic_index,
        keyword=keyword,
    )

    summary_row = con.execute(
        f"""
        WITH dedup AS ({cte})
        SELECT
            COUNT(*),
            COALESCE(SUM(word_count), 0),
            SUM(CASE WHEN published_date_gregorian < '2021-08-15' THEN 1 ELSE 0 END),
            SUM(CASE WHEN published_date_gregorian >= '2021-08-15' THEN 1 ELSE 0 END)
        FROM dedup
        WHERE {where_sql}
        """
    ).fetchone()

    total_cnt = int(summary_row[0] or 0)
    total_words = int(summary_row[1] or 0)
    pre_cnt = int(summary_row[2] or 0)
    post_cnt = int(summary_row[3] or 0)
    denoms = compute_corpus_denominators(con, cte, start_year=start_year, end_year=end_year, outlet=outlet)
    pre_share = (100.0 * pre_cnt / denoms["pre_2021"]) if denoms["pre_2021"] > 0 else 0.0
    post_share = (100.0 * post_cnt / denoms["post_2021"]) if denoms["post_2021"] > 0 else 0.0
    era_shift = round(((post_share - pre_share) / pre_share) * 100.0, 1) if pre_share > 0 else (100.0 if post_share > 0 else 0.0)

    # Yearly timeline (normalized to % share of archived articles in that year)
    yearly = con.execute(
        f"""
        WITH dedup AS ({cte})
        SELECT year, COUNT(*) AS cnt
        FROM dedup
        WHERE {where_sql}
        GROUP BY year
        ORDER BY year
        """
    ).fetchall()
    ymap = {int(r[0]): int(r[1]) for r in yearly}
    all_years = list(range(start_year, end_year + 1))
    yearly_shares = [
        round(100.0 * ymap.get(y, 0) / denoms["by_year"][y], 2) if denoms["by_year"].get(y, 0) > 0 else 0.0
        for y in all_years
    ]

    # Topic breakdown inside this province
    topic_exprs = [
        f"SUM(CASE WHEN regexp_matches(title_norm || ' ' || substr(body_norm, 1, 1400), '{pat}') THEN 1 ELSE 0 END)"
        for _, _, pat in TOPIC_DEFINITIONS
    ]
    trow = con.execute(f"WITH dedup AS ({cte}) SELECT {', '.join(topic_exprs)} FROM dedup WHERE {where_sql}").fetchone()
    topics = sorted(
        [
            {
                "index": i,
                "label_en": TOPIC_DEFINITIONS[i][0],
                "label_fa": TOPIC_DEFINITIONS[i][1],
                "articles": int(trow[i] or 0),
                "share_pct": round((100.0 * int(trow[i] or 0) / total_cnt), 1) if total_cnt else 0.0,
            }
            for i in range(len(TOPIC_DEFINITIONS))
        ],
        key=lambda x: x["articles"],
        reverse=True,
    )

    # Outlet breakdown
    outlets = con.execute(
        f"""
        WITH dedup AS ({cte})
        SELECT outlet, COUNT(*) AS cnt
        FROM dedup
        WHERE {where_sql}
        GROUP BY outlet
        ORDER BY cnt DESC
        """
    ).fetchall()

    # Representative primary articles (preferring title mentions first, then most recent)
    safe_p = entry[2].replace("'", "''")
    articles = con.execute(
        f"""
        WITH dedup AS ({cte})
        SELECT
            article_id,
            outlet,
            published_date_gregorian,
            published_date_shamsi,
            title_norm,
            substr(body_norm, 1, 260) AS excerpt,
            word_count,
            wayback_url
        FROM dedup
        WHERE {where_sql}
        ORDER BY
            CASE WHEN regexp_matches(title_norm, '{safe_p}') THEN 0 ELSE 1 END,
            published_date_gregorian DESC
        LIMIT {int(limit)}
        """
    ).fetchall()

    return {
        "province_en": prov_en,
        "province_fa": prov_fa,
        "total_articles": total_cnt,
        "total_words": total_words,
        "pre_2021": pre_cnt,
        "post_2021": post_cnt,
        "era_rate_shift_pct": era_shift,
        "timeline_chart": {
            "type": "line",
            "unit": "% of archived articles",
            "normalized": True,
            "title": f"{prov_en} ({prov_fa}) Coverage Share ({start_year}–{end_year})",
            "title_fa": f"سهم پوشش رسانه‌ای ولایت {prov_fa} (% از مقالات آرشیف، {start_year}–{end_year})",
            "labels": [str(y) for y in all_years],
            "raw_counts": [ymap.get(y, 0) for y in all_years],
            "denominators": [denoms["by_year"].get(y, 0) for y in all_years],
            "datasets": [
                {
                    "label": f"{prov_fa} (% Share)",
                    "data": yearly_shares,
                    "borderColor": ANARAM_PALETTE["rosewood"],
                    "backgroundColor": "rgba(180, 106, 114, 0.22)",
                }
            ],
            "methodology": make_chart_methodology(
                tool="province_dossier",
                formula="100 × (articles mentioning province in year Y) / (total archived articles in year Y)",
                scope=f"Province={prov_en}, Years={start_year}–{end_year}" + (f", Outlet={outlet}" if outlet else ", " + corpus_outlets_scope(data_dir)),
                total_sample=denoms["total"],
                matched_count=total_cnt,
            ),
        },
        "topics": topics,
        "outlets": [
            {
                "outlet": r[0],
                "label_en": OUTLET_LABELS.get(r[0], (r[0], r[0]))[0],
                "label_fa": OUTLET_LABELS.get(r[0], (r[0], r[0]))[1],
                "articles": int(r[1]),
            }
            for r in outlets
        ],
        "articles": [
            {
                "article_id": r[0],
                "outlet": r[1],
                "outlet_label_en": OUTLET_LABELS.get(r[1], (r[1], r[1]))[0],
                "outlet_label_fa": OUTLET_LABELS.get(r[1], (r[1], r[1]))[1],
                "date_gregorian": r[2],
                "date_shamsi": r[3],
                "title": r[4],
                "excerpt": r[5],
                "word_count": int(r[6]),
                "url": r[7],
            }
            for r in articles
        ],
    }


def _build_filtered_query_parts(
    data_dir: Path,
    start_year: int = 2014,
    end_year: int = 2026,
    outlet: Optional[str] = None,
    province: Optional[str] = None,
    topic_index: Optional[int] = None,
    keyword: Optional[str] = None,
    learned_topic_id: Optional[int] = None,
    entity: Optional[str] = None,
    framing: Optional[str] = None,
    tone: Optional[str] = None,
) -> Tuple[str, str, str]:
    """Build DuckDB FROM/JOIN clause, WHERE clause, and extra NLP SELECT columns for multi-filter queries."""
    nlp_path = data_dir / "nlp"
    topics_pq = nlp_path / "article_topics.parquet"
    framing_pq = nlp_path / "article_framing.parquet"
    mentions_pq = nlp_path / "entity_mentions.parquet"

    joins: List[str] = []
    extra_cols = ["NULL AS learned_topic_id", "NULL AS framing", "NULL AS tone"]
    if topics_pq.exists():
        joins.append(f"LEFT JOIN read_parquet('{topics_pq}') nt ON d.article_id = nt.article_id")
        extra_cols[0] = "nt.topic_id AS learned_topic_id"
    if framing_pq.exists():
        joins.append(f"LEFT JOIN read_parquet('{framing_pq}') nf ON d.article_id = nf.article_id")
        extra_cols[1] = "nf.framing AS framing"
        extra_cols[2] = "nf.tone AS tone"

    parts = [f"d.year BETWEEN {int(start_year)} AND {int(end_year)}"]
    if outlet:
        safe_outlet = outlet.replace("'", "''")
        parts.append(f"d.outlet = '{safe_outlet}'")
    if province:
        prov_entry = PROVINCE_LOOKUP.get(province.strip().lower()) or PROVINCE_LOOKUP.get(province.strip())
        if prov_entry:
            safe_pat = prov_entry[2].replace("'", "''")
            parts.append(f"regexp_matches(d.title_norm || ' ' || d.body_norm, '{safe_pat}')")
    if topic_index is not None and 0 <= int(topic_index) < len(TOPIC_DEFINITIONS):
        safe_tpat = TOPIC_DEFINITIONS[int(topic_index)][2].replace("'", "''")
        parts.append(f"regexp_matches(d.title_norm || ' ' || substr(d.body_norm, 1, 1400), '{safe_tpat}')")
    if keyword:
        norm_kw = normalize_dari(keyword).strip()
        if norm_kw:
            parts += [sql_term_match(forms, "d.title_norm", "d.body_norm") for forms in keyword_groups(norm_kw)]
    if learned_topic_id is not None and topics_pq.exists():
        parts.append(f"nt.topic_id = {int(learned_topic_id)}")
    if framing and framing_pq.exists():
        safe_fr = framing.strip().replace("'", "''")
        parts.append(f"nf.framing = '{safe_fr}'")
    if tone and framing_pq.exists():
        safe_tn = tone.strip().replace("'", "''")
        parts.append(f"nf.tone = '{safe_tn}'")
    if entity and mentions_pq.exists():
        norm_ent = normalize_dari(entity).strip().replace("'", "''")
        if norm_ent:
            parts.append(
                f"d.article_id IN (SELECT DISTINCT article_id FROM read_parquet('{mentions_pq}') WHERE entity = '{norm_ent}' OR lower(entity_en) = lower('{norm_ent}'))"
            )

    from_sql = f"dedup d {' '.join(joins)}"
    return from_sql, " AND ".join(parts), ", ".join(extra_cols)


def keyword_groups(keyword: str) -> List[List[str]]:
    """One group of word forms per idea; an article must match every group. English words are searched by their Persian forms."""
    return [forms for _, forms in english_search_terms(keyword)] or [term_forms(keyword)]


def search_archive_articles(
    data_dir: Path = DEFAULT_DATA_DIR,
    query: Optional[str] = None,
    province: Optional[str] = None,
    outlet: Optional[str] = None,
    topic_index: Optional[int] = None,
    learned_topic_id: Optional[int] = None,
    entity: Optional[str] = None,
    framing: Optional[str] = None,
    tone: Optional[str] = None,
    start_year: int = 2014,
    end_year: int = 2026,
    limit: int = 24,
    offset: int = 0,
) -> Dict[str, Any]:
    """Multi-faceted DuckDB archival search (outlet + province + topic + entity + framing + tone + keyword)."""
    con = duckdb.connect()
    cte = _dedup_articles_sql(data_dir)
    from_sql, where_sql, extra_cols = _build_filtered_query_parts(
        data_dir=data_dir,
        start_year=start_year,
        end_year=end_year,
        outlet=outlet,
        province=province,
        topic_index=topic_index,
        keyword=query,
        learned_topic_id=learned_topic_id,
        entity=entity,
        framing=framing,
        tone=tone,
    )

    counts = con.execute(
        f"""
        WITH dedup AS ({cte})
        SELECT
            COUNT(*),
            SUM(CASE WHEN d.published_date_gregorian < '2021-08-15' THEN 1 ELSE 0 END),
            SUM(CASE WHEN d.published_date_gregorian >= '2021-08-15' THEN 1 ELSE 0 END)
        FROM {from_sql}
        WHERE {where_sql}
        """
    ).fetchone()
    total = int(counts[0] or 0)
    pre_2021 = int(counts[1] or 0)
    post_2021 = int(counts[2] or 0)
    denoms = compute_corpus_denominators(con, cte, start_year=start_year, end_year=end_year, outlet=outlet)
    pre_share = (100.0 * pre_2021 / denoms["pre_2021"]) if denoms["pre_2021"] > 0 else 0.0
    post_share = (100.0 * post_2021 / denoms["post_2021"]) if denoms["post_2021"] > 0 else 0.0
    shift_pct = round(((post_share - pre_share) / pre_share) * 100.0, 1) if pre_share > 0 else (100.0 if post_share > 0 else 0.0)

    yearly = con.execute(
        f"WITH dedup AS ({cte}) SELECT d.year, COUNT(*) FROM {from_sql} WHERE {where_sql} GROUP BY d.year ORDER BY d.year"
    ).fetchall()
    ymap = {int(r[0]): int(r[1]) for r in yearly}
    all_years = list(range(start_year, end_year + 1))
    yearly_shares = [
        round(100.0 * ymap.get(y, 0) / denoms["by_year"][y], 2) if denoms["by_year"].get(y, 0) > 0 else 0.0
        for y in all_years
    ]

    outlets = con.execute(
        f"WITH dedup AS ({cte}) SELECT d.outlet, COUNT(*) FROM {from_sql} WHERE {where_sql} GROUP BY d.outlet ORDER BY COUNT(*) DESC"
    ).fetchall()

    rows = con.execute(
        f"""
        WITH dedup AS ({cte})
        SELECT
            d.article_id,
            d.outlet,
            d.published_date_gregorian,
            d.published_date_shamsi,
            d.title_norm,
            substr(d.body_norm, 1, 300) AS excerpt,
            d.word_count,
            d.wayback_url,
            {extra_cols}
        FROM {from_sql}
        WHERE {where_sql}
        ORDER BY d.published_date_gregorian DESC
        LIMIT {int(limit)} OFFSET {int(offset)}
        """
    ).fetchall()

    return {
        "total": total,
        "pre_2021": pre_2021,
        "post_2021": post_2021,
        "era_rate_shift_pct": shift_pct,
        "active_filters": {
            "q": query,
            "searched_as": [{"word": en, "forms": forms[:4]} for en, forms in english_search_terms(query or "")],
            "province": province,
            "outlet": outlet,
            "learned_topic_id": learned_topic_id,
            "entity": entity,
            "framing": framing,
            "tone": tone,
            "start_year": start_year,
            "end_year": end_year,
        },
        "timeline_chart": {
            "type": "line",
            "unit": "% of archived articles",
            "normalized": True,
            "title": f"Coverage Share Trend ({total:,} matching articles, % of yearly archive)",
            "labels": [str(y) for y in all_years],
            "raw_counts": [ymap.get(y, 0) for y in all_years],
            "denominators": [denoms["by_year"].get(y, 0) for y in all_years],
            "datasets": [
                {
                    "label": f"{query or entity or 'Matching Articles'} (% Share)",
                    "data": yearly_shares,
                    "borderColor": ANARAM_PALETTE["rosewood"],
                    "backgroundColor": "rgba(180, 106, 114, 0.2)",
                }
            ],
            "methodology": make_chart_methodology(
                tool="archive_search",
                formula="100 × (matching articles in year Y) / (total archived articles in year Y)",
                scope=f"Years={start_year}–{end_year}" + (f", Outlet={outlet}" if outlet else ", " + corpus_outlets_scope(data_dir)) + (f", Query={query}" if query else ""),
                total_sample=denoms["total"],
                matched_count=total,
            ),
        },
        "outlets": [
            {
                "outlet": r[0],
                "label_en": OUTLET_LABELS.get(r[0], (r[0], r[0]))[0],
                "label_fa": OUTLET_LABELS.get(r[0], (r[0], r[0]))[1],
                "articles": int(r[1]),
            }
            for r in outlets
        ],
        "articles": [
            {
                "article_id": r[0],
                "outlet": r[1],
                "outlet_label_en": OUTLET_LABELS.get(r[1], (r[1], r[1]))[0],
                "outlet_label_fa": OUTLET_LABELS.get(r[1], (r[1], r[1]))[1],
                "date_gregorian": r[2],
                "date_shamsi": r[3],
                "title": r[4],
                "excerpt": r[5],
                "word_count": int(r[6]),
                "url": r[7],
                "learned_topic_id": int(r[8]) if r[8] is not None else None,
                "framing": r[9],
                "tone": r[10],
            }
            for r in rows
        ],
    }


def get_article_display_mode() -> str:
    """Return 'snippet' (fair-use default for public deployments) or 'full' (private local research)."""
    raw = (os.getenv("ANARAM_ARTICLE_DISPLAY_MODE") or "snippet").strip().lower()
    return "full" if raw == "full" else "snippet"


def _make_fair_use_excerpt(body: str, max_chars: int = 460) -> Tuple[str, bool]:
    if not body or len(body) <= max_chars:
        return body, False
    cut = body[:max_chars].rsplit(" ", 1)[0].strip()
    return f"{cut}…", True


def get_full_article(
    article_id: str,
    data_dir: Path = DEFAULT_DATA_DIR,
    display_mode: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Fetch archived article (fair-use snippet by default, or full text if explicitly enabled) + citations."""
    con = duckdb.connect()
    cte = _dedup_articles_sql(data_dir)
    safe_id = article_id.replace("'", "''")
    row = con.execute(
        f"""
        WITH dedup AS ({cte})
        SELECT
            article_id, outlet, year, published_date_gregorian, published_date_shamsi,
            title_norm, body_norm, word_count, wayback_url, original_url
        FROM dedup
        WHERE article_id = '{safe_id}'
        LIMIT 1
        """
    ).fetchone()
    if not row:
        return None

    aid, outlet, year, d_greg, d_shamsi, title, body, wc, wb_url, orig_url = row
    out_en, out_fa = OUTLET_LABELS.get(outlet, (outlet, outlet))
    mode = (display_mode or get_article_display_mode()).strip().lower()
    if mode == "full":
        returned_body = body
        is_truncated = False
        attribution_notice = f"Full archived text (local research mode). Source: {out_en}."
    else:
        returned_body, is_truncated = _make_fair_use_excerpt(body, max_chars=460)
        attribution_notice = (
            f"Fair-use excerpt shown to respect publisher copyright. "
            f"Read the complete article at {out_en} or its permanent Wayback Machine snapshot."
        )

    cite_key = re.sub(r"[^a-zA-Z0-9_]", "", f"{outlet}_{year}_{aid[-6:]}")
    apa = f"{out_en} ({d_greg or year}). {title}. Indexed via Anaram (آنارام). {wb_url or orig_url}"
    bibtex = (
        f"@article{{{cite_key},\n"
        f"  author = {{{out_en}}},\n"
        f"  title = {{{title}}},\n"
        f"  year = {{{year}}},\n"
        f"  note = {{Shamsi date: {d_shamsi}; Indexed via Anaram (آنارام)}},\n"
        f"  url = {{{wb_url or orig_url}}}\n"
        f"}}"
    )
    return {
        "article_id": aid,
        "outlet": outlet,
        "outlet_label_en": out_en,
        "outlet_label_fa": out_fa,
        "year": int(year),
        "date_gregorian": d_greg,
        "date_shamsi": d_shamsi,
        "title": title,
        "body": returned_body,
        "display_mode": mode,
        "is_truncated": is_truncated,
        "attribution_notice": attribution_notice,
        "word_count": int(wc),
        "wayback_url": wb_url,
        "original_url": orig_url,
        "citation_apa": apa,
        "citation_bibtex": bibtex,
    }


def load_training_logs(data_dir: Path = DEFAULT_DATA_DIR) -> List[Dict[str, Any]]:
    """Load real recorded training runs from data/training/training_logs.json (never hard-coded)."""
    logs_path = data_dir / "training" / "training_logs.json"
    if not logs_path.exists():
        return []
    try:
        data = json.loads(logs_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "runs" in data:
            return list(data["runs"])
        if isinstance(data, list):
            return data
    except (OSError, ValueError) as exc:
        logger.warning("Failed to load training logs from %s: %s", logs_path, exc)
    return []


def import_trainer_state(
    trainer_state_path: Path,
    model_name: str,
    stage: str = "SFT",
    data_dir: Path = DEFAULT_DATA_DIR,
) -> Dict[str, Any]:
    """Import a real Hugging Face/TRL trainer_state.json log into data/training/training_logs.json."""
    raw = json.loads(trainer_state_path.read_text(encoding="utf-8"))
    history = raw.get("log_history") or []
    steps: List[int] = []
    losses: List[float] = []
    for entry in history:
        if "loss" in entry and "step" in entry:
            steps.append(int(entry["step"]))
            losses.append(round(float(entry["loss"]), 6))

    run_entry = {
        "model": model_name,
        "stage": stage,
        "source_file": str(trainer_state_path.name),
        "steps": steps,
        "loss": losses,
    }
    runs = load_training_logs(data_dir=data_dir)
    runs = [r for r in runs if not (r.get("model") == model_name and r.get("stage") == stage)]
    runs.append(run_entry)

    out_path = data_dir / "training" / "training_logs.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"runs": runs}, indent=2, ensure_ascii=False), encoding="utf-8")
    return run_entry


def export_articles_csv(
    data_dir: Path = DEFAULT_DATA_DIR,
    query: Optional[str] = None,
    province: Optional[str] = None,
    outlet: Optional[str] = None,
    topic_index: Optional[int] = None,
    learned_topic_id: Optional[int] = None,
    entity: Optional[str] = None,
    framing: Optional[str] = None,
    tone: Optional[str] = None,
    start_year: int = 2014,
    end_year: int = 2026,
    max_rows: int = 1500,
) -> str:
    """Export filtered researcher metadata dataset as UTF-8-BOM CSV (Excel-safe Persian, no publisher body text)."""
    con = duckdb.connect()
    cte = _dedup_articles_sql(data_dir)
    from_sql, where_sql, extra_cols = _build_filtered_query_parts(
        data_dir=data_dir,
        start_year=start_year,
        end_year=end_year,
        outlet=outlet,
        province=province,
        topic_index=topic_index,
        keyword=query,
        learned_topic_id=learned_topic_id,
        entity=entity,
        framing=framing,
        tone=tone,
    )
    rows = con.execute(
        f"""
        WITH dedup AS ({cte})
        SELECT
            d.article_id, d.outlet, d.year, d.published_date_gregorian, d.published_date_shamsi,
            d.title_norm, d.word_count, d.wayback_url, d.original_url, {extra_cols}
        FROM {from_sql}
        WHERE {where_sql}
        ORDER BY d.published_date_gregorian DESC
        LIMIT {int(max_rows)}
        """
    ).fetchall()

    buf = io.StringIO()
    buf.write("\ufeff")  # UTF-8 BOM for clean Persian rendering in Excel
    writer = csv.writer(buf)
    writer.writerow(
        [
            "article_id",
            "outlet",
            "year",
            "date_gregorian",
            "date_shamsi",
            "title",
            "word_count",
            "archive_url",
            "original_url",
            "learned_topic_id",
            "framing",
            "tone",
        ]
    )
    writer.writerows(rows)
    return buf.getvalue()


def export_articles_jsonl(
    data_dir: Path = DEFAULT_DATA_DIR,
    query: Optional[str] = None,
    province: Optional[str] = None,
    outlet: Optional[str] = None,
    topic_index: Optional[int] = None,
    learned_topic_id: Optional[int] = None,
    entity: Optional[str] = None,
    framing: Optional[str] = None,
    tone: Optional[str] = None,
    start_year: int = 2014,
    end_year: int = 2026,
    max_rows: int = 25000,
) -> str:
    """Export filtered researcher metadata + NLP annotations as NDJSON/JSONL (Pro bulk export)."""
    con = duckdb.connect()
    cte = _dedup_articles_sql(data_dir)
    from_sql, where_sql, extra_cols = _build_filtered_query_parts(
        data_dir=data_dir,
        start_year=start_year,
        end_year=end_year,
        outlet=outlet,
        province=province,
        topic_index=topic_index,
        keyword=query,
        learned_topic_id=learned_topic_id,
        entity=entity,
        framing=framing,
        tone=tone,
    )
    rows = con.execute(
        f"""
        WITH dedup AS ({cte})
        SELECT
            d.article_id, d.outlet, d.year, d.published_date_gregorian, d.published_date_shamsi,
            d.title_norm, d.word_count, d.wayback_url, d.original_url, {extra_cols}
        FROM {from_sql}
        WHERE {where_sql}
        ORDER BY d.published_date_gregorian DESC
        LIMIT {int(max_rows)}
        """
    ).fetchall()

    lines = []
    for r in rows:
        rec = {
            "article_id": r[0],
            "outlet": r[1],
            "year": int(r[2]),
            "date_gregorian": r[3],
            "date_shamsi": r[4],
            "title": r[5],
            "word_count": int(r[6]),
            "archive_url": r[7],
            "original_url": r[8],
            "learned_topic_id": int(r[9]) if r[9] is not None else None,
            "framing": r[10],
            "tone": r[11],
        }
        lines.append(json.dumps(rec, ensure_ascii=False))
    return "\n".join(lines) + ("\n" if lines else "")


def compute_top_topics(
    data_dir: Path = DEFAULT_DATA_DIR,
    top_n: int = 5,
    start_year: int = 2014,
    end_year: int = 2026,
    outlet: Optional[str] = None,
) -> Dict[str, Any]:
    """Classify all mined Afghan Persian articles into topics & compute Top-N + yearly trends."""
    con = duckdb.connect()
    cte = _dedup_articles_sql(data_dir)
    where_sql = _build_where_clause(start_year=start_year, end_year=end_year, outlet=outlet)

    total_articles = int(
        con.execute(f"WITH dedup AS ({cte}) SELECT COUNT(*) FROM dedup WHERE {where_sql}").fetchone()[0]
    )

    sum_exprs = []
    for idx, (_, _, pat) in enumerate(TOPIC_DEFINITIONS):
        safe_pat = pat.replace("'", "''")
        sum_exprs.append(
            f"SUM(CASE WHEN regexp_matches(title_norm || ' ' || substr(body_norm, 1, 1200), '{safe_pat}') THEN 1 ELSE 0 END) AS t_{idx}"
        )

    counts_row = con.execute(
        f"WITH dedup AS ({cte}) SELECT {', '.join(sum_exprs)} FROM dedup WHERE {where_sql}"
    ).fetchone()

    topic_rows = []
    for idx, (label_en, label_fa, _) in enumerate(TOPIC_DEFINITIONS):
        cnt = int(counts_row[idx] or 0)
        pct = round((100.0 * cnt / total_articles), 1) if total_articles else 0.0
        topic_rows.append(
            {
                "topic_index": idx,
                "topic_en": label_en,
                "topic_fa": label_fa,
                "topic_dari": label_fa,  # backward-compat alias for graph.py
                "articles": cnt,
                "share_pct": pct,
            }
        )

    topic_rows.sort(key=lambda x: x["articles"], reverse=True)
    top_topics = topic_rows[:top_n]

    yearly_exprs = []
    for t in top_topics:
        idx = t["topic_index"]
        safe_pat = TOPIC_DEFINITIONS[idx][2].replace("'", "''")
        yearly_exprs.append(
            f"SUM(CASE WHEN regexp_matches(title_norm || ' ' || substr(body_norm, 1, 1200), '{safe_pat}') THEN 1 ELSE 0 END) AS t_{idx}"
        )

    yearly_rows = con.execute(
        f"""
        WITH dedup AS ({cte})
        SELECT year, {', '.join(yearly_exprs)}
        FROM dedup
        WHERE {where_sql}
        GROUP BY year
        ORDER BY year
        """
    ).fetchall()

    years = [str(r[0]) for r in yearly_rows]
    trend_datasets = []
    for pos, t in enumerate(top_topics):
        trend_datasets.append(
            {
                "label": f"{t['topic_en']} ({t['topic_fa']})",
                "data": [int(r[pos + 1] or 0) for r in yearly_rows],
                "borderColor": CHART_COLORS[pos % len(CHART_COLORS)],
                "backgroundColor": CHART_COLORS[pos % len(CHART_COLORS)],
            }
        )

    return {
        "total_articles_analyzed": total_articles,
        "start_year": start_year,
        "end_year": end_year,
        "outlet_filter": outlet,
        "top_topics": top_topics,
        "all_topics": topic_rows,
        "chart": {
            "type": "bar",
            "title": f"Top {top_n} Media Topics Across {total_articles:,} Persian-language Articles from Afghanistan ({start_year}–{end_year})",
            "title_fa": f"{top_n} موضوع برتر در {total_articles:,} مقاله فارسی افغانستان ({start_year}–{end_year})",
            "labels": [f"{t['topic_en']} — {t['topic_fa']}" for t in top_topics],
            "datasets": [
                {
                    "label": "Articles Mentioning Topic",
                    "data": [t["articles"] for t in top_topics],
                    "backgroundColor": CHART_COLORS[: len(top_topics)],
                }
            ],
        },
        "trend_chart": {
            "type": "line",
            "title": f"Yearly Trend of Top {top_n} Topics ({start_year}–{end_year})",
            "title_fa": f"روند سالانه {top_n} موضوع برتر ({start_year}–{end_year})",
            "labels": years,
            "datasets": trend_datasets,
        },
    }


def compute_top_provinces(
    data_dir: Path = DEFAULT_DATA_DIR,
    top_n: int = 10,
    start_year: int = 2014,
    end_year: int = 2026,
) -> Dict[str, Any]:
    """Count Afghan province mentions across all mined articles."""
    matrix = compute_province_map_matrix(data_dir=data_dir, start_year=start_year, end_year=end_year)
    top_items = [
        {
            "province_en": p["province_en"],
            "province_fa": p["province_fa"],
            "province_dari": p["province_fa"],  # backward-compat alias
            "articles": p["articles"],
        }
        for p in matrix["provinces"][:top_n]
    ]
    return {
        "top_provinces": top_items,
        "chart": {
            "type": "bar",
            "title": f"Top {top_n} Most-Covered Provinces in Afghanistan ({start_year}–{end_year})",
            "title_fa": f"{top_n} ولایت پرخبر افغانستان ({start_year}–{end_year})",
            "labels": [f"{p['province_en']} ({p['province_fa']})" for p in top_items],
            "datasets": [
                {
                    "label": "Articles",
                    "data": [p["articles"] for p in top_items],
                    "backgroundColor": ANARAM_PALETTE["midnight_lagoon"],
                }
            ],
        },
    }


def compute_keyword_timeline(
    keyword: str,
    data_dir: Path = DEFAULT_DATA_DIR,
    start_year: int = 2014,
    end_year: int = 2026,
    outlet: Optional[str] = None,
) -> Dict[str, Any]:
    """Track year-by-year and outlet-by-outlet coverage of any Afghan Persian keyword across the archive."""
    norm_kw = normalize_dari(keyword).strip()
    if not norm_kw:
        raise ValueError("Keyword must not be empty.")
    res = search_archive_articles(
        data_dir=data_dir,
        query=norm_kw,
        outlet=outlet,
        start_year=start_year,
        end_year=end_year,
        limit=8,
    )
    return {
        "keyword": norm_kw,
        "total_matches": res["total"],
        "pre_2021": res["pre_2021"],
        "post_2021": res["post_2021"],
        "era_rate_shift_pct": res["era_rate_shift_pct"],
        "by_year": [
            {"year": int(y), "articles": int(raw_c), "share_pct": float(sh)}
            for y, raw_c, sh in zip(
                res["timeline_chart"]["labels"],
                res["timeline_chart"].get("raw_counts", res["timeline_chart"]["datasets"][0]["data"]),
                res["timeline_chart"]["datasets"][0]["data"],
            )
        ],
        "by_outlet": res["outlets"],
        "sample_articles": res["articles"],
        "chart": {
            "type": "line",
            "unit": "% of archived articles",
            "normalized": True,
            "title": f"Share of Coverage for «{norm_kw}» ({res['total']:,} articles, % of yearly archive)",
            "title_fa": f"سهم پوشش رسانه‌ای واژه «{norm_kw}» (% از آرشیف سالانه)",
            "labels": res["timeline_chart"]["labels"],
            "raw_counts": res["timeline_chart"].get("raw_counts", []),
            "denominators": res["timeline_chart"].get("denominators", []),
            "datasets": res["timeline_chart"]["datasets"],
            "methodology": res["timeline_chart"].get("methodology"),
        },
    }


def load_sample_dpo_pairs(data_dir: Path = DEFAULT_DATA_DIR, limit: int = 8) -> List[Dict[str, Any]]:
    """Load sample Afghan Persian vs. Iranian-Persian DPO pairs for inspection in the UI."""
    dpo_path = data_dir / "training" / "anaram_dari_dpo.jsonl"
    if not dpo_path.exists():
        dpo_path = data_dir / "training" / "shahmama_dari_dpo.jsonl"
    if not dpo_path.exists():
        return []
    out: List[Dict[str, Any]] = []
    with dpo_path.open("r", encoding="utf-8") as f:
        for line in f:
            if len(out) >= limit:
                break
            out.append(json.loads(line))
    return out
