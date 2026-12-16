from __future__ import annotations

import datetime as dt
import json
import logging
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import httpx

from anaram.analytics import (
    AFGHAN_PROVINCES,
    CHART_COLORS,
    OUTLET_LABELS,
    PROVINCE_LOOKUP,
    corpus_outlets_scope,
    corpus_total,
    _dedup_articles_sql,
    compute_corpus_denominators,
    compute_province_dossier,
    compute_province_map_matrix,
    compute_top_topics,
    make_chart_methodology,
    search_archive_articles,
)
from anaram.config import DEFAULT_DATA_DIR
from anaram.custom_analysis import compare_custom_cohorts
from anaram.lexicon import compute_lexicon_analysis
from anaram.nlp_common import nlp_dir
from anaram.nlp_events import load_events_summary
from anaram.nlp_framing import load_framing_summary
from anaram.nlp_keyness import load_keyness_summary
from anaram.nlp_ner import CANONICAL_ORGS, CANONICAL_PERSONS, load_ner_summary, query_entity_cooccurrence
from anaram.nlp_topics import load_learned_topics
from anaram.normalize import normalize_dari
from anaram.en_fa import LEXICON
from anaram.normalize import sql_term_match, term_regex
from anaram.query_parser import (
    AFGHAN_SCOPE_REGEX,
    EN_TO_AFGHAN_PERSIAN,
    content_terms,
    find_outlets,
    find_provinces,
    is_broad_question,
    term_forms,
    extract_temporal_filter,
    requires_afghanistan_scope,
)

logger = logging.getLogger(__name__)

# Strict JSON Schema for grammar-constrained decoding in llama.cpp, Ollama, and vLLM (4B-model-safe)
TOOL_CALL_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "tool": {
            "type": "string",
            "enum": [
                "timeline",
                "compare",
                "top",
                "find_articles",
                "summarize",
                "explain_spike",
                "lexicon",
            ],
        },
        "arguments": {
            "type": "object",
            "properties": {
                "term": {"type": ["string", "null"]},
                "terms": {"type": ["array", "null"], "items": {"type": "string"}},
                "query": {"type": ["string", "null"]},
                "what": {"type": ["string", "null"], "enum": ["provinces", "entities", "topics", "terms", "events", None]},
                "by": {"type": ["string", "null"], "enum": ["outlet", "era", "province", "term", None]},
                "a": {"type": ["string", "null"]},
                "b": {"type": ["string", "null"]},
                "entity": {"type": ["string", "null"]},
                "outlet": {"type": ["string", "null"]},
                "province": {"type": ["string", "null"]},
                "period": {"type": ["string", "null"]},
                "scope": {"type": ["string", "null"], "enum": ["province", "period", "event", "query", None]},
                "start_year": {"type": ["integer", "null"]},
                "end_year": {"type": ["integer", "null"]},
                "limit": {"type": ["integer", "null"]},
            },
            "additionalProperties": True,
        },
    },
    "required": ["tool", "arguments"],
    "additionalProperties": False,
}

# Clean 6-tool OpenAI-compatible schema registry
AGENT_TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "timeline",
            "description": "Show how coverage share (%) of a term, topic, or list of terms changed over time (2014-2026), normalized by yearly archived articles.",
            "parameters": {
                "type": "object",
                "properties": {
                    "term": {"type": "string", "nullable": True},
                    "terms": {"type": "array", "items": {"type": "string"}, "nullable": True},
                    "outlet": {"type": "string", "nullable": True},
                    "province": {"type": "string", "nullable": True},
                    "start_year": {"type": "integer", "default": 2014},
                    "end_year": {"type": "integer", "default": 2026},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare",
            "description": "Compare two outlets, eras (2014-2021 vs 2021-2026), provinces, or terms across normalized coverage share, editorial framing, and tone.",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "string", "nullable": True},
                    "b": {"type": "string", "nullable": True},
                    "by": {"type": "string", "enum": ["outlet", "era", "province", "term"], "default": "era"},
                    "term": {"type": "string", "nullable": True},
                    "terms": {"type": "array", "items": {"type": "string"}, "nullable": True},
                    "start_year": {"type": "integer", "default": 2014},
                    "end_year": {"type": "integer", "default": 2026},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "top",
            "description": "Rank top provinces, entities (including co-occurrence with an entity), learned topics, distinctive terms, or cross-outlet events.",
            "parameters": {
                "type": "object",
                "properties": {
                    "what": {"type": "string", "enum": ["provinces", "entities", "topics", "terms", "events"], "default": "topics"},
                    "term": {"type": "string", "nullable": True},
                    "entity": {"type": "string", "nullable": True},
                    "outlet": {"type": "string", "nullable": True},
                    "province": {"type": "string", "nullable": True},
                    "start_year": {"type": "integer", "default": 2014},
                    "end_year": {"type": "integer", "default": 2026},
                    "limit": {"type": "integer", "default": 10},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_articles",
            "description": "Search the 380,311-chunk Hybrid RAG archive for specific reporting, quotes, or factual context.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "outlet": {"type": "string", "nullable": True},
                    "province": {"type": "string", "nullable": True},
                    "start_year": {"type": "integer", "default": 2014},
                    "end_year": {"type": "integer", "default": 2026},
                    "top_k": {"type": "integer", "default": 6},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "summarize",
            "description": "Narrate and summarize coverage for a province, time period, or clustered multi-outlet event.",
            "parameters": {
                "type": "object",
                "properties": {
                    "scope": {"type": "string", "enum": ["province", "period", "event", "query"], "default": "period"},
                    "province": {"type": "string", "nullable": True},
                    "event_id": {"type": "string", "nullable": True},
                    "query": {"type": "string", "nullable": True},
                    "outlet": {"type": "string", "nullable": True},
                    "start_year": {"type": "integer", "default": 2014},
                    "end_year": {"type": "integer", "default": 2026},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "explain_spike",
            "description": "Identify the peak period (by normalized share) for a term and surface the specific articles and outlets that drove the spike.",
            "parameters": {
                "type": "object",
                "properties": {
                    "term": {"type": "string"},
                    "period": {"type": "string", "nullable": True, "description": "Optional year (e.g. '2022') or YYYY-MM month."},
                    "outlet": {"type": "string", "nullable": True},
                    "province": {"type": "string", "nullable": True},
                },
                "required": ["term"],
            },
        },
    },
]

_EN_TO_FA_TERMS: Dict[str, str] = {**{k: v[0] for k, v in LEXICON.items()}, **EN_TO_AFGHAN_PERSIAN}

_OUTLET_ALIASES: Dict[str, Tuple[str, ...]] = {
    "etilaatroz": ("etilaatroz", "اطلاعات روز"),
    "hashte_subh": ("8am", "hasht", "۸صبح", "هشت صبح"),
    "pajhwok_dari": ("pajhwok", "پژواک"),
    "azadi_radio": ("azadi", "رادیو آزادی", "آزادی"),
    "bbc_dari": ("bbc", "بی‌بی‌سی", "بی بی سی"),
    "tolonews_dari": ("tolonews", "tolo", "طلوع"),
    "afghanistan_intl": ("afintl", "afghanistan international", "افغانستان اینترنشنال", "اینترنشنال"),
}


def _resolve_outlet_key(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    low = str(raw).strip().lower()
    if low in OUTLET_LABELS:
        return low
    for key, aliases in _OUTLET_ALIASES.items():
        if any(a in low or a in str(raw) for a in aliases):
            return key
    return None


def _normalize_search_term(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    clean = normalize_dari(str(raw)).strip(" «»\"'؟?!.")
    low = clean.lower()
    if low in _EN_TO_FA_TERMS:
        return _EN_TO_FA_TERMS[low]
    return clean or None


def _count_in_english(term_en: str, term: str, forms: List[str], period: str, mentions: int, headlines: int, total: int, share: float, by_outlet: List[Any], rows: List[Any]) -> str:
    """Exact counts in English. Written here, not by a model."""
    name = f"“{term_en}” ({term})" if term_en else f"“{term}”"
    stories = lambda n: f"{n:,} {'story' if n == 1 else 'stories'}"  # noqa: E731
    if not mentions:
        return f"No story in the archive from {period} mentions {name}. The archive has {stories(total)} from this period."
    out = [f"{stories(mentions)} in the archive from {period} mention{'s' if mentions == 1 else ''} {name}. That is {share}% of the {stories(total)} from this period.", "",
           f"• In the headline: {stories(headlines)}"]
    if by_outlet:
        out.append("• Headlines by outlet: " + ", ".join(f"{OUTLET_LABELS.get(o, (o, o))[0]} {c:,}" for o, c in by_outlet[:5]))
    out.append(f"• Persian forms counted: {', '.join(forms[:6])}")
    out.append("• This counts stories, not events. Several stories can be about one event.")
    if rows:
        out += ["", "The stories below are examples, with their original Persian headlines."]
    return "\n".join(out)


def _run_period_count_tool(args: Dict[str, Any], data_dir: Path) -> Dict[str, Any]:
    """Exact DuckDB count & breakdown for a specific month (YYYY-MM) or year (YYYY) with Afghan scope & synonyms."""
    term = _normalize_search_term(args.get("term"))
    if not term:
        raise ValueError("count_period needs a term to count")
    synonyms = term_forms(term)
    start_date, end_date = args.get("start_date"), args.get("end_date")
    date_prefix = str(args.get("date_prefix") or "").strip()
    period_en = str(args.get("period_label_en") or date_prefix or "2014–2026")
    period_fa = str(args.get("period_label_fa") or date_prefix or "۲۰۱۴–۲۰۲۶")
    outlet = _resolve_outlet_key(args.get("outlet"))
    province = args.get("province") or None
    afghan_only = bool(args.get("afghan_only", True))

    con = duckdb.connect()
    cte = _dedup_articles_sql(data_dir)

    base_where = ["1=1"]
    if date_prefix:
        safe_dp = date_prefix.replace("'", "''")
        base_where.append(f"published_date_gregorian LIKE '{safe_dp}%'")
    elif start_date and end_date:
        base_where.append(f"published_date_gregorian BETWEEN '{dt.date.fromisoformat(start_date)}' AND '{dt.date.fromisoformat(end_date)}'")
    if outlet:
        safe_o = outlet.replace("'", "''")
        base_where.append(f"outlet = '{safe_o}'")
    if province:
        prov_entry = PROVINCE_LOOKUP.get(province.strip().lower()) or PROVINCE_LOOKUP.get(province.strip())
        if prov_entry:
            safe_p = prov_entry[2].replace("'", "''")
            base_where.append(f"regexp_matches(title_norm || ' ' || body_norm, '{safe_p}')")

    base_sql = " AND ".join(base_where)
    total_period_articles = int(
        con.execute(f"WITH dedup AS ({cte}) SELECT COUNT(*) FROM dedup WHERE {base_sql}").fetchone()[0] or 0
    )

    if total_period_articles == 0:
        return {
            "tool": "count_period",
            "abstained": True,
            "arguments": {
                "term": term,
                "date_prefix": date_prefix,
                "outlet": outlet,
                "province": province,
                "afghan_only": afghan_only,
            },
            "summary_fa": (
                f"در آرشیف فعلی {corpus_total(data_dir):,} مقاله‌ای آنارام هیچ مقاله‌ای برای بازه زمانی {period_fa} ({period_en})"
                + (f" در ولایت {province}" if province else "")
                + " ثبت نشده است (۰ مقاله). بنابراین اطلاعات کافی برای پاسخ به این پرسش در آرشیف موجود نیست."
            ),
            "charts": [],
            "direct_citations": [],
            "follow_ups": [
                {"label": f"Timeline of «{term}» (2014–2026)", "query": f"Timeline of {term} from 2014 to 2026"},
                {"label": "Check archive coverage", "query": "What are the top topics covered across Afghanistan’s Persian-language media from 2014 to 2026?"},
            ],
            "explore_filters": {"q": term, "outlet": outlet, "province": province},
            "search_hint": term,
        }

    title_cond = sql_term_match(synonyms, "title_norm")
    any_cond = sql_term_match(synonyms, "title_norm", "body_norm")

    geo_cond = "1=1"
    if afghan_only:
        safe_geo = AFGHAN_SCOPE_REGEX.replace("'", "''")
        foreign_pat = "(ترامپ|اسرائیل|غزه|اوکراین|خاورمیانه|لبنان|سوریه|نتانیاهو)"
        geo_cond = (
            f"(regexp_matches(title_norm || ' ' || substr(body_norm, 1, 1500), '{safe_geo}') "
            f"AND NOT (regexp_matches(title_norm, '{foreign_pat}') AND NOT regexp_matches(title_norm, '{safe_geo}')))"
        )

    headline_count = int(
        con.execute(
            f"WITH dedup AS ({cte}) SELECT COUNT(*) FROM dedup WHERE {base_sql} AND {geo_cond} AND ({title_cond})"
        ).fetchone()[0]
        or 0
    )
    mention_count = int(
        con.execute(
            f"WITH dedup AS ({cte}) SELECT COUNT(*) FROM dedup WHERE {base_sql} AND {geo_cond} AND ({any_cond})"
        ).fetchone()[0]
        or 0
    )
    headline_share = round(100.0 * headline_count / max(1, total_period_articles), 1) if total_period_articles else 0.0
    mention_share = round(100.0 * mention_count / max(1, total_period_articles), 1) if total_period_articles else 0.0

    # Breakdown by outlet (headline matches)
    by_outlet = con.execute(
        f"""
        WITH dedup AS ({cte})
        SELECT outlet, COUNT(*) AS cnt
        FROM dedup
        WHERE {base_sql} AND {geo_cond} AND ({title_cond})
        GROUP BY outlet
        ORDER BY cnt DESC
        """
    ).fetchall()

    # Granular timeline inside period: daily if YYYY-MM, monthly if YYYY
    is_month = len(date_prefix) == 7
    bucket_expr = "substr(published_date_gregorian, 1, 10)" if is_month else "substr(published_date_gregorian, 1, 7)"
    timeline_rows = con.execute(
        f"""
        WITH dedup AS ({cte})
        SELECT {bucket_expr} AS bucket, COUNT(*) AS cnt
        FROM dedup
        WHERE {base_sql} AND {geo_cond} AND ({title_cond}) AND length(published_date_gregorian) >= 7
        GROUP BY bucket
        ORDER BY bucket ASC
        """
    ).fetchall()

    # Exact dated sample articles (strictly inside this period!)
    sample_rows = con.execute(
        f"""
        WITH dedup AS ({cte})
        SELECT outlet, published_date_gregorian, published_date_shamsi, title_norm, substr(body_norm, 1, 280), wayback_url
        FROM dedup
        WHERE {base_sql} AND {geo_cond} AND ({title_cond})
        ORDER BY published_date_gregorian DESC
        LIMIT 8
        """
    ).fetchall()
    if not sample_rows and mention_count > 0:
        sample_rows = con.execute(
            f"""
            WITH dedup AS ({cte})
            SELECT outlet, published_date_gregorian, published_date_shamsi, title_norm, substr(body_norm, 1, 280), wayback_url
            FROM dedup
            WHERE {base_sql} AND {geo_cond} AND ({any_cond})
            ORDER BY published_date_gregorian DESC
            LIMIT 8
            """
        ).fetchall()

    direct_citations = [
        {
            "outlet": r[0],
            "date_gregorian": r[1] or "",
            "date_shamsi": r[2] or "",
            "title": r[3] or "",
            "wayback_url": r[5] or "",
        }
        for r in sample_rows
    ]

    # Check A1 deduplicated events & casualty counts when available so we explicitly distinguish
    # "archived articles" from "deduplicated events" at the source!
    a1_event_line = ""
    a1_events_path = data_dir / "analysis" / "events_casualties" / "events.parquet"
    if a1_events_path.exists():
        try:
            a1_where = ["first_date LIKE ?"]
            a1_params: List[Any] = [f"{date_prefix}%"]
            if province:
                a1_where.append("province = ?")
                a1_params.append(province)
            syn_ev_cond = " OR ".join("headline LIKE ?" for _ in synonyms)
            a1_params.extend([f"%{s}%" for s in synonyms])
            a1_row = con.execute(
                f"""
                SELECT
                    COUNT(*) AS dedup_events,
                    COALESCE(SUM(n_articles), 0) AS grouped_articles,
                    COALESCE(SUM(CASE WHEN is_casualty_event THEN 1 ELSE 0 END), 0) AS casualty_events,
                    COALESCE(SUM(COALESCE(killed_median, 0)), 0) AS killed_sum,
                    COALESCE(SUM(COALESCE(wounded_median, 0)), 0) AS wounded_sum
                FROM read_parquet('{a1_events_path.as_posix()}')
                WHERE {' AND '.join(a1_where)} AND ({syn_ev_cond})
                """,
                a1_params,
            ).fetchone()
            if a1_row and int(a1_row[0]) > 0:
                dedup_ev, grp_art, cas_ev, k_sum, w_sum = (int(x) for x in a1_row)
                a1_event_line = (
                    f"• شمارش رویدادهای بدون تکرار (پایگاه رویداد A1): {dedup_ev:,} رویداد متمایز "
                    f"(تجمیع‌شده از {grp_art:,} مقاله؛ {cas_ev:,} رویداد با گزارش تلفات، "
                    f"مجموع میانه گزارش‌شده: {k_sum:,} کشته و {w_sum:,} زخمی)."
                )
        except Exception:
            pass

    syn_display = "، ".join(synonyms[:6])
    outlet_parts = [f"{OUTLET_LABELS.get(o, (o, o))[1]} ({c} گزارش)" for o, c in by_outlet[:5]]
    lines = [
        f"شمارش دقیق گزارش‌های مرتبط با «{term}» ({syn_display}) در افغانستان در بازه زمانی {period_fa} ({period_en}):",
        f"• تعداد مقالات با موضوع مستقیم در تیتر (Article Count): {headline_count:,} مقاله ({headline_share}٪ از کل {total_period_articles:,} مقاله آرشیف‌شده در {period_fa}).",
        f"• کل مقالاتی که در متن یا تیتر به این موضوع اشاره کرده‌اند: {mention_count:,} مقاله ({mention_share}٪ از کل آرشیف این بازه).",
    ]
    if a1_event_line:
        lines.append(a1_event_line)
    if outlet_parts:
        lines.append("• تفکیک بر اساس رسانه (تیترهای مستقیم): " + " | ".join(outlet_parts) + ".")
    if sample_rows:
        lines.append(f"• نمونه تیترهای ثبت‌شده در {period_fa}:")
        for o, dg, _, title, _, _ in sample_rows[:4]:
            o_fa = OUTLET_LABELS.get(o, (o, o))[1]
            lines.append(f"  - [{o_fa} | {dg}] {title}")
    lines.append(
        "• یادداشت روش‌شناختی: تعداد مقالات (Article Count) با تعداد رویدادهای واقعی (Deduplicated Event Count) متفاوت است؛ چند رسانه یا چند گزارش ممکن است یک رویداد واحد را پوشش دهند و آمار پایگاه رویداد A1 تنها بازتاب‌دهنده گزارش‌های موجود در آرشیف آنارام است."
    )

    charts: List[Dict[str, Any]] = []
    if timeline_rows:
        charts.append(
            {
                "type": "bar",
                "unit": "headline reports",
                "normalized": False,
                "title": f"Archived Headline Reports Matching «{term}» in {period_en} ({headline_count} of {total_period_articles} articles)",
                "title_fa": f"توزیع زمانی گزارش‌های «{term}» در {period_fa}",
                "labels": [r[0] for r in timeline_rows],
                "datasets": [
                    {
                        "label": f"{term} — Headline Reports ({period_en})",
                        "data": [int(r[1]) for r in timeline_rows],
                        "backgroundColor": CHART_COLORS[0],
                        "borderRadius": 5,
                    }
                ],
                "methodology": make_chart_methodology(
                    tool="count_period",
                    formula=f"Exact DuckDB count of deduplicated articles with published_date_gregorian LIKE '{date_prefix}%' matching headline synonyms ({syn_display}) and Afghanistan scope",
                    scope=f"Period={period_en}, Total archived in period={total_period_articles:,}",
                    total_sample=total_period_articles,
                    matched_count=headline_count,
                ),
            }
        )
    if by_outlet:
        charts.append(
            {
                "type": "bar",
                "unit": "headline reports",
                "normalized": False,
                "title": f"Outlet Breakdown for «{term}» in {period_en}",
                "title_fa": f"تفکیک رسانه‌ای گزارش‌های «{term}» در {period_fa}",
                "labels": [OUTLET_LABELS.get(o, (o, o))[0] for o, _ in by_outlet],
                "datasets": [
                    {
                        "label": f"Headline Reports ({period_en})",
                        "data": [int(c) for _, c in by_outlet],
                        "backgroundColor": CHART_COLORS[1],
                        "borderRadius": 5,
                    }
                ],
                "methodology": make_chart_methodology(
                    tool="count_period",
                    formula=f"Exact count of matching headline reports per outlet during {period_en}",
                    scope=f"Period={period_en}",
                    total_sample=total_period_articles,
                    matched_count=headline_count,
                ),
            }
        )

    y_int = int((date_prefix or start_date or '2020')[:4])
    return {
        "tool": "count_period",
        "arguments": {
            "term": term,
            "date_prefix": date_prefix,
            "outlet": outlet,
            "province": province,
            "afghan_only": afghan_only,
        },
        "summary_fa": "\n".join(lines),
        "counts": {"mention_count": mention_count, "headline_count": headline_count, "period_total": total_period_articles},
        # Exact numbers are stated by code, never by the language model (a 4B model once read the title-only count "0" as the total).
        "headline_fa": (
            f"در {period_fa}، {mention_count:,} مقاله در آرشیف آنارام به «{term}» اشاره کرده‌اند "
            f"({headline_count:,} مورد در تیتر؛ {mention_share}٪ از {total_period_articles:,} مقاله این بازه)."
            if mention_count
            else f"در {period_fa}، هیچ مقاله‌ای در آرشیف آنارام به «{term}» اشاره نکرده است (از {total_period_articles:,} مقاله این بازه)."
        ),
        "answer_en": _count_in_english(args.get("term_en") or "", term, synonyms, period_en, mention_count, headline_count, total_period_articles, mention_share, by_outlet, sample_rows),
        "charts": charts,
        "direct_citations": direct_citations,
        "follow_ups": [
            {"label": f"Show full {y_int} monthly trend", "query": f"How many {term} reports happened in {y_int}?"},
            {"label": f"Compare «{term}» across 2014–2026", "query": f"Timeline of {term} from 2014 to 2026"},
            {"label": "Which provinces had the most?", "query": f"Which provinces got the most coverage of {term} in {y_int}?"},
            {"label": "Compare Etilaatroz vs Hasht-e Subh", "query": f"Compare Etilaatroz and 8am on {term}"},
        ],
        "explore_filters": {"q": term, "outlet": outlet, "province": province, "start_year": y_int, "end_year": y_int},
        "search_hint": " ".join(synonyms[:4]),
    }


def _run_timeline_tool(args: Dict[str, Any], data_dir: Path) -> Dict[str, Any]:
    raw_terms = args.get("terms") or ([args["term"]] if args.get("term") else [])
    terms = [t for t in (_normalize_search_term(x) for x in raw_terms) if t][:4]
    if not terms:
        terms = ["افغانستان"]

    sy = int(args.get("start_year") or 2014)
    ey = int(args.get("end_year") or 2026)
    outlet = _resolve_outlet_key(args.get("outlet"))
    province = args.get("province") or None

    con = duckdb.connect()
    cte = _dedup_articles_sql(data_dir)
    denoms = compute_corpus_denominators(con, cte, start_year=sy, end_year=ey, outlet=outlet)
    all_years = list(range(sy, ey + 1))

    datasets = []
    summary_lines = []
    peak_year_overall = None
    peak_share_overall = -1.0
    total_matched_first = 0

    for idx, term in enumerate(terms):
        res = search_archive_articles(
            data_dir=data_dir,
            query=term,
            outlet=outlet,
            province=province,
            start_year=sy,
            end_year=ey,
            limit=5,
        )
        shares = res["timeline_chart"]["datasets"][0]["data"]
        raws = res["timeline_chart"].get("raw_counts", [])
        if idx == 0:
            total_matched_first = res["total"]
        datasets.append(
            {
                "label": f"{term} (% Share)",
                "data": shares,
                "borderColor": CHART_COLORS[idx % len(CHART_COLORS)],
                "backgroundColor": "rgba(180,106,114,0.14)" if len(terms) == 1 else "transparent",
                "tension": 0.3,
            }
        )
        if shares:
            bi = max(range(len(shares)), key=lambda i: shares[i])
            p_yr = all_years[bi]
            p_sh = shares[bi]
            p_raw = raws[bi] if bi < len(raws) else 0
            if idx == 0 or p_sh > peak_share_overall:
                peak_share_overall = p_sh
                peak_year_overall = p_yr
            shift = res["era_rate_shift_pct"]
            summary_lines.append(
                f"• «{term}»: {res['total']:,} مقاله ({res['pre_2021']:,} پیش از اگست ۲۰۲۱؛ {res['post_2021']:,} پس از آن | تغییر سهم نرمال‌شده: {shift:+.1f}٪). اوج سهم پوشش در سال {p_yr} با {p_sh}٪ از مقالات آرشیف آن سال ({p_raw:,} مقاله)."
            )

    scope_desc = f"Terms={', '.join(terms)}, Years={sy}–{ey}" + (f", Outlet={outlet}" if outlet else ", " + corpus_outlets_scope(data_dir)) + (f", Province={province}" if province else "")
    chart = {
        "type": "line",
        "unit": "% of archived articles",
        "normalized": True,
        "title": f"Normalized Coverage Share (% of Yearly Archive): {' vs. '.join(terms)} ({sy}–{ey})",
        "title_fa": f"سهم نرمال‌شده پوشش رسانه‌ای: {' / '.join(terms)} ({sy}–{ey})",
        "labels": [str(y) for y in all_years],
        "datasets": datasets,
        "methodology": make_chart_methodology(
            tool="timeline",
            formula="100 × (articles matching term in year Y) / (total archived articles in year Y for selected scope)",
            scope=scope_desc,
            total_sample=denoms["total"],
            matched_count=total_matched_first,
        ),
    }

    primary_term = terms[0]
    follow_ups = [
        {"label": f"Why did «{primary_term}» peak in {peak_year_overall}?", "query": f"Explain why coverage of {primary_term} spiked in {peak_year_overall}"},
        {"label": "Compare TOLOnews vs Etilaatroz", "query": f"Compare how TOLOnews and Etilaatroz covered {primary_term}"},
        {"label": "Show only Herat", "query": f"Timeline of {primary_term} in Herat"},
        {"label": "Which provinces covered this most?", "query": f"Which provinces got the highest share of {primary_term} coverage?"},
    ]
    return {
        "tool": "timeline",
        "arguments": {"terms": terms, "outlet": outlet, "province": province, "start_year": sy, "end_year": ey},
        "summary_fa": "تحلیل روند سهم نرمال‌شده پوشش (بر اساس درصد از کل مقالات آرشیف هر سال):\n" + "\n".join(summary_lines),
        "charts": [chart],
        "follow_ups": follow_ups,
        "explore_filters": {"q": primary_term, "outlet": outlet, "province": province, "start_year": sy, "end_year": ey},
        "search_hint": primary_term,
    }


def _run_compare_tool(args: Dict[str, Any], data_dir: Path) -> Dict[str, Any]:
    by = (args.get("by") or "era").strip().lower()
    term = _normalize_search_term(args.get("term"))
    sy = int(args.get("start_year") or 2014)
    ey = int(args.get("end_year") or 2026)

    # Support comparing multiple terms across outlets!
    if by == "term" and args.get("terms"):
        terms = [t for t in (_normalize_search_term(x) for x in args["terms"]) if t][:4]
        con = duckdb.connect()
        cte = _dedup_articles_sql(data_dir)
        outlet_totals = dict(
            con.execute(f"WITH dedup AS ({cte}) SELECT outlet, COUNT(*) FROM dedup WHERE year BETWEEN {sy} AND {ey} GROUP BY outlet").fetchall()
        )
        outlets_order = sorted(outlet_totals.keys(), key=lambda o: outlet_totals[o], reverse=True)
        datasets = []
        lines = [f"مقایسه سهم پوشش واژگان ({'، '.join(terms)}) به تفکیک رسانه (نرمال‌شده به درصد مقالات هر رسانه):"]
        for i, t in enumerate(terms):
            o_hits = dict(
                con.execute(
                    f"WITH dedup AS ({cte}) SELECT outlet, COUNT(*) FROM dedup WHERE year BETWEEN {sy} AND {ey} AND {sql_term_match(term_forms(t), 'title_norm', 'body_norm')} GROUP BY outlet"
                ).fetchall()
            )
            shares = [round(100.0 * o_hits.get(o, 0) / max(1, outlet_totals[o]), 2) for o in outlets_order]
            datasets.append({"label": f"{t} (% Share)", "data": shares, "backgroundColor": CHART_COLORS[i % len(CHART_COLORS)]})
            best_o = outlets_order[max(range(len(shares)), key=lambda j: shares[j])] if outlets_order else ""
            lines.append(f"• «{t}»: بیشترین سهم در {OUTLET_LABELS.get(best_o, (best_o, best_o))[1]} ({max(shares) if shares else 0}٪).")

        chart = {
            "type": "bar",
            "unit": "% of outlet's archived articles",
            "normalized": True,
            "title": f"Term Share Comparison Across Outlets: {' vs. '.join(terms)}",
            "labels": [OUTLET_LABELS.get(o, (o, o))[1] for o in outlets_order],
            "datasets": datasets,
            "methodology": make_chart_methodology(
                tool="compare(by=term)",
                formula="100 × (articles in outlet O matching term) / (total archived articles in outlet O)",
                scope=f"Terms={', '.join(terms)}, Years={sy}–{ey}",
                total_sample=sum(outlet_totals.values()),
            ),
        }
        return {
            "tool": "compare",
            "arguments": {"by": "term", "terms": terms, "start_year": sy, "end_year": ey},
            "summary_fa": "\n".join(lines),
            "charts": [chart],
            "follow_ups": [
                {"label": "See yearly timeline", "query": f"Timeline of {', '.join(terms)}"},
                {"label": "Compare pre vs post-2021", "query": f"Compare 2014-2021 vs 2021-2026 coverage of {terms[0]}"},
            ],
            "explore_filters": {"q": terms[0]},
            "search_hint": terms[0],
        }

    # Build Cohort A & Cohort B cleanly (supports pre-supplied cohort dicts too!)
    if isinstance(args.get("cohort_a"), dict) and isinstance(args.get("cohort_b"), dict):
        ca, cb = args["cohort_a"], args["cohort_b"]
    elif by == "outlet":
        oa = _resolve_outlet_key(args.get("a")) or "etilaatroz"
        ob = _resolve_outlet_key(args.get("b")) or "bbc_dari"
        ca = {"label": OUTLET_LABELS[oa][0], "outlet": oa, "keyword": term, "start_year": sy, "end_year": ey}
        cb = {"label": OUTLET_LABELS[ob][0], "outlet": ob, "keyword": term, "start_year": sy, "end_year": ey}
    elif by == "province":
        pa = str(args.get("a") or "Kabul")
        pb = str(args.get("b") or "Herat")
        ca = {"label": pa, "province": pa, "keyword": term, "start_year": sy, "end_year": ey}
        cb = {"label": pb, "province": pb, "keyword": term, "start_year": sy, "end_year": ey}
    else:
        oa = _resolve_outlet_key(args.get("outlet"))
        ca = {"label": "2014–2021 (Republic Era)", "start_year": 2014, "end_year": 2021, "outlet": oa, "keyword": term}
        cb = {"label": "2021–2026 (Post-Aug 2021)", "start_year": 2022, "end_year": 2026, "outlet": oa, "keyword": term}

    cmp = compare_custom_cohorts(ca, cb, data_dir=data_dir)
    a, b = cmp["cohort_a"], cmp["cohort_b"]
    charts = [cmp["chart_framing_compare"], cmp["chart_tone_compare"]]

    # Also compute normalized share (%) of each cohort when comparing outlets with a term!
    extra_share_line = ""
    if by == "outlet" and term:
        oa, ob = ca.get("outlet"), cb.get("outlet")
        con = duckdb.connect()
        cte = _dedup_articles_sql(data_dir)
        da = compute_corpus_denominators(con, cte, start_year=sy, end_year=ey, outlet=oa)
        db = compute_corpus_denominators(con, cte, start_year=sy, end_year=ey, outlet=ob)
        sa_pre = round(100.0 * search_archive_articles(data_dir=data_dir, query=term, outlet=oa, start_year=2014, end_year=2021, limit=1)["pre_2021"] / max(1, da["pre_2021"]), 2)
        sa_post = round(100.0 * search_archive_articles(data_dir=data_dir, query=term, outlet=oa, start_year=2021, end_year=2026, limit=1)["post_2021"] / max(1, da["post_2021"]), 2)
        sb_pre = round(100.0 * search_archive_articles(data_dir=data_dir, query=term, outlet=ob, start_year=2014, end_year=2021, limit=1)["pre_2021"] / max(1, db["pre_2021"]), 2)
        sb_post = round(100.0 * search_archive_articles(data_dir=data_dir, query=term, outlet=ob, start_year=2021, end_year=2026, limit=1)["post_2021"] / max(1, db["post_2021"]), 2)
        extra_share_line = (
            f"\nسهم نرمال‌شده «{term}» پیش و پس از ۲۰۲۱:\n"
            f"• {a['label']}: {sa_pre}٪ (۲۰۱۴–۲۰۲۱) → {sa_post}٪ (۲۰۲۱–۲۰۲۶)\n"
            f"• {b['label']}: {sb_pre}٪ (۲۰۱۴–۲۰۲۱) → {sb_post}٪ (۲۰۲۱–۲۰۲۶)"
        )
        share_chart = {
            "type": "bar",
            "unit": "% of outlet's archived articles",
            "normalized": True,
            "title": f"Share of «{term}» Coverage: {a['label']} vs. {b['label']} (Pre vs. Post-2021, %)",
            "labels": ["2014–2021 (Republic Era)", "2021–2026 (Post-Aug 2021)"],
            "datasets": [
                {"label": f"{a['label']} (% Share)", "data": [sa_pre, sa_post], "backgroundColor": "#2D3A47"},
                {"label": f"{b['label']} (% Share)", "data": [sb_pre, sb_post], "backgroundColor": "#B46A72"},
            ],
            "methodology": make_chart_methodology(
                tool="compare(by=outlet, era)",
                formula="100 × (outlet articles matching term in era) / (total archived articles for that outlet in era)",
                scope=f"Outlets={a['label']} vs {b['label']}, Term={term}",
                total_sample=da["total"] + db["total"],
                matched_count=a["articles"] + b["articles"],
            ),
        }
        charts = [share_chart, cmp["chart_framing_compare"]]

    for ch in charts:
        if "methodology" not in ch:
            ch["unit"] = "% of cohort articles"
            ch["normalized"] = True
            ch["methodology"] = make_chart_methodology(
                tool=f"compare(by={by})",
                formula="100 × (cohort articles in editorial category) / (total articles in cohort)",
                scope=f"{a['label']} (n={a['articles']:,}) vs. {b['label']} (n={b['articles']:,})",
                total_sample=a["articles"] + b["articles"],
            )

    a_kws = "، ".join(k["term"] for k in a["distinctive_keywords"][:5])
    b_kws = "، ".join(k["term"] for k in b["distinctive_keywords"][:5])
    summary = (
        f"مقایسه تطبیقی «{a['label']}» ({a['articles']:,} مقاله) در برابر «{b['label']}» ({b['articles']:,} مقاله):"
        + extra_share_line
        + f"\n• چارچوب {a['label']}: امنیت {a['framing_pct']['security']}٪، حقوق بشر و زنان {a['framing_pct']['rights']}٪، اقتصاد {a['framing_pct']['economy']}٪"
        + (f" | کلیدواژه‌های متمایز: {a_kws}" if a_kws else "")
        + f"\n• چارچوب {b['label']}: امنیت {b['framing_pct']['security']}٪، حقوق بشر و زنان {b['framing_pct']['rights']}٪، اقتصاد {b['framing_pct']['economy']}٪"
        + (f" | کلیدواژه‌های متمایز: {b_kws}" if b_kws else "")
    )
    follow_ups = [
        {"label": "Compare with BBC Persian", "query": f"Compare {a['label']} and BBC Persian" + (f" on {term}" if term else "")},
        {"label": "Compare with Radio Azadi", "query": f"Compare {a['label']} and Radio Azadi" + (f" on {term}" if term else "")},
        {"label": "Show only Post-2021", "query": f"Compare {a['label']} and {b['label']} in 2022-2026"},
    ]
    return {
        "tool": "compare",
        "arguments": {"by": by, "a": a["label"], "b": b["label"], "term": term},
        "summary_fa": summary,
        "charts": charts[:2],
        "follow_ups": follow_ups,
        "explore_filters": {"q": term, "outlet": ca.get("outlet"), "province": ca.get("province")},
        "search_hint": term or f"{a['label']} {b['label']}",
    }


def _run_top_tool(args: Dict[str, Any], data_dir: Path) -> Dict[str, Any]:
    what = (args.get("what") or "topics").strip().lower()
    term = _normalize_search_term(args.get("term"))
    entity = normalize_dari(str(args.get("entity") or "")).strip() or None
    outlet = _resolve_outlet_key(args.get("outlet"))
    sy = int(args.get("start_year") or 2014)
    ey = int(args.get("end_year") or 2026)
    limit = max(3, min(15, int(args.get("limit") or 8)))

    if what == "provinces":
        mat = compute_province_map_matrix(
            data_dir=data_dir,
            start_year=sy,
            end_year=ey,
            outlet=outlet,
            keyword=term,
        )
        top_p = [p for p in mat["provinces"] if p["articles"] > 0][:limit]
        lines = [
            f"ولایت‌های پیشتاز در پوشش {'«' + term + '»' if term else 'کل آرشیف'} ({sy}–{ey} | کل مقالات منطبق: {mat['total_filtered_articles']:,}):"
        ]
        for i, p in enumerate(top_p, 1):
            lines.append(
                f"{i}. ولایت {p['province_fa']} ({p['province_en']}): {p['share_pct']}٪ از پوشش منطبق ({p['articles']:,} مقاله | تغییر پس از ۲۰۲۱: {p['era_rate_shift_pct']:+.1f}٪)"
            )
        chart = {
            "type": "bar",
            "unit": "% of matching archived articles",
            "normalized": True,
            "title": f"Top Provinces by Share of {term or 'All'} Coverage ({sy}–{ey}, %)",
            "labels": [f"{p['province_fa']} ({p['province_en']})" for p in top_p],
            "datasets": [
                {
                    "label": "Share of Matching Coverage (%)",
                    "data": [p["share_pct"] for p in top_p],
                    "backgroundColor": "#B46A72",
                }
            ],
            "methodology": make_chart_methodology(
                tool="top(what=provinces)",
                formula="100 × (matching articles mentioning province P) / (total matching archived articles)",
                scope=f"Term={term or 'All'}, Years={sy}–{ey}",
                total_sample=mat["total_filtered_articles"],
            ),
        }
        top1 = top_p[0]["province_en"] if top_p else "Kabul"
        return {
            "tool": "top",
            "arguments": {"what": "provinces", "term": term, "start_year": sy, "end_year": ey},
            "summary_fa": "\n".join(lines),
            "charts": [chart],
            "follow_ups": [
                {"label": f"Brief on {top1}", "query": f"Summarize coverage of {top1}"},
                {"label": "Timeline over 2014–2026", "query": f"Timeline of {term or top1}"},
                {"label": "Compare Herat vs Kabul", "query": f"Compare Herat and Kabul" + (f" on {term}" if term else "")},
            ],
            "explore_filters": {"province": top1, "q": term, "start_year": sy, "end_year": ey},
            "search_hint": term or top1,
        }

    if what == "entities":
        if entity:
            ego = query_entity_cooccurrence(entity=entity, data_dir=data_dir, limit=limit)
            nbrs = ego.get("neighbors", [])
            lines = [f"نهادها و شخصیت‌هایی که بیشترین هم‌رخدادی را با «{ego['entity']}» داشته‌اند (۲۰۱۴–۲۰۲۶):"]
            for i, n in enumerate(nbrs[:limit], 1):
                lines.append(
                    f"{i}. {n['entity']} ({n['entity_type']}): {n['total']:,} هم‌رخدادی (پیش از ۲۰۲۱: {n['pre_2021']:,} | پس از ۲۰۲۱: {n['post_2021']:,} | تغییر نرخ نرمال‌شده: {n['shift_pct']:+.1f}٪)"
                )
            chart = {
                "type": "bar",
                "unit": "Co-occurring articles (pre vs post-2021)",
                "normalized": False,
                "title": f"Who Is Mentioned Most With «{ego['entity']}» (2014–21 vs. 2021–26)",
                "labels": [n["entity"] for n in nbrs[:8]],
                "datasets": [
                    {"label": "2014–2021", "data": [n["pre_2021"] for n in nbrs[:8]], "backgroundColor": "#2D3A47"},
                    {"label": "2021–2026", "data": [n["post_2021"] for n in nbrs[:8]], "backgroundColor": "#B46A72"},
                ],
                "methodology": make_chart_methodology(
                    tool="top(what=entities)",
                    formula=f"Pairwise document co-occurrence counts across {corpus_total(data_dir):,} articles; shift_pct compares post-2021 rate vs pre-2021 rate",
                    scope=f"Entity={ego['entity']}",
                    total_sample=22408,
                ),
            }
            return {
                "tool": "top",
                "arguments": {"what": "entities", "entity": ego["entity"]},
                "summary_fa": "\n".join(lines),
                "charts": [chart],
                "follow_ups": [
                    {"label": f"Timeline of {ego['entity']}", "query": f"Timeline of {ego['entity']}"},
                    {"label": f"Explain peak for {ego['entity']}", "query": f"Explain why coverage of {ego['entity']} spiked"},
                    {"label": "Compare outlets on this", "query": f"Compare Etilaatroz and BBC Persian on {ego['entity']}"},
                ],
                "explore_filters": {"entity": ego["entity"]},
                "search_hint": ego["entity"],
            }
        ner = load_ner_summary(data_dir=data_dir)
        if ner:
            risers = ner.get("era_risers", [])[:limit]
            fallers = ner.get("era_fallers", [])[:limit]
            lines = [
                f"برترین شخصیت‌ها و نهادهای آرشیف آنارام ({ner['total_mentions']:,} اشاره، {ner['unique_entities']} نهاد):",
                "بیشترین افزایش سهم پس از اگست ۲۰۲۱: " + "، ".join(f"{r['entity']} (+{r['era_shift_pp']}pp)" for r in risers[:6]),
                "بیشترین کاهش سهم پس از اگست ۲۰۲۱: " + "، ".join(f"{f['entity']} ({f['era_shift_pp']}pp)" for f in fallers[:6]),
            ]
            chart = {
                "type": "bar",
                "unit": "Percentage-point share shift (post vs pre-2021)",
                "normalized": True,
                "title": "Actors With Biggest Share Shift Post-Aug 2021 (pp)",
                "labels": [r["entity"] for r in risers[:6]] + [f["entity"] for f in fallers[:4]],
                "datasets": [
                    {
                        "label": "Era Share Shift (pp)",
                        "data": [r["era_shift_pp"] for r in risers[:6]] + [f["era_shift_pp"] for f in fallers[:4]],
                        "backgroundColor": ["#B46A72"] * min(6, len(risers)) + ["#2D3A47"] * min(4, len(fallers)),
                    }
                ],
                "methodology": make_chart_methodology(
                    tool="top(what=entities)",
                    formula="(post-2021 share %) − (pre-2021 share %) across all archived articles",
                    scope="PERSON & ORG entities, 2014–2026",
                    total_sample=ner["total_articles"],
                ),
            }
            return {
                "tool": "top",
                "arguments": {"what": "entities"},
                "summary_fa": "\n".join(lines),
                "charts": [chart],
                "follow_ups": [
                    {"label": "Who is mentioned with طالبان?", "query": "Who is mentioned with طالبان and how has that changed since 2021?"},
                    {"label": "Who is mentioned with سازمان ملل متحد?", "query": "Who is mentioned with سازمان ملل متحد?"},
                ],
                "explore_filters": {},
                "search_hint": risers[0]["entity"] if risers else "افغانستان",
            }

    if what == "terms":
        kd = load_keyness_summary(data_dir=data_dir)
        if kd:
            risers = kd["rising_words_post_2021"][:limit]
            fallers = kd["falling_words_post_2021"][:limit]
            ch = dict(kd["chart_words_rose_fell"])
            ch["unit"] = "Dunning Log-Likelihood G²"
            ch["normalized"] = True
            ch["methodology"] = make_chart_methodology(
                tool="top(what=terms)",
                formula="Dunning's Log-Likelihood G² comparing word rate per 10,000 tokens (2021–26 vs 2014–21)",
                scope=f"{corpus_outlets_scope(data_dir)}, 2014–2026",
                total_sample=kd["total_articles"],
            )
            return {
                "tool": "top",
                "arguments": {"what": "terms"},
                "summary_fa": (
                    "واژگانی که پس از اگست ۲۰۲۱ بیشترین رشد آماری را داشته‌اند (کلیدواژگی G²): "
                    + "، ".join(r["word"] for r in risers[:8])
                    + "\nواژگانی که بیشترین کاهش را نسبت به دوره ۲۰۱۴–۲۰۲۱ داشته‌اند: "
                    + "، ".join(f["word"] for f in fallers[:8])
                ),
                "charts": [ch],
                "follow_ups": [
                    {"label": f"Timeline of «{risers[0]['word']}»", "query": f"Timeline of {risers[0]['word']}"},
                    {"label": "Top learned topics", "query": "What are the top learned topics across all articles?"},
                ],
                "explore_filters": {"q": risers[0]["word"] if risers else None},
                "search_hint": risers[0]["word"] if risers else "افغانستان",
            }

    if what == "events":
        ev = load_events_summary(data_dir=data_dir)
        if ev:
            events = ev["events"][:limit]
            lines = [f"رویدادهای شاخص چندرسانه‌ای (از مجموع {ev['total_cross_outlet_events']:,} رویداد کشف‌شده):"]
            for i, e in enumerate(events[:5], 1):
                lines.append(
                    f"{i}. [{e['start_date']}] «{e['headline']}» — {e['outlet_count']} رسانه ({e['article_count']} گزارش | نخستین رسانه: {e['first_outlet_fa']})."
                )
            return {
                "tool": "top",
                "arguments": {"what": "events"},
                "summary_fa": "\n".join(lines),
                "charts": [],
                "follow_ups": [{"label": "Compare outlet framing", "query": "Compare sentiment and framing across outlets"}],
                "explore_filters": {},
                "search_hint": events[0]["headline"] if events else "افغانستان",
            }

    # Default: what == "topics" (Learned Topics!)
    learned = load_learned_topics(data_dir=data_dir)
    if learned and not outlet and sy == 2014 and ey == 2026 and learned.get("topics"):
        top_t = learned["topics"][:limit]
        lines = [
            f"موضوعات کشف‌شده با خوشه‌بندی هوشمند ({learned['discovered_topics_count']} موضوع در {learned['total_articles']:,} مقاله؛ سهم نرمال‌شده):"
        ]
        for i, t in enumerate(top_t, 1):
            lines.append(
                f"{i}. {t['label_fa']} ({t['label_en']}): {t['share_pct']}٪ ({t['articles']:,} مقاله | تغییر پس از ۲۰۲۱: {t['era_shift_pp']:+.2f} واحد درصد)"
            )
        ch1 = {
            "type": "bar",
            "unit": "% of archived articles",
            "normalized": True,
            "title": f"Top {len(top_t)} Learned Topics (% Share of Archived Corpus)",
            "labels": [t["label_fa"] for t in top_t],
            "datasets": [
                {
                    "label": "Share of Corpus (%)",
                    "data": [t["share_pct"] for t in top_t],
                    "backgroundColor": [CHART_COLORS[i % len(CHART_COLORS)] for i in range(len(top_t))],
                }
            ],
            "methodology": make_chart_methodology(
                tool="top(what=topics)",
                formula=f"UMAP (FAISS k-NN) + HDBSCAN + c-TF-IDF over {corpus_total(data_dir):,} article embeddings; plotted as % share of total archived articles",
                scope=f"{corpus_outlets_scope(data_dir)}, 2014–2026",
                total_sample=learned["total_articles"],
            ),
        }
        ch2 = dict(learned["chart_era_shift"])
        ch2["unit"] = "Percentage-point shift (pp)"
        ch2["normalized"] = True
        ch2["methodology"] = make_chart_methodology(
            tool="top(what=topics, era_shift)",
            formula="(post-2021 topic share %) − (2014–2021 topic share %)",
            scope="Pre- vs. Post-August 2021",
            total_sample=learned["total_articles"],
        )
        return {
            "tool": "top",
            "arguments": {"what": "topics", "limit": limit},
            "summary_fa": "\n".join(lines),
            "charts": [ch1, ch2],
            "follow_ups": [
                {"label": "Compare outlet framing", "query": "Compare framing between Etilaatroz and BBC Persian"},
                {"label": "Words that rose or fell", "query": "Which terms rose or fell most since 2021?"},
                {"label": "Top rising actors since 2021", "query": "Which entities rose most after 2021?"},
            ],
            "explore_filters": {},
            "search_hint": top_t[0]["label_fa"] if top_t else "افغانستان",
        }

    res = compute_top_topics(data_dir=data_dir, top_n=min(limit, 8), start_year=sy, end_year=ey, outlet=outlet)
    lines = [f"موضوعات برتر در {res['total_articles_analyzed']:,} مقاله ({sy}–{ey}):"]
    for i, t in enumerate(res["top_topics"], 1):
        lines.append(f"{i}. {t['topic_dari']} ({t['topic_en']}): {t['share_pct']}٪ ({t['articles']:,} مقاله)")
    return {
        "tool": "top",
        "arguments": {"what": "topics", "outlet": outlet, "start_year": sy, "end_year": ey},
        "summary_fa": "\n".join(lines),
        "charts": [res["chart"], res["trend_chart"]],
        "follow_ups": [{"label": "Compare with BBC Persian", "query": "Compare framing between Etilaatroz and BBC Persian"}],
        "explore_filters": {"outlet": outlet, "start_year": sy, "end_year": ey},
        "search_hint": res["top_topics"][0]["topic_dari"] if res["top_topics"] else "افغانستان",
    }


def _run_explain_spike_tool(args: Dict[str, Any], data_dir: Path) -> Dict[str, Any]:
    term = _normalize_search_term(args.get("term") or args.get("query")) or "پوهنتون"
    period_raw = str(args.get("period") or "").strip()
    outlet = _resolve_outlet_key(args.get("outlet"))
    province = args.get("province") or None

    con = duckdb.connect()
    cte = _dedup_articles_sql(data_dir)
    denoms = compute_corpus_denominators(con, cte, start_year=2014, end_year=2026, outlet=outlet)

    res = search_archive_articles(
        data_dir=data_dir,
        query=term,
        outlet=outlet,
        province=province,
        start_year=2014,
        end_year=2026,
        limit=5,
    )
    years = [int(y) for y in res["timeline_chart"]["labels"]]
    shares = res["timeline_chart"]["datasets"][0]["data"]
    raws = res["timeline_chart"].get("raw_counts", [0] * len(years))

    target_year: Optional[int] = None
    m_yr = re.search(r"(201\d|202\d)", period_raw)
    if m_yr:
        target_year = int(m_yr.group(1))
    elif shares:
        best_i = max(range(len(shares)), key=lambda i: shares[i])
        target_year = years[best_i]
    else:
        target_year = 2022

    idx_t = years.index(target_year) if target_year in years else 0
    peak_share = shares[idx_t] if idx_t < len(shares) else 0.0
    peak_raw = raws[idx_t] if idx_t < len(raws) else 0
    other_shares = [s for i, s in enumerate(shares) if i != idx_t and s > 0]
    baseline_share = sum(other_shares) / max(1, len(other_shares)) if other_shares else 0.1
    spike_mult = round(peak_share / max(baseline_share, 0.05), 2)

    # Fetch the specific driving articles from that peak year!
    peak_search = search_archive_articles(
        data_dir=data_dir,
        query=term,
        outlet=outlet,
        province=province,
        start_year=target_year,
        end_year=target_year,
        limit=6,
    )
    drivers = peak_search["articles"]
    driver_lines = [
        f"• [{a['outlet_label_fa']} | {a['date_gregorian']}] {a['title']}" for a in drivers[:5]
    ]

    # Highlight the spike year in Rosewood and other years in Misty Sky
    chart = {
        "type": "bar",
        "unit": "% of archived articles",
        "normalized": True,
        "title": f"Coverage Share Spike for «{term}» — Peak Year {target_year} ({peak_share}%, {spike_mult}x Baseline)",
        "labels": [str(y) for y in years],
        "datasets": [
            {
                "label": f"{term} (% Share)",
                "data": shares,
                "backgroundColor": [
                    "#B46A72" if y == target_year else "#A9B7C6" for y in years
                ],
            }
        ],
        "methodology": make_chart_methodology(
            tool="explain_spike",
            formula="Peak year selected by highest normalized share (%); spike ratio = peak_year_share / mean(other_years_share)",
            scope=f"Term={term}, Peak={target_year}" + (f", Outlet={outlet}" if outlet else ", " + corpus_outlets_scope(data_dir)),
            total_sample=denoms["total"],
            matched_count=peak_raw,
        ),
    }

    summary = (
        f"تحلیل جهش پوشش واژه «{term}» در سال {target_year}:\n"
        f"سهم نرمال‌شده پوشش در سال {target_year} به {peak_share}٪ از کل مقالات آرشیف آن سال ({peak_raw:,} مقاله) رسید که {spike_mult} برابر میانگین سایر سال‌ها ({baseline_share:.2f}٪) است.\n"
        f"گزارش‌های اصلی محرک این جهش:\n" + ("\n".join(driver_lines) if driver_lines else "مقاله‌ای یافت نشد.")
    )
    return {
        "tool": "explain_spike",
        "arguments": {"term": term, "period": str(target_year), "outlet": outlet, "province": province},
        "summary_fa": summary,
        "charts": [chart],
        "follow_ups": [
            {"label": f"Compare outlets on «{term}»", "query": f"Compare Etilaatroz and BBC Persian on {term}"},
            {"label": f"Which provinces drove «{term}»?", "query": f"Which provinces got the highest share of {term} coverage?"},
            {"label": "Open peak year in Explore", "explore_filters": {"q": term, "start_year": target_year, "end_year": target_year}},
        ],
        "explore_filters": {"q": term, "start_year": target_year, "end_year": target_year, "outlet": outlet, "province": province},
        "search_hint": f"{term} {target_year}",
    }


def _run_summarize_tool(args: Dict[str, Any], data_dir: Path) -> Dict[str, Any]:
    from anaram.nlp_summaries import summarize_event, summarize_period, summarize_province

    scope = (args.get("scope") or "period").strip().lower()
    sy = int(args.get("start_year") or 2014)
    ey = int(args.get("end_year") or 2026)
    outlet = _resolve_outlet_key(args.get("outlet"))
    province = args.get("province")

    if scope == "province" or province:
        prov_name = str(province or "Kabul")
        ps = summarize_province(province=prov_name, start_year=sy, end_year=ey, data_dir=data_dir)
        dos = compute_province_dossier(province=prov_name, data_dir=data_dir, start_year=sy, end_year=ey)
        return {
            "tool": "summarize",
            "arguments": {"scope": "province", "province": dos["province_en"], "start_year": sy, "end_year": ey},
            "summary_fa": ps["summary_fa"],
            "charts": [dos["timeline_chart"]],
            "follow_ups": [
                {"label": f"Compare {dos['province_en']} vs Kabul", "query": f"Compare {dos['province_en']} and Kabul"},
                {"label": f"Open {dos['province_en']} in Atlas", "explore_filters": {"province": dos["province_en"]}},
            ],
            "explore_filters": {"province": dos["province_en"], "start_year": sy, "end_year": ey},
            "search_hint": dos["province_fa"],
        }

    if scope == "event" and args.get("event_id"):
        es = summarize_event(event_id=str(args["event_id"]), data_dir=data_dir)
        return {
            "tool": "summarize",
            "arguments": {"scope": "event", "event_id": args["event_id"]},
            "summary_fa": es["summary_fa"],
            "charts": [],
            "follow_ups": [{"label": "See top cross-outlet events", "query": "Show top multi-outlet events"}],
            "explore_filters": {},
            "search_hint": es["headline"],
        }

    ps = summarize_period(start_year=sy, end_year=ey, outlet=outlet, data_dir=data_dir)
    return {
        "tool": "summarize",
        "arguments": {"scope": "period", "start_year": sy, "end_year": ey, "outlet": outlet},
        "summary_fa": ps["summary_fa"],
        "charts": [],
        "follow_ups": [
            {"label": "Top learned topics", "query": "What are the top learned topics across all articles?"},
            {"label": "Compare 2014–21 vs 2021–26", "query": "Compare 2014-2021 and 2021-2026 coverage"},
        ],
        "explore_filters": {"start_year": sy, "end_year": ey, "outlet": outlet},
        "search_hint": args.get("query") or "افغانستان",
    }


def _run_lexicon_tool(args: Dict[str, Any], data_dir: Path) -> Dict[str, Any]:
    outlet = _resolve_outlet_key(args.get("outlet"))
    cache_p = nlp_dir(data_dir) / "lexicon_summary.json"
    if not outlet and cache_p.exists():
        lex = json.loads(cache_p.read_text(encoding="utf-8"))
    else:
        lex = compute_lexicon_analysis(data_dir=data_dir, outlet=outlet)
    lines = [f"تحلیل اصالت واژگانی فارسی افغانستان ({lex['lexicon_size']} جفت واژگانی و {lex['pashto_lexicon_size']} وام‌واژه پشتو):"]
    for o in lex["by_outlet"][:7]:
        lines.append(
            f"• {o['label_fa']}: {o['afghan_authenticity_pct']}٪ فارسی افغانستان | {o['pashto_per_10k_words']} وام‌واژه پشتو در هر ۱۰هزار واژه"
        )
    ch = dict(lex["chart_outlet_authenticity"])
    ch["unit"] = "% Persian (Afghanistan) lexical share"
    ch["normalized"] = True
    ch["methodology"] = make_chart_methodology(
        tool="lexicon",
        formula="100 × (Persian (Afghanistan) lexical hits) / (Persian (Afghanistan) + Iranian Persian variant hits)",
        scope=f"90 lexical pairs across {lex['articles_analyzed']:,} archived articles",
        total_sample=lex["articles_analyzed"],
    )
    return {
        "tool": "lexicon",
        "arguments": {"outlet": outlet},
        "summary_fa": "\n".join(lines),
        "charts": [ch],
        "follow_ups": [
            {"label": "Words that rose or fell post-2021", "query": "Which words rose or fell most since 2021?"},
            {"label": "Compare BBC vs Etilaatroz", "query": "Compare framing between Etilaatroz and BBC Persian"},
        ],
        "explore_filters": {"outlet": outlet},
        "search_hint": "پوهنتون ولایت",
    }


def execute_agent_tool(
    tool_name: str,
    arguments: Dict[str, Any],
    data_dir: Path = DEFAULT_DATA_DIR,
) -> Dict[str, Any]:
    """Execute one parameterized analytics tool (supports both new 6-tool names & legacy aliases)."""
    args = arguments or {}

    # Clean 6-tool dispatch + period count + legacy aliases for backwards compatibility
    if tool_name == "count_period":
        return _run_period_count_tool(args, data_dir)

    if tool_name in {"timeline", "get_keyword_trend"}:
        if "keyword" in args and "term" not in args:
            args = {**args, "term": args["keyword"]}
        if args.get("date_prefix"):
            return _run_period_count_tool(args, data_dir)
        return _run_timeline_tool(args, data_dir)

    if tool_name in {"compare", "compare_cohorts"}:
        return _run_compare_tool(args, data_dir)

    if tool_name == "top":
        return _run_top_tool(args, data_dir)
    if tool_name == "get_learned_topics":
        return _run_top_tool({**args, "what": "topics", "limit": args.get("top_n", 6)}, data_dir)
    if tool_name == "get_entity_cooccurrence":
        return _run_top_tool({**args, "what": "entities"}, data_dir)
    if tool_name == "get_province_analysis":
        if args.get("province"):
            return _run_summarize_tool({**args, "scope": "province"}, data_dir)
        return _run_top_tool({**args, "what": "provinces"}, data_dir)
    if tool_name == "get_event_timelines":
        return _run_top_tool({**args, "what": "events"}, data_dir)

    if tool_name == "get_sentiment_and_framing":
        fr = load_framing_summary(data_dir=data_dir)
        if not fr:
            return {"tool": tool_name, "arguments": args, "summary_fa": "مدل تحلیل لحن و چارچوب هنوز اجرا نشده است.", "charts": [], "follow_ups": [], "explore_filters": {}, "search_hint": ""}
        pre_f = fr["by_era"]["pre_2021"]["framing_pct"]
        post_f = fr["by_era"]["post_2021"]["framing_pct"]
        ch1 = dict(fr["chart_outlet_framing"])
        ch1["unit"] = "% of outlet articles"
        ch1["normalized"] = True
        ch1["methodology"] = make_chart_methodology(
            tool="framing_sentiment",
            formula="Embedding LogisticRegression classifier (5-fold CV=76%) normalized to % share per outlet",
            scope=f"{corpus_outlets_scope(data_dir)}, 2014–2026",
            total_sample=fr["total_articles"],
        )
        return {
            "tool": tool_name,
            "arguments": args,
            "summary_fa": (
                f"تحلیل چارچوب خبری و لحن در {fr['total_articles']:,} مقاله آرشیف آنارام:\n"
                f"تغییر سهم پیش و پس از اگست ۲۰۲۱ — امنیت: {pre_f['security']}٪ ← {post_f['security']}٪ | "
                f"حقوق بشر و زنان: {pre_f['rights']}٪ ← {post_f['rights']}٪ | اقتصاد: {pre_f['economy']}٪ ← {post_f['economy']}٪."
            ),
            "charts": [ch1],
            "follow_ups": [
                {"label": "Compare Etilaatroz vs BBC", "query": "Compare framing between Etilaatroz and BBC Persian"},
                {"label": "Show top learned topics", "query": "What are the top learned topics across all articles?"},
            ],
            "explore_filters": {},
            "search_hint": "",
        }

    if tool_name == "explain_spike":
        return _run_explain_spike_tool(args, data_dir)

    if tool_name == "summarize":
        return _run_summarize_tool(args, data_dir)

    if tool_name in {"lexicon", "get_lexicon_analysis"}:
        return _run_lexicon_tool(args, data_dir)

    if tool_name == "find_articles":
        q = str(args.get("query") or args.get("term") or "").strip()
        return {
            "tool": "find_articles",
            "arguments": args,
            "summary_fa": "",
            "charts": [],
            "follow_ups": [
                {"label": f"Timeline of «{q[:24]}»", "query": f"Timeline of {q[:24]}"},
                {"label": "Compare outlets on this", "query": f"Compare Etilaatroz and BBC Persian on {q[:24]}"},
            ],
            "explore_filters": {"q": q, "outlet": _resolve_outlet_key(args.get("outlet")), "province": args.get("province")},
            "search_hint": q,
        }

    return {"tool": tool_name, "arguments": args, "summary_fa": "", "charts": [], "follow_ups": [], "explore_filters": {}, "search_hint": ""}


def _llm_constrained_tool_plan(question: str) -> Optional[List[Tuple[str, Dict[str, Any]]]]:
    """4B-model-safe grammar/JSON-schema constrained tool router (works with Ollama, llama.cpp & vLLM)."""
    if os.getenv("ANARAM_LLM_ROUTER", "false").strip().lower() != "true":
        return None
    api_key = os.getenv("ANARAM_API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = (os.getenv("ANARAM_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
    model = os.getenv("ANARAM_MODEL") or "anaram-4b"
    if not api_key and "localhost" not in base_url and "127.0.0.1" not in base_url:
        return None

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    sys_prompt = (
        "You are the Anaram (آنارام) query router. Convert the user question into ONE valid JSON tool call "
        "matching the schema. Tools: timeline(term/terms), compare(a, b, by=outlet|era|province|term, term), "
        "top(what=provinces|entities|topics|terms|events, term, entity), find_articles(query), "
        "summarize(scope=province|period|event, province), explain_spike(term, period), lexicon(outlet). "
        "Translate English subject terms to Afghan Persian (e.g. drought->خشکسالی, girls education->تحصیل دختران, university->پوهنتون). "
        "Output ONLY valid JSON."
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": question},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "anaram_tool_call",
                "strict": True,
                "schema": TOOL_CALL_JSON_SCHEMA,
            },
        },
        "temperature": 0.0,
        "max_tokens": 180,
    }
    is_local = "127.0.0.1" in base_url or "localhost" in base_url
    try:
        with httpx.Client(timeout=18.0, trust_env=not is_local) as client:
            resp = client.post(f"{base_url}/chat/completions", headers=headers, json=payload)
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"].strip()
            parsed = json.loads(content)
            tool = parsed.get("tool")
            args = parsed.get("arguments") or {}
            if tool in {"timeline", "compare", "top", "find_articles", "summarize", "explain_spike", "lexicon"}:
                if tool == "find_articles":
                    return []  # fall through cleanly to Corrective Hybrid RAG
                return [(tool, args)]
    except Exception as exc:
        logger.debug("Constrained JSON router unavailable (%s); falling back to semantic planner.", exc)
    return None


# Words that describe the request, not its subject
_FA_COMMAND = set("تغییر تغییرات تغییری افزایش کاهش جهش اوج رشد علت دلیل سهم درصد پرخبرترین پرتکرارترین پربحث‌ترین برتر موضوع موضوعات واژه واژه‌ها واژگان کلمه شخصیت‌ها افراد چهره‌ها پیش‌ازاگست اگست مقاله‌ها بار مورد تحلیل ارائه اشاره ذکر نام یاد نوشته نشر".split())
_EN_COMMAND = set("trend timeline chart graph plot spike spiked peak surge topic topics theme themes word words vocabulary usage sentiment tone framing proper".split())


def _extract_subject_term(q: str) -> Optional[str]:
    """What the question is about, as one Persian search term; None when it names no subject."""
    m = re.search(r"[«\"“]([^»\"”]{2,40})[»\"”]", q)
    if m:
        return _normalize_search_term(m.group(1))
    c = content_terms(q)
    for en, forms in c["translated"]:
        if en not in _EN_COMMAND:
            return EN_TO_AFGHAN_PERSIAN.get(en, forms[0])
    fa = [w for w in c["persian"] if w not in _FA_COMMAND]
    if not fa:
        return None
    # keep a two-word subject together when the question has it («تحصیل دختران», «مواد مخدر»)
    norm = normalize_dari(q)
    for x, y in zip(fa, fa[1:]):
        if re.search(rf"{re.escape(x)}[\s\u200c]+{re.escape(y)}", norm):
            return f"{x} {y}"
    return fa[0]


def _subject_in_english(q: str, subject: str) -> str:
    """The word the person used for the counted subject, for English answers."""
    for en, fa in find_provinces(q):
        if fa == subject:
            return en
    for en, forms in content_terms(q)["translated"]:
        if en not in _EN_COMMAND and (subject in forms or EN_TO_AFGHAN_PERSIAN.get(en) == subject):
            return en
    return next((en.split(" (")[0] for fa, en, _ in CANONICAL_PERSONS + CANONICAL_ORGS if fa == subject), "")


def _cue(q: str, *patterns: str) -> bool:
    return any(re.search(p, q) for p in patterns)


_COUNTABLE_EVENTS = r"(attacks?|explosions?|blasts?|bombings?|su[ic]+ide (attacks?|bombings?)|sucide attacks?|earthquakes?|floods?|protests?|assassinations?)"


def plan_agent_tools(
    question: str,
    outlet_filter: Optional[str] = None,
    year_filter: Optional[int] = None,
) -> List[Tuple[str, Dict[str, Any]]]:
    """Decide whether a question asks for an analysis of the archive. Everything else goes to search.

    Tools run only on an explicit request for a count, trend, ranking or comparison. A headline or an ordinary
    question that merely contains a word like «تغییر», «جهش» or "minister" is not such a request.
    """
    llm_plan = _llm_constrained_tool_plan(question)
    if llm_plan is not None:
        return llm_plan

    q = normalize_dari(question)
    low = q.lower()
    both = f"{low}"
    outlets = find_outlets(q)
    provs = [en for en, _ in find_provinces(q)]
    prov = provs[0] if len(provs) == 1 else None
    outlet = outlet_filter or (outlets[0] if len(outlets) == 1 else None)
    entities = [fa for fa, en, pat in CANONICAL_PERSONS + CANONICAL_ORGS if en.lower() in low or re.search(pat, q)]
    temporal = extract_temporal_filter(q)
    sy = year_filter or temporal.get("start_year") or 2014
    ey = year_filter or temporal.get("end_year") or 2026
    has_period = bool(temporal.get("date_prefix") or temporal.get("start_date") or year_filter)
    subject = _extract_subject_term(q)
    afghan_only = requires_afghanistan_scope(q)

    # words that rose or fell
    if _cue(both, r"\b(which|what|top) words\b", r"\bwords (that )?(rose|fell|increased|decreased|changed)", r"\bkeyness\b", r"(کدام|چه) (واژه|کلمه|کلمات|واژگان)", r"(واژه|کلمه)‌?ها.{0,30}(بیشتر|کمتر|افزایش|کاهش|پرکاربرد)"):
        return [("top", {"what": "terms", "limit": 10})]

    # why did coverage spike
    if _cue(both, r"\bspiked?\b", r"\b(why|explain).{0,60}\b(surge|jump|peak)", r"(چرا|دلیل|علت).{0,40}(پوشش|خبرها|گزارش‌ها).{0,30}(افزایش|جهش|اوج|زیاد)", r"(چرا|دلیل|علت).{0,25}(افزایش|جهش|اوج).{0,25}(پوشش|خبرها|گزارش‌ها)") and subject:
        y = re.search(r"(20[12]\d)", q)
        return [("explain_spike", {"term": subject, "period": y.group(1) if y else None, "outlet": outlet, "province": prov})]

    # comparison
    compare_cue = _cue(both, r"\bcompar(e|ed|ison|ing)\b", r"\bversus\b", r"\bvs\.?\b", r"\bbefore and after\b", r"\bcovered? .{0,30}differently\b", r"مقایسه", r"پیش و پس از", r"قبل و بعد", r"تفاوت پوشش")
    if compare_cue:
        if len(outlets) >= 2:
            args = {"by": "outlet", "a": outlets[0], "b": outlets[1], "term": subject}
        elif len(provs) >= 2:
            args = {"by": "province", "a": provs[0], "b": provs[1], "term": subject}
        else:
            args = {"by": "era", "term": subject, "outlet": outlet}
        planned = [("compare", args)]
        if _cue(both, r"sentiment", r"\btone\b", r"framing", r"لحن", r"چارچوب"):
            planned.append(("get_sentiment_and_framing", {"outlet": outlet_filter}))
        return planned

    # people and organisations
    if _cue(both, r"most (mentioned|quoted|frequent|covered) (people|persons?|figures?|politicians?|organi[sz]ations?|names?|actors?)", r"who (is|are|was|were) (the )?(most )?(mentioned|quoted)", r"\b(mentioned|quoted) (together )?with\b", r"\bco-?occur",
            r"(پرتکرارترین|بیشترین|پرخبرترین).{0,25}(شخصیت|افراد|چهره|نهادها)", r"با چه کسانی", r"\b(which|top) (entities|organi[sz]ations|people)\b", r"نهادهای مرتبط با"):
        return [("top", {"what": "entities", "entity": entities[0] if entities else None, "limit": 10})]

    # provinces ranking
    if _cue(both, r"\b(which|what|top|most covered) provinces?\b.{0,50}(cover|news|report|mention|most)", r"\b(top|most covered|most reported) (\d+ )?provinces?\b", r"\b(top|most) (covered|reported|mentioned) provinces?\b", r"کدام ولایت.{0,60}(بیشتر|بیشترین|پوشش|پرخبر|خبر)", r"پرخبرترین ولایت", r"ولایت‌های (پرخبر|برتر)"):
        return [("top", {"what": "provinces", "term": subject, "outlet": outlet_filter, "start_year": sy, "end_year": ey})]

    # topics
    if _cue(both, r"\b(top|main|which|most common|leading)( \w+)? (topics?|themes?)\b", r"\btop \d+ topics\b", r"موضوعات? (برتر|اصلی|مهم|داغ)", r"(پنج|ده|کدام) موضوع"):
        return [("top", {"what": "topics", "outlet": outlet, "start_year": sy, "end_year": ey, "limit": 8})]

    if _cue(both, r"sentiment", r"\bframing\b", r"\btone of\b", r"لحن (پوشش|رسانه|خبر|گزارش)", r"چارچوب خبری"):
        return [("get_sentiment_and_framing", {"outlet": outlet})]

    if _cue(both, r"\b(lexicon|vocabulary|loanwords?|dialect)\b", r"وام‌?واژه", r"واژگان (ایرانی|پشتو|افغانستان|فارسی)", r"اصالت واژ"):
        return [("lexicon", {"outlet": outlet})]

    if _cue(both, r"\bcross-outlet events?\b", r"\bbroke first\b", r"\bfirst reported by\b", r"رویدادهای مشترک رسانه", r"کدام رسانه (اول|نخست)"):
        return [("top", {"what": "events", "limit": 6})]

    # counts: "how many articles/reports ..." or a countable kind of event in a named period
    counts_articles = _cue(both, r"how many (\w+ ){0,2}(articles?|reports?|stories|news|times)\b", r"\bnumber of (articles?|reports?|stories)\b", r"چند (مقاله|گزارش|خبر|بار)\b", r"تعداد (مقاله|گزارش|خبر)")
    counts_events = _cue(both, rf"how many (\w+ ){{0,1}}{_COUNTABLE_EVENTS}", r"چند (حمله|انفجار|زلزله|سیلاب|تظاهرات)")
    if counts_articles and not subject and (provs or entities):  # "How many articles mention Herat?": the place or person is what is counted
        subject = find_provinces(q)[0][1] if provs else entities[0]
        prov = None
    if (counts_articles or counts_events) and subject and "نمودار" not in q and "chart" not in low:
        if has_period:
            return [("count_period", {
                "term": subject, "term_en": _subject_in_english(q, subject),
                "date_prefix": temporal.get("date_prefix") or (str(year_filter) if year_filter else None),
                "start_date": temporal.get("start_date"), "end_date": temporal.get("end_date"),
                "period_label_en": temporal.get("period_label_en") or str(year_filter or ""),
                "period_label_fa": temporal.get("period_label_fa") or str(year_filter or ""),
                "outlet": outlet, "province": prov, "afghan_only": afghan_only,
            })]
        return [("timeline", {"term": subject, "outlet": outlet, "province": prov, "start_year": sy, "end_year": ey, "afghan_only": afghan_only})]

    # trend
    if _cue(both, r"\btimeline\b", r"\btrends?\b", r"\bover time\b", r"\bover the years\b", r"how (has|have|did) (the )?coverage", r"\b(chart|graph|plot)\b", r"\bby year\b", r"روند (پوشش|خبر|گزارش|سهم)", r"نمودار", r"در طول سال", r"سال به سال", r"آمار پوشش", r"تغییر(ات)?( سالانه)? پوشش", r"در طول زمان"):
        term = subject or (entities[0] if entities else None) or (find_provinces(q)[0][1] if provs else None)
        if term:
            return [("timeline", {"term": term, "outlet": outlet, "province": prov if subject else None, "start_year": sy, "end_year": ey, "afghan_only": afghan_only})]

    # province overview: only when the question has no topic of its own ("brief on Ghor", not "the volcano in Panjshir")
    if prov and not temporal.get("month") and not temporal.get("narrow") and is_broad_question(q):
        if _cue(both, r"\bbrief\b", r"summar", r"\boverview\b", r"\bprofile\b", r"خلاصه", r"یادداشت سیاستی", r"گزارش جامع") or not has_period:
            return [("summarize", {"scope": "province", "province": prov, "start_year": sy, "end_year": ey})]
    if not prov and has_period and not temporal.get("month") and is_broad_question(q) and _cue(both, r"summar", r"خلاصه", r"\boverview\b"):
        return [("summarize", {"scope": "period", "start_year": sy, "end_year": ey, "outlet": outlet})]

    return []
