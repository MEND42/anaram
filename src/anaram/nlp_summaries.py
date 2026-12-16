from __future__ import annotations

import datetime as dt
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from anaram.analytics import (
    OUTLET_LABELS,
    compute_province_dossier,
    search_archive_articles,
)
from anaram.analytics import corpus_outlets_scope
from anaram.config import DEFAULT_DATA_DIR
from anaram.finetune_prep import AFGHAN_DARI_STYLE_SYSTEM_PROMPT
from anaram.graph import _call_openai_compatible_llm, check_afghan_dari_dialect
from anaram.nlp_common import nlp_dir
from anaram.nlp_events import load_events_summary
from anaram.nlp_framing import FRAMING_META, TONE_META, load_framing_summary
from anaram.nlp_keyness import load_keyness_summary
from anaram.nlp_topics import load_learned_topics

logger = logging.getLogger(__name__)


def _cache_path(data_dir: Path) -> Path:
    return nlp_dir(data_dir) / "summaries_cache.json"


def _read_cache(data_dir: Path) -> Dict[str, Any]:
    p = _cache_path(data_dir)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _write_cache(data_dir: Path, cache: Dict[str, Any]) -> None:
    _cache_path(data_dir).write_text(
        json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _active_model_label() -> str:
    return os.getenv("ANARAM_MODEL") or "anaram-finetuned-llm"


def _run_llm_or_fallback(
    prompt: str,
    fallback_fa: str,
    fallback_en: str,
) -> Dict[str, Any]:
    llm_out = _call_openai_compatible_llm(AFGHAN_DARI_STYLE_SYSTEM_PROMPT, prompt)
    if llm_out:
        warnings = check_afghan_dari_dialect(llm_out)
        return {
            "summary_fa": llm_out,
            "summary_en": fallback_en,
            "generator": f"fine_tuned_llm:{_active_model_label()}",
            "is_llm_generated": True,
            "dialect_passed": len(warnings) == 0,
            "dialect_warnings": warnings,
            "generated_at": dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        }
    warnings = check_afghan_dari_dialect(fallback_fa)
    return {
        "summary_fa": fallback_fa,
        "summary_en": fallback_en,
        "generator": "grounded_extractive_fallback",
        "is_llm_generated": False,
        "dialect_passed": len(warnings) == 0,
        "dialect_warnings": warnings,
        "generated_at": dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
    }


def summarize_province(
    province: str,
    start_year: int = 2014,
    end_year: int = 2026,
    data_dir: Path = DEFAULT_DATA_DIR,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    """Generate a cached Afghan Persian intelligence summary for a province over a time span."""
    cache_key = f"province:{province.strip().lower()}:{start_year}:{end_year}"
    cache = _read_cache(data_dir)
    if not force_refresh and cache_key in cache:
        return cache[cache_key]

    dossier = compute_province_dossier(
        province=province,
        data_dir=data_dir,
        start_year=start_year,
        end_year=end_year,
    )
    keyness = load_keyness_summary(data_dir=data_dir) or {}
    prov_kws = [k["term"] for k in keyness.get("province_keywords", {}).get(dossier["province_en"], [])[:6]]

    top_topics = dossier.get("topics", [])[:3]
    top_outlets = dossier.get("outlets", [])[:3]
    sample_arts = dossier.get("articles", [])[:5]

    topics_fa = "، ".join(f"{t['label_fa']} ({t['articles']:,} مقاله)" for t in top_topics) or "موضوعات متنوع"
    outlets_fa = "، ".join(f"{o['label_fa']} ({o['articles']:,})" for o in top_outlets) or "رسانه‌های آرشیف"
    kw_line = f" کلیدواژه‌های متمایز این ولایت شامل «{'»، «'.join(prov_kws)}» است." if prov_kws else ""
    shift_val = dossier.get("era_rate_shift_pct", 0.0)
    shift_desc_fa = f"افزایش {shift_val}٪" if shift_val >= 0 else f"کاهش {abs(shift_val)}٪"

    evidence_lines = "\n".join(
        f"- [{a.get('outlet_label_fa') or a.get('outlet', '')} | {a.get('date_gregorian', '')}] {a['title']}: {(a.get('excerpt') or '')[:220]}"
        for a in sample_arts
    )

    fallback_fa = (
        f"خلاصه تحلیلی ولایت {dossier['province_fa']} ({start_year}–{end_year}):\n"
        f"در آرشیف آنارام مجموعاً {dossier['total_articles']:,} مقاله درباره ولایت {dossier['province_fa']} ثبت شده است "
        f"({dossier['pre_2021']:,} مقاله در دوره ۲۰۱۴–۲۰۲۱ و {dossier['post_2021']:,} مقاله پس از اگست ۲۰۲۱؛ {shift_desc_fa} در نرخ سالانه پوشش).\n"
        f"مهم‌ترین محورهای پوشش رسانه‌ای این ولایت عبارت‌اند از: {topics_fa}.{kw_line}\n"
        f"بیشترین پوشش از سوی {outlets_fa} منتشر شده است."
    )
    if sample_arts:
        fallback_fa += f"\n\nنمونه گزارش‌های محوری:\n{evidence_lines}"

    fallback_en = (
        f"{dossier['province_en']} ({start_year}–{end_year}): {dossier['total_articles']:,} archived reports "
        f"({dossier['pre_2021']:,} pre-Aug 2021 vs. {dossier['post_2021']:,} post-Aug 2021; {shift_val:+.1f}% annual rate shift). "
        f"Primary themes: {', '.join(t['label_en'] for t in top_topics)}."
    )

    prompt = (
        f"یک خلاصه تحلیلی دقیق، بی‌طرف و مستند به زبان معیاری فارسی افغانستان (۲ پاراگراف) درباره پوشش رسانه‌ای ولایت {dossier['province_fa']} "
        f"در بازه {start_year} تا {end_year} بنویسید.\n\n"
        f"آمار واقعی آرشیف آنارام:\n{fallback_fa}\n\n"
        "قوانین: فقط بر اساس آمار و اسناد بالا بنویسید، از واژگان اصیل فارسی افغانستان (ولایت، ولسوالی، پوهنتون، سرک، محصل) استفاده کنید."
    )
    gen = _run_llm_or_fallback(prompt, fallback_fa, fallback_en)
    result = {
        "scope": "province",
        "province_en": dossier["province_en"],
        "province_fa": dossier["province_fa"],
        "start_year": start_year,
        "end_year": end_year,
        "total_articles": dossier["total_articles"],
        "distinctive_keywords": prov_kws,
        "citations": [
            {
                "article_id": a["article_id"],
                "title": a["title"],
                "outlet": a["outlet"],
                "date": a.get("date_gregorian", ""),
                "wayback_url": a.get("wayback_url", ""),
            }
            for a in sample_arts
        ],
        **gen,
    }
    cache[cache_key] = result
    _write_cache(data_dir, cache)
    return result


def summarize_period(
    start_year: int = 2021,
    end_year: int = 2026,
    outlet: Optional[str] = None,
    data_dir: Path = DEFAULT_DATA_DIR,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    """Generate a cached Afghan Persian period summary covering topics, framing shifts, and key reports."""
    cache_key = f"period:{start_year}:{end_year}:{outlet or 'all'}"
    cache = _read_cache(data_dir)
    if not force_refresh and cache_key in cache:
        return cache[cache_key]

    search_res = search_archive_articles(
        data_dir=data_dir,
        outlet=outlet,
        start_year=start_year,
        end_year=end_year,
        limit=6,
    )
    topics_data = load_learned_topics(data_dir=data_dir) or {}
    framing_data = load_framing_summary(data_dir=data_dir) or {}
    keyness_data = load_keyness_summary(data_dir=data_dir) or {}

    top_learned = topics_data.get("topics", [])[:4]
    topics_fa = "، ".join(f"«{t['label_fa']}» ({t['articles']:,} مقاله)" for t in top_learned)

    era_key = "post_2021" if start_year >= 2021 else "pre_2021"
    era_fr = (framing_data.get("by_era", {}).get(era_key) or {}).get("framing_pct", {})
    era_tn = (framing_data.get("by_era", {}).get(era_key) or {}).get("tone_pct", {})

    top_fr_str = ""
    if era_fr:
        sorted_fr = sorted(era_fr.items(), key=lambda kv: kv[1], reverse=True)[:3]
        top_fr_str = "، ".join(f"{FRAMING_META.get(k, {}).get('fa', k)} ({v}٪)" for k, v in sorted_fr)
    top_tn_str = ""
    if era_tn:
        sorted_tn = sorted(era_tn.items(), key=lambda kv: kv[1], reverse=True)[:2]
        top_tn_str = "، ".join(f"{TONE_META.get(k, {}).get('fa', k)} ({v}٪)" for k, v in sorted_tn)

    movers = (
        keyness_data.get("rising_words_post_2021", [])[:6]
        if start_year >= 2021
        else keyness_data.get("falling_words_post_2021", [])[:6]
    )
    mover_words = "، ".join(m["word"] for m in movers)

    outlet_label = OUTLET_LABELS.get(outlet, (outlet, outlet))[1] if outlet else corpus_outlets_scope(data_dir, "fa")
    arts = search_res.get("articles", [])[:5]
    ev_lines = "\n".join(
        f"- [{a.get('outlet_label_fa') or a.get('outlet', '')} | {a.get('date_gregorian', '')}] {a['title']}" for a in arts
    )

    fallback_fa = (
        f"خلاصه دوره‌ای آرشیف آنارام ({start_year} تا {end_year} — {outlet_label}):\n"
        f"در این بازه زمانی {search_res['total']:,} مقاله فارسی افغانستان بررسی شده است.\n"
        + (f"موضوعات کشف‌شده محوری شامل {topics_fa} است.\n" if topics_fa else "")
        + (f"از نظر چارچوب خبری، بیشترین سهم به {top_fr_str} و از نظر لحن رسانه‌ای به {top_tn_str} اختصاص داشته است.\n" if top_fr_str else "")
        + (f"واژگان کلیدی شاخص این دوره: {mover_words}.\n" if mover_words else "")
        + (f"\nگزارش‌های شاخص:\n{ev_lines}" if ev_lines else "")
    )
    fallback_en = (
        f"Period summary ({start_year}–{end_year}, {outlet or corpus_outlets_scope(data_dir)}): "
        f"{search_res['total']:,} Persian-language articles from Afghanistan analyzed."
    )

    prompt = (
        f"یک جمع‌بندی پژوهشی کوتاه (۲ پاراگراف) به زبان معیاری فارسی افغانستان برای بازه {start_year} تا {end_year} ({outlet_label}) بنویسید.\n\n"
        f"داده‌های واقعی آرشیف:\n{fallback_fa}\n\n"
        "فقط از حقایق و آمار ارائه‌شده استفاده کنید و از واژگان اصیل فارسی افغانستان بهره ببرید."
    )
    gen = _run_llm_or_fallback(prompt, fallback_fa, fallback_en)
    result = {
        "scope": "period",
        "start_year": start_year,
        "end_year": end_year,
        "outlet": outlet,
        "total_articles": search_res["total"],
        "citations": [
            {
                "article_id": a["article_id"],
                "title": a["title"],
                "outlet": a["outlet"],
                "date": a.get("date_gregorian", ""),
                "wayback_url": a.get("wayback_url", ""),
            }
            for a in arts
        ],
        **gen,
    }
    cache[cache_key] = result
    _write_cache(data_dir, cache)
    return result


def summarize_event(
    event_id: str,
    data_dir: Path = DEFAULT_DATA_DIR,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    """Generate a cached Afghan Persian cross-outlet synthesis comparing how each outlet framed a clustered event."""
    cache_key = f"event:{event_id}"
    cache = _read_cache(data_dir)
    if not force_refresh and cache_key in cache:
        return cache[cache_key]

    events_data = load_events_summary(data_dir=data_dir)
    if not events_data:
        raise ValueError("Event clusters have not been built yet.")

    event = next((e for e in events_data.get("events", []) if e["event_id"] == event_id), None)
    if not event:
        raise ValueError(f"Event '{event_id}' not found.")

    comp_lines = []
    for item in event.get("outlet_comparison", []):
        comp_lines.append(
            f"- {item['outlet_fa']} ({item['date']} | چارچوب: {item['framing_fa']} | لحن: {item['tone_fa']}): "
            f"«{item['title']}» — {item['excerpt'][:180]}"
        )
    comp_block = "\n".join(comp_lines)

    fallback_fa = (
        f"خلاصه رویداد چندرسانه‌ای: {event['headline']}\n"
        f"بازه پوشش: {event['start_date']} تا {event['end_date']} ({event['article_count']} گزارش از {event['outlet_count']} رسانه).\n"
        f"نخستین رسانه گزارش‌دهنده: {event['first_outlet_fa']} در تاریخ {event['start_date']}.\n\n"
        f"مقایسه زاویه دید و چارچوب رسانه‌ها:\n{comp_block}"
    )
    fallback_en = (
        f"Cross-outlet event ({event['start_date']}–{event['end_date']}): covered by {event['outlet_count']} outlets "
        f"({event['article_count']} reports). First reported by {event['first_outlet_en']}."
    )

    prompt = (
        "شما تحلیل‌گر رسانه‌های فارسی افغانستان هستید. بر اساس گزارش‌های چندرسانه‌ای زیر درباره یک رویداد مشترک، "
        "یک خلاصه تحلیلی (۲ پاراگراف) به فارسی معیاری افغانستان بنویسید که توضیح دهد: "
        "(۱) اصل رویداد چیست و کدام رسانه نخست آن را گزارش داد، و (۲) هر رسانه چگونه آن را چارچوب‌بندی کرده است.\n\n"
        f"{fallback_fa}"
    )
    gen = _run_llm_or_fallback(prompt, fallback_fa, fallback_en)
    result = {
        "scope": "event",
        "event_id": event_id,
        "headline": event["headline"],
        "start_date": event["start_date"],
        "end_date": event["end_date"],
        "first_outlet_fa": event["first_outlet_fa"],
        "citations": [
            {
                "article_id": it["article_id"],
                "title": it["title"],
                "outlet": it["outlet"],
                "date": it["date"],
                "wayback_url": it["wayback_url"],
            }
            for it in event.get("timeline", [])[:8]
        ],
        **gen,
    }
    cache[cache_key] = result
    _write_cache(data_dir, cache)
    return result
