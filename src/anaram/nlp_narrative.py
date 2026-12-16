from __future__ import annotations

from collections import Counter
import json
import logging
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple
import urllib.request

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from anaram.config import DEFAULT_DATA_DIR
from anaram.nlp_common import (
    analysis_dir,
    build_df_coverage_stats,
    load_dedup_articles_df,
    write_analysis_meta,
)
from anaram.normalize import normalize_dari

logger = logging.getLogger(__name__)

# Canonical political, military, civic, and international actors in Afghan Persian media
CANONICAL_ACTORS: List[Tuple[str, str]] = [
    ("طالبان", r"(?:گروه\s+)?طالبان|امارت\s+اسلامی"),
    ("داعش", r"داعش|دولت\s+اسلامی\s+خراسان"),
    ("حکومت افغانستان", r"حکومت\s+افغانستان|دولت\s+افغانستان|ارگ\s+ریاست‌جمهوری"),
    ("نیروهای امنیتی", r"نیروهای\s+امنیتی|اردوی\s+ملی|پولیس\s+ملی|امنیت\s+ملی"),
    ("جبهه مقاومت ملی", r"جبهه\s+مقاومت(?:\s+ملی)?|احمد\s+مسعود"),
    ("اشرف غنی", r"(?:محمد\s+)?اشرف\s+غنی"),
    ("عبدالله عبدالله", r"عبدالله\s+عبدالله"),
    ("حامد کرزی", r"حامد\s+کرزی"),
    ("ذبیح‌الله مجاهد", r"ذبیح‌الله\s+مجاهد|ذبیح\s+الله\s+مجاهد"),
    ("سراج‌الدین حقانی", r"سراج‌الدین\s+حقانی|شبکه\s+حقانی"),
    ("ملا هبت‌الله", r"(?:ملا\s+)?هبت‌الله(?:\s+آخندزاده)?"),
    ("ملا برادر", r"(?:ملا\s+)?(?:عبدالغنی\s+)?برادر"),
    ("امیرخان متقی", r"امیرخان\s+متقی|وزارت\s+خارجه\s+طالبان"),
    ("زنان و دختران", r"زنان(?:\s+و\s+دختران)?|دختران(?:\s+دانش‌آموز)?|بانوان|فعالان\s+زن"),
    ("خبرنگاران و رسانه‌ها", r"خبرنگاران|رسانه‌ها|کارمندان\s+رسانه‌ای"),
    ("غیرنظامیان", r"غیرنظامیان|ملکی‌ها|شهروندان|مردم\s+ملکی"),
    ("مهاجرین", r"مهاجرین|مهاجران|پناهجویان|پناهندگان"),
    ("سازمان ملل", r"سازمان\s+ملل|یوناما|شورای\s+امنیت(?:\s+سازمان\s+ملل)?"),
    ("ایالات متحده امریکا", r"ایالات\s+متحده|امریکا|آمریکا|واشنگتن|پنتاگون"),
    ("پاکستان", r"پاکستان|اسلام‌آباد|ارتش\s+پاکستان"),
    ("ایران", r"ایران|تهران"),
    ("روسیه", r"روسیه|مسکو"),
    ("چین", r"چین|بیجینگ|پکن"),
    ("اتحادیه اروپا", r"اتحادیه\s+اروپا|بروکسل"),
    ("ناتو", r"ناتو|نیروهای\s+خارجی"),
    ("وزارت معارف", r"وزارت\s+معارف|وزارت\s+تحصیلات\s+عالی"),
    ("وزارت امر به معروف", r"وزارت\s+امر\s+به\s+معروف|امر\s+به\s+معروف"),
    ("کمیسیون حقوق بشر", r"کمیسیون\s+حقوق\s+بشر|دیده‌بان\s+حقوق\s+بشر|عفو\s+بین‌الملل"),
]

_ACTOR_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    (name, re.compile(r"(?<![\u0600-\u06ff\u200c])(?:" + pat + r")(?![\u0600-\u06ff\u200c])", re.UNICODE))
    for name, pat in CANONICAL_ACTORS
]

# Structured Afghan Persian action categories with directional cues
# Format: (action_category, regex_pattern)
ACTION_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    (
        "attack_violence",
        re.compile(
            r"(حمله\s+کرد|حمله\s+کردند|حملات\s+انجام\s+داد|هدف\s+قرار\s+داد|هدف\s+قرار\s+دادند|کشت|کشتند|به\s+قتل\s+رساند|تیرباران\s+کرد|بمباران\s+کرد|منفجر\s+کرد|مسئولیت\s+حمله\s+را\s+بر\s+عهده\s+گرفت|درگیر\s+شدند|مورد\s+حمله\s+قرار\s+داد)",
            re.UNICODE,
        ),
    ),
    (
        "arrest_ban",
        re.compile(
            r"(بازداشت\s+کرد|بازداشت\s+کردند|دستگیر\s+کرد|زندانی\s+کرد|ممنوع\s+کرد|ممنوع\s+اعلام\s+کرد|منع\s+کرد|بست|بستند|مسدود\s+کرد|محدود\s+کرد|محدودیت\s+وضع\s+کرد|اخراج\s+کرد|اخراج\s+کردند|شکنجه\s+کرد|تهدید\s+کرد)",
            re.UNICODE,
        ),
    ),
    (
        "condemn_criticize",
        re.compile(
            r"(محکوم\s+کرد|محکوم\s+کردند|انتقاد\s+کرد|انتقاد\s+کردند|نکوهش\s+کرد|هشدار\s+داد|هشدار\s+دادند|ابراز\s+نگرانی\s+کرد|اعتراض\s+کرد|اعتراض\s+کردند|رد\s+کرد|رد\s+کردند|متهم\s+کرد|متهم\s+کردند)",
            re.UNICODE,
        ),
    ),
    (
        "negotiate_meet",
        re.compile(
            r"(دیدار\s+کرد|دیدار\s+کردند|مذاکره\s+کرد|مذاکره\s+کردند|گفتگو\s+کرد|گفت‌وگو\s+کرد|توافق\s+کرد|توافق\s+کردند|امضا\s+کرد|امضا\s+کردند|آتش‌بس\s+اعلام\s+کرد|صلح\s+کرد)",
            re.UNICODE,
        ),
    ),
    (
        "support_aid",
        re.compile(
            r"(کمک\s+کرد|کمک\s+کردند|حمایت\s+کرد|حمایت\s+کردند|پشتیبانی\s+کرد|توزیع\s+کرد|آزاد\s+کرد|آزاد\s+کردند|رها\s+کرد|استقبال\s+کرد|تمجید\s+کرد|تقدیر\s+کرد)",
            re.UNICODE,
        ),
    ),
    (
        "announce_order",
        re.compile(
            r"(دستور\s+داد|دستور\s+دادند|فرمان\s+داد|خواستار\s+شد|خواستار\s+شدند|مطالبه\s+کرد|اعلام\s+کرد|تصمیم\s+گرفت|تأکید\s+کرد|تاکید\s+کرد)",
            re.UNICODE,
        ),
    ),
]

_SENT_SPLIT_RE = re.compile(r"[^.!؟\n]+[.!؟]?", re.UNICODE)


def extract_narrative_triples_from_text(
    text: str,
    max_triples: int = 8,
) -> List[Dict[str, Any]]:
    """Extract Actor -> Action -> Target triples with exact verbatim sentence spans (char offsets)."""
    norm = normalize_dari(text or "")
    if len(norm) < 20:
        return []

    triples: List[Dict[str, Any]] = []
    seen_keys: set[Tuple[str, str, str]] = set()

    for m_sent in _SENT_SPLIT_RE.finditer(norm):
        sent = m_sent.group(0).strip()
        if len(sent) < 20 or len(sent) > 450:
            continue
        s_start = m_sent.start()
        s_end = m_sent.end()

        # Find action verbs in this sentence
        action_hit: Optional[Tuple[str, str, int]] = None
        for cat, apat in ACTION_PATTERNS:
            am = apat.search(sent)
            if am:
                action_hit = (cat, am.group(0).strip(), am.start())
                break
        if action_hit is None:
            continue

        # Find distinct canonical actors ordered by their first appearance in the sentence
        found_actors: List[Tuple[int, str]] = []
        for aname, ap in _ACTOR_PATTERNS:
            am = ap.search(sent)
            if am:
                found_actors.append((am.start(), aname))
        if len(found_actors) < 2:
            continue

        found_actors.sort(key=lambda x: x[0])
        # Deduplicate keeping earliest position
        ordered_actors: List[Tuple[int, str]] = []
        seen_a: set[str] = set()
        for pos, aname in found_actors:
            if aname not in seen_a:
                seen_a.add(aname)
                ordered_actors.append((pos, aname))
        if len(ordered_actors) < 2:
            continue

        # In Persian SOV clauses, the subject/actor typically precedes the object/target before the final verb.
        # Check for passive cue ("توسط" / "از سوی"): if present right before actor2, swap actor & target!
        pos1, a1 = ordered_actors[0]
        pos2, a2 = ordered_actors[1]
        between = sent[pos1:pos2]
        if re.search(r"(?:توسط|از\s+سوی|از\s+جانب)\s*$", between):
            actor, target = a2, a1
        else:
            actor, target = a1, a2

        action_cat, action_verb, _ = action_hit
        key = (actor, action_cat, target)
        if key in seen_keys or actor == target:
            continue
        seen_keys.add(key)

        triples.append(
            {
                "actor": actor,
                "action_category": action_cat,
                "action_verb": action_verb,
                "target": target,
                "span_start": int(s_start),
                "span_end": int(s_end),
                "evidence_span": sent[:360],
                "extraction_method": "rule_sov_span",
            }
        )
        if len(triples) >= max_triples:
            break

    return triples


def _llm_extract_triples_optional(
    text: str,
    base_url: str,
    model: str,
    timeout_s: float = 12.0,
) -> List[Dict[str, Any]]:
    """Optional local LLM triple extraction with strict verbatim span verification."""
    norm = normalize_dari(text or "")[:1400]
    prompt = (
        "از متن خبری زیر حداکثر ۳ سه‌تایی روایی (کنشگر، کنش، هدف) با جمله دقیق گواه استخراج کن. "
        "فقط JSON به شکل {\"triples\": [{\"actor\": ..., \"action_category\": ..., \"action_verb\": ..., "
        "\"target\": ..., \"evidence_span\": ...}]} برگردان.\n\nمتن:\n" + norm
    )
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": 350,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
        m = re.search(r"\{.*\}", content, re.DOTALL)
        if not m:
            return []
        parsed = json.loads(m.group(0))
        verified: List[Dict[str, Any]] = []
        for item in parsed.get("triples", []):
            ev = normalize_dari(str(item.get("evidence_span", "")).strip())
            if not ev or len(ev) < 12:
                continue
            idx = norm.find(ev[:60])
            if idx < 0:
                continue  # Strict span verification: reject ungrounded LLM spans!
            verified.append(
                {
                    "actor": str(item.get("actor", "")).strip(),
                    "action_category": str(item.get("action_category", "announce_order")).strip(),
                    "action_verb": str(item.get("action_verb", "")).strip(),
                    "target": str(item.get("target", "")).strip(),
                    "span_start": int(idx),
                    "span_end": int(idx + len(ev)),
                    "evidence_span": ev[:360],
                    "extraction_method": f"llm_verified:{model}",
                }
            )
        return verified
    except Exception:
        return []


def build_narrative_networks(
    data_dir: Path = DEFAULT_DATA_DIR,
    df: Optional[pd.DataFrame] = None,
    max_triples_per_article: int = 6,
    llm_sample_size: int = 0,
    llm_base_url: Optional[str] = None,
    llm_model: Optional[str] = None,
) -> Dict[str, Any]:
    """A5: Actor-Action-Target narrative networks with verbatim span-level evidence."""
    if df is None:
        df = load_dedup_articles_df(data_dir=data_dir)
    if df.empty:
        raise ValueError("No articles available for A5 narrative networks.")

    df = df.reset_index(drop=True).copy()
    if "era" not in df.columns:
        df["era"] = np.where(
            (df["published_date_gregorian"].fillna("") >= "2021-08-15") | (df["year"] >= 2022),
            "post_2021",
            "pre_2021",
        )

    triple_rows: List[Dict[str, Any]] = []
    edge_counts: Counter[Tuple[str, str, str, str]] = Counter()
    edge_sample_span: Dict[Tuple[str, str, str, str], str] = {}
    action_counts: Counter[str] = Counter()

    base_url = llm_base_url or os.environ.get("ANARAM_BASE_URL", "http://127.0.0.1:8081/v1")
    model_name = llm_model or os.environ.get("ANARAM_MODEL", "anaram-4b")
    llm_enriched = 0

    for i, r in enumerate(df.itertuples(index=False)):
        aid = str(r.article_id)
        outlet = str(r.outlet)
        dstr = str(r.published_date_gregorian or "")
        year = int(r.year) if pd.notna(r.year) else 0
        era = str(r.era)
        full_text = f"{r.title_norm or ''}. {str(r.body_norm or '')[:2200]}"

        ts = extract_narrative_triples_from_text(full_text, max_triples=max_triples_per_article)
        if llm_sample_size > 0 and i < llm_sample_size:
            llm_ts = _llm_extract_triples_optional(full_text, base_url=base_url, model=model_name)
            if llm_ts:
                ts.extend(llm_ts)
                llm_enriched += len(llm_ts)

        for t in ts:
            triple_rows.append(
                {
                    "article_id": aid,
                    "outlet": outlet,
                    "published_date_gregorian": dstr,
                    "year": year,
                    "era": era,
                    **t,
                }
            )
            ek = (t["actor"], t["action_category"], t["target"], era)
            edge_counts[ek] += 1
            if ek not in edge_sample_span:
                edge_sample_span[ek] = t["evidence_span"]
            action_counts[t["action_category"]] += 1

    triples_df = pd.DataFrame(triple_rows)
    edge_rows = [
        {
            "actor": a,
            "action_category": act,
            "target": tgt,
            "era": era,
            "weight": int(w),
            "sample_evidence_span": edge_sample_span[(a, act, tgt, era)],
        }
        for (a, act, tgt, era), w in edge_counts.items()
    ]
    edges_df = pd.DataFrame(edge_rows)
    if not edges_df.empty:
        edges_df = edges_df.sort_values("weight", ascending=False).reset_index(drop=True)

    out_dir = analysis_dir("narrative_networks", data_dir=data_dir)
    if not triples_df.empty:
        pq.write_table(pa.Table.from_pandas(triples_df, preserve_index=False), out_dir / "triples.parquet", compression="zstd")
    else:
        pq.write_table(
            pa.Table.from_pylist([], schema=pa.schema([
                ("article_id", pa.string()), ("outlet", pa.string()), ("published_date_gregorian", pa.string()),
                ("year", pa.int64()), ("era", pa.string()), ("actor", pa.string()), ("action_category", pa.string()),
                ("action_verb", pa.string()), ("target", pa.string()), ("span_start", pa.int64()),
                ("span_end", pa.int64()), ("evidence_span", pa.string()), ("extraction_method", pa.string()),
            ])),
            out_dir / "triples.parquet",
            compression="zstd",
        )

    if not edges_df.empty:
        pq.write_table(pa.Table.from_pandas(edges_df, preserve_index=False), out_dir / "narrative_edges.parquet", compression="zstd")
    else:
        pq.write_table(
            pa.Table.from_pylist([], schema=pa.schema([
                ("actor", pa.string()), ("action_category", pa.string()), ("target", pa.string()),
                ("era", pa.string()), ("weight", pa.int64()), ("sample_evidence_span", pa.string()),
            ])),
            out_dir / "narrative_edges.parquet",
            compression="zstd",
        )

    # Era-split action distribution
    era_actions: Dict[str, Dict[str, int]] = {"pre_2021": {}, "post_2021": {}}
    if not triples_df.empty:
        for (era_v, act_v), cnt in triples_df.groupby(["era", "action_category"]).size().items():
            era_actions.setdefault(str(era_v), {})[str(act_v)] = int(cnt)

    summary = {
        "total_triples": int(len(triples_df)),
        "unique_directed_narrative_edges": int(len(edges_df)),
        "llm_verified_triples": int(llm_enriched),
        "action_category_counts": dict(action_counts),
        "action_category_by_era": era_actions,
        "top_narrative_edges_pre_2021": (
            edges_df[edges_df["era"] == "pre_2021"].head(20).to_dict(orient="records") if not edges_df.empty else []
        ),
        "top_narrative_edges_post_2021": (
            edges_df[edges_df["era"] == "post_2021"].head(20).to_dict(orient="records") if not edges_df.empty else []
        ),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    cov = build_df_coverage_stats(df)
    meta = write_analysis_meta(
        name="narrative_networks",
        method="Persian (Afghanistan) Actor-Action-Target narrative triple extraction (SOV/passive-voice clause extractor + optional span-verified LLM enrichment) with verbatim sentence evidence offsets",
        parameters={
            "max_triples_per_article": max_triples_per_article,
            "llm_sample_size": llm_sample_size,
            "n_canonical_actors": len(CANONICAL_ACTORS),
            "n_action_categories": len(ACTION_PATTERNS),
        },
        n_articles=cov["n_articles"],
        date_range=cov["date_range"],
        outlets_covered=cov["outlets_covered"],
        sampling_caveat="Narrative triple frequencies reflect how sampled Persian-language outlets in Afghanistan frame actor interactions, not ground-truth event tallies.",
        validation_status="none",
        limits_note="SOV ordering with passive-voice ('توسط'/'از سوی') reversal handles standard journalistic prose in Afghanistan well, but complex nested subordinate clauses can occasionally invert actor/target; every edge retains verbatim evidence spans for audit and Claude C1 validation.",
        artifacts=["triples.parquet", "narrative_edges.parquet", "summary.json", "meta.json"],
        extra={
            "total_triples": int(len(triples_df)),
            "unique_edges": int(len(edges_df)),
            "llm_verified_triples": int(llm_enriched),
        },
        data_dir=data_dir,
    )
    logger.info("A5 complete: %d narrative triples across %d unique directed edges", len(triples_df), len(edges_df))
    return {"summary": summary, "meta": meta}
