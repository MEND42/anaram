from __future__ import annotations

import json
import logging
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer

from anaram.analytics import AFGHAN_PROVINCES, AFGHAN_PROVINCES_CORE
from anaram.config import DEFAULT_DATA_DIR
from anaram.nlp_common import (
    analysis_dir,
    build_df_coverage_stats,
    compute_article_embeddings,
    load_dedup_articles_df,
    write_analysis_meta,
)
from anaram.normalize import FA_LETTERS, fa_word_regex, normalize_dari
from anaram.query_parser import normalize_digits

logger = logging.getLogger(__name__)

# Persian spelled-out cardinal numbers (common in Afghan journalism)
_FA_NUM_WORDS: Dict[str, int] = {
    "یک": 1, "دو": 2, "سه": 3, "چهار": 4, "پنج": 5, "شش": 6, "شیش": 6, "هفت": 7, "هشت": 8, "نه": 9,
    "ده": 10, "یازده": 11, "دوازده": 12, "سیزده": 13, "چهارده": 14, "پانزده": 15, "شانزده": 16,
    "هفده": 17, "هجده": 18, "نوزده": 19, "بیست": 20, "سی": 30, "چهل": 40, "پنجاه": 50,
    "شصت": 60, "هفتاد": 70, "هشتاد": 80, "نود": 90, "صد": 100, "یکصد": 100, "دوصد": 200,
    "سه‌صد": 300, "چهارصد": 400, "پانصد": 500,
}
_VAGUE_NUM_WORDS: Dict[str, int] = {"ده‌ها": 20, "صدها": 100, "چندین": 3, "شماری": 3, "تعدادی": 3}

_NUM_TOKEN_PAT = (
    rf"(?<![\d{FA_LETTERS},.٬])(?P<num>\d{{1,4}}|"
    + "|".join(sorted(list(_FA_NUM_WORDS.keys()) + list(_VAGUE_NUM_WORDS.keys()), key=len, reverse=True))
    + rf")(?![\d{FA_LETTERS}])"
)

_PERSON_UNIT = r"(?:\s*(?:تن|نفر|غیرنظامی|ملکی|سرباز|نیروی\s+امنیتی|پلیس|پولیس|کودک|طفل|زن|مرد|محصل|دانش‌آموز|شاگرد|شهروند|طالب|جنگ‌جو|شورشی|مهاجم|فرد|عضو|کارمند|خبرنگار|مسافر|زائر|نمازگزار|تن\s+دیگر|نفر\s+دیگر))?"

_KILLED_RE = re.compile(
    _NUM_TOKEN_PAT
    + _PERSON_UNIT
    + r"(?:\s+از\s+[\u0600-\u06ff\u200c]+){0,2}\s*(?:کشته|جان\s+باخت|جان\s+باخته|جان\s+باختند|جان\s+باخته‌اند|جان\s+باخته‌است|جان‌باخته|شهید|تیرباران|قربانی|هلاک)",
    re.UNICODE,
)

_WOUNDED_RE = re.compile(
    _NUM_TOKEN_PAT
    + _PERSON_UNIT
    + r"(?:\s+از\s+[\u0600-\u06ff\u200c]+){0,2}\s*(?:زخمی|مجروح|مصدوم)",
    re.UNICODE,
)

# Combined pattern: "3 کشته و 7 زخمی" / "یک کشته و دو زخمی"
_PAIR_RE = re.compile(
    r"(?P<k>" + _NUM_TOKEN_PAT.replace("(?P<num>", "(?:") + r")"
    + _PERSON_UNIT
    + r"\s*(?:کشته|جان\s+باخته|شهید)\s*و\s*"
    + r"(?P<w>" + _NUM_TOKEN_PAT.replace("(?P<num>", "(?:") + r")"
    + _PERSON_UNIT
    + r"\s*(?:زخمی|مجروح)",
    re.UNICODE,
)

# Ignore cumulative historical / annual / report totals ("در سال گذشته 2000 نفر کشته", "طی یک سال")
_CUMULATIVE_CUE_RE = re.compile(
    r"(در\s+(?:جریان\s+)?(?:یک|دو|سه|چهار|پنج|شش|هفت|هشت|نه|ده|بیست|\d+)?\s*(?:سال|ماه|هفته)(?:\s+(?:گذشته|اخیر|پسین))|در\s+سال\s+(?:گذشته|\d{4}|روان|جاری)|"
    r"(?:طی|ظرف|در\s+جریان)\s+(?:یک|دو|سه|چهار|پنج|شش|\d+)?\s*(?:سال|ماه|هفته)|از\s+(?:آغاز|شروع|ابتدای)\s+(?:سال|جنگ)|تا\s*کنون|تاکنون|مجموع|مجموعا|"
    r"گزارش\s+سالانه|یوناما|سازمان\s+ملل|دیده‌بان|آمار|ارقام|سالگرد|سال\s+\d{4}|جنگ\s+جهانی|در\s+اخیر)",
    re.UNICODE,
)
_FOREIGN_TITLE_RE = re.compile(fa_word_regex(
    "سوریه|عراق|غزه|اسرائیل|فلسطین|اوکراین|روسیه|هند|هندوستان|بنگله‌دیش|نیپال|چین|ترکیه|مصر|لیبیا|یمن|نایجریا|سومالیا|امریکا|فرانسه|پاریس|لندن|اندونیزیا|فلیپین|جاپان|پاکستان|ایران|کراچی|لاهور|پیشاور|پشاور|کویته|بلوچستان|تهران|مکسیکو|لبنان|سودان"))
_AFGHAN_RE = re.compile(fa_word_regex("افغانستان|افغان|افغان‌ها|طالبان|ولسوالی|" + "|".join(f"(?:{pat})" for _, _, pat in AFGHAN_PROVINCES_CORE)))
# "8صبح، کابل:" / "اطلاعات روز:" names the newsroom, not where it happened
_DATELINE_RE = re.compile(r"^\s*(?:8\s*صبح|هشت\s*صبح|اطلاعات\s*روز)[^:\n]{0,25}:")
CASUALTY_TYPES = {"suicide_attack", "explosion_ied", "assassination", "airstrike", "armed_clash", "disaster_earthquake_flood", "other_incident"}


def is_domestic(title: str, lead: str) -> bool:
    if _FOREIGN_TITLE_RE.search(title) and not _AFGHAN_RE.search(title):
        return False
    return bool(_AFGHAN_RE.search(f"{title} {_DATELINE_RE.sub(' ', lead[:600])}"))


_EVENT_TYPE_RULES: List[Tuple[str, re.Pattern]] = [
    ("suicide_attack", re.compile(fa_word_regex(r"انتحاری|مهاجم\s+انتحاری|حمله\s+انتحاری"))),
    ("explosion_ied", re.compile(fa_word_regex(r"انفجار|ماین|بمب|موتربمب|چسپکی"))),
    ("assassination", re.compile(fa_word_regex(r"ترور|تیرباران|قتل\s+هدفمند|به\s+قتل\s+رسید\w*|کشته\s+شد"))),
    ("airstrike", re.compile(fa_word_regex(r"حمله\s+هوایی|بمباران|پهپاد|هواپیمای\s+بی‌سرنشین"))),
    ("armed_clash", re.compile(fa_word_regex(r"درگیری|حمله\s+مسلحانه|حمله\s+طالبان|عملیات\s+نظامی|کمینی|کمین"))),
    ("disaster_earthquake_flood", re.compile(fa_word_regex(r"زلزله|زمین‌لرزه|سیلاب|سیل|برف‌کوچ|لغزش\s+زمین|آتش‌سوزی"))),
    ("political_peace", re.compile(fa_word_regex(r"مذاکرات\s+صلح|توافقنامه\s+صلح|آتش‌بس|کابینه|انتخابات|پارلمان"))),
    ("rights_education", re.compile(fa_word_regex(r"مکاتب\s+دخترانه|تحصیل\s+دختران|پوهنتون|حقوق\s+زنان|خبرنگاران"))),
]

_PROVINCE_COMPILED = [(en, fa, re.compile(pat)) for en, fa, pat in AFGHAN_PROVINCES]


def _parse_num_token(tok: str) -> Tuple[Optional[int], bool]:
    """Return (int_value, is_vague_quantifier)."""
    t = normalize_digits(normalize_dari(tok)).strip()
    if t.isdigit():
        val = int(t)
        # Sanity cap for single-incident casualty count (avoid years like 2020 or 1399!)
        if 1380 <= val <= 1410 or 1990 <= val <= 2035 or val > 1500:
            return None, False
        return val, False
    if t in _FA_NUM_WORDS:
        return _FA_NUM_WORDS[t], False
    if t in _VAGUE_NUM_WORDS:
        return _VAGUE_NUM_WORDS[t], True
    return None, False


def _detect_event_type(title: str, lead: str) -> str:
    txt = f"{title} {_DATELINE_RE.sub(' ', lead)[:300]}"
    for etype, pat in _EVENT_TYPE_RULES:
        if pat.search(txt):
            return etype
    return "general_news"


def _detect_primary_province(title: str, lead: str) -> str:
    for en, _, pat in _PROVINCE_COMPILED:
        if pat.search(title):
            return en
    snippet = _DATELINE_RE.sub(' ', lead)[:500]
    for en, _, pat in _PROVINCE_COMPILED:
        if pat.search(snippet):
            return en
    return "National / Unspecified"


def extract_casualties_from_text(title_norm: str, body_norm: str) -> List[Dict[str, Any]]:
    """Extract incident-level killed/wounded figures with confidence scores and exact character spans."""
    mentions: List[Dict[str, Any]] = []
    sections = [
        ("title", normalize_digits(normalize_dari(title_norm or "")), 0.92),
        ("body", normalize_digits(normalize_dari((body_norm or "")[:1200])), 0.78),
    ]

    for sec_name, text, base_conf in sections:
        if not text:
            continue
        used_spans: List[Tuple[int, int]] = []

        # 1. Paired killed + wounded mentions first (highest precision)
        for m in _PAIR_RE.finditer(text):
            k_val, k_vague = _parse_num_token(m.group("k"))
            w_val, w_vague = _parse_num_token(m.group("w"))
            if k_val is None and w_val is None:
                continue
            ctx = text[max(0, m.start() - 45) : min(len(text), m.end() + 45)]
            is_cum = bool(_CUMULATIVE_CUE_RE.search(ctx))
            conf = base_conf - (0.35 if is_cum else 0.0) - (0.30 if (k_vague or w_vague) else 0.0)
            mentions.append(
                {
                    "killed": k_val,
                    "wounded": w_val,
                    "confidence": round(max(0.15, min(0.98, conf)), 3),
                    "is_cumulative_report": is_cum,
                    "source_section": sec_name,
                    "span_start": int(m.start()),
                    "span_end": int(m.end()),
                    "source_span": text[max(0, m.start() - 12) : min(len(text), m.end() + 12)].strip(),
                }
            )
            used_spans.append((m.start(), m.end()))

        # 2. Standalone killed mentions not overlapping a pair
        for m in _KILLED_RE.finditer(text):
            if any(s <= m.start() and m.end() <= e for s, e in used_spans):
                continue
            k_val, k_vague = _parse_num_token(m.group("num"))
            if k_val is None:
                continue
            ctx = text[max(0, m.start() - 45) : min(len(text), m.end() + 45)]
            is_cum = bool(_CUMULATIVE_CUE_RE.search(ctx))
            conf = (base_conf - 0.05) - (0.35 if is_cum else 0.0) - (0.30 if k_vague else 0.0)
            mentions.append(
                {
                    "killed": k_val,
                    "wounded": None,
                    "confidence": round(max(0.15, min(0.95, conf)), 3),
                    "is_cumulative_report": is_cum,
                    "source_section": sec_name,
                    "span_start": int(m.start()),
                    "span_end": int(m.end()),
                    "source_span": text[max(0, m.start() - 12) : min(len(text), m.end() + 12)].strip(),
                }
            )
            used_spans.append((m.start(), m.end()))

        # 3. Standalone wounded mentions not overlapping a pair
        for m in _WOUNDED_RE.finditer(text):
            if any(s <= m.start() and m.end() <= e for s, e in used_spans):
                continue
            w_val, w_vague = _parse_num_token(m.group("num"))
            if w_val is None:
                continue
            ctx = text[max(0, m.start() - 45) : min(len(text), m.end() + 45)]
            is_cum = bool(_CUMULATIVE_CUE_RE.search(ctx))
            conf = (base_conf - 0.06) - (0.35 if is_cum else 0.0) - (0.30 if w_vague else 0.0)
            mentions.append(
                {
                    "killed": None,
                    "wounded": w_val,
                    "confidence": round(max(0.15, min(0.95, conf)), 3),
                    "is_cumulative_report": is_cum,
                    "source_section": sec_name,
                    "span_start": int(m.start()),
                    "span_end": int(m.end()),
                    "source_span": text[max(0, m.start() - 12) : min(len(text), m.end() + 12)].strip(),
                }
            )

    # Sort highest-confidence non-cumulative incident mentions first
    mentions.sort(key=lambda x: (not x["is_cumulative_report"], x["confidence"]), reverse=True)
    return mentions


def _cluster_events_windowed(
    df: pd.DataFrame,
    vectors: np.ndarray,
    sim_threshold: float = 0.84,
    window_days: int = 5,
    max_size: int = 40,
) -> np.ndarray:
    """Group articles about one incident. An article joins a cluster only if it matches the cluster's FIRST article,
    within `window_days`, with a compatible place and type. Matching the seed prevents A~B~C chains."""
    n = len(df)
    days = pd.to_datetime(df["published_date_gregorian"], errors="coerce").map(lambda d: d.toordinal() if pd.notna(d) else -1).to_numpy(dtype=np.int64)
    provs, types = df["province"].tolist(), df["event_type"].tolist()
    titles = [set(w for w in re.findall(rf"[{FA_LETTERS}\u200c]{{3,}}|\d+", str(x))) for x in df["title_norm"]]
    labels = np.full(n, -1, dtype=np.int64)
    seeds: List[int] = []
    size: List[int] = []
    active: List[int] = []  # cluster ids whose seed is inside the window
    for i in np.argsort(days, kind="stable"):
        i = int(i)
        if days[i] < 0:
            labels[i] = len(seeds); seeds.append(i); size.append(1)
            continue
        active = [c for c in active if days[i] - days[seeds[c]] <= window_days]
        best, best_sim = -1, sim_threshold
        if active:
            sims = vectors[[seeds[c] for c in active]] @ vectors[i]
            for k in np.argsort(-sims)[:8]:
                c, s = active[int(k)], float(sims[int(k)])
                if s < best_sim:
                    break
                j = seeds[c]
                if size[c] >= max_size:
                    continue
                known = "National / Unspecified"
                if provs[i] != provs[j] and known not in (provs[i], provs[j]):
                    continue
                if types[i] != types[j] and s < min(0.95, sim_threshold + 0.08):
                    continue
                if len(titles[i] & titles[j]) < 2 and s < min(0.95, sim_threshold + 0.08):
                    continue
                best, best_sim = c, s
                break
        if best < 0:
            labels[i] = len(seeds); active.append(len(seeds)); seeds.append(i); size.append(1)
        else:
            labels[i] = best; size[best] += 1
    # relabel 0..K-1 in row order
    remap: Dict[int, int] = {}
    return np.array([remap.setdefault(int(l), len(remap)) for l in labels], dtype=np.int64)


def _mark_repeats(ev: pd.DataFrame, min_killed: int = 25, window_days: int = 45) -> List[Optional[str]]:
    """Follow-up stories about one large tragedy (aid, condolences, later tolls) repeat its death toll.

    A later item with a similar toll (half to double), of the same kind or place, within `window_days` points to the first one,
    so yearly totals count each tragedy once. The first item takes the highest toll seen in its follow-ups' medians.
    """
    out: List[Optional[str]] = [None] * len(ev)
    day = pd.to_datetime(ev["first_date"], errors="coerce").map(lambda d: d.toordinal() if pd.notna(d) else -1).tolist()
    killed, typ, prov, ids = ev["killed_median"].tolist(), ev["event_type"].tolist(), ev["province"].tolist(), ev["event_id"].tolist()
    open_: List[int] = []
    for i in sorted((i for i in range(len(ev)) if killed[i] is not None and killed[i] == killed[i] and killed[i] >= min_killed), key=lambda i: (day[i], -killed[i])):
        open_ = [j for j in open_ if day[i] - day[j] <= window_days]
        for j in open_:
            disaster = typ[i] == typ[j] == "disaster_earthquake_flood"
            near = prov[i] == prov[j] or "National / Unspecified" in (prov[i], prov[j])
            close_in_time = day[i] - day[j] <= (window_days if disaster else 10)
            if 0.5 <= killed[i] / killed[j] <= 2.0 and close_in_time and (disaster or near):
                out[i] = ids[j]
                break
        else:
            open_.append(i)
    return out


def build_event_casualty_database(
    data_dir: Path = DEFAULT_DATA_DIR,
    df: Optional[pd.DataFrame] = None,
    vectors: Optional[np.ndarray] = None,
    sim_threshold: float = 0.84,
    window_days: int = 5,
) -> Dict[str, Any]:
    """A1: Deduplicated event database with span-level casualty extraction & article-vs-event distinction."""
    if df is None:
        df = load_dedup_articles_df(data_dir=data_dir)
    if df.empty:
        raise ValueError("No articles available for A1 event casualty database.")

    df = df[df["published_date_gregorian"].astype(str) >= "2014-01-01"].reset_index(drop=True).copy()
    df["event_type"] = [
        _detect_event_type(str(t or ""), str(b or ""))
        for t, b in zip(df["title_norm"].tolist(), df["body_norm"].tolist())
    ]
    df["province"] = [
        _detect_primary_province(str(t or ""), str(b or ""))
        for t, b in zip(df["title_norm"].tolist(), df["body_norm"].tolist())
    ]

    # Obtain L2-normalized article embeddings (precomputed RAG vectors or TF-IDF SVD fallback for synthetic tests)
    if vectors is None:
        rag_emb = data_dir / "rag" / "embeddings.npy"
        if rag_emb.exists() and (data_dir / "rag" / "chunks.parquet").exists():
            aids = df["article_id"].tolist()
            _, vectors = compute_article_embeddings(data_dir=data_dir, article_ids=aids)
        else:
            texts = [f"{t} {str(b or '')[:400]}" for t, b in zip(df["title_norm"], df["body_norm"])]
            tf = TfidfVectorizer(max_features=4000, ngram_range=(1, 2))
            mat = tf.fit_transform(texts).toarray().astype(np.float32)
            norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
            vectors = mat / norms

    labels = _cluster_events_windowed(df, vectors=vectors, sim_threshold=sim_threshold, window_days=window_days)
    df["cluster_num"] = labels

    # Extract casualty mentions per article
    all_mentions: List[Dict[str, Any]] = []
    art_best_casualty: Dict[int, Dict[str, Any]] = {}
    for i, row in df.iterrows():
        title_s, body_s = str(row["title_norm"] or ""), str(row["body_norm"] or "")
        c_mentions = extract_casualties_from_text(title_s, body_s)
        if not c_mentions:
            continue
        if row["event_type"] not in CASUALTY_TYPES and row["event_type"] != "general_news":
            c_mentions = []
        elif not is_domestic(title_s, body_s):
            c_mentions = []
        # more than 60 dead in one article is a disaster, a major attack, or a running total: require the headline to say it
        c_mentions = [m for m in c_mentions if (m["killed"] or 0) <= 60 or m["source_section"] == "title" or row["event_type"] == "disaster_earthquake_flood"]
        eid = f"evt_{int(row['cluster_num']):06d}"
        for cm in c_mentions:
            rec = {
                "event_id": eid,
                "article_id": str(row["article_id"]),
                "outlet": str(row["outlet"]),
                "published_date_gregorian": str(row["published_date_gregorian"] or ""),
                **cm,
            }
            all_mentions.append(rec)
        # Pick highest-confidence non-cumulative mention per article for event reconciliation
        inc_mentions = [m for m in c_mentions if not m["is_cumulative_report"]]
        if inc_mentions:
            art_best_casualty[i] = inc_mentions[0]

    # Aggregate deduplicated events
    events_rows: List[Dict[str, Any]] = []
    event_articles_rows: List[Dict[str, Any]] = []
    for cl_id, grp in df.groupby("cluster_num", sort=True):
        eid = f"evt_{int(cl_id):06d}"
        grp_sorted = grp.sort_values("published_date_gregorian")
        dates = [str(d) for d in grp_sorted["published_date_gregorian"].tolist() if d]
        first_date = dates[0] if dates else ""
        last_date = dates[-1] if dates else ""
        outlets = sorted({str(o) for o in grp_sorted["outlet"].tolist()})
        first_outlet = str(grp_sorted.iloc[0]["outlet"])
        year_val = int(grp_sorted.iloc[0]["year"]) if pd.notna(grp_sorted.iloc[0]["year"]) else 0
        ym = first_date[:7] if len(first_date) >= 7 else ""
        era = str(grp_sorted.iloc[0]["era"]) if "era" in grp_sorted.columns else ("post_2021" if first_date >= "2021-08-15" else "pre_2021")

        # Majority vote for event_type & province (preferring non-generic)
        etypes = [e for e in grp_sorted["event_type"].tolist() if e != "general_news"]
        etype = max(set(etypes), key=etypes.count) if etypes else "general_news"
        provs = [p for p in grp_sorted["province"].tolist() if p != "National / Unspecified"]
        prov = max(set(provs), key=provs.count) if provs else "National / Unspecified"

        # Reconcile casualty counts across deduplicated articles (median avoids double-counting!)
        k_vals: List[int] = []
        w_vals: List[int] = []
        confs: List[float] = []
        for idx in grp_sorted.index:
            m = art_best_casualty.get(int(idx))
            if m:
                if m["killed"] is not None:
                    k_vals.append(int(m["killed"]))
                if m["wounded"] is not None:
                    w_vals.append(int(m["wounded"]))
                confs.append(float(m["confidence"]))

        killed_med = int(round(float(np.median(k_vals)))) if k_vals else None
        wounded_med = int(round(float(np.median(w_vals)))) if w_vals else None
        cas_conf = round(float(np.mean(confs)), 3) if confs else 0.0

        events_rows.append(
            {
                "event_id": eid,
                "first_date": first_date,
                "last_date": last_date,
                "year": year_val,
                "ym": ym,
                "era": era,
                "event_type": etype,
                "province": prov,
                "headline": str(grp_sorted.iloc[0]["title_norm"] or ""),
                "n_articles": int(len(grp_sorted)),
                "n_outlets": int(len(outlets)),
                "outlets_json": json.dumps(outlets, ensure_ascii=False),
                "first_outlet": first_outlet,
                "killed_median": killed_med,
                "killed_min": int(min(k_vals)) if k_vals else None,
                "killed_max": int(max(k_vals)) if k_vals else None,
                "wounded_median": wounded_med,
                "wounded_min": int(min(w_vals)) if w_vals else None,
                "wounded_max": int(max(w_vals)) if w_vals else None,
                "casualty_confidence": cas_conf,
                "is_casualty_event": bool(k_vals or w_vals),
                "is_event": etype != "general_news" or bool(k_vals or w_vals),
            }
        )

        for _, r in grp_sorted.iterrows():
            event_articles_rows.append(
                {
                    "event_id": eid,
                    "article_id": str(r["article_id"]),
                    "outlet": str(r["outlet"]),
                    "published_date_gregorian": str(r["published_date_gregorian"] or ""),
                    "title_norm": str(r["title_norm"] or ""),
                    "wayback_url": str(r.get("wayback_url") or ""),
                }
            )

    out_dir = analysis_dir("events_casualties", data_dir=data_dir)
    events_df = pd.DataFrame(events_rows)
    events_df["repeat_of"] = _mark_repeats(events_df)
    ev_art_df = pd.DataFrame(event_articles_rows)
    mentions_df = pd.DataFrame(all_mentions)

    pq.write_table(pa.Table.from_pandas(events_df, preserve_index=False), out_dir / "events.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pandas(ev_art_df, preserve_index=False), out_dir / "event_articles.parquet", compression="zstd")
    if not mentions_df.empty:
        pq.write_table(pa.Table.from_pandas(mentions_df, preserve_index=False), out_dir / "casualty_mentions.parquet", compression="zstd")
    else:
        empty_schema = pa.schema([
            ("event_id", pa.string()), ("article_id", pa.string()), ("outlet", pa.string()),
            ("published_date_gregorian", pa.string()), ("killed", pa.int64()), ("wounded", pa.int64()),
            ("confidence", pa.float64()), ("is_cumulative_report", pa.bool_()), ("source_section", pa.string()),
            ("span_start", pa.int64()), ("span_end", pa.int64()), ("source_span", pa.string()),
        ])
        pq.write_table(pa.Table.from_pylist([], schema=empty_schema), out_dir / "casualty_mentions.parquet", compression="zstd")

    # Summary statistics — explicitly separating article_count vs deduplicated event_count!
    n_articles_total = int(len(df))
    n_events_total = int(events_df["is_event"].sum())  # ordinary news items are not events
    multi_article_events = int((events_df["n_articles"] >= 2).sum())
    multi_outlet_events = int((events_df["n_outlets"] >= 2).sum())
    casualty_events = events_df[events_df["is_casualty_event"]]
    violent_events = events_df[events_df["event_type"].isin(["suicide_attack", "explosion_ied", "assassination", "airstrike", "armed_clash"])]

    by_year = []
    for y, g in events_df[events_df["year"].between(2014, 2026) & events_df["is_event"]].groupby("year"):
        vg = g[g["event_type"].isin(["suicide_attack", "explosion_ied", "assassination", "airstrike", "armed_clash"])]
        cg = g[g["is_casualty_event"]]
        by_year.append(
            {
                "year": int(y),
                "article_count": int(g["n_articles"].sum()),
                "dedup_event_count": int(len(g)),
                "violent_event_count": int(len(vg)),
                "casualty_event_count": int(len(cg)),
                "reported_killed_sum_median": int(cg.loc[cg["repeat_of"].isna(), "killed_median"].dropna().sum()),
                "reported_wounded_sum_median": int(cg.loc[cg["repeat_of"].isna(), "wounded_median"].dropna().sum()),
            }
        )

    top_casualty_events = (
        casualty_events[casualty_events["repeat_of"].isna()].sort_values(["killed_median", "n_articles"], ascending=[False, False])
        .head(40)
        .to_dict(orient="records")
    )

    summary = {
        "terminology_note": "Always distinguish `article_count` (news reports published) from `dedup_event_count` (clustered real-world events). Multiple outlets/follow-ups covering one incident count as 1 event.",
        "article_count": n_articles_total,
        "dedup_event_count": n_events_total,
        "dedup_compression_ratio": round(n_articles_total / max(1, n_events_total), 3),
        "multi_article_events": multi_article_events,
        "multi_outlet_events": multi_outlet_events,
        "violent_event_count": int(len(violent_events)),
        "casualty_event_count": int(len(casualty_events)),
        "casualty_mentions_extracted": int(len(mentions_df)),
        "by_event_type": {str(k): int(v) for k, v in events_df["event_type"].value_counts().to_dict().items()},
        "by_year": by_year,
        "top_casualty_events": top_casualty_events,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    cov = build_df_coverage_stats(df)
    meta = write_analysis_meta(
        name="events_casualties",
        method="5-day sliding-window cosine deduplication (sim>=0.84 to the first article of the event, province/type/headline guarded) + rule-based Persian/numeric casualty extractor with exact character source spans and cross-article median reconciliation",
        parameters={"sim_threshold": sim_threshold, "window_days": window_days},
        n_articles=cov["n_articles"],
        date_range=cov["date_range"],
        outlets_covered=cov["outlets_covered"],
        sampling_caveat="Corpus is a stratified multi-outlet domestic Persian (Afghanistan) sample (primarily Etilaatroz and Hasht-e Subh across 156 months, plus 5 secondary outlets); deduplicated event counts are archived media-reported events, not an official casualty registry.",
        validation_status="none",
        limits_note="Rule-based casualty extraction may still misattribute historical tallies when cumulative cues are phrased unusually; multi-article median reconciliation reduces double-counting but requires C1 expert spot-checking before publication.",
        artifacts=["events.parquet", "event_articles.parquet", "casualty_mentions.parquet", "summary.json", "meta.json"],
        extra={
            "article_count": n_articles_total,
            "dedup_event_count": n_events_total,
            "multi_outlet_events": multi_outlet_events,
            "casualty_event_count": int(len(casualty_events)),
        },
        data_dir=data_dir,
    )
    logger.info(
        "A1 complete: %d articles -> %d dedup events (%d multi-article, %d casualty events, %d span mentions)",
        n_articles_total,
        n_events_total,
        multi_article_events,
        len(casualty_events),
        len(mentions_df),
    )
    return {"summary": summary, "meta": meta}
