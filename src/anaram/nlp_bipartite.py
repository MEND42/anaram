from __future__ import annotations

import json
import logging
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from anaram.analytics import AFGHAN_PROVINCES_CORE as AFGHAN_PROVINCES, TOPIC_DEFINITIONS
from anaram.config import DEFAULT_DATA_DIR
from anaram.nlp_common import (
    analysis_dir,
    build_df_coverage_stats,
    load_dedup_articles_df,
    write_analysis_meta,
)
from anaram.nlp_quotes import extract_quotes_from_article
from anaram.normalize import normalize_dari

logger = logging.getLogger(__name__)

_PROVINCE_PATTERNS: List[Tuple[str, str, re.Pattern[str]]] = [
    (
        en,
        fa,
        re.compile(r"(?<![\u0600-\u06ff\u200c])(?:" + pat + r")(?![\u0600-\u06ff\u200c])", re.UNICODE),
    )
    for en, fa, pat in AFGHAN_PROVINCES
]

_TOPIC_REGEXES: List[Tuple[str, str, re.Pattern[str]]] = [
    (en, fa, re.compile(pat, re.UNICODE)) for en, fa, pat in TOPIC_DEFINITIONS
]


def _classify_fallback_topic(text: str) -> Tuple[str, str]:
    best_en, best_fa, best_hits = "General / Other", "عمومی", 0
    for en, fa, pat in _TOPIC_REGEXES:
        hits = len(pat.findall(text))
        if hits > best_hits:
            best_hits = hits
            best_en, best_fa = en, fa
    return best_en, best_fa


def _compute_bipartite_metrics(
    pair_counts: Dict[Tuple[str, str], int],
    left_totals: Dict[str, int],
    right_totals: Dict[str, int],
    total_edges: int,
) -> Dict[str, Any]:
    n_left = len(left_totals)
    n_right = len(right_totals)
    possible = max(1, n_left * n_right)
    density = len(pair_counts) / possible

    # Per-left-node Herfindahl-Hirschman Index (concentration) & Shannon entropy
    left_spec: List[Dict[str, Any]] = []
    for lnode, ltot in left_totals.items():
        if ltot <= 0:
            continue
        shares = [w / ltot for (l, _), w in pair_counts.items() if l == lnode]
        hhi = sum(p * p for p in shares)
        entropy = -sum(p * math.log2(p) for p in shares if p > 0)
        left_spec.append(
            {
                "node": lnode,
                "total_weight": int(ltot),
                "degree": len(shares),
                "hhi_concentration": round(hhi, 4),
                "shannon_entropy": round(entropy, 4),
            }
        )
    left_spec.sort(key=lambda x: x["total_weight"], reverse=True)
    return {
        "n_left_nodes": int(n_left),
        "n_right_nodes": int(n_right),
        "n_edges": int(len(pair_counts)),
        "total_weight": int(total_edges),
        "bipartite_density": round(density, 4),
        "left_node_metrics": left_spec[:40],
    }


def build_bipartite_networks(
    data_dir: Path = DEFAULT_DATA_DIR,
    df: Optional[pd.DataFrame] = None,
    article_topics_df: Optional[pd.DataFrame] = None,
    quotes_df: Optional[pd.DataFrame] = None,
    min_outlet_source_weight: Optional[int] = None,
) -> Dict[str, Any]:
    """A4: Province-Topic and Outlet-Quoted-Source bipartite networks with PMI/lift & specialization."""
    if df is None:
        df = load_dedup_articles_df(data_dir=data_dir)
    if df.empty:
        raise ValueError("No articles available for A4 bipartite networks.")

    df = df.reset_index(drop=True).copy()
    if "era" not in df.columns:
        df["era"] = np.where(
            (df["published_date_gregorian"].fillna("") >= "2021-08-15") | (df["year"] >= 2022),
            "post_2021",
            "pre_2021",
        )

    # ---- 1. Resolve per-article topic label ----
    topic_map: Dict[str, Tuple[str, str]] = {}
    if article_topics_df is None:
        tp = data_dir / "nlp" / "article_topics.parquet"
        if tp.exists():
            article_topics_df = pd.read_parquet(tp)

    topic_source = "learned_topics"
    if article_topics_df is not None and not article_topics_df.empty and "article_id" in article_topics_df.columns:
        label_col = "topic_label_fa" if "topic_label_fa" in article_topics_df.columns else "topic_label"
        id_col = "topic_id" if "topic_id" in article_topics_df.columns else None
        for r in article_topics_df.itertuples(index=False):
            aid = str(getattr(r, "article_id"))
            lbl = str(getattr(r, label_col, "عمومی"))
            tid = f"T{getattr(r, id_col)}" if id_col else lbl
            topic_map[aid] = (tid, lbl)
    else:
        topic_source = "lexical_topic_fallback"

    # ---- 2. Province x Topic bipartite projection ----
    pt_counts: Dict[Tuple[str, str], int] = {}
    pt_pre: Dict[Tuple[str, str], int] = {}
    pt_post: Dict[Tuple[str, str], int] = {}
    prov_totals: Dict[str, int] = {}
    topic_totals: Dict[str, int] = {}
    topic_labels: Dict[str, str] = {}
    prov_fa_map: Dict[str, str] = {en: fa for en, fa, _ in AFGHAN_PROVINCES}
    total_pt_edges = 0

    for r in df.itertuples(index=False):
        aid = str(r.article_id)
        era = str(r.era)
        title = normalize_dari(str(r.title_norm or ""))
        body = normalize_dari(str(r.body_norm or ""))[:1200]
        head_text = f"{title} {body}"

        # Match provinces mentioned in title or lead body
        matched_provs: List[str] = []
        for en, _fa, pat in _PROVINCE_PATTERNS:
            if pat.search(head_text):
                matched_provs.append(en)
        if not matched_provs:
            continue

        if aid in topic_map:
            t_key, t_lbl = topic_map[aid]
        else:
            t_key, t_lbl = _classify_fallback_topic(head_text)
        topic_labels[t_key] = t_lbl

        for prov in matched_provs:
            pair = (prov, t_key)
            pt_counts[pair] = pt_counts.get(pair, 0) + 1
            if era == "pre_2021":
                pt_pre[pair] = pt_pre.get(pair, 0) + 1
            else:
                pt_post[pair] = pt_post.get(pair, 0) + 1
            prov_totals[prov] = prov_totals.get(prov, 0) + 1
            topic_totals[t_key] = topic_totals.get(t_key, 0) + 1
            total_pt_edges += 1

    pt_rows: List[Dict[str, Any]] = []
    for (prov, t_key), w in pt_counts.items():
        p_prov = prov_totals[prov] / max(1, total_pt_edges)
        p_top = topic_totals[t_key] / max(1, total_pt_edges)
        p_joint = w / max(1, total_pt_edges)
        lift = p_joint / max(1e-12, p_prov * p_top)
        pmi = math.log2(max(1e-12, lift))
        pt_rows.append(
            {
                "province": prov,
                "province_fa": prov_fa_map.get(prov, prov),
                "topic_key": t_key,
                "topic_label": topic_labels.get(t_key, t_key),
                "weight": int(w),
                "pre_2021_weight": int(pt_pre.get((prov, t_key), 0)),
                "post_2021_weight": int(pt_post.get((prov, t_key), 0)),
                "province_share_pct": round((w / max(1, prov_totals[prov])) * 100.0, 2),
                "topic_share_pct": round((w / max(1, topic_totals[t_key])) * 100.0, 2),
                "lift": round(lift, 3),
                "pmi": round(pmi, 3),
            }
        )
    pt_df = pd.DataFrame(pt_rows)
    if not pt_df.empty:
        pt_df = pt_df.sort_values(["weight", "pmi"], ascending=[False, False]).reset_index(drop=True)

    pt_metrics = _compute_bipartite_metrics(pt_counts, prov_totals, topic_totals, total_pt_edges)

    # ---- 3. Outlet x Quoted-Source bipartite projection ----
    if quotes_df is None:
        qp = data_dir / "analysis" / "quotes" / "quotes.parquet"
        if qp.exists():
            quotes_df = pd.read_parquet(qp)

    if quotes_df is None:
        # Extract on-the-fly for synthetic/standalone test frames
        q_rows: List[Dict[str, Any]] = []
        for r in df.itertuples(index=False):
            qs = extract_quotes_from_article(str(r.title_norm or ""), str(r.body_norm or ""))
            for q in qs:
                q_rows.append(
                    {
                        "article_id": str(r.article_id),
                        "outlet": str(r.outlet),
                        "published_date_gregorian": str(r.published_date_gregorian or ""),
                        "era": str(r.era),
                        **q,
                    }
                )
        quotes_df = pd.DataFrame(q_rows)

    min_os_w = min_outlet_source_weight if min_outlet_source_weight is not None else (3 if len(df) >= 500 else 1)
    os_counts: Dict[Tuple[str, str], int] = {}
    os_pre: Dict[Tuple[str, str], int] = {}
    os_post: Dict[Tuple[str, str], int] = {}
    speaker_role_map: Dict[str, str] = {}
    outlet_totals: Dict[str, int] = {}
    source_totals: Dict[str, int] = {}
    total_os_edges = 0

    if quotes_df is not None and not quotes_df.empty:
        for r in quotes_df.itertuples(index=False):
            outlet = str(getattr(r, "outlet", ""))
            speaker = str(getattr(r, "speaker", "")).strip()
            if not outlet or not speaker:
                continue
            role = str(getattr(r, "speaker_role", "other_or_unspecified"))
            era = str(getattr(r, "era", "pre_2021"))
            pair = (outlet, speaker)
            os_counts[pair] = os_counts.get(pair, 0) + 1
            if era == "pre_2021":
                os_pre[pair] = os_pre.get(pair, 0) + 1
            else:
                os_post[pair] = os_post.get(pair, 0) + 1
            speaker_role_map[speaker] = role
            outlet_totals[outlet] = outlet_totals.get(outlet, 0) + 1
            source_totals[speaker] = source_totals.get(speaker, 0) + 1
            total_os_edges += 1

    os_rows: List[Dict[str, Any]] = []
    for (outlet, speaker), w in os_counts.items():
        if w < min_os_w:
            continue
        p_out = outlet_totals[outlet] / max(1, total_os_edges)
        p_src = source_totals[speaker] / max(1, total_os_edges)
        p_joint = w / max(1, total_os_edges)
        lift = p_joint / max(1e-12, p_out * p_src)
        pmi = math.log2(max(1e-12, lift))
        os_rows.append(
            {
                "outlet": outlet,
                "source_speaker": speaker,
                "speaker_role": speaker_role_map.get(speaker, "other_or_unspecified"),
                "weight": int(w),
                "pre_2021_weight": int(os_pre.get((outlet, speaker), 0)),
                "post_2021_weight": int(os_post.get((outlet, speaker), 0)),
                "outlet_share_pct": round((w / max(1, outlet_totals[outlet])) * 100.0, 3),
                "source_share_pct": round((w / max(1, source_totals[speaker])) * 100.0, 2),
                "lift": round(lift, 3),
                "pmi": round(pmi, 3),
            }
        )
    os_df = pd.DataFrame(os_rows)
    if not os_df.empty:
        os_df = os_df.sort_values(["weight", "pmi"], ascending=[False, False]).reset_index(drop=True)

    os_metrics = _compute_bipartite_metrics(os_counts, outlet_totals, source_totals, total_os_edges)

    # Distinctive province-topic associations (high PMI with meaningful volume)
    min_distinct_w = 20 if len(df) >= 500 else 1
    distinct_pt = (
        pt_df[pt_df["weight"] >= min_distinct_w]
        .sort_values(["pmi", "weight"], ascending=[False, False])
        .head(30)
        .to_dict(orient="records")
        if not pt_df.empty
        else []
    )
    distinct_os = (
        os_df[os_df["weight"] >= max(min_os_w, 5 if len(df) >= 500 else 1)]
        .sort_values(["pmi", "weight"], ascending=[False, False])
        .head(30)
        .to_dict(orient="records")
        if not os_df.empty
        else []
    )

    out_dir = analysis_dir("bipartite_networks", data_dir=data_dir)
    if not pt_df.empty:
        pq.write_table(pa.Table.from_pandas(pt_df, preserve_index=False), out_dir / "province_topic_edges.parquet", compression="zstd")
    else:
        pq.write_table(
            pa.Table.from_pylist([], schema=pa.schema([
                ("province", pa.string()), ("province_fa", pa.string()), ("topic_key", pa.string()),
                ("topic_label", pa.string()), ("weight", pa.int64()), ("pre_2021_weight", pa.int64()),
                ("post_2021_weight", pa.int64()), ("province_share_pct", pa.float64()),
                ("topic_share_pct", pa.float64()), ("lift", pa.float64()), ("pmi", pa.float64()),
            ])),
            out_dir / "province_topic_edges.parquet",
            compression="zstd",
        )

    if not os_df.empty:
        pq.write_table(pa.Table.from_pandas(os_df, preserve_index=False), out_dir / "outlet_source_edges.parquet", compression="zstd")
    else:
        pq.write_table(
            pa.Table.from_pylist([], schema=pa.schema([
                ("outlet", pa.string()), ("source_speaker", pa.string()), ("speaker_role", pa.string()),
                ("weight", pa.int64()), ("pre_2021_weight", pa.int64()), ("post_2021_weight", pa.int64()),
                ("outlet_share_pct", pa.float64()), ("source_share_pct", pa.float64()),
                ("lift", pa.float64()), ("pmi", pa.float64()),
            ])),
            out_dir / "outlet_source_edges.parquet",
            compression="zstd",
        )

    summary = {
        "topic_source": topic_source,
        "province_topic_network": pt_metrics,
        "outlet_source_network": os_metrics,
        "top_province_topic_edges": pt_df.head(30).to_dict(orient="records") if not pt_df.empty else [],
        "most_distinctive_province_topics": distinct_pt,
        "top_outlet_source_edges": os_df.head(30).to_dict(orient="records") if not os_df.empty else [],
        "most_distinctive_outlet_sources": distinct_os,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    cov = build_df_coverage_stats(df)
    meta = write_analysis_meta(
        name="bipartite_networks",
        method="Two-mode bipartite projections (Province x Topic and Outlet x Quoted Source) with PMI, lift, Herfindahl-Hirschman specialization, and Shannon diversity",
        parameters={"topic_source": topic_source, "min_outlet_source_weight": min_os_w},
        n_articles=cov["n_articles"],
        date_range=cov["date_range"],
        outlets_covered=cov["outlets_covered"],
        sampling_caveat="Edge weights reflect archived article volume per outlet; always interpret PMI/lift and within-outlet shares rather than raw counts when comparing outlets.",
        validation_status="none",
        limits_note="Province matching counts all provinces mentioned in the headline and lead paragraph; outlet-source links depend on A3 explicit quotation extraction and exclude unattributed pronoun speech.",
        artifacts=["province_topic_edges.parquet", "outlet_source_edges.parquet", "summary.json", "meta.json"],
        extra={
            "province_topic_edges": int(len(pt_df)),
            "outlet_source_edges": int(len(os_df)),
            "province_topic_density": pt_metrics["bipartite_density"],
            "outlet_source_density": os_metrics["bipartite_density"],
        },
        data_dir=data_dir,
    )
    logger.info(
        "A4 complete: %d province-topic edges (density=%.3f), %d outlet-source edges (density=%.3f)",
        len(pt_df),
        pt_metrics["bipartite_density"],
        len(os_df),
        os_metrics["bipartite_density"],
    )
    return {"summary": summary, "meta": meta}
