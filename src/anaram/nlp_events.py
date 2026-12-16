from __future__ import annotations

from collections import Counter, defaultdict
import datetime as dt
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import faiss
import numpy as np
import pyarrow.parquet as pq

from anaram.analytics import OUTLET_LABELS
from anaram.config import DEFAULT_DATA_DIR
from anaram.nlp_common import (
    compute_article_embeddings,
    load_dedup_articles_df,
    nlp_dir,
    tokenize_persian_clean,
)
from anaram.nlp_framing import FRAMING_META, TONE_META
from anaram.normalize import parse_iso_date

logger = logging.getLogger(__name__)


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def build_event_clusters(
    data_dir: Path = DEFAULT_DATA_DIR,
    window_days: int = 5,
    sim_threshold: float = 0.78,
    min_shared_tokens: int = 2,
    max_events_saved: int = 120,
) -> Dict[str, Any]:
    """Cluster articles covering the same news event across outlets within a tight temporal window.

    Uses FAISS exact cosine similarity + date-window gating + lexical token overlap so only
    genuinely co-occurring cross-outlet stories are merged into an event timeline.
    """
    df = load_dedup_articles_df(data_dir=data_dir)
    if df.empty:
        raise ValueError("No articles found for event clustering.")

    article_ids = df["article_id"].tolist()
    _, X = compute_article_embeddings(data_dir=data_dir, article_ids=article_ids)
    X = np.ascontiguousarray(X, dtype=np.float32)
    n_docs, dim = X.shape

    # Load framing & tone labels if already built
    framing_lookup: Dict[str, Dict[str, str]] = {}
    framing_path = nlp_dir(data_dir) / "article_framing.parquet"
    if framing_path.exists():
        ft = pq.read_table(framing_path, columns=["article_id", "framing", "tone"])
        for aid, fr, tn in zip(
            ft["article_id"].to_pylist(), ft["framing"].to_pylist(), ft["tone"].to_pylist()
        ):
            framing_lookup[str(aid)] = {"framing": str(fr), "tone": str(tn)}

    # Parse dates as ordinal ints for fast delta checks
    ordinals: List[Optional[int]] = []
    date_strs: List[str] = []
    for raw_d, y in zip(df["published_date_gregorian"].fillna("").tolist(), df["year"].tolist()):
        parsed = parse_iso_date(str(raw_d))
        if parsed:
            ordinals.append(parsed.toordinal())
            date_strs.append(parsed.isoformat())
        else:
            ordinals.append(None)
            date_strs.append(f"{int(y)}-01-01")

    # Pre-tokenize title + lead 280 chars for lexical verification
    lead_tokens: List[Set[str]] = [
        set(tokenize_persian_clean(f"{t} {str(b)[:280]}"))
        for t, b in zip(df["title_norm"].fillna("").tolist(), df["body_norm"].fillna("").tolist())
    ]

    # Fast FAISS nearest-neighbor search (k=25)
    k = min(25, n_docs)
    index = faiss.IndexFlatIP(dim)
    index.add(X)
    sims, nbrs = index.search(X, k)

    uf = _UnionFind(n_docs)
    for i in range(n_docs):
        ord_i = ordinals[i]
        if ord_i is None:
            continue
        tok_i = lead_tokens[i]
        if not tok_i:
            continue
        for pos in range(1, k):
            j = int(nbrs[i, pos])
            if j < 0 or j <= i:
                continue
            sim_ij = float(sims[i, pos])
            if sim_ij < sim_threshold:
                break
            ord_j = ordinals[j]
            if ord_j is None or abs(ord_i - ord_j) > window_days:
                continue
            if len(tok_i & lead_tokens[j]) < min_shared_tokens:
                continue
            uf.union(i, j)

    # Group clusters
    clusters: Dict[int, List[int]] = defaultdict(list)
    for i in range(n_docs):
        clusters[uf.find(i)].append(i)

    # Keep cross-outlet events (unique_outlets >= 2) and sort by outlet diversity * size
    events: List[Dict[str, Any]] = []
    first_mover_counts: Counter = Counter()

    for root, idxs in clusters.items():
        if len(idxs) < 2:
            continue
        outlets_in_cluster = {str(df.iat[i, 1]) for i in idxs}
        if len(outlets_in_cluster) < 2:
            continue
        # Cap runaway mega-clusters (>25 articles usually means recurring boilerplate)
        if len(idxs) > 25:
            continue

        # Sort chronologically
        idxs_sorted = sorted(idxs, key=lambda idx: (ordinals[idx] or 0, str(df.iat[idx, 0])))
        start_ord = ordinals[idxs_sorted[0]] or 0
        end_ord = ordinals[idxs_sorted[-1]] or start_ord
        span_days = max(0, end_ord - start_ord)
        if span_days > 18:
            continue

        first_idx = idxs_sorted[0]
        first_outlet = str(df.iat[first_idx, 1])
        first_mover_counts[first_outlet] += 1

        # Build timeline & outlet framing comparison
        timeline_items = []
        framing_counts: Counter = Counter()
        tone_counts: Counter = Counter()
        per_outlet_first: Dict[str, Dict[str, Any]] = {}

        for idx in idxs_sorted:
            aid = str(df.iat[idx, 0])
            o_key = str(df.iat[idx, 1])
            d_str = date_strs[idx]
            title = str(df.iat[idx, 5])
            body = str(df.iat[idx, 6])
            wayback = str(df.iat[idx, 8] or "")
            fr_info = framing_lookup.get(aid, {"framing": "diplomacy_governance", "tone": "neutral_wire"})
            fr_key = fr_info["framing"]
            tn_key = fr_info["tone"]
            framing_counts[fr_key] += 1
            tone_counts[tn_key] += 1

            excerpt = body[:260].strip() + ("…" if len(body) > 260 else "")
            item = {
                "article_id": aid,
                "outlet": o_key,
                "outlet_en": OUTLET_LABELS.get(o_key, (o_key, o_key))[0],
                "outlet_fa": OUTLET_LABELS.get(o_key, (o_key, o_key))[1],
                "date": d_str,
                "day_offset": (ordinals[idx] or start_ord) - start_ord,
                "title": title,
                "excerpt": excerpt,
                "wayback_url": wayback,
                "framing": fr_key,
                "framing_fa": FRAMING_META.get(fr_key, {}).get("fa", fr_key),
                "tone": tn_key,
                "tone_fa": TONE_META.get(tn_key, {}).get("fa", tn_key),
            }
            timeline_items.append(item)
            if o_key not in per_outlet_first:
                per_outlet_first[o_key] = item

        # Compute representative keywords from event titles
        kw_counter: Counter = Counter()
        for it in timeline_items:
            kw_counter.update(tokenize_persian_clean(it["title"]))
        top_kws = [w for w, _ in kw_counter.most_common(6)]

        # Check whether outlets differed in framing/tone (great journalistic signal!)
        distinct_framings = len(framing_counts)
        distinct_tones = len(tone_counts)
        era = "post_2021" if date_strs[first_idx] >= "2021-08-15" else "pre_2021"

        events.append(
            {
                "event_id": f"evt_{date_strs[first_idx].replace('-', '')}_{root}",
                "headline": timeline_items[0]["title"],
                "start_date": date_strs[first_idx],
                "end_date": date_strs[idxs_sorted[-1]],
                "year": int(df.iat[first_idx, 2]),
                "era": era,
                "span_days": span_days,
                "article_count": len(timeline_items),
                "outlet_count": len(outlets_in_cluster),
                "first_outlet": first_outlet,
                "first_outlet_en": OUTLET_LABELS.get(first_outlet, (first_outlet, first_outlet))[0],
                "first_outlet_fa": OUTLET_LABELS.get(first_outlet, (first_outlet, first_outlet))[1],
                "keywords": top_kws,
                "framing_divergence": distinct_framings > 1 or distinct_tones > 1,
                "dominant_framing": framing_counts.most_common(1)[0][0] if framing_counts else "diplomacy_governance",
                "dominant_tone": tone_counts.most_common(1)[0][0] if tone_counts else "neutral_wire",
                "outlet_comparison": list(per_outlet_first.values()),
                "timeline": timeline_items,
            }
        )

    # Rank events by outlet coverage breadth first, then article count, then recency
    events.sort(key=lambda e: (e["outlet_count"], e["article_count"], e["start_date"]), reverse=True)
    saved_events = events[:max_events_saved]

    leaderboard = [
        {
            "outlet": o,
            "label_en": OUTLET_LABELS.get(o, (o, o))[0],
            "label_fa": OUTLET_LABELS.get(o, (o, o))[1],
            "first_to_report_count": int(c),
            "share_pct": round(100.0 * int(c) / max(1, len(events)), 1),
        }
        for o, c in first_mover_counts.most_common()
    ]

    summary = {
        "total_articles_scanned": n_docs,
        "total_cross_outlet_events": len(events),
        "saved_events_count": len(saved_events),
        "window_days": window_days,
        "sim_threshold": sim_threshold,
        "first_mover_leaderboard": leaderboard,
        "events": saved_events,
    }
    out_dir = nlp_dir(data_dir)
    (out_dir / "events_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Event clustering complete: %d cross-outlet events discovered.", len(events))
    return summary


def load_events_summary(data_dir: Path = DEFAULT_DATA_DIR) -> Optional[Dict[str, Any]]:
    path = nlp_dir(data_dir) / "events_summary.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
