from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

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

_MERSENNE_PRIME = (1 << 61) - 1
_MAX_HASH = (1 << 32) - 1


def _shingle_hashes(text: str, k: int = 4, max_words: int = 160) -> np.ndarray:
    """Hash overlapping k-word Afghan Persian shingles into uint64 values."""
    words = normalize_dari(text or "").split()[:max_words]
    if len(words) < k:
        if not words:
            return np.empty(0, dtype=np.uint64)
        shingles = [" ".join(words)]
    else:
        shingles = [" ".join(words[i : i + k]) for i in range(len(words) - k + 1)]
    out = np.empty(len(shingles), dtype=np.uint64)
    for i, s in enumerate(shingles):
        # Fast deterministic 64-bit blake2b digest
        out[i] = int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little") & 0xFFFFFFFF
    return np.unique(out)


def _compute_minhash_signatures(
    shingle_sets: List[np.ndarray],
    num_perm: int = 64,
    seed: int = 42,
) -> np.ndarray:
    """Vectorized universal-hashing MinHash signatures (N x num_perm uint32)."""
    rng = np.random.default_rng(seed)
    a = rng.integers(1, _MAX_HASH, size=(1, num_perm), dtype=np.uint64)
    b = rng.integers(0, _MAX_HASH, size=(1, num_perm), dtype=np.uint64)
    n = len(shingle_sets)
    sigs = np.full((n, num_perm), _MAX_HASH, dtype=np.uint32)
    for i, sh in enumerate(shingle_sets):
        if len(sh) == 0:
            continue
        # (M, 1) * (1, P) + (1, P) -> min over M
        h = ((sh[:, None] * a + b) % _MERSENNE_PRIME) & _MAX_HASH
        sigs[i] = h.min(axis=0).astype(np.uint32)
    return sigs


def _exact_jaccard(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) == 0 or len(b) == 0:
        return 0.0
    inter = len(np.intersect1d(a, b, assume_unique=True))
    union = len(a) + len(b) - inter
    return float(inter) / float(max(1, union))


def build_syndication_clusters(
    data_dir: Path = DEFAULT_DATA_DIR,
    df: Optional[pd.DataFrame] = None,
    num_perm: int = 64,
    bands: int = 16,
    jaccard_threshold: float = 0.45,
    max_lag_days: int = 14,
) -> Dict[str, Any]:
    """A8: MinHash LSH syndication & near-duplicate copy detection + first-mover leaderboard."""
    if df is None:
        df = load_dedup_articles_df(data_dir=data_dir)
    if df.empty:
        raise ValueError("No articles available for A8 Syndication / MinHash clusters.")

    df = df.reset_index(drop=True).copy()
    n = len(df)
    rows_per_band = num_perm // bands
    assert num_perm % bands == 0, "num_perm must be divisible by bands"

    # Build 4-word shingle hash sets
    shingle_sets = [
        _shingle_hashes(f"{t or ''} {b or ''}", k=4, max_words=150)
        for t, b in zip(df["title_norm"].tolist(), df["body_norm"].tolist())
    ]
    sigs = _compute_minhash_signatures(shingle_sets, num_perm=num_perm, seed=42)

    dates = pd.to_datetime(df["published_date_gregorian"], errors="coerce")
    ordinals = dates.map(lambda d: d.toordinal() if pd.notna(d) else -1).to_numpy(dtype=np.int64)
    outlets = df["outlet"].astype(str).tolist()
    aids = df["article_id"].astype(str).tolist()
    titles = df["title_norm"].astype(str).tolist()
    date_strs = df["published_date_gregorian"].fillna("").astype(str).tolist()

    # LSH banding to generate candidate pairs
    candidate_pairs: Set[Tuple[int, int]] = set()
    for band_idx in range(bands):
        c0 = band_idx * rows_per_band
        c1 = c0 + rows_per_band
        buckets: Dict[bytes, List[int]] = defaultdict(list)
        band_mat = np.ascontiguousarray(sigs[:, c0:c1])
        for i in range(n):
            if len(shingle_sets[i]) < 6:
                continue
            key = band_mat[i].tobytes()
            buckets[key].append(i)
        for idxs in buckets.values():
            if len(idxs) < 2 or len(idxs) > 80:
                continue
            for p_i in range(len(idxs)):
                u = idxs[p_i]
                for p_j in range(p_i + 1, len(idxs)):
                    v = idxs[p_j]
                    if ordinals[u] > 0 and ordinals[v] > 0 and abs(int(ordinals[u]) - int(ordinals[v])) > max_lag_days:
                        continue
                    candidate_pairs.add((u, v) if u < v else (v, u))

    # Exact Jaccard verification + union-find clustering
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    copy_pairs: List[Dict[str, Any]] = []
    copy_matrix: Counter = Counter()
    pair_sims: Dict[int, List[float]] = defaultdict(list)

    for u, v in sorted(candidate_pairs):
        sim = _exact_jaccard(shingle_sets[u], shingle_sets[v])
        if sim < jaccard_threshold:
            continue
        ru, rv = _find(u), _find(v)
        if ru != rv:
            if ru < rv:
                parent[rv] = ru
            else:
                parent[ru] = rv

        # Order chronologically (first_mover -> later_copy)
        first, second = (u, v) if (ordinals[u] <= ordinals[v]) else (v, u)
        lag = int(ordinals[second] - ordinals[first]) if (ordinals[first] > 0 and ordinals[second] > 0) else 0
        same_o = outlets[first] == outlets[second]
        copy_pairs.append(
            {
                "first_article_id": aids[first],
                "first_outlet": outlets[first],
                "first_date": date_strs[first],
                "copy_article_id": aids[second],
                "copy_outlet": outlets[second],
                "copy_date": date_strs[second],
                "lag_days": lag,
                "jaccard_sim": round(sim, 4),
                "same_outlet": same_o,
                "title": titles[first][:140],
            }
        )
        if not same_o:
            copy_matrix[(outlets[first], outlets[second])] += 1

    # Assemble multi-article clusters
    groups: Dict[int, List[int]] = defaultdict(list)
    for i in range(n):
        groups[_find(i)].append(i)

    # Index pair similarities by cluster root
    for p in copy_pairs:
        pass
    # Map article_id -> index
    aid_to_idx = {a: i for i, a in enumerate(aids)}
    for cp in copy_pairs:
        root = _find(aid_to_idx[cp["first_article_id"]])
        pair_sims[root].append(float(cp["jaccard_sim"]))

    cluster_rows: List[Dict[str, Any]] = []
    first_mover_counts: Counter = Counter()
    c_num = 0
    for root, members in groups.items():
        if len(members) < 2:
            continue
        members_sorted = sorted(members, key=lambda idx: (ordinals[idx] if ordinals[idx] > 0 else 99999999, idx))
        m_outlets = sorted({outlets[m] for m in members_sorted})
        first_m = members_sorted[0]
        last_m = members_sorted[-1]
        lag_max = int(ordinals[last_m] - ordinals[first_m]) if (ordinals[first_m] > 0 and ordinals[last_m] > 0) else 0
        mean_j = round(float(np.mean(pair_sims.get(root, [jaccard_threshold]))), 4)
        if len(m_outlets) >= 2:
            first_mover_counts[outlets[first_m]] += 1
        cluster_rows.append(
            {
                "cluster_id": f"syn_{c_num:05d}",
                "n_articles": int(len(members_sorted)),
                "n_outlets": int(len(m_outlets)),
                "outlets_json": json.dumps(m_outlets, ensure_ascii=False),
                "first_outlet": outlets[first_m],
                "first_date": date_strs[first_m],
                "last_date": date_strs[last_m],
                "max_lag_days": lag_max,
                "mean_jaccard": mean_j,
                "headline": titles[first_m][:160],
                "article_ids_json": json.dumps([aids[m] for m in members_sorted]),
            }
        )
        c_num += 1

    out_dir = analysis_dir("syndication", data_dir=data_dir)
    clusters_df = pd.DataFrame(cluster_rows).sort_values(["n_outlets", "n_articles"], ascending=[False, False]) if cluster_rows else pd.DataFrame()
    pairs_df = pd.DataFrame(copy_pairs).sort_values("jaccard_sim", ascending=False) if copy_pairs else pd.DataFrame()

    if not clusters_df.empty:
        pq.write_table(pa.Table.from_pandas(clusters_df, preserve_index=False), out_dir / "syndication_clusters.parquet", compression="zstd")
    else:
        empty_c = pa.schema([
            ("cluster_id", pa.string()), ("n_articles", pa.int64()), ("n_outlets", pa.int64()),
            ("outlets_json", pa.string()), ("first_outlet", pa.string()), ("first_date", pa.string()),
            ("last_date", pa.string()), ("max_lag_days", pa.int64()), ("mean_jaccard", pa.float64()),
            ("headline", pa.string()), ("article_ids_json", pa.string()),
        ])
        pq.write_table(pa.Table.from_pylist([], schema=empty_c), out_dir / "syndication_clusters.parquet", compression="zstd")

    if not pairs_df.empty:
        pq.write_table(pa.Table.from_pandas(pairs_df, preserve_index=False), out_dir / "copy_pairs.parquet", compression="zstd")
    else:
        empty_p = pa.schema([
            ("first_article_id", pa.string()), ("first_outlet", pa.string()), ("first_date", pa.string()),
            ("copy_article_id", pa.string()), ("copy_outlet", pa.string()), ("copy_date", pa.string()),
            ("lag_days", pa.int64()), ("jaccard_sim", pa.float64()), ("same_outlet", pa.bool_()), ("title", pa.string()),
        ])
        pq.write_table(pa.Table.from_pylist([], schema=empty_p), out_dir / "copy_pairs.parquet", compression="zstd")

    cross_outlet_clusters = int((clusters_df["n_outlets"] >= 2).sum()) if not clusters_df.empty else 0
    same_outlet_dups = int((clusters_df["n_outlets"] == 1).sum()) if not clusters_df.empty else 0

    summary = {
        "total_clusters": int(len(clusters_df)),
        "cross_outlet_syndication_clusters": cross_outlet_clusters,
        "same_outlet_near_duplicate_clusters": same_outlet_dups,
        "verified_copy_pairs": int(len(pairs_df)),
        "first_mover_leaderboard": dict(first_mover_counts.most_common()),
        "outlet_copy_matrix": [
            {"first_outlet": a, "later_outlet": b, "pair_count": int(c)}
            for (a, b), c in copy_matrix.most_common(30)
        ],
        "top_cross_outlet_clusters": (
            clusters_df[clusters_df["n_outlets"] >= 2].head(25).to_dict(orient="records")
            if not clusters_df.empty
            else []
        ),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    cov = build_df_coverage_stats(df)
    meta = write_analysis_meta(
        name="syndication",
        method="64-permutation MinHash LSH (16 bands x 4 rows) over 4-word Persian (Afghanistan) shingles with exact Jaccard verification (>=0.45) and 14-day lag window",
        parameters={"num_perm": num_perm, "bands": bands, "jaccard_threshold": jaccard_threshold, "max_lag_days": max_lag_days},
        n_articles=cov["n_articles"],
        date_range=cov["date_range"],
        outlets_covered=cov["outlets_covered"],
        sampling_caveat="Date-level timestamps only (day resolution) mean same-day cross-outlet copies have lag_days=0; first-mover attribution on same-day ties depends on archive ingestion order.",
        validation_status="none",
        limits_note="Shared official press releases (e.g. ministry statements) published verbatim by two outlets are detected as near-duplicates just like syndication/copying; human review separates wire syndication from official communiques.",
        artifacts=["syndication_clusters.parquet", "copy_pairs.parquet", "summary.json", "meta.json"],
        extra={
            "total_clusters": int(len(clusters_df)),
            "cross_outlet_clusters": cross_outlet_clusters,
            "verified_pairs": int(len(pairs_df)),
        },
        data_dir=data_dir,
    )
    logger.info("A8 complete: %d clusters (%d cross-outlet, %d verified pairs)", len(clusters_df), cross_outlet_clusters, len(pairs_df))
    return {"summary": summary, "meta": meta}
