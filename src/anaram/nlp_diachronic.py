from __future__ import annotations

from collections import Counter
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import linalg as sp_linalg
from scipy import sparse
from scipy.sparse.linalg import svds

from anaram.config import DEFAULT_DATA_DIR
from anaram.nlp_common import (
    analysis_dir,
    build_df_coverage_stats,
    load_dedup_articles_df,
    tokenize_persian_clean,
    write_analysis_meta,
)

logger = logging.getLogger(__name__)

# Chronological slices capturing key institutional periods in Afghanistan (2014-2026)
DIACHRONIC_SLICES: List[Tuple[str, str, str]] = [
    ("2014_2017", "2014-01-01", "2017-12-31"),
    ("2018_2021", "2018-01-01", "2021-08-14"),
    ("2021_2026", "2021-08-15", "2026-12-31"),
]

# Spotlight Afghan political, social, civic & economic vocabulary tracked across eras
SPOTLIGHT_TERMS: List[str] = [
    "طالبان", "صلح", "زنان", "دختران", "مکتب", "پوهنتون", "اقتصاد", "مهاجرین",
    "حکومت", "امنیت", "کابل", "پاکستان", "ایران", "انتخابات", "داعش", "خبرنگاران",
    "معارف", "آزادی", "بانک", "مقاومت", "حقوق", "فقر", "تجارت", "امریکا",
    "پناهجویان", "ولسوالی", "اردو", "پولیس", "رسانه‌ها", "عدالت",
]


def _build_sppmi_svd_embeddings(
    token_docs: List[List[str]],
    vocab: List[str],
    window: int = 5,
    dim: int = 96,
    shift_k: float = 1.0,
) -> np.ndarray:
    """Build L2-normalized Shifted-PPMI + Truncated SVD word vectors for a single time slice."""
    v = len(vocab)
    if v < 3:
        return np.zeros((v, max(1, min(dim, v))), dtype=np.float32)

    w2i = {w: i for i, w in enumerate(vocab)}
    pair_counts: Counter[Tuple[int, int]] = Counter()
    word_counts = np.zeros(v, dtype=np.float64)

    for toks in token_docs:
        ids = [w2i[t] for t in toks if t in w2i]
        n = len(ids)
        for i, wi in enumerate(ids):
            word_counts[wi] += 1.0
            end = min(n, i + window + 1)
            for j in range(i + 1, end):
                wj = ids[j]
                if wi == wj:
                    continue
                pair_counts[(wi, wj)] += 1
                pair_counts[(wj, wi)] += 1

    if not pair_counts:
        return np.zeros((v, max(2, min(dim, v - 1))), dtype=np.float32)

    rows = np.fromiter((k[0] for k in pair_counts.keys()), dtype=np.int32, count=len(pair_counts))
    cols = np.fromiter((k[1] for k in pair_counts.keys()), dtype=np.int32, count=len(pair_counts))
    vals = np.fromiter(pair_counts.values(), dtype=np.float64, count=len(pair_counts))

    total_pairs = float(vals.sum())
    # Row marginal counts in the co-occurrence matrix
    row_sums = np.bincount(rows, weights=vals, minlength=v).astype(np.float64)
    row_sums = np.where(row_sums > 0, row_sums, 1.0)

    # Shifted Positive PMI: max(0, log(count * D / (sum_i * sum_j)) - log(k))
    pmi = np.log((vals * total_pairs) / (row_sums[rows] * row_sums[cols]) + 1e-12) - np.log(max(1.0, shift_k))
    pos_mask = pmi > 0
    if not np.any(pos_mask):
        pmi_pos = vals
        r_pos, c_pos = rows, cols
    else:
        pmi_pos = pmi[pos_mask]
        r_pos, c_pos = rows[pos_mask], cols[pos_mask]

    mat = sparse.csr_matrix((pmi_pos, (r_pos, c_pos)), shape=(v, v), dtype=np.float64)
    k = max(2, min(dim, v - 2))
    # Deterministic SVD (fixed starting vector v0)
    rng = np.random.default_rng(42)
    v0 = rng.standard_normal(v)
    u, s, _vt = svds(mat, k=k, v0=v0)
    # Sort descending by singular value
    order = np.argsort(s)[::-1]
    u = u[:, order]
    s = np.maximum(s[order], 0.0)
    # Standard Levy & Goldberg (2014) symmetric weighting: U * sqrt(S)
    vecs = (u * np.sqrt(s)[None, :]).astype(np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (vecs / norms).astype(np.float32)


def _align_procrustes(target_vecs: np.ndarray, source_vecs: np.ndarray) -> np.ndarray:
    """Align source_vecs into target_vecs space via exact Orthogonal Procrustes (Hamilton et al. 2016)."""
    r_mat, _scale = sp_linalg.orthogonal_procrustes(source_vecs, target_vecs)
    aligned = (source_vecs @ r_mat).astype(np.float32)
    norms = np.linalg.norm(aligned, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (aligned / norms).astype(np.float32)


def _top_neighbors(vecs: np.ndarray, vocab: List[str], word_idx: int, top_k: int = 8) -> List[Dict[str, Any]]:
    sims = vecs @ vecs[word_idx]
    sims[word_idx] = -2.0
    top_ids = np.argsort(sims)[::-1][:top_k]
    return [{"word": vocab[int(idx)], "cosine": round(float(sims[int(idx)]), 4)} for idx in top_ids]


def build_diachronic_embeddings(
    data_dir: Path = DEFAULT_DATA_DIR,
    df: Optional[pd.DataFrame] = None,
    vocab_size: int = 3500,
    min_count_per_slice: Optional[int] = None,
    window: int = 5,
    dim: int = 96,
    max_tokens_per_doc: int = 160,
) -> Dict[str, Any]:
    """A9: Diachronic SPPMI-SVD word embeddings aligned with Orthogonal Procrustes (2014-2026)."""
    if df is None:
        df = load_dedup_articles_df(data_dir=data_dir)
    if df.empty:
        raise ValueError("No articles available for A9 diachronic embeddings.")

    df = df.reset_index(drop=True).copy()
    dates = df["published_date_gregorian"].fillna("").astype(str)

    # Partition into chronological slices
    slice_docs: Dict[str, List[List[str]]] = {}
    slice_word_counts: Dict[str, Counter[str]] = {}
    slice_article_counts: Dict[str, int] = {}

    for s_name, d_start, d_end in DIACHRONIC_SLICES:
        sub = df[(dates >= d_start) & (dates <= d_end)]
        if sub.empty:
            continue
        docs_toks: List[List[str]] = []
        wc: Counter[str] = Counter()
        for r in sub.itertuples(index=False):
            text = f"{r.title_norm or ''} {str(r.body_norm or '')[:1200]}"
            toks = tokenize_persian_clean(text, min_len=2)[:max_tokens_per_doc]
            if len(toks) >= 2:
                docs_toks.append(toks)
                wc.update(toks)
        if docs_toks:
            slice_docs[s_name] = docs_toks
            slice_word_counts[s_name] = wc
            slice_article_counts[s_name] = len(sub)

    active_slices = list(slice_docs.keys())
    if len(active_slices) < 2:
        raise ValueError(f"Need at least 2 populated chronological slices for A9 diachronic drift; found {active_slices}.")

    # Shared vocabulary present in ALL active slices above threshold
    min_c = min_count_per_slice if min_count_per_slice is not None else (25 if len(df) >= 2000 else 2)
    shared_candidates = set.intersection(*[
        {w for w, c in wc.items() if c >= min_c}
        for wc in slice_word_counts.values()
    ])
    # Rank by total frequency across slices, keep top vocab_size
    total_wc = Counter()
    for wc in slice_word_counts.values():
        total_wc.update(wc)
    vocab = sorted(shared_candidates, key=lambda w: total_wc[w], reverse=True)[:vocab_size]
    if len(vocab) < 4:
        raise ValueError(f"Insufficient shared vocabulary ({len(vocab)} words) across slices {active_slices}.")

    eff_dim = max(2, min(dim, len(vocab) - 2))
    raw_vecs: Dict[str, np.ndarray] = {}
    for s_name in active_slices:
        raw_vecs[s_name] = _build_sppmi_svd_embeddings(
            slice_docs[s_name], vocab=vocab, window=window, dim=eff_dim, shift_k=1.0
        )

    # Align every slice to the earliest slice via Orthogonal Procrustes
    ref_slice = active_slices[0]
    aligned_vecs: Dict[str, np.ndarray] = {ref_slice: raw_vecs[ref_slice]}
    for s_name in active_slices[1:]:
        aligned_vecs[s_name] = _align_procrustes(aligned_vecs[ref_slice], raw_vecs[s_name])

    # Compute exact cosine semantic drift (1 - cosine_similarity) between consecutive & first-to-last slices
    first_s = active_slices[0]
    last_s = active_slices[-1]
    drift_rows: List[Dict[str, Any]] = []
    v_first = aligned_vecs[first_s]
    v_last = aligned_vecs[last_s]
    mid_s = active_slices[1] if len(active_slices) >= 3 else None

    for idx, w in enumerate(vocab):
        cos_fl = float(np.clip(np.dot(v_first[idx], v_last[idx]), -1.0, 1.0))
        drift_fl = 1.0 - cos_fl
        row: Dict[str, Any] = {
            "word": w,
            "is_spotlight": w in SPOTLIGHT_TERMS,
            "total_count": int(total_wc[w]),
            f"count_{first_s}": int(slice_word_counts[first_s][w]),
            f"count_{last_s}": int(slice_word_counts[last_s][w]),
            "cosine_first_to_last": round(cos_fl, 4),
            "semantic_drift_first_to_last": round(drift_fl, 4),
        }
        if mid_s is not None:
            v_mid = aligned_vecs[mid_s]
            cos_12 = float(np.clip(np.dot(v_first[idx], v_mid[idx]), -1.0, 1.0))
            cos_23 = float(np.clip(np.dot(v_mid[idx], v_last[idx]), -1.0, 1.0))
            row[f"count_{mid_s}"] = int(slice_word_counts[mid_s][w])
            row["drift_slice1_to_slice2"] = round(1.0 - cos_12, 4)
            row["drift_slice2_to_slice3"] = round(1.0 - cos_23, 4)
        drift_rows.append(row)

    drift_df = pd.DataFrame(drift_rows).sort_values("semantic_drift_first_to_last", ascending=False).reset_index(drop=True)

    # Nearest semantic neighbors per slice for spotlight words + top-30 drifters
    w2i = {w: i for i, w in enumerate(vocab)}
    inspect_words = list(dict.fromkeys(
        [w for w in SPOTLIGHT_TERMS if w in w2i] + drift_df["word"].head(30).tolist()
    ))
    era_neighbors: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for w in inspect_words:
        wi = w2i[w]
        era_neighbors[w] = {
            s_name: _top_neighbors(aligned_vecs[s_name], vocab, wi, top_k=min(8, len(vocab) - 1))
            for s_name in active_slices
        }

    out_dir = analysis_dir("diachronic_embeddings", data_dir=data_dir)
    pq.write_table(pa.Table.from_pandas(drift_df, preserve_index=False), out_dir / "word_drift.parquet", compression="zstd")
    (out_dir / "era_neighbors.json").write_text(json.dumps(era_neighbors, indent=2, ensure_ascii=False), encoding="utf-8")

    # Summary payload
    spotlight_rows = drift_df[drift_df["is_spotlight"]].sort_values("semantic_drift_first_to_last", ascending=False)
    high_freq_cut = max(min_c * 3, 150 if len(df) >= 2000 else min_c)
    top_stable = drift_df[drift_df["total_count"] >= high_freq_cut].tail(20).to_dict(orient="records")
    top_drifted = drift_df[drift_df["total_count"] >= high_freq_cut].head(30).to_dict(orient="records")

    summary = {
        "slices": active_slices,
        "slice_article_counts": slice_article_counts,
        "shared_vocab_size": len(vocab),
        "embedding_dim": eff_dim,
        "mean_semantic_drift": round(float(drift_df["semantic_drift_first_to_last"].mean()), 4),
        "spotlight_terms_drift": spotlight_rows.to_dict(orient="records"),
        "top_drifted_words": top_drifted,
        "most_stable_words": top_stable,
        "spotlight_neighbors_sample": {w: era_neighbors[w] for w in inspect_words[:20]},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    cov = build_df_coverage_stats(df)
    meta = write_analysis_meta(
        name="diachronic_embeddings",
        method="Chronological Shifted-PPMI Truncated-SVD word embeddings aligned across 3 eras (2014-2017, 2018-2021, 2021-2026) via exact Orthogonal Procrustes rotation (Hamilton et al., 2016)",
        parameters={
            "slices": active_slices,
            "vocab_size": len(vocab),
            "min_count_per_slice": min_c,
            "window": window,
            "dim": eff_dim,
        },
        n_articles=cov["n_articles"],
        date_range=cov["date_range"],
        outlets_covered=cov["outlets_covered"],
        sampling_caveat="Semantic drift measures shifts in co-occurrence neighborhoods within the archived Persian-language news corpus from Afghanistan; frequency changes across eras can inflate drift for rarer terms.",
        validation_status="none",
        limits_note="Uses type-level SPPMI-SVD embeddings (not contextual token embeddings), so polysemous words reflect their dominant journalistic sense per era; inspect nearest neighbors alongside cosine drift before claiming meaning change.",
        artifacts=["word_drift.parquet", "era_neighbors.json", "summary.json", "meta.json"],
        extra={
            "shared_vocab_size": len(vocab),
            "slices": active_slices,
            "mean_drift": summary["mean_semantic_drift"],
        },
        data_dir=data_dir,
    )
    logger.info("A9 complete: %d shared words aligned across %s (mean drift=%.4f)", len(vocab), active_slices, summary["mean_semantic_drift"])
    return {"summary": summary, "meta": meta}
