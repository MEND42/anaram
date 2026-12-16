from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from anaram.config import DEFAULT_DATA_DIR
from anaram.nlp_common import (
    analysis_dir,
    build_df_coverage_stats,
    load_dedup_articles_df,
    nlp_dir,
    tokenize_persian_clean,
    write_analysis_meta,
)

logger = logging.getLogger(__name__)


def build_dynamic_topics(
    data_dir: Path = DEFAULT_DATA_DIR,
    df: Optional[pd.DataFrame] = None,
    article_topics_df: Optional[pd.DataFrame] = None,
    n_macro_themes: int = 6,
) -> Dict[str, Any]:
    """A6: Dynamic topics — monthly/yearly evolution, outlet & era covariate regression, and 2-level hierarchy."""
    if df is None:
        df = load_dedup_articles_df(data_dir=data_dir)
    if df.empty:
        raise ValueError("No articles available for A6 Dynamic Topics.")

    topic_labels: Dict[int, str] = {}
    if article_topics_df is None:
        cached_at = nlp_dir(data_dir) / "article_topics.parquet"
        cached_sum = nlp_dir(data_dir) / "topics_summary.json"
        if cached_at.exists() and len(df) > 1000:
            article_topics_df = pq.read_table(cached_at).to_pandas()
            if cached_sum.exists():
                tsum = json.loads(cached_sum.read_text(encoding="utf-8"))
                for t in tsum.get("topics", []):
                    topic_labels[int(t["topic_id"])] = str(t.get("label_fa") or t.get("label") or f"Topic {t['topic_id']}")

    if article_topics_df is None or article_topics_df.empty:
        # Synthetic/small-corpus fallback: TF-IDF + MiniBatchKMeans
        k = min(max(2, len(df) // 4), 8)
        docs = [" ".join(tokenize_persian_clean(f"{t} {str(b or '')[:500]}")) for t, b in zip(df["title_norm"], df["body_norm"])]
        vec = TfidfVectorizer(max_features=2000)
        X = vec.fit_transform(docs)
        km = MiniBatchKMeans(n_clusters=k, random_state=42, n_init="auto").fit(X)
        article_topics_df = pd.DataFrame({"article_id": df["article_id"].astype(str), "topic_id": km.labels_.astype(int)})
        feats = vec.get_feature_names_out()
        for cid in range(k):
            top_idx = km.cluster_centers_[cid].argsort()[::-1][:3]
            topic_labels[cid] = " / ".join(feats[j] for j in top_idx)

    merged = df.merge(
        article_topics_df[["article_id", "topic_id"]].drop_duplicates("article_id"),
        on="article_id",
        how="inner",
    )
    merged = merged[merged["topic_id"] >= 0].copy()
    if merged.empty:
        raise ValueError("No non-outlier topic assignments found for A6 Dynamic Topics.")

    merged["ym"] = merged["published_date_gregorian"].fillna("").astype(str).str.slice(0, 7)
    topic_ids = sorted(merged["topic_id"].unique().astype(int).tolist())
    for tid in topic_ids:
        topic_labels.setdefault(tid, f"موضوع {tid}")

    # 1. Monthly & yearly topic evolution (% share of period archive)
    monthly_totals = merged.groupby("ym").size().to_dict()
    monthly_rows: List[Dict[str, Any]] = []
    for (ym, tid), cnt in merged[merged["ym"].str.len() == 7].groupby(["ym", "topic_id"]).size().items():
        tot = monthly_totals.get(ym, 1)
        monthly_rows.append(
            {
                "ym": str(ym),
                "topic_id": int(tid),
                "topic_label": topic_labels[int(tid)],
                "articles": int(cnt),
                "share_pct": round(100.0 * int(cnt) / max(1, int(tot)), 3),
            }
        )

    # 2. Outlet x Era covariate analysis (OLS controlling for outlet dummy + era dummy!)
    # Design matrix: [is_post_2021, outlet_dummies...]
    outlets_sorted = sorted(merged["outlet"].astype(str).unique().tolist())
    is_post = (merged["era"] == "post_2021").astype(np.float32).to_numpy()
    X_cols = [is_post]
    for o in outlets_sorted[1:]:
        X_cols.append((merged["outlet"].astype(str) == o).astype(np.float32).to_numpy())
    X_cov = np.column_stack(X_cols) if X_cols else np.zeros((len(merged), 1), dtype=np.float32)

    covariate_rows: List[Dict[str, Any]] = []
    outlet_totals = merged.groupby("outlet").size().to_dict()
    pre_total = max(1, int((merged["era"] == "pre_2021").sum()))
    post_total = max(1, int((merged["era"] == "post_2021").sum()))

    for tid in topic_ids:
        y_bin = (merged["topic_id"] == tid).astype(np.float32).to_numpy()
        pre_share = 100.0 * float(((merged["topic_id"] == tid) & (merged["era"] == "pre_2021")).sum()) / pre_total
        post_share = 100.0 * float(((merged["topic_id"] == tid) & (merged["era"] == "post_2021")).sum()) / post_total

        # Controlled era effect (percentage points, controlling for outlet composition!)
        reg = Ridge(alpha=1.0).fit(X_cov, y_bin)
        controlled_era_pp = round(100.0 * float(reg.coef_[0]), 3)

        outlet_shares = {}
        for o in outlets_sorted:
            oc = int(((merged["topic_id"] == tid) & (merged["outlet"] == o)).sum())
            outlet_shares[o] = round(100.0 * oc / max(1, int(outlet_totals.get(o, 1))), 2)

        covariate_rows.append(
            {
                "topic_id": int(tid),
                "topic_label": topic_labels[int(tid)],
                "total_articles": int(y_bin.sum()),
                "pre_2021_share_pct": round(pre_share, 3),
                "post_2021_share_pct": round(post_share, 3),
                "raw_era_shift_pp": round(post_share - pre_share, 3),
                "outlet_controlled_era_shift_pp": controlled_era_pp,
                "outlet_shares_json": json.dumps(outlet_shares, ensure_ascii=False),
            }
        )

    # 3. 2-Level Topic Hierarchy via Ward clustering on topic c-TF-IDF vectors
    topic_docs = []
    for tid in topic_ids:
        sub_t = merged[merged["topic_id"] == tid].head(300)
        toks = []
        for t, b in zip(sub_t["title_norm"].tolist(), sub_t["body_norm"].tolist()):
            toks.extend(tokenize_persian_clean(f"{t} {str(b or '')[:260]}"))
        topic_docs.append(" ".join(toks[:6000]) or topic_labels[tid])

    macro_map: Dict[int, int] = {}
    hierarchy_tree: List[Dict[str, Any]] = []
    if len(topic_ids) >= 3:
        tvec = TfidfVectorizer(max_features=3000)
        tmat = tvec.fit_transform(topic_docs).toarray()
        Z = linkage(tmat, method="ward")
        eff_macro = min(n_macro_themes, max(2, len(topic_ids) // 2))
        macro_labels = fcluster(Z, t=eff_macro, criterion="maxclust")
        for tid, mid in zip(topic_ids, macro_labels):
            macro_map[int(tid)] = int(mid)
    else:
        for tid in topic_ids:
            macro_map[int(tid)] = 1

    cov_by_tid = {r["topic_id"]: r for r in covariate_rows}
    for mid in sorted(set(macro_map.values())):
        children = [tid for tid, m in macro_map.items() if m == mid]
        children_sorted = sorted(children, key=lambda x: cov_by_tid[x]["total_articles"], reverse=True)
        macro_arts = sum(cov_by_tid[x]["total_articles"] for x in children_sorted)
        macro_name = " · ".join(topic_labels[x].split("/")[0].strip() for x in children_sorted[:2])
        hierarchy_tree.append(
            {
                "macro_id": int(mid),
                "macro_label": macro_name,
                "total_articles": int(macro_arts),
                "children": [
                    {
                        "topic_id": int(c),
                        "topic_label": topic_labels[c],
                        "articles": cov_by_tid[c]["total_articles"],
                        "controlled_era_shift_pp": cov_by_tid[c]["outlet_controlled_era_shift_pp"],
                    }
                    for c in children_sorted
                ],
            }
        )
    hierarchy_tree.sort(key=lambda x: x["total_articles"], reverse=True)

    for row in covariate_rows:
        row["macro_id"] = int(macro_map.get(row["topic_id"], 1))

    out_dir = analysis_dir("dynamic_topics", data_dir=data_dir)
    monthly_df = pd.DataFrame(monthly_rows)
    cov_df = pd.DataFrame(covariate_rows).sort_values("total_articles", ascending=False)
    if not monthly_df.empty:
        pq.write_table(pa.Table.from_pandas(monthly_df, preserve_index=False), out_dir / "monthly_evolution.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pandas(cov_df, preserve_index=False), out_dir / "topic_covariates.parquet", compression="zstd")

    summary = {
        "n_topics": int(len(topic_ids)),
        "n_macro_themes": int(len(hierarchy_tree)),
        "months_covered": int(len(monthly_totals)),
        "hierarchy": hierarchy_tree,
        "top_rising_controlled": cov_df.sort_values("outlet_controlled_era_shift_pp", ascending=False).head(8).to_dict(orient="records"),
        "top_falling_controlled": cov_df.sort_values("outlet_controlled_era_shift_pp", ascending=True).head(8).to_dict(orient="records"),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    cov_stats = build_df_coverage_stats(df)
    meta = write_analysis_meta(
        name="dynamic_topics",
        method="Monthly/yearly normalized topic prevalence + Ridge linear-probability covariate regression controlling for outlet composition + Ward hierarchical clustering of c-TF-IDF topic centroids into macro-themes",
        parameters={"n_macro_themes": n_macro_themes},
        n_articles=cov_stats["n_articles"],
        date_range=cov_stats["date_range"],
        outlets_covered=cov_stats["outlets_covered"],
        sampling_caveat="Controlled era shifts adjust for outlet share differences in the archived sample, but underlying topic labels remain unsupervised clusters requiring C1 coherence validation.",
        validation_status="none",
        limits_note="Topic assignments inherit any boundary noise from upstream HDBSCAN/BERTopic clustering; macro-theme labels are auto-derived from top child topics.",
        artifacts=["monthly_evolution.parquet", "topic_covariates.parquet", "summary.json", "meta.json"],
        extra={"n_topics": len(topic_ids), "n_macro_themes": len(hierarchy_tree), "months_covered": len(monthly_totals)},
        data_dir=data_dir,
    )
    logger.info("A6 complete: %d topics in %d macro-themes across %d months", len(topic_ids), len(hierarchy_tree), len(monthly_totals))
    return {"summary": summary, "meta": meta}
