from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import CountVectorizer

from anaram.analytics import CHART_COLORS, OUTLET_LABELS
from anaram.config import DEFAULT_DATA_DIR
from anaram.nlp_common import (
    PERSIAN_STOPWORDS,
    compute_article_embeddings,
    load_dedup_articles_df,
    nlp_dir,
)

logger = logging.getLogger(__name__)


def _ctfidf_keywords(
    docs: List[str],
    labels: np.ndarray,
    top_n: int = 10,
    max_features: int = 12000,
) -> Dict[int, List[Tuple[str, float]]]:
    """Compute BERTopic class-based TF-IDF (c-TF-IDF) keywords per discovered topic cluster."""
    unique_topics = sorted({int(t) for t in labels if int(t) >= 0})
    if not unique_topics:
        return {}

    topic_docs: List[str] = []
    for t in unique_topics:
        members = [docs[i] for i in range(len(docs)) if int(labels[i]) == t]
        topic_docs.append("\n".join(members))

    vectorizer = CountVectorizer(
        token_pattern=r"[\u0600-\u06ff\u200c]{2,}",
        stop_words=list(PERSIAN_STOPWORDS),
        ngram_range=(1, 2),
        min_df=1,
        max_df=0.85 if len(unique_topics) > 3 else 1.0,
        max_features=max_features,
    )
    X = vectorizer.fit_transform(topic_docs)
    vocab = np.array(vectorizer.get_feature_names_out())

    # Exact BERTopic c-TF-IDF weighting: tf_{w,c} * log(1 + A / tf_w)
    tf = X.toarray().astype(np.float64)
    words_per_class = tf.sum(axis=1, keepdims=True)
    avg_words = float(words_per_class.mean()) if len(words_per_class) else 1.0
    tf_total = tf.sum(axis=0, keepdims=True)
    idf = np.log(1.0 + avg_words / np.maximum(tf_total, 1.0))
    # Normalize per class so large topics don't dominate scores
    tf_norm = tf / np.maximum(words_per_class, 1.0)
    ctfidf = tf_norm * idf

    out: Dict[int, List[Tuple[str, float]]] = {}
    for idx, t in enumerate(unique_topics):
        row = ctfidf[idx]
        top_idx = np.argsort(row)[::-1][: top_n * 2]
        chosen: List[Tuple[str, float]] = []
        seen_roots = set()
        for wi in top_idx:
            score = float(row[wi])
            if score <= 0:
                continue
            term = str(vocab[wi]).strip()
            # Avoid near-duplicate bigrams overlapping with already picked single terms
            if term in seen_roots:
                continue
            seen_roots.add(term)
            chosen.append((term, round(score, 5)))
            if len(chosen) >= top_n:
                break
        out[t] = chosen
    return out


# Lightweight bilingual domain glosses to generate clear English subtitles alongside Afghan Persian topic names
_FA_TO_EN_HINTS: Dict[str, str] = {
    "طالبان": "Taliban",
    "صلح": "Peace Talks",
    "مذاکرات": "Negotiations",
    "انتخابات": "Elections",
    "رئیس‌جمهور": "Presidency",
    "حکومت": "Government",
    "پارلمان": "Parliament",
    "انفجار": "Explosions",
    "حمله": "Attacks",
    "داعش": "ISIS-K",
    "امنیتی": "Security Forces",
    "کشته": "Casualties",
    "زخمی": "Casualties",
    "زنان": "Women",
    "دختران": "Girls",
    "پوهنتون": "Universities",
    "مکتب": "Schools",
    "مکاتب": "Schools",
    "تحصیل": "Education",
    "معارف": "Education",
    "حقوق": "Human Rights",
    "خبرنگاران": "Journalists",
    "رسانه": "Media",
    "اقتصاد": "Economy",
    "تجارت": "Trade",
    "بانک": "Banking",
    "دالر": "Currency",
    "افغانی": "Afghani",
    "فقر": "Poverty",
    "بیکاری": "Unemployment",
    "مهاجرین": "Refugees",
    "مهاجران": "Migrants",
    "پناهجویان": "Asylum Seekers",
    "پاکستان": "Pakistan",
    "ایران": "Iran",
    "امریکا": "United States",
    "آمریکا": "United States",
    "چین": "China",
    "روسیه": "Russia",
    "سازمان ملل": "UN",
    "کرونا": "COVID-19",
    "ویروس": "Health / Pandemic",
    "واکسین": "Vaccines",
    "شفاخانه": "Healthcare",
    "صحت": "Public Health",
    "زلزله": "Earthquakes",
    "سیلاب": "Floods",
    "خشکسالی": "Drought",
    "کمک": "Humanitarian Aid",
    "کریکت": "Cricket",
    "فوتبال": "Football",
    "ورزش": "Sports",
    "فرهنگ": "Culture",
    "سینما": "Cinema",
    "موسیقی": "Music",
    "کتاب": "Literature",
    "شعر": "Poetry",
    "بامیان": "Bamyan",
    "هرات": "Herat",
    "کندهار": "Kandahar",
    "پنجشیر": "Panjshir",
    "بلخ": "Balkh",
    "ننگرهار": "Nangarhar",
    "هلمند": "Helmand",
    "بدخشان": "Badakhshan",
    "غزنی": "Ghazni",
    "مواد مخدر": "Narcotics",
    "کوکنار": "Opium",
    "زراعت": "Agriculture",
    "برق": "Energy / Power",
    "آب": "Water",
    "معادن": "Mining",
    "فساد": "Corruption",
    "محکمه": "Judiciary",
    "زندان": "Prisons",
}


def _name_topic(keywords: List[Tuple[str, float]], topic_id: int) -> Tuple[str, str]:
    """Generate a crisp Afghan Persian name and an English gloss from top c-TF-IDF keywords."""
    terms = [w for w, _ in keywords]
    fa_name = "، ".join(terms[:3]) if terms else f"موضوع {topic_id + 1}"

    en_hits: List[str] = []
    for term in terms[:8]:
        for fa_key, en_val in _FA_TO_EN_HINTS.items():
            if fa_key in term and en_val not in en_hits:
                en_hits.append(en_val)
                break
        if len(en_hits) >= 3:
            break
    if en_hits:
        en_name = " & ".join(en_hits[:2]) if len(en_hits) <= 2 else f"{en_hits[0]}, {en_hits[1]} & {en_hits[2]}"
    else:
        en_name = f"Discovered Theme #{topic_id + 1} ({terms[0]})" if terms else f"Theme #{topic_id + 1}"
    return fa_name, en_name


def build_learned_topics(
    data_dir: Path = DEFAULT_DATA_DIR,
    min_cluster_size: int = 120,
    max_topics: int = 26,
    reassign_threshold: float = 0.42,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Run BERTopic-style learned topic modeling (UMAP + HDBSCAN + c-TF-IDF) on corpus embeddings.

    Persists:
      - data/nlp/article_topics.parquet (article_id, topic_id, topic_prob)
      - data/nlp/topics_summary.json (discovered topics, keywords, yearly evolution, era shift, outlet breakdown)
    """
    import hdbscan
    import umap

    df = load_dedup_articles_df(data_dir=data_dir)
    if df.empty:
        raise ValueError("No articles found to cluster.")

    article_ids = df["article_id"].tolist()
    _, X = compute_article_embeddings(data_dir=data_dir, article_ids=article_ids)
    n_docs = len(article_ids)

    # Adapt hyperparameters cleanly for small test corpora vs full 22.4K corpus
    if n_docs < 40:
        from sklearn.cluster import KMeans

        k = max(2, min(5, n_docs // 3))
        km = KMeans(n_clusters=k, random_state=random_state, n_init="auto")
        labels = km.fit_predict(X).astype(np.int32)
        probs = np.ones(n_docs, dtype=np.float32)
        method_desc = f"KMeans(k={k}) + c-TF-IDF (small corpus)"
    else:
        import faiss
        from sklearn.decomposition import TruncatedSVD

        eff_min_cluster = max(15, min(min_cluster_size, max(20, n_docs // 90)))
        eff_neighbors = min(20, max(8, n_docs // 50))
        logger.info(
            "Reducing %d article embeddings (n_neighbors=%d) + HDBSCAN(min_cluster_size=%d)...",
            n_docs,
            eff_neighbors,
            eff_min_cluster,
        )
        X_contig = np.ascontiguousarray(X, dtype=np.float32)
        try:
            # Compute exact cosine k-NN via FAISS C++ (skips pynndescent/numba JIT issues & runs in <1s)
            knn_index = faiss.IndexFlatIP(X_contig.shape[1])
            knn_index.add(X_contig)
            sims, knn_indices = knn_index.search(X_contig, eff_neighbors)
            knn_dists = np.clip(1.0 - sims, 0.0, 2.0).astype(np.float32)
            reducer = umap.UMAP(
                n_neighbors=eff_neighbors,
                n_components=5,
                min_dist=0.0,
                metric="cosine",
                precomputed_knn=(knn_indices.astype(np.int32), knn_dists, None),
                random_state=random_state,
                low_memory=True,
            )
            reduced = reducer.fit_transform(X_contig)
            reducer_label = "UMAP (FAISS k-NN)"
        except Exception as exc:
            logger.warning("UMAP reduction failed (%s); falling back to TruncatedSVD(n_components=12).", exc)
            n_comp = min(12, X_contig.shape[1] - 1, max(2, n_docs - 1))
            svd = TruncatedSVD(n_components=n_comp, random_state=random_state)
            reduced = svd.fit_transform(X_contig)
            r_norms = np.linalg.norm(reduced, axis=1, keepdims=True)
            reduced = reduced / np.where(r_norms > 1e-12, r_norms, 1.0)
            reducer_label = f"TruncatedSVD({n_comp}D)"

        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=eff_min_cluster,
            min_samples=max(5, eff_min_cluster // 6),
            metric="euclidean",
            cluster_selection_method="eom",
            prediction_data=False,
        )
        raw_labels = clusterer.fit_predict(reduced).astype(np.int32)
        probs = np.asarray(clusterer.probabilities_, dtype=np.float32)

        unique_pos = sorted({int(t) for t in raw_labels if int(t) >= 0})
        # If HDBSCAN produces too few clusters (< 6), fall back to MiniBatchKMeans on the reduced manifold
        if len(unique_pos) < 5:
            from sklearn.cluster import MiniBatchKMeans

            k = min(max_topics, max(10, int(round(np.sqrt(n_docs / 60)))))
            mbk = MiniBatchKMeans(n_clusters=k, random_state=random_state, batch_size=2048, n_init="auto")
            labels = mbk.fit_predict(X_contig).astype(np.int32)
            # Compute cosine confidence to assigned centroid
            c_norm = mbk.cluster_centers_ / np.maximum(
                np.linalg.norm(mbk.cluster_centers_, axis=1, keepdims=True), 1e-12
            )
            probs = np.clip((X_contig * c_norm[labels]).sum(axis=1), 0.0, 1.0).astype(np.float32)
            method_desc = f"BERTopic Pipeline ({reducer_label} + Spherical KMeans(k={k}) + c-TF-IDF)"
        else:
            labels = raw_labels.copy()
            # Compute normalized cluster centroids in original embedding space
            centroids = []
            for t in unique_pos:
                c_vec = X_contig[labels == t].mean(axis=0)
                c_norm = float(np.linalg.norm(c_vec))
                centroids.append(c_vec / max(c_norm, 1e-12))
            centroids_mat = np.vstack(centroids).astype(np.float32)

            # Reduce outlier noise (-1) by assigning to nearest centroid above cosine threshold
            outlier_idx = np.where(labels == -1)[0]
            if len(outlier_idx) > 0:
                sims = X_contig[outlier_idx] @ centroids_mat.T
                best_pos = np.argmax(sims, axis=1)
                best_sim = sims[np.arange(len(outlier_idx)), best_pos]
                for oi, bp, bs in zip(outlier_idx, best_pos, best_sim):
                    if float(bs) >= reassign_threshold:
                        labels[oi] = unique_pos[int(bp)]
                        probs[oi] = float(bs)

            # If > max_topics, hierarchically merge smallest topics into their closest larger neighbor
            while True:
                pos_counts = {
                    int(t): int(np.sum(labels == t)) for t in sorted({int(x) for x in labels if int(x) >= 0})
                }
                if len(pos_counts) <= max_topics:
                    break
                smallest = min(pos_counts.items(), key=lambda kv: kv[1])[0]
                others = [t for t in pos_counts if t != smallest]
                s_vec = X_contig[labels == smallest].mean(axis=0)
                s_vec /= max(float(np.linalg.norm(s_vec)), 1e-12)
                best_target = others[0]
                best_dot = -1.0
                for ot in others:
                    o_vec = X_contig[labels == ot].mean(axis=0)
                    o_vec /= max(float(np.linalg.norm(o_vec)), 1e-12)
                    d = float(np.dot(s_vec, o_vec))
                    if d > best_dot:
                        best_dot = d
                        best_target = ot
                labels[labels == smallest] = best_target

            method_desc = f"BERTopic Pipeline ({reducer_label} + HDBSCAN + Outlier Reduction + c-TF-IDF)"

    # Re-index surviving topics 0..K-1 ordered by descending article count
    pos_topics = sorted(
        [(int(t), int(np.sum(labels == t))) for t in set(labels.tolist()) if int(t) >= 0],
        key=lambda kv: kv[1],
        reverse=True,
    )
    remap = {old_t: new_i for new_i, (old_t, _) in enumerate(pos_topics)}
    final_labels = np.array([remap.get(int(t), -1) for t in labels], dtype=np.int32)

    # Prepare text for c-TF-IDF (title repeated 2x + first 1200 chars of body for sharp topic names)
    docs_for_tfidf = [
        f"{t} {t} {str(b)[:1200]}"
        for t, b in zip(df["title_norm"].fillna("").tolist(), df["body_norm"].fillna("").tolist())
    ]
    kw_map = _ctfidf_keywords(docs_for_tfidf, final_labels, top_n=10)

    df["topic_id"] = final_labels
    df["topic_prob"] = probs

    # Era denominators for normalized era-shift comparison
    pre_total = max(1, int((df["era"] == "pre_2021").sum()))
    post_total = max(1, int((df["era"] == "post_2021").sum()))
    years = sorted(int(y) for y in df["year"].dropna().unique().tolist() if 2014 <= int(y) <= 2026)

    topics_list: List[Dict[str, Any]] = []
    for tid in range(len(pos_topics)):
        sub = df[df["topic_id"] == tid]
        kws = kw_map.get(tid, [])
        fa_name, en_name = _name_topic(kws, tid)

        count = int(len(sub))
        pre_c = int((sub["era"] == "pre_2021").sum())
        post_c = int((sub["era"] == "post_2021").sum())
        pre_share = round(100.0 * pre_c / pre_total, 2)
        post_share = round(100.0 * post_c / post_total, 2)
        era_delta_pp = round(post_share - pre_share, 2)

        by_year = {int(y): int(c) for y, c in sub["year"].value_counts().items()}
        yearly_series = [by_year.get(y, 0) for y in years]

        outlet_counts = [
            {
                "outlet": o,
                "label_en": OUTLET_LABELS.get(o, (o, o))[0],
                "label_fa": OUTLET_LABELS.get(o, (o, o))[1],
                "articles": int(c),
                "share_pct": round(100.0 * int(c) / max(1, count), 1),
            }
            for o, c in sub["outlet"].value_counts().items()
        ]

        # Representative titles (highest probability / closest to centroid)
        rep_sub = sub.sort_values("topic_prob", ascending=False).head(4)
        sample_titles = [
            {
                "article_id": str(r["article_id"]),
                "title": str(r["title_norm"]),
                "outlet": str(r["outlet"]),
                "date": str(r["published_date_gregorian"] or r["year"]),
            }
            for _, r in rep_sub.iterrows()
        ]

        topics_list.append(
            {
                "topic_id": tid,
                "label_fa": fa_name,
                "label_en": en_name,
                "articles": count,
                "share_pct": round(100.0 * count / max(1, n_docs), 2),
                "pre_2021_articles": pre_c,
                "post_2021_articles": post_c,
                "pre_2021_share_pct": pre_share,
                "post_2021_share_pct": post_share,
                "era_shift_pp": era_delta_pp,
                "keywords": [{"term": w, "score": s} for w, s in kws],
                "yearly_counts": yearly_series,
                "outlets": outlet_counts,
                "representative_articles": sample_titles,
            }
        )

    outliers_count = int((final_labels == -1).sum())

    # Chart payloads
    top12 = topics_list[:12]
    top6_trend = topics_list[:6]
    era_sorted = sorted(topics_list, key=lambda x: x["era_shift_pp"])
    biggest_movers = era_sorted[:5] + list(reversed(era_sorted[-5:]))

    summary = {
        "method": method_desc,
        "total_articles": n_docs,
        "discovered_topics_count": len(topics_list),
        "outlier_articles": outliers_count,
        "coverage_pct": round(100.0 * (n_docs - outliers_count) / max(1, n_docs), 1),
        "years": years,
        "topics": topics_list,
        "chart_top_topics": {
            "type": "bar",
            "title": "Top Learned Topics Across 22.4K Articles (UMAP + HDBSCAN + c-TF-IDF)",
            "title_fa": "موضوعات کشف‌شده هوشمند در کل آرشیف (یادگیری ماشین بدون نظارت)",
            "labels": [t["label_fa"] for t in top12],
            "datasets": [
                {
                    "label": "Articles / مقالات",
                    "data": [t["articles"] for t in top12],
                    "backgroundColor": [CHART_COLORS[i % len(CHART_COLORS)] for i in range(len(top12))],
                }
            ],
        },
        "chart_topic_evolution": {
            "type": "line",
            "title": "Learned Topic Evolution Over Time (2014–2026)",
            "title_fa": "تکامل موضوعات کشف‌شده در طول زمان (۲۰۱۴ تا ۲۰۲۶)",
            "labels": [str(y) for y in years],
            "datasets": [
                {
                    "label": t["label_fa"],
                    "data": t["yearly_counts"],
                    "borderColor": CHART_COLORS[i % len(CHART_COLORS)],
                    "backgroundColor": "transparent",
                    "tension": 0.3,
                }
                for i, t in enumerate(top6_trend)
            ],
        },
        "chart_era_shift": {
            "type": "bar",
            "title": "Topic Share Shift: Post-2021 vs. 2014–2021 (Percentage Points)",
            "title_fa": "تغییر سهم موضوعات پس از اگست ۲۰۲۱ نسبت به دوره جمهوریت (واحد درصد)",
            "labels": [t["label_fa"] for t in biggest_movers],
            "datasets": [
                {
                    "label": "Era Shift (pp)",
                    "data": [t["era_shift_pp"] for t in biggest_movers],
                    "backgroundColor": [
                        "#B46A72" if t["era_shift_pp"] >= 0 else "#2D3A47" for t in biggest_movers
                    ],
                }
            ],
        },
    }

    out_dir = nlp_dir(data_dir)
    table = pa.Table.from_pydict(
        {
            "article_id": df["article_id"].astype(str).tolist(),
            "topic_id": final_labels.tolist(),
            "topic_prob": [round(float(p), 4) for p in probs],
        }
    )
    pq.write_table(table, out_dir / "article_topics.parquet", compression="zstd")
    (out_dir / "topics_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Saved %d learned topics covering %.1f%% of corpus.", len(topics_list), summary["coverage_pct"])
    return summary


def load_learned_topics(data_dir: Path = DEFAULT_DATA_DIR) -> Optional[Dict[str, Any]]:
    path = nlp_dir(data_dir) / "topics_summary.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
