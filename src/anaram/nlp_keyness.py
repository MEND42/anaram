from __future__ import annotations

from collections import Counter, defaultdict
import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from anaram.analytics import AFGHAN_PROVINCES_CORE as AFGHAN_PROVINCES, OUTLET_LABELS
from anaram.config import DEFAULT_DATA_DIR
from anaram.nlp_common import (
    PERSIAN_STOPWORDS,
    load_dedup_articles_df,
    nlp_dir,
    tokenize_persian_clean,
)

logger = logging.getLogger(__name__)


def _log_likelihood_g2(a: int, b: int, c: int, d: int) -> float:
    """Dunning's Log-Likelihood G^2 statistic comparing word frequency in two subcorpora."""
    total = float(a + b + c + d)
    if total <= 0:
        return 0.0
    e1 = (a + b) * (a + c) / total
    e2 = (a + b) * (b + d) / total
    g2 = 0.0
    if a > 0 and e1 > 0:
        g2 += 2.0 * a * math.log(a / e1)
    if b > 0 and e2 > 0:
        g2 += 2.0 * b * math.log(b / e2)
    return g2


def build_keyness_and_collocations(
    data_dir: Path = DEFAULT_DATA_DIR,
    top_n_movers: int = 30,
    top_n_collocations: int = 40,
) -> Dict[str, Any]:
    """Compute corpus-wide keyness ('words that rose or fell'), TF-IDF keywords by outlet/province, and PMI collocations."""
    df = load_dedup_articles_df(data_dir=data_dir)
    if df.empty:
        raise ValueError("No articles found for keyness & collocation analysis.")

    pre_counts: Counter = Counter()
    post_counts: Counter = Counter()
    unigram_counts: Counter = Counter()
    bigram_counts: Counter = Counter()
    bigram_pre: Counter = Counter()
    bigram_post: Counter = Counter()

    outlet_docs: Dict[str, List[str]] = defaultdict(list)
    province_docs: Dict[str, List[str]] = defaultdict(list)

    titles = df["title_norm"].fillna("").tolist()
    bodies = df["body_norm"].fillna("").tolist()
    outlets = df["outlet"].astype(str).tolist()
    eras = df["era"].astype(str).tolist()

    # Compile province check patterns once for top-province TF-IDF aggregation
    import re

    prov_patterns = [
        (en, fa, re.compile(rf"(?<![\u0600-\u06ff])(?:{pat})(?![\u0600-\u06ff])"))
        for en, fa, pat in AFGHAN_PROVINCES
    ]

    for idx in range(len(df)):
        text_sample = f"{titles[idx]} {bodies[idx][:1800]}"
        toks = tokenize_persian_clean(text_sample, min_len=3)
        if not toks:
            continue
        era = eras[idx]
        outlet_docs[outlets[idx]].append(" ".join(toks[:220]))

        # Assign to matching provinces (for per-province TF-IDF keywords)
        head_text = f"{titles[idx]} {bodies[idx][:800]}"
        for en, fa, p_re in prov_patterns:
            if p_re.search(head_text):
                province_docs[en].append(" ".join(toks[:140]))

        unigram_counts.update(toks)
        if era == "pre_2021":
            pre_counts.update(toks)
        else:
            post_counts.update(toks)

        # Bigram collocations (skip identical adjacent words)
        for i in range(len(toks) - 1):
            w1, w2 = toks[i], toks[i + 1]
            if w1 == w2:
                continue
            bg = (w1, w2)
            bigram_counts[bg] += 1
            if era == "pre_2021":
                bigram_pre[bg] += 1
            else:
                bigram_post[bg] += 1

    total_pre = max(1, sum(pre_counts.values()))
    total_post = max(1, sum(post_counts.values()))
    total_tokens = max(1, sum(unigram_counts.values()))

    # 1. "Words that Rose or Fell" (Dunning G^2 + Smoothed Log-Odds Ratio)
    min_word_freq = 30 if len(df) >= 500 else 2
    movers = []
    for word, tot in unigram_counts.items():
        if tot < min_word_freq:
            continue
        c_pre = pre_counts.get(word, 0)
        c_post = post_counts.get(word, 0)
        rate_pre = 10000.0 * c_pre / total_pre
        rate_post = 10000.0 * c_post / total_post
        g2 = _log_likelihood_g2(c_post, c_pre, total_post - c_post, total_pre - c_pre)
        # Signed G^2 and smoothed log2 fold-change
        log2_fc = math.log2((rate_post + 0.08) / (rate_pre + 0.08))
        signed_g2 = g2 if rate_post >= rate_pre else -g2
        movers.append(
            {
                "word": word,
                "pre_2021_count": int(c_pre),
                "post_2021_count": int(c_post),
                "pre_per_10k": round(rate_pre, 2),
                "post_per_10k": round(rate_post, 2),
                "log2_fold_change": round(log2_fc, 2),
                "keyness_g2": round(signed_g2, 1),
            }
        )

    rising_words = sorted([m for m in movers if m["keyness_g2"] > 0], key=lambda x: x["keyness_g2"], reverse=True)[:top_n_movers]
    falling_words = sorted([m for m in movers if m["keyness_g2"] < 0], key=lambda x: x["keyness_g2"])[:top_n_movers]

    # 2. Distinctive TF-IDF keywords per outlet
    outlet_keys = sorted(outlet_docs.keys(), key=lambda o: len(outlet_docs[o]), reverse=True)
    outlet_corpus = [" ".join(outlet_docs[o]) for o in outlet_keys]
    outlet_keywords: List[Dict[str, Any]] = []
    if len(outlet_corpus) >= 2:
        vec = TfidfVectorizer(
            token_pattern=r"[\u0600-\u06ff\u200c]{3,}",
            stop_words=list(PERSIAN_STOPWORDS),
            sublinear_tf=True,
            max_features=8000,
        )
        M = vec.fit_transform(outlet_corpus).toarray()
        vocab = vec.get_feature_names_out()
        # Subtract mean across outlets to highlight truly outlet-distinctive vocabulary
        mean_vec = M.mean(axis=0, keepdims=True)
        distinct = M - 0.72 * mean_vec
        for i, o_key in enumerate(outlet_keys):
            row = distinct[i]
            top_i = np.argsort(row)[::-1][:14]
            kws = [
                {"term": str(vocab[j]), "score": round(float(M[i, j]), 4)}
                for j in top_i
                if row[j] > 0
            ]
            outlet_keywords.append(
                {
                    "outlet": o_key,
                    "label_en": OUTLET_LABELS.get(o_key, (o_key, o_key))[0],
                    "label_fa": OUTLET_LABELS.get(o_key, (o_key, o_key))[1],
                    "articles": len(outlet_docs[o_key]),
                    "keywords": kws[:12],
                }
            )
    elif len(outlet_corpus) == 1:
        o_key = outlet_keys[0]
        top_c = Counter(outlet_corpus[0].split()).most_common(12)
        outlet_keywords.append(
            {
                "outlet": o_key,
                "label_en": OUTLET_LABELS.get(o_key, (o_key, o_key))[0],
                "label_fa": OUTLET_LABELS.get(o_key, (o_key, o_key))[1],
                "articles": len(outlet_docs[o_key]),
                "keywords": [{"term": w, "score": float(c)} for w, c in top_c],
            }
        )

    # 3. Distinctive TF-IDF keywords per Province (all provinces with >= 5 articles)
    prov_fa_map = {en: fa for en, fa, _ in AFGHAN_PROVINCES}
    min_prov_docs = 5 if len(df) >= 200 else 1
    active_provs = [p for p, docs in province_docs.items() if len(docs) >= min_prov_docs]
    active_provs.sort(key=lambda p: len(province_docs[p]), reverse=True)
    province_keywords: Dict[str, List[Dict[str, Any]]] = {}
    if len(active_provs) >= 2:
        p_corpus = [" ".join(province_docs[p]) for p in active_provs]
        p_vec = TfidfVectorizer(
            token_pattern=r"[\u0600-\u06ff\u200c]{3,}",
            stop_words=list(PERSIAN_STOPWORDS),
            sublinear_tf=True,
            max_features=8000,
        )
        PM = p_vec.fit_transform(p_corpus).toarray()
        p_vocab = p_vec.get_feature_names_out()
        p_mean = PM.mean(axis=0, keepdims=True)
        p_dist = PM - 0.78 * p_mean
        for i, p_en in enumerate(active_provs):
            p_fa = prov_fa_map.get(p_en, p_en)
            row = p_dist[i]
            top_i = np.argsort(row)[::-1][:16]
            kws = []
            for j in top_i:
                term = str(p_vocab[j])
                if term == p_fa or p_fa in term:
                    continue
                if row[j] <= 0:
                    continue
                kws.append({"term": term, "score": round(float(PM[i, j]), 4)})
                if len(kws) >= 10:
                    break
            province_keywords[p_en] = kws

    # 4. Top PMI Bigram Collocations + Word Co-occurrence Network
    min_bg_freq = 25 if len(df) >= 500 else 2
    collocations = []
    for (w1, w2), c_bg in bigram_counts.items():
        if c_bg < min_bg_freq:
            continue
        p_xy = c_bg / total_tokens
        p_x = unigram_counts[w1] / total_tokens
        p_y = unigram_counts[w2] / total_tokens
        if p_x <= 0 or p_y <= 0:
            continue
        pmi = math.log2(p_xy / (p_x * p_y))
        if pmi < 2.0:
            continue
        # Score combines PMI and log frequency so ultra-rare pairs don't crowd out real journalism collocations
        score = pmi * math.log1p(c_bg)
        collocations.append(
            {
                "bigram": f"{w1} {w2}",
                "w1": w1,
                "w2": w2,
                "count": int(c_bg),
                "pre_2021": int(bigram_pre.get((w1, w2), 0)),
                "post_2021": int(bigram_post.get((w1, w2), 0)),
                "pmi": round(pmi, 2),
                "salience": round(score, 2),
            }
        )
    collocations.sort(key=lambda x: x["salience"], reverse=True)
    top_collocations = collocations[:top_n_collocations]

    # Build chart for "Words that Rose or Fell"
    chart_risers = rising_words[:10]
    chart_fallers = falling_words[:10]
    chart_movers = list(reversed(chart_fallers)) + chart_risers

    summary = {
        "total_articles": len(df),
        "total_clean_tokens": int(total_tokens),
        "rising_words_post_2021": rising_words,
        "falling_words_post_2021": falling_words,
        "outlet_keywords": outlet_keywords,
        "province_keywords": province_keywords,
        "collocations": top_collocations,
        "chart_words_rose_fell": {
            "type": "bar",
            "title": "Words That Rose or Fell Since Aug 2021 (Dunning Log-Likelihood G²)",
            "title_fa": "واژگانی که پس از اگست ۲۰۲۱ بیشترین افزایش یا کاهش را داشته‌اند (کلیدواژگی G²)",
            "labels": [m["word"] for m in chart_movers],
            "datasets": [
                {
                    "label": "Keyness G² (+ Rose Post-2021 / − Fell from 2014–21)",
                    "data": [m["keyness_g2"] for m in chart_movers],
                    "backgroundColor": [
                        "#B46A72" if m["keyness_g2"] >= 0 else "#2D3A47" for m in chart_movers
                    ],
                }
            ],
        },
    }
    out_dir = nlp_dir(data_dir)
    (out_dir / "keyness_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info(
        "Keyness & collocations complete: %d rising, %d falling, %d collocations.",
        len(rising_words),
        len(falling_words),
        len(top_collocations),
    )
    return summary


def load_keyness_summary(data_dir: Path = DEFAULT_DATA_DIR) -> Optional[Dict[str, Any]]:
    path = nlp_dir(data_dir) / "keyness_summary.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
