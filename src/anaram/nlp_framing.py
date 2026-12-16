from __future__ import annotations

import json
import logging
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

from anaram.analytics import CHART_COLORS, OUTLET_LABELS
from anaram.config import DEFAULT_DATA_DIR
from anaram.nlp_common import (
    compute_article_embeddings,
    load_dedup_articles_df,
    nlp_dir,
)

logger = logging.getLogger(__name__)

FRAMING_META: Dict[str, Dict[str, str]] = {
    "security": {"en": "Security & Conflict", "fa": "امنیت و درگیری", "color": "#2D3A47"},
    "rights": {"en": "Rights, Women & Press", "fa": "حقوق بشر، زنان و رسانه", "color": "#B46A72"},
    "economy": {"en": "Economy & Livelihoods", "fa": "اقتصاد، معیشت و تجارت", "color": "#A8B58A"},
    "diplomacy_governance": {"en": "Governance & Diplomacy", "fa": "حکومتداری و دیپلماسی", "color": "#A9B7C6"},
    "humanitarian_society": {"en": "Humanitarian & Culture", "fa": "بشردوستانه، صحت و فرهنگ", "color": "#E39AA8"},
}

TONE_META: Dict[str, Dict[str, str]] = {
    "alarm_crisis": {"en": "Crisis / Alarm", "fa": "بحران و هشدار", "color": "#8D4951"},
    "critical_rights": {"en": "Critical / Accountability", "fa": "انتقادی و مطالبه‌گر", "color": "#B46A72"},
    "neutral_wire": {"en": "Neutral / Factual Wire", "fa": "خبری و بی‌طرف", "color": "#A9B7C6"},
    "constructive": {"en": "Constructive / Positive", "fa": "سازنده و مثبت", "color": "#7C8F67"},
}

# High-precision weak-supervision lexical anchor cues used only to bootstrap seed training examples
# when an LLM-labelled gold sample (data/nlp/framing_gold_sample.jsonl) is not yet provided.
# The trained LogisticRegression generalizes across the dense embedding space for all 22.4K articles.
_FRAMING_ANCHORS: Dict[str, re.Pattern] = {
    "security": re.compile(
        r"(انفجار|حمله\s*انتحاری|تلفات|کشته\s*و\s*زخمی|عملیات\s*نظامی|درگیری\s*مسلحانه|ماین\s*کنار\s*جاده|داعش|تروریستی|اختطاف|ترور|حمله\s*مسلحانه)"
    ),
    "rights": re.compile(
        r"(حقوق\s*بشر|حقوق\s*زنان|ممنوعیت\s*تحصیل|آزادی\s*بیان|خبرنگاران|بازداشت\s*خودسرانه|شکنجه|آپارتاید\s*جنسیتی|تظاهرات\s*زنان|محدودیت\s*بر\s*زنان|جامعه\s*مدنی|مکاتب\s*دخترانه|پوهنتون\s*بر\s*روی\s*دختران)"
    ),
    "economy": re.compile(
        r"(اقتصاد|تجارت|صادرات|واردات|بانک\s*مرکزی|د\s*افغانستان\s*بانک|نرخ\s*دالر|افغانی|بازار|قیمت\s*مواد|بیکاری|فقر\s*اقتصادی|گمرک|سرمایه‌گذاری|بودجه|معادن|زراعت)"
    ),
    "diplomacy_governance": re.compile(
        r"(رئیس‌جمهور|انتخابات|کابینه|مذاکرات\s*صلح|توافق\s*دوحه|سازمان\s*ملل|شورای\s*امنیت|دیپلمات|سفارت|وزارت\s*خارجه|ولسی\s*جرگه|پارلمان|رسمیت\s*شناختن|نشست\s*دوحه|نماینده\s*ویژه)"
    ),
    "humanitarian_society": re.compile(
        r"(کمک‌های\s*بشردوستانه|زلزله|سیلاب|خشکسالی|سوءتغذیه|شفاخانه|واکسین|کرونا|بی‌جاشدگان|پناهجویان|فرهنگ|ادبیات|سینما|ورزش|کریکت|فوتبال|میراث\s*فرهنگی)"
    ),
}

_TONE_ANCHORS: Dict[str, re.Pattern] = {
    "alarm_crisis": re.compile(
        r"(فاجعه|بحران\s*شدید|کشته\s*شدند|خونین|هولناک|قحطی|تلفات\s*سنگین|سقوط|وحشت|فروپاشی|مرگبار|گسترده\s*کشته|اضطراری|هشدار\s*جدی|آواره\s*شدند)"
    ),
    "critical_rights": re.compile(
        r"(محکوم\s*کرد|نقض\s*حقوق|انتقاد\s*شدید|نگرانی\s*عمیق|فساد\s*اداری|سرکوب|سانسور|ممنوعیت|غیرقانونی|تبعیض|بی‌عدالتی|اعتراض\s*کردند|واکنش\s*تند|خواستار\s*پاسخگویی)"
    ),
    "constructive": re.compile(
        r"(افتتاح\s*شد|به\s*بهره‌برداری|افزایش\s*یافت|توسعه|پیشرفت|موفقیت|پیروزی|قهرمان|بازسازی|توافق\s*شد|حمایت\s*مالی|کمک\s*توزیع|رونق|دستاورد|مدال\s*طلا|امیدواری)"
    ),
    "neutral_wire": re.compile(
        r"(خبرنامه|اعلامیه|دیدار\s*و\s*گفت‌وگو|سفر\s*کرد|نشست\s*خبری|برگزار\s*شد|گزارش\s*داد|اعلام\s*کرد|تایید\s*کرد|اظهار\s*داشت|در\s*پیامی)"
    ),
}


def _bootstrap_seed_labels(
    texts: List[str],
    anchors: Dict[str, re.Pattern],
    min_margin: int = 1,
) -> Tuple[List[int], List[str]]:
    """Select high-confidence unambiguous seed articles where one class clearly dominates."""
    idxs: List[int] = []
    labels: List[str] = []
    keys = list(anchors.keys())
    for i, text in enumerate(texts):
        counts = [(k, len(anchors[k].findall(text))) for k in keys]
        counts.sort(key=lambda kv: kv[1], reverse=True)
        top_k, top_c = counts[0]
        second_c = counts[1][1] if len(counts) > 1 else 0
        if top_c >= 2 and (top_c - second_c) >= min_margin:
            idxs.append(i)
            labels.append(top_k)
    # Fallback for tiny corpora: relax to top_c >= 1
    if len(set(labels)) < 2:
        idxs, labels = [], []
        for i, text in enumerate(texts):
            counts = [(k, len(anchors[k].findall(text))) for k in keys]
            counts.sort(key=lambda kv: kv[1], reverse=True)
            if counts[0][1] >= 1:
                idxs.append(i)
                labels.append(counts[0][0])
    return idxs, labels


def _load_gold_sample(data_dir: Path) -> Dict[str, Dict[str, str]]:
    """Optionally load LLM-labelled or human-verified gold sample (data/nlp/framing_gold_sample.jsonl)."""
    path = nlp_dir(data_dir) / "framing_gold_sample.jsonl"
    if not path.exists():
        return {}
    out: Dict[str, Dict[str, str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            aid = str(obj.get("article_id", ""))
            if aid:
                out[aid] = obj
        except json.JSONDecodeError:
            continue
    return out


def label_framing_sample_with_llm(
    data_dir: Path = DEFAULT_DATA_DIR,
    sample_size: int = 200,
    seed: int = 42,
) -> Dict[str, Any]:
    """Use configured OpenAI-compatible/fine-tuned LLM to label a stratified sample for teacher-student training."""
    from anaram.graph import _call_openai_compatible_llm

    df = load_dedup_articles_df(data_dir=data_dir)
    if df.empty:
        return {"labelled": 0}
    sampled = df.sample(n=min(sample_size, len(df)), random_state=seed)
    sys_prompt = (
        "You are an expert Afghan Persian media analyst. Classify the article's primary framing into one of: "
        "[security, rights, economy, diplomacy_governance, humanitarian_society] and its tone into one of: "
        "[alarm_crisis, critical_rights, neutral_wire, constructive]. "
        "Reply ONLY with JSON: {\"framing\": \"...\", \"tone\": \"...\"}."
    )
    out_path = nlp_dir(data_dir) / "framing_gold_sample.jsonl"
    records = []
    for _, row in sampled.iterrows():
        user_p = f"Title: {row['title_norm']}\nExcerpt: {str(row['body_norm'])[:900]}"
        resp = _call_openai_compatible_llm(sys_prompt, user_p)
        if not resp:
            break
        m = re.search(r"\{.*\}", resp, re.DOTALL)
        if not m:
            continue
        try:
            parsed = json.loads(m.group(0))
            if parsed.get("framing") in FRAMING_META and parsed.get("tone") in TONE_META:
                records.append(
                    {
                        "article_id": str(row["article_id"]),
                        "framing": parsed["framing"],
                        "tone": parsed["tone"],
                    }
                )
        except json.JSONDecodeError:
            continue
    if records:
        with out_path.open("w", encoding="utf-8") as fh:
            for r in records:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"labelled": len(records), "path": str(out_path)}


def _train_and_predict(
    X: np.ndarray,
    seed_idxs: List[int],
    seed_labels: List[str],
    default_label: str,
) -> Tuple[List[str], List[float], Dict[str, Any]]:
    """Train a calibrated LogisticRegression on article embeddings and predict all articles."""
    unique_classes = sorted(set(seed_labels))
    if len(unique_classes) < 2 or len(seed_idxs) < 6:
        return [default_label] * len(X), [0.5] * len(X), {"cv_accuracy": None, "train_samples": len(seed_idxs)}

    # Cap per-class training examples so classes stay balanced (max 800 per class -> fast & unbiased)
    rng = np.random.default_rng(42)
    bal_idxs: List[int] = []
    bal_labels: List[str] = []
    for cls in unique_classes:
        cls_pos = [seed_idxs[i] for i, lbl in enumerate(seed_labels) if lbl == cls]
        if len(cls_pos) > 800:
            cls_pos = rng.choice(cls_pos, size=800, replace=False).tolist()
        bal_idxs.extend(cls_pos)
        bal_labels.extend([cls] * len(cls_pos))

    X_train = X[bal_idxs]
    y_train = np.array(bal_labels)

    clf = LogisticRegression(
        C=2.0,
        max_iter=400,
        class_weight="balanced",
        random_state=42,
    )
    cv_acc: Optional[float] = None
    min_class_count = min(int(np.sum(y_train == c)) for c in unique_classes)
    if min_class_count >= 5:
        n_splits = min(5, min_class_count)
        scores = cross_val_score(clf, X_train, y_train, cv=n_splits, scoring="accuracy")
        cv_acc = round(float(scores.mean()), 4)

    clf.fit(X_train, y_train)
    probs = clf.predict_proba(X)
    best_i = np.argmax(probs, axis=1)
    classes = list(clf.classes_)
    preds = [str(classes[i]) for i in best_i]
    confs = [round(float(probs[row, i]), 4) for row, i in enumerate(best_i)]
    return preds, confs, {
        "cv_accuracy": cv_acc,
        "train_samples": len(bal_idxs),
        "classes": classes,
    }


def build_sentiment_and_framing(data_dir: Path = DEFAULT_DATA_DIR) -> Dict[str, Any]:
    """Train lightweight embedding classifiers for editorial framing & tone, classify all articles, and compare outlets & eras.

    Uses LLM-labelled gold samples (data/nlp/framing_gold_sample.jsonl) when available,
    otherwise bootstraps balanced weak-supervision seed anchors and generalizes across the
    dense article embeddings with regularized LogisticRegression.
    """
    df = load_dedup_articles_df(data_dir=data_dir)
    if df.empty:
        raise ValueError("No articles found for framing & tone classification.")

    article_ids = df["article_id"].tolist()
    _, X = compute_article_embeddings(data_dir=data_dir, article_ids=article_ids)
    texts = [
        f"{t} {t} {str(b)[:1800]}"
        for t, b in zip(df["title_norm"].fillna("").tolist(), df["body_norm"].fillna("").tolist())
    ]

    gold = _load_gold_sample(data_dir)
    supervision_source = "weak_anchor_bootstrapped_embedding_classifier"
    if len(gold) >= 30:
        f_idxs, f_lbls, t_idxs, t_lbls = [], [], [], []
        for idx, aid in enumerate(article_ids):
            rec = gold.get(str(aid))
            if not rec:
                continue
            if rec.get("framing") in FRAMING_META:
                f_idxs.append(idx)
                f_lbls.append(rec["framing"])
            if rec.get("tone") in TONE_META:
                t_idxs.append(idx)
                t_lbls.append(rec["tone"])
        supervision_source = f"llm_gold_sample_distilled_classifier(n={len(gold)})"
    else:
        f_idxs, f_lbls = _bootstrap_seed_labels(texts, _FRAMING_ANCHORS, min_margin=1)
        t_idxs, t_lbls = _bootstrap_seed_labels(texts, _TONE_ANCHORS, min_margin=1)

    framing_preds, framing_confs, framing_eval = _train_and_predict(X, f_idxs, f_lbls, "diplomacy_governance")
    tone_preds, tone_confs, tone_eval = _train_and_predict(X, t_idxs, t_lbls, "neutral_wire")

    df["framing"] = framing_preds
    df["framing_conf"] = framing_confs
    df["tone"] = tone_preds
    df["tone_conf"] = tone_confs

    # Save article-level classifications
    out_dir = nlp_dir(data_dir)
    pq.write_table(
        pa.Table.from_pydict(
            {
                "article_id": df["article_id"].astype(str).tolist(),
                "outlet": df["outlet"].astype(str).tolist(),
                "year": df["year"].astype(int).tolist(),
                "era": df["era"].astype(str).tolist(),
                "framing": framing_preds,
                "framing_conf": framing_confs,
                "tone": tone_preds,
                "tone_conf": tone_confs,
            }
        ),
        out_dir / "article_framing.parquet",
        compression="zstd",
    )

    framing_keys = list(FRAMING_META.keys())
    tone_keys = list(TONE_META.keys())

    # Aggregate by outlet (overall + pre_2021 + post_2021)
    by_outlet = []
    for o_key, grp in df.groupby("outlet"):
        n_o = len(grp)
        pre_g = grp[grp["era"] == "pre_2021"]
        post_g = grp[grp["era"] == "post_2021"]

        f_pct = {k: round(100.0 * float((grp["framing"] == k).sum()) / max(1, n_o), 1) for k in framing_keys}
        t_pct = {k: round(100.0 * float((grp["tone"] == k).sum()) / max(1, n_o), 1) for k in tone_keys}

        f_pre = {k: round(100.0 * float((pre_g["framing"] == k).sum()) / max(1, len(pre_g)), 1) for k in framing_keys} if len(pre_g) else None
        f_post = {k: round(100.0 * float((post_g["framing"] == k).sum()) / max(1, len(post_g)), 1) for k in framing_keys} if len(post_g) else None
        t_pre = {k: round(100.0 * float((pre_g["tone"] == k).sum()) / max(1, len(pre_g)), 1) for k in tone_keys} if len(pre_g) else None
        t_post = {k: round(100.0 * float((post_g["tone"] == k).sum()) / max(1, len(post_g)), 1) for k in tone_keys} if len(post_g) else None

        by_outlet.append(
            {
                "outlet": str(o_key),
                "label_en": OUTLET_LABELS.get(str(o_key), (str(o_key), str(o_key)))[0],
                "label_fa": OUTLET_LABELS.get(str(o_key), (str(o_key), str(o_key)))[1],
                "articles": int(n_o),
                "pre_2021_articles": int(len(pre_g)),
                "post_2021_articles": int(len(post_g)),
                "framing_pct": f_pct,
                "tone_pct": t_pct,
                "framing_pre_2021": f_pre,
                "framing_post_2021": f_post,
                "tone_pre_2021": t_pre,
                "tone_post_2021": t_post,
            }
        )
    by_outlet.sort(key=lambda x: x["articles"], reverse=True)

    # Era-level totals
    era_summary = {}
    for era_key in ("pre_2021", "post_2021"):
        eg = df[df["era"] == era_key]
        n_e = max(1, len(eg))
        era_summary[era_key] = {
            "articles": int(len(eg)),
            "framing_pct": {k: round(100.0 * float((eg["framing"] == k).sum()) / n_e, 1) for k in framing_keys},
            "tone_pct": {k: round(100.0 * float((eg["tone"] == k).sum()) / n_e, 1) for k in tone_keys},
        }

    # Yearly evolution of framing & tone
    years = sorted(int(y) for y in df["year"].dropna().unique().tolist() if 2014 <= int(y) <= 2026)
    yearly_framing = {k: [] for k in framing_keys}
    yearly_tone = {k: [] for k in tone_keys}
    for y in years:
        yg = df[df["year"] == y]
        n_y = max(1, len(yg))
        for k in framing_keys:
            yearly_framing[k].append(round(100.0 * float((yg["framing"] == k).sum()) / n_y, 1))
        for k in tone_keys:
            yearly_tone[k].append(round(100.0 * float((yg["tone"] == k).sum()) / n_y, 1))

    summary = {
        "supervision": supervision_source,
        "total_articles": int(len(df)),
        "framing_model": framing_eval,
        "tone_model": tone_eval,
        "framing_labels": FRAMING_META,
        "tone_labels": TONE_META,
        "by_outlet": by_outlet,
        "by_era": era_summary,
        "years": years,
        "chart_outlet_framing": {
            "type": "bar",
            "title": "Editorial Framing Mix by Outlet (%)",
            "title_fa": "سهم چارچوب‌های خبری (امنیت، حقوق، اقتصاد، دیپلماسی) به تفکیک رسانه",
            "labels": [o["label_fa"] for o in by_outlet],
            "datasets": [
                {
                    "label": f"{FRAMING_META[k]['fa']} ({FRAMING_META[k]['en']})",
                    "data": [o["framing_pct"][k] for o in by_outlet],
                    "backgroundColor": FRAMING_META[k]["color"],
                }
                for k in framing_keys
            ],
        },
        "chart_outlet_tone": {
            "type": "bar",
            "title": "Editorial Tone & Stance by Outlet (%)",
            "title_fa": "لحن و رویکرد خبری رسانه‌ها (بحران، انتقادی، بی‌طرف، سازنده)",
            "labels": [o["label_fa"] for o in by_outlet],
            "datasets": [
                {
                    "label": f"{TONE_META[k]['fa']} ({TONE_META[k]['en']})",
                    "data": [o["tone_pct"][k] for o in by_outlet],
                    "backgroundColor": TONE_META[k]["color"],
                }
                for k in tone_keys
            ],
        },
        "chart_era_framing": {
            "type": "bar",
            "title": "Editorial Framing Shift: 2014–2021 vs. Post-Aug 2021 (%)",
            "title_fa": "مقایسه چارچوب‌های خبری پیش و پس از اگست ۲۰۲۱ (٪)",
            "labels": [FRAMING_META[k]["fa"] for k in framing_keys],
            "datasets": [
                {
                    "label": "2014–2021 (Republic Era)",
                    "data": [era_summary["pre_2021"]["framing_pct"][k] for k in framing_keys],
                    "backgroundColor": "#2D3A47",
                },
                {
                    "label": "2021–2026 (Post-Aug 2021)",
                    "data": [era_summary["post_2021"]["framing_pct"][k] for k in framing_keys],
                    "backgroundColor": "#B46A72",
                },
            ],
        },
        "chart_yearly_tone": {
            "type": "line",
            "title": "Editorial Tone Trajectory Across Afghanistan’s Persian-language Media (2014–2026)",
            "title_fa": "روند تغییر لحن خبری رسانه‌های فارسی افغانستان (۲۰۱۴ تا ۲۰۲۶)",
            "labels": [str(y) for y in years],
            "datasets": [
                {
                    "label": TONE_META[k]["fa"],
                    "data": yearly_tone[k],
                    "borderColor": TONE_META[k]["color"],
                    "backgroundColor": "transparent",
                    "tension": 0.3,
                }
                for k in tone_keys
            ],
        },
    }
    (out_dir / "framing_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info(
        "Framing & tone classification complete (framing CV=%s, tone CV=%s).",
        framing_eval.get("cv_accuracy"),
        tone_eval.get("cv_accuracy"),
    )
    return summary


def load_framing_summary(data_dir: Path = DEFAULT_DATA_DIR) -> Optional[Dict[str, Any]]:
    path = nlp_dir(data_dir) / "framing_summary.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
