"""Validation helpers (Claude-owned): agreement between labelers, accuracy with bootstrap CIs, confusion matrices, calibration.

Used for expert-labelled samples (framing/tone, topics, NER links, event dedup, red-team verdicts). Pure numpy/pandas.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd


def cohen_kappa(a: Sequence[Any], b: Sequence[Any]) -> float:
    a, b = list(a), list(b)
    if len(a) != len(b) or not a:
        raise ValueError("label lists must have the same non-zero length")
    labels = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum((ca[l] / n) * (cb[l] / n) for l in labels)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def krippendorff_alpha_nominal(ratings: Sequence[Sequence[Optional[Any]]]) -> float:
    """ratings[item][rater] with None for missing. Nominal-data alpha (works for >2 raters and gaps)."""
    items = [[r for r in row if r is not None] for row in ratings]
    items = [row for row in items if len(row) >= 2]
    if not items:
        raise ValueError("need at least one item rated by two raters")
    labels = sorted({r for row in items for r in row}, key=str)
    idx = {l: i for i, l in enumerate(labels)}
    o = np.zeros((len(labels), len(labels)))
    for row in items:
        m = len(row)
        c = Counter(row)
        for l1, n1 in c.items():
            for l2, n2 in c.items():
                o[idx[l1], idx[l2]] += (n1 * (n2 - (1 if l1 == l2 else 0))) / (m - 1)
    n_total = o.sum()
    nc = o.sum(axis=1)
    do = (n_total - np.trace(o)) / n_total
    de = (n_total ** 2 - (nc ** 2).sum()) / (n_total * (n_total - 1))
    return 1.0 if de == 0 else 1.0 - do / de


def bootstrap_ci(values: Sequence[float], stat=np.mean, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> Dict[str, float]:
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    boots = np.array([stat(rng.choice(x, size=len(x), replace=True)) for _ in range(n_boot)])
    return {"estimate": float(stat(x)), "lo": float(np.quantile(boots, alpha / 2)), "hi": float(np.quantile(boots, 1 - alpha / 2)), "n": int(len(x))}


def wilson_interval(successes: int, n: int, z: float = 1.96) -> Dict[str, float]:
    """Proportion CI that stays sane at 0%/100% and small n (use this for 'refused 11/11')."""
    if n == 0:
        return {"estimate": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return {"estimate": p, "lo": float(centre - half), "hi": float(centre + half), "n": n}


def classification_report(y_true: Sequence[Any], y_pred: Sequence[Any]) -> Dict[str, Any]:
    labels = sorted(set(y_true) | set(y_pred), key=str)
    cm = pd.crosstab(pd.Series(list(y_true), name="true"), pd.Series(list(y_pred), name="pred")).reindex(index=labels, columns=labels, fill_value=0)
    per = {}
    for l in labels:
        tp = int(cm.loc[l, l])
        fp = int(cm[l].sum() - tp)
        fn = int(cm.loc[l].sum() - tp)
        prec = tp / (tp + fp) if tp + fp else float("nan")
        rec = tp / (tp + fn) if tp + fn else float("nan")
        f1 = 2 * prec * rec / (prec + rec) if prec and rec and not np.isnan(prec) and not np.isnan(rec) else float("nan")
        per[str(l)] = {"precision": prec, "recall": rec, "f1": f1, "support": int(cm.loc[l].sum())}
    acc = float(np.trace(cm.values) / cm.values.sum())
    return {"accuracy": acc, "accuracy_ci": wilson_interval(int(np.trace(cm.values)), int(cm.values.sum())), "per_class": per,
            "macro_f1": float(np.nanmean([v["f1"] for v in per.values()])), "confusion_matrix": cm.to_dict()}


def expected_calibration_error(probs: Sequence[float], correct: Sequence[int], n_bins: int = 10) -> Dict[str, Any]:
    p, c = np.asarray(probs, dtype=float), np.asarray(correct, dtype=float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece, rows = 0.0, []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.any():
            gap = abs(p[m].mean() - c[m].mean())
            ece += gap * m.mean()
            rows.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": int(m.sum()), "mean_conf": float(p[m].mean()), "accuracy": float(c[m].mean())})
    return {"ece": float(ece), "bins": rows}


def best_threshold(scores_pos: Sequence[float], scores_neg: Sequence[float], max_false_refusal: float = 0.05) -> Dict[str, float]:
    """Pick an abstain threshold on dev data: maximise refusal of unanswerable (neg) while refusing <= max_false_refusal of answerable (pos).

    Answer when score >= threshold. Use dev-set scores here and report on a separate test set."""
    pos, neg = np.sort(np.asarray(scores_pos, float)), np.asarray(scores_neg, float)
    cut = pos[int(np.floor(max_false_refusal * len(pos)))] if len(pos) else -np.inf
    return {"threshold": float(cut), "false_refusal": float((pos < cut).mean()) if len(pos) else 0.0, "unanswerable_refused": float((neg < cut).mean()) if len(neg) else 0.0}
