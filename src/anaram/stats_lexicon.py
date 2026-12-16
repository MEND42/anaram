"""Corpus evidence for the Afghan-vs-Iranian Persian word list (Claude-owned module).

For every pair in `anaram.lexicon.LEXICAL_PAIRS` this counts how many archived articles use each form (whole-word match),
per outlet and year, then classifies the pair so the dialect critic only flags forms that the corpus itself marks as
Iranian (rare in these outlets), instead of flagging words Afghan newspapers use all the time.

Outputs -> data/analysis/lexicon_evidence/: pair_frequencies.parquet, pair_summary.parquet, proposed_critic_markers.json,
summary.json, meta.json
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any, Dict, List

import duckdb
import pandas as pd

from anaram.analytics import _dedup_articles_sql
from anaram.config import DEFAULT_DATA_DIR
from anaram.lexicon import LEXICAL_PAIRS, LexicalPair

MIN_ARTICLES = 30          # below this combined usage the pair has too little evidence
AFGHAN_DOMINANT = 0.70     # Afghan form share >= 0.70 -> Iranian form is a corpus-confirmed marker
IRANIAN_DOMINANT = 0.30    # Afghan form share < 0.30 -> the "Afghan" replacement is rare in these outlets


def _vocab(pairs: List[LexicalPair]) -> List[str]:
    words = set()
    for p in pairs:
        words.add(p.iranian)
        words.add(p.afghan)
    return sorted(w for w in words if " " not in w)


def count_forms(data_dir: Path, words: List[str]) -> pd.DataFrame:
    """Articles per (outlet, year, word) containing the word as a whole token (ZWNJ counts as part of the word)."""
    lit = "[" + ",".join("'" + w.replace("'", "''") + "'" for w in words) + "]"
    sql = f"""
    WITH a AS ({_dedup_articles_sql(data_dir)}),
    t AS (
        SELECT outlet, year, article_id,
               unnest(list_distinct(list_filter(string_split_regex(title_norm || ' ' || body_norm, '[^\\pL\\x{{200c}}]+'),
                                                x -> list_contains({lit}, x)))) AS word
        FROM a WHERE year BETWEEN 2014 AND 2026
    )
    SELECT outlet, year, word, COUNT(*) AS n_articles FROM t GROUP BY ALL
    """
    return duckdb.connect().execute(sql).df()


def classify(af_share: float, total: int) -> str:
    if total < MIN_ARTICLES:
        return "insufficient_evidence"
    if af_share >= AFGHAN_DOMINANT:
        return "afghan_dominant"
    if af_share < IRANIAN_DOMINANT:
        return "iranian_dominant"
    return "mixed"


def run_lexicon_evidence(data_dir: Path = DEFAULT_DATA_DIR, out_name: str = "lexicon_evidence") -> Dict[str, Any]:
    out_dir = data_dir / "analysis" / out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = list(LEXICAL_PAIRS)
    words = _vocab(pairs)
    counts = count_forms(data_dir, words)
    counts.to_parquet(out_dir / "pair_frequencies.parquet", index=False)
    main = counts[counts.outlet.isin(["etilaatroz", "hashte_subh"])]
    by_word = main.groupby("word")["n_articles"].sum().to_dict()
    by_word_outlet = main.groupby(["outlet", "word"])["n_articles"].sum().to_dict()

    rows = []
    for p in pairs:
        ir, af = by_word.get(p.iranian, 0), by_word.get(p.afghan, 0)
        tot = ir + af
        share = af / tot if tot else float("nan")
        per_outlet = {}
        for o in ("etilaatroz", "hashte_subh"):
            i2, a2 = by_word_outlet.get((o, p.iranian), 0), by_word_outlet.get((o, p.afghan), 0)
            per_outlet[o] = round(a2 / (i2 + a2), 3) if (i2 + a2) else None
        rows.append(
            {
                "iranian": p.iranian, "afghan": p.afghan, "category": p.category, "gloss_en": p.gloss_en,
                "strict_check_now": p.strict_check, "iranian_articles": ir, "afghan_articles": af,
                "afghan_share": None if tot == 0 else round(share, 3),
                "afghan_share_etilaatroz": per_outlet["etilaatroz"], "afghan_share_hashte_subh": per_outlet["hashte_subh"],
                "verdict": classify(share if tot else 0.0, tot),
            }
        )
    summ = pd.DataFrame(rows)
    # recommendation for the critic
    def rec(r: pd.Series) -> str:
        if r.verdict == "afghan_dominant":
            return "flag"
        if r.verdict == "insufficient_evidence":
            return "keep_if_strict_else_skip"
        return "do_not_flag"
    summ["critic_recommendation"] = summ.apply(rec, axis=1)
    summ.to_parquet(out_dir / "pair_summary.parquet", index=False)

    flag = summ[(summ.critic_recommendation == "flag") & summ.strict_check_now]
    dont = summ[(summ.critic_recommendation == "do_not_flag") & summ.strict_check_now]
    proposed = {
        "flag_iranian_forms": {r.iranian: r.afghan for r in flag.itertuples()},
        "do_not_flag": {r.iranian: {"afghan": r.afghan, "afghan_share": r.afghan_share, "verdict": r.verdict} for r in dont.itertuples()},
        "rule": f"flag only when the Afghan form accounts for >= {AFGHAN_DOMINANT:.0%} of article-level usage in Etilaatroz + Hasht-e Subh and the pair has >= {MIN_ARTICLES} articles",
    }
    (out_dir / "proposed_critic_markers.json").write_text(json.dumps(proposed, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        "pairs": len(summ),
        "verdict_counts": summ.verdict.value_counts().to_dict(),
        "currently_flagged_strict_pairs": int(summ.strict_check_now.sum()),
        "would_still_flag": int(len(flag)),
        "would_stop_flagging": int(len(dont)),
        "stop_flagging_examples": [
            {"iranian": r.iranian, "afghan": r.afghan, "afghan_share": r.afghan_share, "iranian_articles": r.iranian_articles, "afghan_articles": r.afghan_articles}
            for r in dont.sort_values("iranian_articles", ascending=False).head(15).itertuples()
        ],
        "afghan_markers_examples": [
            {"iranian": r.iranian, "afghan": r.afghan, "afghan_share": r.afghan_share, "iranian_articles": r.iranian_articles, "afghan_articles": r.afghan_articles}
            for r in flag.sort_values("afghan_articles", ascending=False).head(15).itertuples()
        ],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    meta = {
        "name": out_name, "owner": "claude",
        "method": "Whole-token article counts per form (title+body, deduplicated, 2014–2026) for each LEXICAL_PAIR; Afghan share = afghan/(afghan+iranian) over Etilaatroz + Hasht-e Subh",
        "parameters": {"min_articles": MIN_ARTICLES, "afghan_dominant": AFGHAN_DOMINANT, "iranian_dominant": IRANIAN_DOMINANT},
        "n_articles": int(counts.groupby("outlet")["n_articles"].sum().sum()), "date_range": {"min": "2014-01-01", "max": "2026-12-31"},
        "validation_status": "internal",
        "limits_note": "Counts are articles containing the form (not tokens); polysemous or multi-word forms are skipped; semantic equivalence of pairs (e.g. bomb-planting vs mine-planting) is not verified here.",
        "generated_at": dt.datetime.utcnow().isoformat() + "Z",
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run_lexicon_evidence(), ensure_ascii=False, indent=2))
