"""Deterministic corpus split and version record.

* ``used_in_ft_v1``  - article appeared in the first fine-tuning export (CPT/SFT/DPO).
* ``split=heldout``  - never trained on, in any run. Evaluation questions and expert label tasks come only from here.
* ``split=train``    - everything else.

Outputs: data/splits/articles_split.parquet, data/splits/heldout_ids.json, data/corpus_versions.json
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Set

import duckdb
import pandas as pd

from anaram.config import DEFAULT_DATA_DIR

HELDOUT_TARGET = 2500
SALT = "anaram-heldout-v1"


def _ids_in_jsonl(paths: Iterable[Path]) -> Set[str]:
    ids: Set[str] = set()
    for p in paths:
        with p.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    aid = rec.get("article_id") or rec.get("id")
                    if aid:
                        ids.add(str(aid))
    return ids


def _rank(article_id: str) -> str:
    return hashlib.sha256(f"{SALT}:{article_id}".encode()).hexdigest()


def load_heldout_ids(data_dir: Path = DEFAULT_DATA_DIR) -> Set[str]:
    p = data_dir / "splits" / "heldout_ids.json"
    return set(json.loads(p.read_text(encoding="utf-8"))) if p.exists() else set()


def build_splits(data_dir: Path = DEFAULT_DATA_DIR, target: int = HELDOUT_TARGET) -> Dict[str, Any]:
    from anaram.analytics import _dedup_articles_sql

    out = data_dir / "splits"
    out.mkdir(parents=True, exist_ok=True)
    df = duckdb.connect().execute(
        f"SELECT article_id, outlet, year, published_date_gregorian AS dt, word_count, title_norm FROM ({_dedup_articles_sql(data_dir)})"
    ).df()
    df = df.drop_duplicates("article_id")
    # v1 = the Dec-2026 export; only files that carry article ids count
    v1 = _ids_in_jsonl(sorted((data_dir / "training").glob("shahmama_dari_*.jsonl")))
    df["used_in_ft_v1"] = df["article_id"].isin(v1)

    # near-duplicates must not straddle the split: repeated titles and syndication clusters are never held out
    blocked = set(df.loc[df["title_norm"].duplicated(keep=False), "article_id"])
    syn = data_dir / "analysis" / "syndication" / "syndication_clusters.parquet"
    if syn.exists():
        s = pd.read_parquet(syn)
        if "article_id" in s.columns:
            blocked |= set(s["article_id"])
        elif "article_ids_json" in s.columns:
            blocked |= {a for js in s["article_ids_json"] for a in json.loads(js)}

    prior = load_heldout_ids(data_dir)  # held-out membership is permanent once assigned
    ok = (~df["used_in_ft_v1"]) & (~df["article_id"].isin(blocked)) & (df["word_count"] >= 80) & df["year"].between(2014, 2026)
    pool = df[ok].copy()
    pool["rank"] = pool["article_id"].map(_rank)
    pool = pool.sort_values("rank")
    strata = pool.groupby(["outlet", "year"], sort=True)
    frac = target / max(1, len(pool))
    chosen = set(prior)
    if not prior:
        for _, g in strata:
            chosen |= set(g["article_id"].head(int(round(len(g) * frac))))
    df["split"] = df["article_id"].isin(chosen).map({True: "heldout", False: "train"})

    leaked = df[(df.split == "heldout") & df.used_in_ft_v1]
    if len(leaked):
        raise RuntimeError(f"{len(leaked)} held-out articles were used in fine-tune v1")
    df[["article_id", "outlet", "year", "dt", "used_in_ft_v1", "split"]].to_parquet(out / "articles_split.parquet", index=False)
    (out / "heldout_ids.json").write_text(json.dumps(sorted(chosen)), encoding="utf-8")

    def _sha(ids: Iterable[str]) -> str:
        return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()

    v = {
        "ft_v1": {"articles": len(v1), "sha256_of_ids": _sha(v1), "source": "data/training/shahmama_dari_{cpt,sft,dpo}.jsonl"},
        "archive_current": {"articles": int(len(df)), "sha256_of_ids": _sha(df["article_id"]), "generated_at": dt.datetime.utcnow().isoformat() + "Z"},
        "heldout": {"articles": len(chosen), "sha256_of_ids": _sha(chosen), "salt": SALT},
    }
    (data_dir / "corpus_versions.json").write_text(json.dumps(v, indent=2), encoding="utf-8")
    return {"articles": len(df), "used_in_ft_v1": int(df.used_in_ft_v1.sum()), "heldout": len(chosen),
            "heldout_by_outlet": df[df.split == "heldout"].outlet.value_counts().to_dict(),
            "heldout_by_year": {int(k): int(n) for k, n in df[df.split == "heldout"].year.value_counts().sort_index().items()}}


if __name__ == "__main__":
    print(json.dumps(build_splits(), indent=2, ensure_ascii=False))
