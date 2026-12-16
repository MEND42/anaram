#!/usr/bin/env python3
"""Stratified 2014-2026 Afghan-only corpus expansion (+80K+ articles, >=500/month, ~10+/day).

Priority order:
  1. Etilaatroz + Hasht-e Subh (8am) — parallel WordPress REST APIs (3 ten-day slices/month, domestic Afghan only)
  2. TOLOnews -> Pajhwok -> BBC Persian -> Radio Azadi -> Afghanistan International (Wayback balanced fill)
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import logging
from pathlib import Path
import time

import duckdb

from anaram.config import DEFAULT_DATA_DIR
from anaram.wp_miner import mine_wordpress_stratified

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("mine_80k")


def run_wave_1_wp(data_dir: Path, target_per_month: int = 380) -> dict:
    """Mine Etilaatroz and Hasht-e Subh in parallel across all 156 months (2014-2026)."""
    t0 = time.time()
    results = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = {
            pool.submit(
                mine_wordpress_stratified,
                outlet=outlet,
                start_year=2014,
                end_year=2026,
                target_per_month=target_per_month,
                min_per_day_slice=120,
                min_words=40,
                afghan_only=True,
                delay_seconds=0.10,
                data_dir=data_dir,
            ): outlet
            for outlet in ("etilaatroz", "hashte_subh")
        }
        for fut in as_completed(futs):
            outlet = futs[fut]
            res = fut.result()
            results[outlet] = res
            logger.info("FINISHED %s: total=%d (+%d new)", outlet, res["total_articles"], res["new_articles"])
    logger.info("Wave 1 (Etilaatroz + 8am) finished in %.1f min", (time.time() - t0) / 60.0)
    return results


def summarize_corpus(data_dir: Path) -> dict:
    con = duckdb.connect()
    glob = str(data_dir / "articles" / "**" / "*.parquet")
    cte = f"""
    WITH dedup AS (
      SELECT article_id, outlet, year, published_date_gregorian, substr(published_date_gregorian,1,7) AS ym
      FROM read_parquet('{glob}', union_by_name=true, hive_partitioning=false)
      QUALIFY ROW_NUMBER() OVER (PARTITION BY original_url ORDER BY wayback_timestamp ASC) = 1
          AND ROW_NUMBER() OVER (PARTITION BY content_hash ORDER BY wayback_timestamp ASC) = 1
    )
    """
    total = int(con.execute(cte + "SELECT COUNT(*) FROM dedup").fetchone()[0])
    by_outlet = [
        {"outlet": r[0], "articles": int(r[1]), "months": int(r[2])}
        for r in con.execute(cte + "SELECT outlet, COUNT(*), COUNT(DISTINCT ym) FROM dedup GROUP BY outlet ORDER BY COUNT(*) DESC").fetchall()
    ]
    by_year = [
        {"year": int(r[0]), "articles": int(r[1]), "months": int(r[2]), "days": int(r[3])}
        for r in con.execute(
            cte + "SELECT year, COUNT(*), COUNT(DISTINCT ym), COUNT(DISTINCT published_date_gregorian) FROM dedup WHERE year BETWEEN 2014 AND 2026 GROUP BY year ORDER BY year"
        ).fetchall()
    ]
    key_months = {}
    for ym in ("2016-03", "2018-05", "2018-06", "2018-07", "2018-08", "2019-07", "2020-12"):
        key_months[ym] = int(con.execute(cte + f"SELECT COUNT(*) FROM dedup WHERE ym = '{ym}'").fetchone()[0])
    return {"total_unique_articles": total, "by_outlet": by_outlet, "by_year": by_year, "key_months": key_months}


if __name__ == "__main__":
    data_dir = Path("/Users/gandom/.gemini/antigravity/scratch/anaram/data")
    wave1 = run_wave_1_wp(data_dir=data_dir, target_per_month=380)
    summary = summarize_corpus(data_dir=data_dir)
    out = {"wave1": wave1, "summary": summary}
    print("\n=== CORPUS EXPANSION SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    (data_dir / "mining_80k_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
