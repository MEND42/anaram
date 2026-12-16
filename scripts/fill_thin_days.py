"""Collect what Etilaatroz and Hasht-e Subh published on days with fewer than 10 articles in the archive.

Reads data/manifests/thin_days.csv, uses the same cleaning rules as the rest of the archive, and writes to
data/staging/thin_days/outlet=<name>.parquet. Nothing reaches the live archive until the files are moved there.
"""
import csv
import logging
import sys
import time
from pathlib import Path

import duckdb
import httpx
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from anaram.extractor import ARTICLE_SCHEMA  # noqa: E402
from anaram.wp_miner import USER_AGENT, WP_OUTLET_ENDPOINTS, _fetch_wp_window  # noqa: E402

logging.basicConfig(level=logging.WARNING)
out = Path("data/staging/thin_days")
out.mkdir(parents=True, exist_ok=True)
rows = list(csv.DictReader(open("data/manifests/thin_days.csv")))
for o in ("hashte_subh", "etilaatroz"):
    cfg = WP_OUTLET_ENDPOINTS[o]
    have = duckdb.connect().execute("select original_url, content_hash from read_parquet('data/articles/**/*.parquet', union_by_name=true) where outlet=?", [o]).fetchall()
    urls, hashes, new = {h[0] for h in have}, {h[1] for h in have}, []
    todo = [r["day"] for r in rows if int(r[f"{o}_published"] or 0) > int(r[f"{o}_have"])]
    with httpx.Client(headers={"User-Agent": USER_AGENT, "Accept": "application/json"}, follow_redirects=True, timeout=40) as c:
        for i, d in enumerate(todo, 1):
            new += _fetch_wp_window(client=c, endpoint=cfg["url"], after_iso=f"{d}T00:00:00", before_iso=f"{d}T23:59:59", target_count=200, per_page=int(cfg["per_page"]), use_fields=bool(cfg["use_fields"]),
                                    categories_exclude=str(cfg.get("categories_exclude") or ""), outlet=o, seen_urls=urls, seen_hashes=hashes, min_words=40, afghan_only=True, delay_seconds=0.3, exclude_cat_ids=set(cfg.get("exclude_cat_ids") or ()))
            time.sleep(0.3)
            if i % 25 == 0 or i == len(todo):
                pq.write_table(pa.Table.from_pylist(new, schema=ARTICLE_SCHEMA), out / f"outlet={o}.parquet", compression="zstd")
                print(o, f"{i}/{len(todo)} days, {len(new)} new articles", flush=True)
