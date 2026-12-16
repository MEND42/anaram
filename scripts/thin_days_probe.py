"""How many articles did Etilaatroz and Hasht-e Subh publish on the days where the archive has fewer than 10?

Asks each newspaper's own public article list for a count only (no texts). Result: data/manifests/thin_days.csv
"""
import csv
import sys
import time
from pathlib import Path

import duckdb
import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from anaram.wp_miner import USER_AGENT, WP_OUTLET_ENDPOINTS  # noqa: E402

OUT = Path("data/manifests/thin_days.csv")
days = duckdb.connect().execute("""
  with a as (select distinct article_id, outlet, try_cast(published_date_gregorian[:10] as date) d from read_parquet('data/articles/**/*.parquet', union_by_name=true)),
       g as (select x::date d from generate_series(date '2014-01-01', current_date - 1, interval 1 day) t(x))
  select g.d, count(article_id) n, count(*) filter (where outlet='etilaatroz') e, count(*) filter (where outlet='hashte_subh') h from g left join a on a.d=g.d group by 1 having count(article_id) < 10 order by 1""").fetchall()
done = {r["day"] for r in csv.DictReader(OUT.open())} if OUT.exists() else set()
with OUT.open("a", newline="") as f, httpx.Client(headers={"User-Agent": USER_AGENT}, follow_redirects=True, timeout=30) as c:
    w = csv.writer(f)
    if not done:
        w.writerow(["day", "weekday", "archive", "etilaatroz_have", "hashte_subh_have", "etilaatroz_published", "hashte_subh_published"])
    for d, n, e, h in days:
        if str(d) in done:
            continue
        got = []
        for o in ("etilaatroz", "hashte_subh"):
            cfg, v = WP_OUTLET_ENDPOINTS[o], ""
            p = {"per_page": 1, "after": f"{d}T00:00:00", "before": f"{d}T23:59:59", "_fields": "id"}
            if cfg.get("categories_exclude"):
                p["categories_exclude"] = cfg["categories_exclude"]
            for k in range(4):
                try:
                    r = c.get(cfg["url"], params=p)
                    if r.status_code == 200:
                        v = r.headers.get("X-WP-Total", "")
                        break
                    time.sleep(3 * (k + 1))
                except httpx.HTTPError:
                    time.sleep(3 * (k + 1))
            got.append(v)
            time.sleep(0.25)
        w.writerow([d, d.strftime("%a"), n, e, h, *got])
        f.flush()
print("done", len(days))
