from __future__ import annotations

import datetime as dt
import html
import json
import logging
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Set

import httpx
from lxml import html as lxml_html
import pyarrow as pa
import pyarrow.parquet as pq

from anaram.config import DEFAULT_DATA_DIR
from anaram.extractor import ARTICLE_SCHEMA
from anaram.normalize import (
    exact_content_hash,
    gregorian_to_shamsi,
    is_clean_dari,
    normalize_dari,
    parse_iso_date,
    pashto_char_ratio,
    persian_script_ratio,
)

logger = logging.getLogger(__name__)

WP_OUTLET_ENDPOINTS: Dict[str, Dict[str, Any]] = {
    "etilaatroz": {
        "url": "https://www.etilaatroz.com/wp-json/wp/v2/posts",
        "per_page": 50,
        "use_fields": False,
    },
    "hashte_subh": {
        "url": "https://8am.media/fa/wp-json/wp/v2/posts",
        "per_page": 100,
        "use_fields": True,
    },
}

USER_AGENT = "AnaramDariResearch/0.1 (python-httpx)"


def _html_to_clean_text(raw_html: str) -> str:
    """Convert WordPress rendered HTML body into clean paragraph-separated plain text."""
    if not raw_html:
        return ""
    try:
        tree = lxml_html.fromstring(raw_html)
        for bad in tree.xpath("//script|//style|//noscript|//iframe"):
            bad.drop_tree()
        paragraphs = []
        for elem in tree.xpath("//p|//li|//h2|//h3|//blockquote"):
            txt = " ".join(elem.itertext()).strip()
            if txt:
                paragraphs.append(html.unescape(txt))
        if paragraphs:
            return "\n\n".join(paragraphs)
        return html.unescape(" ".join(tree.itertext()))
    except Exception:
        cleaned = re.sub(r"<[^>]+>", " ", raw_html)
        return html.unescape(cleaned)


def _wp_post_to_record(post: Dict[str, Any], outlet: str, min_words: int = 40) -> Optional[Dict[str, Any]]:
    title_html = (post.get("title") or {}).get("rendered") or ""
    body_html = (post.get("content") or {}).get("rendered") or ""

    title_raw = html.unescape(re.sub(r"<[^>]+>", " ", title_html)).strip()
    body_raw = _html_to_clean_text(body_html)

    title_norm = normalize_dari(title_raw)
    body_norm = normalize_dari(body_raw)

    if not is_clean_dari(body_norm, min_words=min_words):
        return None

    date_str = post.get("date_gmt") or post.get("date") or ""
    pub_date = parse_iso_date(date_str)
    gregorian_str = pub_date.isoformat() if pub_date else ""
    shamsi_str = gregorian_to_shamsi(pub_date) if pub_date else ""
    year_val = pub_date.year if pub_date else 0

    original_url = (post.get("link") or "").strip()
    content_hash = exact_content_hash(title_norm, body_norm)
    ts = pub_date.strftime("%Y%m%d000000") if pub_date else ""

    return {
        "article_id": f"{outlet}_wp_{post.get('id', content_hash[:12])}",
        "outlet": outlet,
        "year": int(year_val),
        "original_url": original_url,
        "wayback_url": original_url,
        "wayback_timestamp": ts,
        "published_date_gregorian": gregorian_str,
        "published_date_shamsi": shamsi_str,
        "title_raw": title_raw,
        "title_norm": title_norm,
        "body_norm": body_norm,
        "author": "",
        "categories": json.dumps(post.get("categories") or []),
        "tags": json.dumps(post.get("tags") or []),
        "word_count": len(body_norm.split()),
        "persian_ratio": float(round(persian_script_ratio(body_norm), 4)),
        "pashto_ratio": float(round(pashto_char_ratio(body_norm), 4)),
        "content_hash": content_hash,
        "extracted_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }


def mine_wordpress_outlet(
    outlet: str,
    start_year: int = 2014,
    end_year: int = 2026,
    target_per_year: int = 850,
    min_words: int = 40,
    delay_seconds: float = 0.25,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> Dict[str, Any]:
    """Politely mine structured Dari articles year-by-year from a WordPress REST API."""
    if outlet not in WP_OUTLET_ENDPOINTS:
        raise ValueError(f"Outlet '{outlet}' has no configured WP endpoint. Available: {list(WP_OUTLET_ENDPOINTS)}")

    cfg = WP_OUTLET_ENDPOINTS[outlet]
    endpoint = cfg["url"]
    per_page = int(cfg["per_page"])
    use_fields = bool(cfg["use_fields"])
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    saved_total = 0
    per_year_counts: Dict[int, int] = {}

    with httpx.Client(headers=headers, follow_redirects=True, timeout=30.0) as client:
        for year in range(start_year, end_year + 1):
            out_path = data_dir / "articles" / f"outlet={outlet}" / f"wp_year={year}.parquet"
            out_path.parent.mkdir(parents=True, exist_ok=True)

            existing_rows: List[Dict[str, Any]] = []
            seen_urls: Set[str] = set()
            seen_hashes: Set[str] = set()
            if out_path.exists():
                existing_rows = pq.ParquetFile(out_path).read().to_pylist()
                for row in existing_rows:
                    seen_urls.add(row["original_url"])
                    seen_hashes.add(row["content_hash"])
                if len(existing_rows) >= target_per_year:
                    logger.info("[%s WP %d] Already has %d articles; skipping.", outlet, year, len(existing_rows))
                    per_year_counts[year] = len(existing_rows)
                    saved_total += len(existing_rows)
                    continue

            new_rows: List[Dict[str, Any]] = []
            page = 1
            max_pages = 100  # hard cap safety

            while len(existing_rows) + len(new_rows) < target_per_year and page <= max_pages:
                params: Dict[str, Any] = {
                    "per_page": per_page,
                    "page": page,
                    "after": f"{year}-01-01T00:00:00",
                    "before": f"{year}-12-31T23:59:59",
                }
                if use_fields:
                    params["_fields"] = "id,date_gmt,link,title,content,categories,tags"
                posts: Optional[List[Dict[str, Any]]] = None
                total_pages = max_pages

                for attempt in range(1, 5):
                    try:
                        resp = client.get(endpoint, params=params)
                        if resp.status_code == 400:
                            # Past last page
                            posts = []
                            break
                        if resp.status_code in {429, 500, 502, 503, 504}:
                            wait = 1.5 * attempt
                            logger.warning("[%s WP %d p%d] HTTP %d; retrying in %.1fs", outlet, year, page, resp.status_code, wait)
                            time.sleep(wait)
                            continue
                        resp.raise_for_status()
                        total_pages = int(resp.headers.get("X-WP-TotalPages", "1") or "1")
                        posts = resp.json()
                        break
                    except (httpx.HTTPError, ValueError) as exc:
                        if attempt == 4:
                            logger.warning("[%s WP %d p%d] failed: %s", outlet, year, page, exc)
                            posts = []
                        else:
                            time.sleep(1.5 * attempt)

                if not posts:
                    break

                for post in posts:
                    if len(existing_rows) + len(new_rows) >= target_per_year:
                        break
                    url = (post.get("link") or "").strip()
                    if url in seen_urls:
                        continue
                    rec = _wp_post_to_record(post, outlet=outlet, min_words=min_words)
                    if rec and rec["content_hash"] not in seen_hashes:
                        seen_urls.add(url)
                        seen_hashes.add(rec["content_hash"])
                        new_rows.append(rec)

                logger.info(
                    "[%s WP %d] page=%d/%d collected=%d/%d",
                    outlet,
                    year,
                    page,
                    total_pages,
                    len(existing_rows) + len(new_rows),
                    target_per_year,
                )

                if page >= total_pages:
                    break
                page += 1
                time.sleep(delay_seconds)

            combined = existing_rows + new_rows
            if combined:
                table = pa.Table.from_pylist(combined, schema=ARTICLE_SCHEMA)
                pq.write_table(table, out_path, compression="zstd")
                logger.info("[%s WP %d] Saved %d clean Dari articles to %s", outlet, year, len(combined), out_path)
            per_year_counts[year] = len(combined)
            saved_total += len(combined)

    return {"outlet": outlet, "total_articles": saved_total, "by_year": per_year_counts}
