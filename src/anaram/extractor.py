from __future__ import annotations

import datetime as dt
import json
import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Set

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import trafilatura

from anaram.config import DEFAULT_DATA_DIR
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

USER_AGENT = "AnaramArchiveBot/0.1 (+https://github.com/anaram-af; Afghan Persian NLP & RAG)"

ARTICLE_SCHEMA = pa.schema(
    [
        ("article_id", pa.string()),
        ("outlet", pa.string()),
        ("year", pa.int32()),
        ("original_url", pa.string()),
        ("wayback_url", pa.string()),
        ("wayback_timestamp", pa.string()),
        ("published_date_gregorian", pa.string()),
        ("published_date_shamsi", pa.string()),
        ("title_raw", pa.string()),
        ("title_norm", pa.string()),
        ("body_norm", pa.string()),
        ("author", pa.string()),
        ("categories", pa.string()),
        ("tags", pa.string()),
        ("word_count", pa.int32()),
        ("persian_ratio", pa.float32()),
        ("pashto_ratio", pa.float32()),
        ("content_hash", pa.string()),
        ("extracted_at_utc", pa.string()),
    ]
)


def _fetch_raw_snapshot(
    client: httpx.Client,
    timestamp: str,
    original_url: str,
    delay_seconds: float = 1.0,
    max_retries: int = 3,
) -> Optional[str]:
    """Fetch original HTML from Wayback Machine using the id_ raw-capture modifier."""
    raw_url = f"https://web.archive.org/web/{timestamp}id_/{original_url}"
    for attempt in range(1, max_retries + 1):
        try:
            resp = client.get(raw_url, timeout=30.0)
            if resp.status_code == 429 or resp.status_code >= 500:
                wait = delay_seconds * (2 ** attempt)
                logger.warning("Wayback %d for %s; sleeping %.1fs", resp.status_code, original_url, wait)
                time.sleep(wait)
                continue
            if resp.status_code != 200:
                return None
            # Ensure UTF-8 decoding when server headers omit charset
            if not resp.encoding or resp.encoding.lower() in {"iso-8859-1", "latin-1"}:
                resp.encoding = "utf-8"
            return resp.text
        except httpx.HTTPError as exc:
            if attempt == max_retries:
                logger.debug("Fetch failed for %s: %s", original_url, exc)
                return None
            time.sleep(delay_seconds * attempt)
    return None


def _extract_article_record(
    html: str,
    outlet: str,
    year: int,
    timestamp: str,
    original_url: str,
    wayback_url: str,
    min_words: int = 40,
) -> Optional[Dict[str, Any]]:
    """Parse HTML into a normalized Afghan Persian article record."""
    doc = trafilatura.bare_extraction(
        html,
        url=original_url,
        include_comments=False,
        include_tables=False,
        favor_precision=True,
        with_metadata=True,
    )
    if not doc:
        return None

    # trafilatura 2.x returns a Document object; 1.x returns a dict
    if isinstance(doc, dict):
        title_raw = (doc.get("title") or "").strip()
        body_raw = (doc.get("text") or "").strip()
        author = (doc.get("author") or "").strip()
        date_str = (doc.get("date") or "").strip()
        categories = doc.get("categories") or []
        tags = doc.get("tags") or []
    else:
        title_raw = (getattr(doc, "title", None) or "").strip()
        body_raw = (getattr(doc, "text", None) or "").strip()
        author = (getattr(doc, "author", None) or "").strip()
        date_str = (getattr(doc, "date", None) or "").strip()
        categories = getattr(doc, "categories", None) or []
        tags = getattr(doc, "tags", None) or []

    title_norm = normalize_dari(title_raw)
    body_norm = normalize_dari(body_raw)

    if not is_clean_dari(body_norm, min_words=min_words):
        return None

    pub_date = parse_iso_date(date_str) or parse_iso_date(timestamp[:8])
    gregorian_str = pub_date.isoformat() if pub_date else ""
    shamsi_str = gregorian_to_shamsi(pub_date) if pub_date else ""
    content_hash = exact_content_hash(title_norm, body_norm)

    return {
        "article_id": f"{outlet}_{content_hash[:16]}",
        "outlet": outlet,
        "year": int(pub_date.year if pub_date else year),
        "original_url": original_url,
        "wayback_url": wayback_url,
        "wayback_timestamp": timestamp,
        "published_date_gregorian": gregorian_str,
        "published_date_shamsi": shamsi_str,
        "title_raw": title_raw,
        "title_norm": title_norm,
        "body_norm": body_norm,
        "author": normalize_dari(author),
        "categories": json.dumps(list(categories), ensure_ascii=False),
        "tags": json.dumps(list(tags), ensure_ascii=False),
        "word_count": len(body_norm.split()),
        "persian_ratio": float(round(persian_script_ratio(body_norm), 4)),
        "pashto_ratio": float(round(pashto_char_ratio(body_norm), 4)),
        "content_hash": content_hash,
        "extracted_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }


def extract_from_manifest(
    manifest_path: Path,
    max_articles: int = 50,
    min_words: int = 40,
    delay_seconds: float = 0.8,
    afghan_only: bool = True,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> Optional[Path]:
    """Fetch and extract clean Afghan Persian articles for a single CDX manifest Parquet file."""
    from anaram.wp_miner import is_afghan_domestic_article

    manifest = pq.ParquetFile(manifest_path).read().to_pylist()
    if not manifest:
        return None

    outlet = manifest[0]["outlet"]
    year = int(manifest[0]["year"])
    out_path = data_dir / "articles" / f"outlet={outlet}" / f"year={year}.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    existing_rows: List[Dict[str, Any]] = []
    seen_urls: Set[str] = set()
    seen_hashes: Set[str] = set()

    if out_path.exists():
        existing_rows = pq.ParquetFile(out_path).read().to_pylist()
        for row in existing_rows:
            seen_urls.add(row["original_url"])
            seen_hashes.add(row["content_hash"])

    new_rows: List[Dict[str, Any]] = []
    attempted = 0
    headers = {"User-Agent": USER_AGENT}

    with httpx.Client(headers=headers, follow_redirects=True) as client:
        for entry in manifest:
            if len(existing_rows) + len(new_rows) >= max_articles:
                break
            url = entry["original_url"]
            if url in seen_urls:
                continue

            attempted += 1
            html = _fetch_raw_snapshot(
                client=client,
                timestamp=entry["timestamp"],
                original_url=url,
                delay_seconds=delay_seconds,
            )
            if html:
                rec = _extract_article_record(
                    html=html,
                    outlet=outlet,
                    year=year,
                    timestamp=entry["timestamp"],
                    original_url=url,
                    wayback_url=entry["wayback_url"],
                    min_words=min_words,
                )
                if rec and rec["content_hash"] not in seen_hashes:
                    if afghan_only and not is_afghan_domestic_article(rec["title_norm"], rec["body_norm"]):
                        continue
                    seen_urls.add(url)
                    seen_hashes.add(rec["content_hash"])
                    new_rows.append(rec)
                    logger.info(
                        "[%s %d] +%d/%d words=%d title=%s",
                        outlet,
                        year,
                        len(existing_rows) + len(new_rows),
                        max_articles,
                        rec["word_count"],
                        rec["title_norm"][:60],
                    )
            time.sleep(delay_seconds)

            # Safety cap on failed attempts so one broken manifest doesn't stall a batch
            if attempted >= max_articles * 4:
                logger.warning("Hit attempt cap (%d) for %s %d", attempted, outlet, year)
                break

    combined = existing_rows + new_rows
    if not combined:
        return None

    table = pa.Table.from_pylist(combined, schema=ARTICLE_SCHEMA)
    pq.write_table(table, out_path, compression="zstd")
    logger.info("Saved %d clean Afghan Persian articles to %s", len(combined), out_path)
    return out_path
