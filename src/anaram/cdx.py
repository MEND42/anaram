from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import time
from typing import Dict, List, Optional

import httpx
import pyarrow as pa
import pyarrow.parquet as pq

from anaram.config import DEFAULT_DATA_DIR, OutletConfig

logger = logging.getLogger(__name__)

CDX_ENDPOINT = "https://web.archive.org/cdx/search/cdx"
USER_AGENT = "AnaramArchiveBot/0.1 (+https://github.com/anaram-af; Afghan Persian NLP research)"

MANIFEST_SCHEMA = pa.schema(
    [
        ("outlet", pa.string()),
        ("year", pa.int32()),
        ("timestamp", pa.string()),
        ("original_url", pa.string()),
        ("wayback_url", pa.string()),
        ("mimetype", pa.string()),
        ("statuscode", pa.string()),
        ("digest", pa.string()),
        ("length", pa.int64()),
        ("cdx_prefix", pa.string()),
    ]
)


@dataclass
class CDXRecord:
    outlet: str
    year: int
    timestamp: str
    original_url: str
    wayback_url: str
    mimetype: str
    statuscode: str
    digest: str
    length: int
    cdx_prefix: str


def query_cdx_prefix(
    client: httpx.Client,
    outlet: OutletConfig,
    prefix: str,
    year: int,
    limit: int = 1000,
    delay_seconds: float = 1.2,
    max_retries: int = 4,
) -> List[CDXRecord]:
    """Query the Wayback CDX API politely for one outlet prefix and year."""
    params = [
        ("url", prefix),
        ("from", f"{year}0101000000"),
        ("to", f"{year}1231235959"),
        ("output", "json"),
        ("fl", "timestamp,original,mimetype,statuscode,digest,length"),
        ("filter", "statuscode:200"),
        ("filter", "mimetype:text/html"),
        ("collapse", "urlkey"),
        ("limit", str(limit)),
    ]

    for attempt in range(1, max_retries + 1):
        try:
            resp = client.get(CDX_ENDPOINT, params=params, timeout=45.0)
            if resp.status_code == 429 or resp.status_code >= 500:
                wait = delay_seconds * (2 ** attempt)
                logger.warning(
                    "CDX %s (%s %d) returned %d; retrying in %.1fs",
                    outlet.key,
                    prefix,
                    year,
                    resp.status_code,
                    wait,
                )
                time.sleep(wait)
                continue
            resp.raise_for_status()
            rows = resp.json()
            break
        except (httpx.HTTPError, ValueError) as exc:
            if attempt == max_retries:
                logger.error("CDX failed for %s (%s %d): %s", outlet.key, prefix, year, exc)
                return []
            wait = delay_seconds * (2 ** attempt)
            logger.warning("CDX error for %s (%s %d): %s; retrying in %.1fs", outlet.key, prefix, year, exc, wait)
            time.sleep(wait)
    else:
        return []

    if not rows or len(rows) <= 1:
        return []

    header = rows[0]
    idx = {name: i for i, name in enumerate(header)}
    records: List[CDXRecord] = []

    for row in rows[1:]:
        if len(row) < len(header):
            continue
        original = row[idx["original"]]
        if not outlet.matches_article_url(original):
            continue
        ts = row[idx["timestamp"]]
        raw_len = row[idx["length"]]
        try:
            length_val = int(raw_len)
        except (TypeError, ValueError):
            length_val = 0

        records.append(
            CDXRecord(
                outlet=outlet.key,
                year=year,
                timestamp=ts,
                original_url=original,
                wayback_url=f"https://web.archive.org/web/{ts}/{original}",
                mimetype=row[idx["mimetype"]],
                statuscode=row[idx["statuscode"]],
                digest=row[idx["digest"]],
                length=length_val,
                cdx_prefix=prefix,
            )
        )

    time.sleep(delay_seconds)
    return records


def save_manifest_parquet(records: List[CDXRecord], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Deduplicate by (original_url) keeping the first clean capture
    seen: Dict[str, CDXRecord] = {}
    for rec in records:
        if rec.original_url not in seen:
            seen[rec.original_url] = rec
    deduped = list(seen.values())

    columns = {
        "outlet": [r.outlet for r in deduped],
        "year": [r.year for r in deduped],
        "timestamp": [r.timestamp for r in deduped],
        "original_url": [r.original_url for r in deduped],
        "wayback_url": [r.wayback_url for r in deduped],
        "mimetype": [r.mimetype for r in deduped],
        "statuscode": [r.statuscode for r in deduped],
        "digest": [r.digest for r in deduped],
        "length": [r.length for r in deduped],
        "cdx_prefix": [r.cdx_prefix for r in deduped],
    }
    table = pa.table(columns, schema=MANIFEST_SCHEMA)
    pq.write_table(table, output_path, compression="zstd")
    return output_path


def mine_cdx_manifests(
    outlets: List[OutletConfig],
    start_year: int,
    end_year: int,
    limit_per_prefix: int = 1000,
    data_dir: Path = DEFAULT_DATA_DIR,
    delay_seconds: float = 1.2,
    overwrite: bool = False,
) -> List[Path]:
    """Mine Wayback CDX manifests for all selected outlets & years."""
    saved_paths: List[Path] = []
    headers = {"User-Agent": USER_AGENT}

    with httpx.Client(headers=headers, follow_redirects=True) as client:
        for outlet in outlets:
            effective_start = max(start_year, outlet.start_year)
            if effective_start > end_year:
                logger.info("Skipping %s for %d-%d (starts in %d)", outlet.key, start_year, end_year, outlet.start_year)
                continue

            for year in range(effective_start, end_year + 1):
                out_path = data_dir / "manifests" / f"outlet={outlet.key}" / f"year={year}.parquet"
                if out_path.exists() and not overwrite:
                    logger.info("Manifest exists, skipping: %s", out_path)
                    saved_paths.append(out_path)
                    continue

                all_records: List[CDXRecord] = []
                for raw_prefix in outlet.cdx_prefixes:
                    prefix = raw_prefix.format(year=year)
                    logger.info("Querying CDX: outlet=%s prefix=%s year=%d", outlet.key, prefix, year)
                    recs = query_cdx_prefix(
                        client=client,
                        outlet=outlet,
                        prefix=prefix,
                        year=year,
                        limit=limit_per_prefix,
                        delay_seconds=delay_seconds,
                    )
                    logger.info("  -> %d matched article URLs", len(recs))
                    all_records.extend(recs)

                if all_records:
                    save_manifest_parquet(all_records, out_path)
                    logger.info("Saved %d unique URLs to %s", len(all_records), out_path)
                    saved_paths.append(out_path)
                else:
                    logger.info("No matching article URLs for %s in %d", outlet.key, year)

    return saved_paths
