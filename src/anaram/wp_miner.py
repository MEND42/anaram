from __future__ import annotations

import calendar
import datetime as dt
import html
import json
import logging
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Set, Tuple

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

# Domestic Afghan signal regex (provinces, cities, institutions, national leaders & vocabulary)
_AFGHAN_DOMESTIC_RE = re.compile(
    r"(افغانستان|کابل|هرات|کندهار|قندهار|بلخ|مزارشریف|مزار\s*شریف|ننگرهار|جلال‌آباد|بامیان|غزنی|"
    r"هلمند|کندز|قندوز|بدخشان|غور|پنجشیر|پکتیا|پکتیکا|خوست|لوگر|میدان\s*وردک|وردک|پروان|کاپیسا|"
    r"لغمان|کنر|نورستان|تخار|بغلان|سمنگان|جوزجان|سرپل|فاریاب|بادغیس|فراه|نیمروز|ارزگان|"
    r"زابل|دایکندی|طالبان|پوهنتون|ولسوالی|ولایت|ارگ|کابینه|مجلس\s*نمایندگان|ولسی\s*جرگه|"
    r"مشرانو\s*جرگه|ریاست\s*جمهوری|ریاست‌جمهوری|امنیت\s*ملی|شاروالی|افغانی|غنی|کرزی|"
    r"عبدالله|حکمتیار|داعش|هشت\s*صبح|اطلاعات\s*روز|طلوع‌نیوز|پژواک|معارف|مکاتب)"
)

# Foreign / global news & sports headline cues to exclude when Afghanistan is NOT in the headline
_FOREIGN_HEADLINE_RE = re.compile(
    r"(ترامپ|بایدن|اوباما|پوتین|زلنسکی|نتانیاهو|مکرون|اردوغان|خامنه‌ای|روحانی|رئیسی|پزشکیان|"
    r"اوکراین|غزه|اسرائیل|فلسطین|لبنان|حزب‌الله|حماس|سوریه|یمن|سودان|خاورمیانه|تایوان|"
    r"کره\s*شمالی|ونزوئلا|برازیل|آرژانتین|مکزیک|کانادا|استرالیا|انگلستان|فرانسه|آلمان|اسپانیا|ایتالیا|"
    r"لیگ\s*قهرمانان|جام\s*جهانی|بارسلونا|رئال\s*مادرید|مسی|رونالدو|لیورپول|منچستر|"
    r"بورس\s*نیویورک|وال\s*استریت|سنا\s*امریکا|کنگره\s*امریکا|کاخ\s*سفید)"
)


def is_afghan_domestic_article(title_norm: str, body_norm: str) -> bool:
    """Strict domestic-Afghanistan filter to avoid global/international & sports news pollution."""
    title = title_norm or ""
    lead = (body_norm or "")[:1600]
    has_af_title = bool(_AFGHAN_DOMESTIC_RE.search(title))
    if _FOREIGN_HEADLINE_RE.search(title) and not has_af_title:
        return False
    if has_af_title:
        return True
    return bool(_AFGHAN_DOMESTIC_RE.search(lead))


WP_OUTLET_ENDPOINTS: Dict[str, Dict[str, Any]] = {
    "etilaatroz": {
        "url": "https://www.etilaatroz.com/wp-json/wp/v2/posts",
        "per_page": 50,
        "use_fields": False,
        # Filter excluded categories in Python (avoid long categories_exclude URL params that trigger WAF 303 on early years)
        "categories_exclude": "",
        "exclude_cat_ids": {23, 3140, 345, 9, 17, 3141, 20599, 12297, 10927, 5203, 348},
    },
    "hashte_subh": {
        "url": "https://8am.media/fa/wp-json/wp/v2/posts",
        "per_page": 100,
        "use_fields": True,
        # Exclude international(50 - 23,958 posts!), varzandegi(46), online(62), gallery(87),
        # cinema(459), poetry(639), literature(103)
        "categories_exclude": "50,46,62,87,459,639,103",
        "exclude_cat_ids": {50, 46, 62, 87, 459, 639, 103},
    },
}

USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"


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


def _wp_post_to_record(
    post: Dict[str, Any],
    outlet: str,
    min_words: int = 40,
    afghan_only: bool = True,
    exclude_cat_ids: Optional[Set[int]] = None,
) -> Optional[Dict[str, Any]]:
    if exclude_cat_ids:
        post_cats = set(int(c) for c in (post.get("categories") or []) if isinstance(c, int) or str(c).isdigit())
        if post_cats & exclude_cat_ids:
            return None
    title_html = (post.get("title") or {}).get("rendered") or ""
    body_html = (post.get("content") or {}).get("rendered") or ""

    title_raw = html.unescape(re.sub(r"<[^>]+>", " ", title_html)).strip()
    body_raw = _html_to_clean_text(body_html)

    title_norm = normalize_dari(title_raw)
    body_norm = normalize_dari(body_raw)

    if not is_clean_dari(body_norm, min_words=min_words):
        return None
    if afghan_only and not is_afghan_domestic_article(title_norm, body_norm):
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


def _fetch_wp_window(
    client: httpx.Client,
    endpoint: str,
    after_iso: str,
    before_iso: str,
    target_count: int,
    per_page: int,
    use_fields: bool,
    categories_exclude: str,
    outlet: str,
    seen_urls: Set[str],
    seen_hashes: Set[str],
    min_words: int,
    afghan_only: bool,
    delay_seconds: float,
    exclude_cat_ids: Optional[Set[int]] = None,
) -> List[Dict[str, Any]]:
    collected: List[Dict[str, Any]] = []
    page = 1
    max_pages = max(2, (target_count // max(1, per_page)) + 3)

    while len(collected) < target_count and page <= max_pages:
        params: Dict[str, Any] = {
            "per_page": per_page,
            "page": page,
            "after": after_iso,
            "before": before_iso,
            "orderby": "date",
            "order": "asc",
        }
        if categories_exclude:
            params["categories_exclude"] = categories_exclude
        if use_fields:
            params["_fields"] = "id,date_gmt,link,title,content,categories,tags"

        posts: Optional[List[Dict[str, Any]]] = None
        total_pages = 1
        for attempt in range(1, 5):
            try:
                resp = client.get(endpoint, params=params)
                if resp.status_code == 400:
                    posts = []
                    break
                if resp.status_code in {429, 500, 502, 503, 504}:
                    time.sleep(1.5 * attempt)
                    continue
                resp.raise_for_status()
                total_pages = int(resp.headers.get("X-WP-TotalPages", "1") or "1")
                posts = resp.json()
                break
            except (httpx.HTTPError, ValueError) as exc:
                if attempt == 4:
                    logger.warning("[%s %s..%s p%d] failed: %s", outlet, after_iso[:10], before_iso[:10], page, exc)
                    posts = []
                else:
                    time.sleep(1.5 * attempt)

        if not posts:
            break

        for post in posts:
            if len(collected) >= target_count:
                break
            url = (post.get("link") or "").strip()
            if not url or url in seen_urls:
                continue
            rec = _wp_post_to_record(
                post,
                outlet=outlet,
                min_words=min_words,
                afghan_only=afghan_only,
                exclude_cat_ids=exclude_cat_ids,
            )
            if rec and rec["content_hash"] not in seen_hashes:
                seen_urls.add(url)
                seen_hashes.add(rec["content_hash"])
                collected.append(rec)

        if page >= total_pages:
            break
        page += 1
        if delay_seconds > 0:
            time.sleep(delay_seconds)

    return collected


def mine_wordpress_stratified(
    outlet: str,
    start_year: int = 2014,
    end_year: int = 2026,
    target_per_month: int = 300,
    min_per_day_slice: int = 100,
    min_words: int = 40,
    afghan_only: bool = True,
    delay_seconds: float = 0.12,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> Dict[str, Any]:
    """Stratified daily/monthly Afghan-only WordPress miner (3 ten-day slices per month -> ~10+ articles/day).

    Automatically filters out international/global news via categories_exclude + is_afghan_domestic_article(),
    resumes cleanly per year, and saves deduplicated ZSTD Parquets after every year!
    """
    if outlet not in WP_OUTLET_ENDPOINTS:
        raise ValueError(f"Outlet '{outlet}' has no configured WP endpoint. Available: {list(WP_OUTLET_ENDPOINTS)}")

    cfg = WP_OUTLET_ENDPOINTS[outlet]
    endpoint = cfg["url"]
    per_page = int(cfg["per_page"])
    use_fields = bool(cfg["use_fields"])
    cats_excl = str(cfg.get("categories_exclude") or "")
    excl_ids: Set[int] = set(cfg.get("exclude_cat_ids") or set())
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}

    today = dt.date.today()
    saved_total = 0
    new_total = 0
    by_year: Dict[int, int] = {}

    with httpx.Client(headers=headers, follow_redirects=True, timeout=30.0) as client:
        for year in range(start_year, end_year + 1):
            out_path = data_dir / "articles" / f"outlet={outlet}" / f"wp_year={year}.parquet"
            out_path.parent.mkdir(parents=True, exist_ok=True)

            existing_rows: List[Dict[str, Any]] = []
            seen_urls: Set[str] = set()
            seen_hashes: Set[str] = set()
            month_counts: Dict[int, int] = {m: 0 for m in range(1, 13)}

            if out_path.exists():
                raw_existing = pq.ParquetFile(out_path).read().to_pylist()
                for row in raw_existing:
                    # Clean out any previously scraped foreign/global news if afghan_only=True
                    if afghan_only and not is_afghan_domestic_article(row.get("title_norm", ""), row.get("body_norm", "")):
                        continue
                    url = row.get("original_url", "")
                    ch = row.get("content_hash", "")
                    if url in seen_urls or ch in seen_hashes:
                        continue
                    seen_urls.add(url)
                    seen_hashes.add(ch)
                    existing_rows.append(row)
                    dg = str(row.get("published_date_gregorian") or "")
                    if len(dg) >= 7 and dg[5:7].isdigit():
                        m_idx = int(dg[5:7])
                        if 1 <= m_idx <= 12:
                            month_counts[m_idx] += 1

            year_new: List[Dict[str, Any]] = []
            last_month = today.month if year == today.year else 12

            for month in range(1, last_month + 1):
                have_m = month_counts.get(month, 0)
                if have_m >= target_per_month:
                    continue
                need_m = target_per_month - have_m
                last_day = calendar.monthrange(year, month)[1]
                if year == today.year and month == today.month:
                    last_day = min(last_day, today.day)

                # 3 ten-day slices across the month -> guarantees even daily spread (~10+/day)!
                slices: List[Tuple[int, int]] = []
                if last_day >= 21:
                    slices = [(1, 10), (11, 20), (21, last_day)]
                elif last_day >= 11:
                    slices = [(1, 10), (11, last_day)]
                else:
                    slices = [(1, last_day)]

                per_slice_target = max(min_per_day_slice, (need_m + len(slices) - 1) // len(slices))
                month_added = 0
                for d1, d2 in slices:
                    if month_added >= need_m:
                        break
                    slice_need = min(per_slice_target, need_m - month_added)
                    after_iso = f"{year:04d}-{month:02d}-{d1:02d}T00:00:00"
                    before_iso = f"{year:04d}-{month:02d}-{d2:02d}T23:59:59"
                    recs = _fetch_wp_window(
                        client=client,
                        endpoint=endpoint,
                        after_iso=after_iso,
                        before_iso=before_iso,
                        target_count=slice_need,
                        per_page=per_page,
                        use_fields=use_fields,
                        categories_exclude=cats_excl,
                        outlet=outlet,
                        seen_urls=seen_urls,
                        seen_hashes=seen_hashes,
                        min_words=min_words,
                        afghan_only=afghan_only,
                        delay_seconds=delay_seconds,
                        exclude_cat_ids=excl_ids,
                    )
                    year_new.extend(recs)
                    month_added += len(recs)

                logger.info(
                    "[%s %04d-%02d] existing=%d + added=%d -> total=%d",
                    outlet,
                    year,
                    month,
                    have_m,
                    month_added,
                    have_m + month_added,
                )

            combined = existing_rows + year_new
            if combined:
                table = pa.Table.from_pylist(combined, schema=ARTICLE_SCHEMA)
                pq.write_table(table, out_path, compression="zstd")
            by_year[year] = len(combined)
            saved_total += len(combined)
            new_total += len(year_new)
            logger.info(
                "[%s %d] Year complete: %d clean Afghan articles (+%d new)",
                outlet,
                year,
                len(combined),
                len(year_new),
            )

    return {
        "outlet": outlet,
        "total_articles": saved_total,
        "new_articles": new_total,
        "by_year": by_year,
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
    """Backwards-compatible wrapper that delegates to stratified month-by-month Afghan-only mining."""
    per_month = max(50, (int(target_per_year) + 11) // 12)
    return mine_wordpress_stratified(
        outlet=outlet,
        start_year=start_year,
        end_year=end_year,
        target_per_month=per_month,
        min_per_day_slice=max(20, per_month // 3),
        min_words=min_words,
        afghan_only=True,
        delay_seconds=delay_seconds,
        data_dir=data_dir,
    )
