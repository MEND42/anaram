# Task for Antigravity: Wave 3 — +50K articles (target ≈150K), fix gaps, diversify sources

Written after a read-only audit of `data/articles/` (103,543 rows, 103,390 unique). Companion file: `docs/task_50k/daily_gap_map.csv` (one row per day 2014-01-01 → 2026-12-14: counts per outlet group, floor, deficit).

## 0. Ground rules (read first)
1. **Wait until the FAISS/FTS5 rebuild finishes.** Do not run mining while indexing is using the 12 cores and the local llama-server is loaded. One heavy job at a time.
2. **Never modify or delete existing partitions in `data/articles/`.** Write new data to `data/articles_wave3/outlet=…/year=….parquet` (same schema + new columns below). Merge only after the acceptance report (section 7) is reviewed by the owner.
3. **Do not change `graph.py`, `web.py`, `rag.py` in this task.** Data work only.
4. **Politeness:** ≤ 2 concurrent requests per host, ≥ 0.5 s delay, exponential backoff on 429/5xx, honest User-Agent. **Do not bypass blocks, CAPTCHAs or bot protection** (TOLOnews returns 403 on its live site: use Wayback only for it).
5. **Resumable:** checkpoint per outlet-year (or per outlet-month); a crash or sleep must not lose progress. Log rejected items with reason to `data/articles_wave3/_rejected.parquet`.
6. **After the first 1,000 articles of each source, stop and print throughput, memory, disk growth and reject rate.** Extrapolate to the planned volume before continuing.

## 1. What the audit found (the problems this task fixes)
| # | Finding | Evidence |
|---|---|---|
| F1 | The corpus is effectively **2 outlets**. | 8am 56,195 + Etilaatroz 46,890 = 99.7%. TOLOnews 77, Pajhwok 64, Azadi 55, BBC 43, AfIntl 30 (≈270 total). Only **77 of 4,731 days** contain any article from the other 5 outlets. Cross-outlet comparison is currently impossible. |
| F2 | "18–26/day" is a **mean**, not a floor. | 174 days with 0 articles; 275 days with 1–4; 367 with 5–9; 595 with 10–14. Thu/Fri are naturally lower (avg 15.0 / 13.7 vs ~25 other days), so using floor = 15 (Sat–Wed), 10 (Thu), 6 (Fri) still leaves **1,045 days under floor, total deficit 6,318 articles** (worst: 2016-09, 2021-08, 2018-08, 2022-08/09, 2017-06). |
| F3 | **Live headroom exists.** `X-WP-Total`: 8am.media/fa = **134,200** posts (we hold 56,195); etilaatroz.com = **60,328** (we hold 46,890). 8am 2024 alone has 10,667 posts vs 4,883 held. (8am total may include non-Dari/briefs; verify language/section.) | WP REST headers, 2026-12-15. |
| F4 | **Bad dates / out-of-range rows:** TOLOnews 63 rows dated 2000-01-01; stray 2003–2013 dates for Azadi/8am/Pajhwok/BBC. | min date 2000-01-01. |
| F5 | **Duplicates:** 152 duplicate article_ids and 153 duplicate content_hash; 828 titles occur more than once (syndication / re-posts). | |
| F6 | **Categories are raw WordPress IDs** (e.g. `[22, 6]`, `[6743]`), authors are ~100% null for Etilaatroz and 8am, tags unresolved. Section-based filtering and per-section analytics are impossible. | |
| F7 | **Afghan-domestic filter is unproven.** ~5,680 rows (5.5%) have no Afghan place/actor term in title+first 1,200 chars; ~520 titles contain international keywords (Trump, Gaza, Ukraine, Iran…) without an Afghan term. Most look domestic, so keyword rules alone are not a safe filter, and no precision/recall has been measured. | |
| F8 | 193 Etilaatroz and 49 8am articles under 60 words (stubs/teasers); 162 rows with Persian ratio < 0.8. | |

## 2. Budget for the 50K (flexible; quality beats count — stop a bucket early if yield is poor)
| Bucket | Target | Purpose |
|---|---|---|
| **B. Source diversity** | ~12,000 | Make outlets #3–#7 real. |
| **C. Floor gap-fill** | ~7,000 | Close the 6,318 deficit in `daily_gap_map.csv` (+ margin for filtering loss). |
| **D. Signal days** | ~12,000 | Take *all* domestic articles on high-signal days (section 5). |
| **E. Rank-order depth** | ~19,000 | Fill remaining budget by outlet rank (Etilaatroz first until its ~13K headroom is used, then 8am), preferring days/months with the lowest current counts. |

## 3. Bucket B — source diversity (do this first; highest product value)
Goal by end of task: every outlet below has **≥ 8 articles/month** in every month it existed, i.e. at minimum ~100/yr, aiming for several hundred per year for TOLOnews and Pajhwok.
- **Azadi (da.azadiradio.com):** the live site has a public sitemap index (`/sitemap.xml` → gz sitemaps with `lastmod`). Enumerate from sitemaps; fetch pages directly. Fall back to Wayback for pre-sitemap years.
- **Afghanistan International (afintl.com, 2021→):** use its sitemap index; direct fetch.
- **Pajhwok (pajhwok.com/dr):** `wp-json` returns 404 and `/dr/sitemap.xml` is 404, so use the site's own archive/date URLs (`/dr/YYYY/MM/DD/…` pattern in `outlets.yaml`) and Wayback CDX; extract with trafilatura.
- **TOLOnews (tolonews.com/fa):** live site is 403 — **Wayback CDX only**; do not circumvent protection.
- **BBC Persian (Afghanistan section):** keep only the Afghanistan section / Afghanistan-tagged items; Wayback or the section's own pagination if permitted by robots.
- Spread across all years 2014–2026 (AfIntl 2021→); do not let one year dominate.
- Report per outlet × year counts and the month-coverage table.

## 4. Bucket C & E — WordPress outlets (Etilaatroz, 8am)
- Use `wp-json/wp/v2/posts?after=…&before=…&per_page=100&_fields=…` **per day or per week window** (not just per year) so you can target specific deficit days from `daily_gap_map.csv`. Use `X-WP-Total` for each window to record the **true number of posts published that day** (`wp_total_that_day`) — this lets analytics normalise counts later.
- 8am: confirm the language of `8am.media/fa` posts and exclude non-Dari/non-news items (the 134,200 total looks larger than expected).
- Resolve and store **category names, tag names and author names** via `/wp/v2/categories`, `/tags`, `/users` for both outlets, **and back-fill them for the existing ~103K articles** (F6) in a separate side table `data/articles_wave3/_taxonomy_{outlet}.parquet` (id → name/slug/parent), not by editing old partitions.
- Fill order on a deficit day: Etilaatroz → 8am → others (owner's ranking), until the day reaches its floor, but never drop an article already in the archive.

## 5. Bucket D — signal days
Define a signal day per outlet-group as: daily domestic article count ≥ rolling 90-day median + 3 × MAD, **or** a province/entity/topic count with z ≥ 3 vs its own trailing 90 days, **or** a date on the owner's anchor list (2014 & 2019 elections, 2018–2021 peace talks, 2021-08-15 collapse/after, major attacks, cabinet decrees, earthquakes/floods). For each signal day (±1 day), take **all** domestic articles available from the WP APIs and the diversity sources. Store `reason_kept = 'signal'` and the trigger.

## 6. Afghanistan-domestic filter (apply to all new data; also tag existing)
- Three labels, **tag, never delete**: `afg_internal`, `afg_related_international` (UN/Doha talks, Pakistan/Iran–Taliban relations, refugees, sanctions about Afghanistan), `world_other`.
- Stage 1 rules: gazetteer (34 provinces + major districts, with Kandahar/Qandahar-type spelling variants), actor lexicon (Taliban, Islamic Emirate, ministries…), source section/category names (from F6). Stage 2: classify the uncertain remainder (small local model or zero-shot), with the label reason logged.
- **Validation required:** hand-label (or have the owner label) **300 stratified articles** (both outlets, early/late years, each label); report precision/recall per label **before** using the tag to drop anything. Quota counts (floor) are computed on `afg_internal + afg_related_international` only.

## 7. Schema additions (new columns for wave 3; add nullable equivalents for old rows in the side table)
`reason_kept` (floor | signal | diversity | depth), `sampling_weight` (= wp_total_that_day / kept_that_day for WP outlets; null otherwise), `wp_total_that_day`, `afg_label`, `afg_label_reason`, `category_names`, `tag_names`, `author_name`, `section`, `near_dup_cluster_id` (title-normalised + MinHash), `date_source` (wp_date | url | meta | wayback), `date_confidence`, `capture_date`, `language`.

## 8. Quality gates (reject to `_rejected.parquet` with reason)
word_count ≥ 80 (stubs go to a separate `teaser` flag instead of dropping if they are the only item that day), persian_ratio ≥ 0.85, pashto_ratio ≤ 0.03, valid date within 2014-01-01…today, no boilerplate/menus/“related articles” text in body (trim before hashing), exact-hash dedup against **existing + new**, near-dup clustering (flag, keep the earliest from the higher-ranked outlet). Send pre-2014 and `2000-01-01` rows to a `quarantine` file instead of the main corpus.

## 9. Existing-data hygiene (read-only for old partitions; produce reports + side tables)
1. List the 152 duplicate ids / 153 hashes and the 828 repeated titles → `data/articles_wave3/_hygiene_duplicates.parquet`.
2. List all rows with date < 2014-01-01 or = 2000-01-01 → `_hygiene_bad_dates.parquet`, with a proposed corrected date from URL/Wayback where derivable.
3. Taxonomy back-fill table (section 4).
4. `afg_label` for all existing articles (section 6), same side-table approach.

## 10. Acceptance report (write to `docs/task_50k/REPORT_wave3.md`, then stop and wait for review)
1. Counts per outlet × year (before/after) and per bucket.
2. Daily coverage: number of days with 0 articles, < floor, ≥ floor — before vs after (target: zero-article days → only genuine no-data days; days under floor ↓ from 1,045 to < 150).
3. Days containing ≥ 2 outlets, and ≥ 3 outlets (before: 3,557 days with ≥ 2 outlets, almost always just the two WP outlets) → target: ≥ 3 distinct outlets on a clear majority of 2021–2026 days.
4. Filter validation: precision/recall table on the 300 labelled articles.
5. Reject-reason histogram; duplicate stats; throughput, memory, disk used.
6. List of anything that could not be obtained (e.g. TOLOnews months absent from Wayback) — report honestly rather than padding with other outlets.
7. Disk and re-embedding estimate for the new total (current index is 380K chunks from 103K articles).

## 10b. Corpus versioning and fine-tuning reuse (the 22K corpus already trained Qwen 35B; a bigger corpus may be used for training again later)
1. **Freeze v1.** Write `data/corpus_versions.json` listing the article_ids (or a hash of the id list) used for the first fine-tune (the ~22K articles behind `data/training/*`). Never change or re-order them. New wave-3 articles are `corpus_version = "v2"`; add a `used_in_finetune` column (`none` | `ft_v1`) so later training runs can tell new data from already-seen data.
2. **Held-out evaluation set.** Choose ~2–3K articles (stratified by outlet, year, topic, and both Afghan-label classes) as `split = "heldout"`. They are **never** used for CPT/SFT/DPO, in any future run. The eval questions in `data/eval/` and the expert-review questions must be built **only** from held-out articles (or from articles published after the last training cut-off). Otherwise a fine-tuned model will look accurate because it memorised the answer.
3. **Mark what the existing eval used.** Report how many of the questions in `anaram_eval_100.jsonl` / `antihallucination_40.jsonl` are about articles that were in the v1 training set.
4. **Reproducible snapshot.** Save the final merged corpus under a versioned name (`articles_v2`, plus row count and SHA of the id list) so a future training run can state exactly what it saw. Do not overwrite v1 partitions.
5. **Training-only filters stay out of this task.** Cleanup of training text (e.g. removing teasers, near-dups, boilerplate for CPT) is a later `prep-finetune` concern; here just keep the flags (`near_dup_cluster_id`, `teaser`, `afg_label`) so it can be done later.

## 11. Do not
- Do not pad the quota with international/world news, near-duplicates or teasers.
- Do not invent or "repair" dates without recording `date_source`/`date_confidence`.
- Do not overwrite existing data, delete the old index, or restart the live server as part of this task.
- Do not scrape behind logins, paywalls or bot protection.
