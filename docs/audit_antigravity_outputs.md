# Audit of Antigravity's analysis outputs (2026-12-15, Claude)

**Update, same day: the quote, event and casualty problems below are fixed and the analyses rebuilt. The December over-collection is still open.**

Method: read-only checks on `data/analysis/*` against the archive. No expert labels yet; findings are anomalies a reviewer will see immediately.

## Events (`events_casualties`) — 62,466 events from 103,354 articles
| Finding | Evidence | Suggested fix |
|---|---|---|
| Over-merged giant cluster | One event holds 2,954 articles (mean 1.65, median 1) | Cap cluster size; require shared province + type + date window + named-entity/number overlap; re-split clusters > 25 articles |
| Two-thirds are not events | 41,818 of 62,466 are `general_news` singletons | Report event counts only for typed events; keep `general_news` out of event totals/charts |
| Non-Afghan items in casualty events | "1,300 IS killed by Russian airstrikes" (2015), "heat victims in Pakistan 1,233" | Apply the domestic filter before casualty extraction (country gazetteer + actor check) |
| Number mis-parsed as casualties | "3 million dollars aid to earthquake victims" → killed_median 1000 | Casualty regex must require a casualty verb/noun adjacent to the number; exclude currency/units |
| Pre-2014 dates still in | 119 events dated 2000–2013 | Exclude or quarantine rows with date < 2014-01-01 (e.g. TOLOnews 2000-01-01 placeholders) |
| Cumulative/aggregate claims | "3,500 Taliban killed recently", "23,000 killed in 9 years" counted as single events | Flag `is_cumulative_report` events and exclude from event-level totals |

## Quotes (`quotes`) — 122,818 quotes
| Finding | Evidence | Suggested fix |
|---|---|---|
| Speaker extraction picks non-persons | Top "speakers": «منبع» (source) 1,642; «هم‌چنان» (also) 932; «همین حال» 877; «حال» 588; «نهاد» 566; «واگذار میکند یا خیر» (a clause) | Require a named entity (PERSON/ORG from NER) or a known title+name pattern; add a stoplist of function words; validate on 200 sampled quotes |
| Wrong role | A quote by «آقای غنی» in 2018 labelled `taliban_official` | Role from title lexicon + entity dictionary, not from the nearest keyword; unknown roles → `unknown` |
| Dependent products inherit the noise | Gender-of-sources shares (about 10–12% female among "identified person quotes") are computed from these speakers | Rerun after speaker precision is fixed; validate gender inference on a labelled name sample before publishing |

## Other layers
- **Narrative networks:** 25,669 triples, 0 LLM-verified; keep as "rule-based, unverified" until a sample is checked.
- **Entity graph v2:** 180 nodes, 4 communities, modularity 0.119 (weak structure); communities mix people, places and organisations, so they are not informative as is. Try typed subgraphs (people only) or a larger node set.
- **Syndication:** 269 clusters, 13 cross-outlet (12 first by Etilaatroz, 1 by 8am). Plausible for two distinct newsrooms; fine to ship.
- **Time-series note (Claude):** the archive has a December over-collection (December = 10.7% of annual articles vs ~8% for other months; 2022–2024 Decembers hold 1,000–1,200 articles vs ~750 normal). Any raw-volume or raw-event-count series will show a false annual December peak. The time-series suite therefore uses shares; other products should normalise by weekly/monthly totals or fix the mining quota.

## Priority order for fixes
1. Quote speaker precision (blocks quote search, quote network, gender-of-sources).
2. Event over-merging + domestic filter before casualties (blocks event DB and conflict tracker).
3. December over-collection in the mining quotas (affects every volume-based chart).
