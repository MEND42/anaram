# Statistical modelling & network analysis — split between Claude and Antigravity

Status on 2026-12-15: none of the items below were built by Claude. What already exists (built by Antigravity, not yet validated): learned topics (`nlp_topics`), framing/tone classifier (`nlp_framing`), NER + entity co-occurrence graph (`nlp_ner`), keyness/word shifts (`nlp_keyness`), Afghan-vs-Iranian lexicon (`lexicon`), cross-outlet events with first-mover leaderboard (`nlp_events`).

## Ground rules (both agents)
1. **One owner per module.** Never edit the other's files. Claude owns `src/anaram/stats_*.py` and `tests/test_stats_*.py`; Antigravity owns `nlp_*.py`, `agent_tools.py`, `web.py` endpoints (Codex owns the UI).
2. **Output contract.** Every analysis writes to `data/analysis/<name>/` as Parquet/JSON plus a `meta.json` with: `method`, `parameters`, `n_articles`, `date_range`, `outlets_covered`, `sampling_caveat`, `validation_status` (`none|internal|expert`), `limits_note`, `generated_at`. The UI renders the validation page and limits note from this file.
3. **Held-out & versioning.** Use `corpus_version` / `split` fields once the wave-3 hygiene work lands; never evaluate on articles used in fine-tuning.
4. **Tests.** Each module ships with unit tests (synthetic data with known answer) and a smoke test on the real archive.

## Claude — methods, validation, time series (read-only on `data/`)
| # | Item | Notes |
|---|---|---|
| C1 | **Validation framework + validation pages** | Agreement stats (Cohen/Krippendorff), confusion matrices, calibration; used for framing/tone, topics, NER, event dedup. Needs expert labels later. |
| C2 | **Sampling reweighting** | Use per-day totals (`wp_total_that_day` when mined; otherwise archived-count denominators) so shares are not distorted. |
| C3 | **Time-series suite** | STL (weekly/annual) → change-point (PELT) → interrupted time series around Aug 2021 (outlet/province comparison) → burst detection/anomaly alerts → coverage forecasts (labelled as coverage, not events). |
| C4 | **Hawkes / self-exciting models** | Follow-up reporting after trigger events; fit on event layer once available. |
| C5 | **Lexicon evidence** | Corpus-frequency table for Afghan vs Iranian forms per outlet/year; replaces the hand-written dialect map (several entries are contested or semantically wrong, e.g. `بمب‌گذاری→ماین‌گذاری`). |
| C6 | **Evaluation of Antigravity's outputs** | Red-team set (`docs/redteam/`), event-dedup precision/recall, entity-linking spot checks. |

## Antigravity — pipelines & heavy compute (owns `nlp_*`)
| # | Item | Notes |
|---|---|---|
| A1 | **Event database with casualty counts** | Dedup events across outlets, extract casualties with confidence and source spans; fix "article count vs event count" wording at the source. |
| A2 | **Entity graph v2** | Leiden communities, centrality over time, evolving ego networks (person/org dossiers). |
| A3 | **Quotes** | Extract quotes with speaker, role, offset; build quote network (who quotes/answers whom). |
| A4 | **Bipartite networks** | Province–topic and outlet–source. |
| A5 | **Narrative networks** | Actor–action–target triples (LLM extraction with span-level evidence). |
| A6 | **Dynamic topics** | Topic evolution with outlet/era covariates; hierarchy. |
| A7 | **Spatial** | District-level gazetteer, hotspot maps, coverage-vs-events gap index (needs A1). |
| A8 | **Syndication / near-duplicate clusters** | MinHash clusters; first-mover and copy detection. |
| A9 | **Diachronic embeddings** | Word-meaning drift (needs embedding compute). |
| A10 | **Gender-of-sources extraction** | Extraction only; Claude owns the validation (C1). Sensitive: needs expert-validated name lists and an opt-out for private individuals. |

## Order of work (suggested)
1. Claude C1+C2, Antigravity A1 (events/casualties) — foundations other items need.
2. Claude C3 (time series), Antigravity A2+A3 (graph, quotes).
3. Claude C5, C4; Antigravity A6, A8.
4. Antigravity A4, A5, A7, A9, A10 with C1 validation each.
5. Codex builds UI for each once its `meta.json` exists.
