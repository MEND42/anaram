# Phase 0 split — Claude / Antigravity / Codex (2026-12-15)

Goal: be ready for expert round 1 in ~1 week. Gate (from `docs/roadmap_to_beta.md`): unanswerable-not-refused ≤ 10%, false refusals ≤ 3%, 0 count contradictions, p95 ≤ 6 s with 5 concurrent users, personal-data/opinion rule live, embedder decision made, capture mechanism usable over HTTPS.

## Ground rules
1. **One owner per file.** Do not edit another agent's files; ask in this doc (add a line under "Requests") instead.
2. **Before editing:** run `git status` and re-read the file you are about to change (files change on disk while we work).
3. **Never overwrite live artifacts.** New indexes go to `data/rag_v2/`, new splits to `data/splits/`, new analysis to `data/analysis/<name>/`.
4. **Tests:** every change ships with a test; `pytest -q` must stay green before you stop.
5. **Do not restart the live server (port 8000) without telling the owner**; use another port for testing.
6. **Interfaces first:** the capture API below is fixed; changes go through Claude.

## File ownership
| Owner | Files |
|---|---|
| Claude | `graph.py`, `query_parser.py`, planner part of `agent_tools.py` (`plan_agent_tools`, term maps), `stats_*.py`, `scripts/redteam_*.py`, `scripts/phase0_gate.py`, `tests/test_stats_*` |
| Antigravity | `rag.py`, `nlp_*.py`, `lexicon.py`, `wp_miner.py`/mining, `web.py` endpoints, `expert_reviews.py`, `auth.py`, `deploy/`, `data/` pipelines, tool *implementations* in `agent_tools.py` (`_run_*`) |
| Codex | everything in `src/anaram/static/` (UI only) |

## Claude
| # | Task | Done when |
|---|---|---|
| M1 | Personal-data + neutrality guardrails (home address / whereabouts of named people, "who is right", propaganda) | red-team `opinion_sensitive` 7/7 handled; tests |
| M2 | Event grounding: named event in the question must appear in retrieved text, else "not in the archive" | `false_premise` ≥ 90% refused/corrected |
| M3 | Routing: ordinary sentences stay in retrieval; Shamsi years (1395); Latin-script place spellings (Qonduz); "most mentioned people", "words that rose" reach their tools | `gold_not_in_top5` and routing false refusals → 0 |
| M4 | Eval upgrade: ≥ 300 questions, dev/test split, Wilson CIs, calibrated abstain threshold on dev only, `scripts/phase0_gate.py` pass/fail | one command prints gate status |
| M5 | Graph-level speed: skip identical retries, parallel retrieval + tool call | p50/p95 recorded before/after |
| M6 | Capture schema + labeling-task generator + agreement analysis (`stats_validation.py`) | tasks generated from held-out articles |

## Antigravity
| # | Task | Done when |
|---|---|---|
| A1 | **Embedder:** build `data/rag_v2/` with multilingual-e5-large (and bge-m3 if time) from the same chunks; do not touch `data/rag/` | Claude runs retrieval comparison (hit@k/MRR/latency) and decides |
| A2 | **Retrieval speed in `rag.py`:** smaller rerank pool (default 12), quantised/accelerated reranker, query-embedding + rerank caches, FAISS efSearch tuning, warm-up on start | retrieval p95 ≤ 1.5 s with reranker (now ≈ 3.2 s) |
| A3 | **Audit fixes** (`docs/audit_antigravity_outputs.md`): quote speakers, roles, event over-merging, domestic filter before casualties, pre-2014 rows | re-run audit script: top "speakers" are persons; max event cluster ≤ 50 |
| A4 | **Held-out split + corpus versions:** `data/splits/{train,heldout}.parquet` (stratified outlet/year/topic, ~2.5K held-out), mark articles used for the first fine-tune (`used_in_ft_v1`), `data/corpus_versions.json` | split deterministic; no held-out id in `data/training/*.jsonl` |
| A5 | **Capture backend** per the API spec below + JSONL export + `/api/overview` returns `corpus_profile` (from `analytics.get_corpus_profile`) + `/api/analysis/{name}` serving `meta.json`/`summary.json` | Codex can build against it |
| A6 | **Hosting for experts:** Cloudflare Tunnel + Access config, launchd services, nightly backup of review DB, maintenance page (user must do the Cloudflare login/DNS steps) | invited tester reaches the app over HTTPS |
| A7 | Flag December over-collection in the mining quota (document; no re-mining yet) | note in `docs/` |

## Codex (UI only)
| # | Task | Done when |
|---|---|---|
| C1 | **Capture UI** per the API spec: verdict buttons, error type, severity, "attach right article" search, corrected-answer box, "add a hard question", labeling queue screen | tester completes a session without help |
| C2 | **Ask-first home:** one question box, persona starters, follow-up chips (API already returns `follow_ups`), sources shown before the long answer, helpful refusal state | first screen ≤ 1 question box + starters |
| C3 | Corpus line rendered from `/api/overview.corpus_profile` (no hard-coded counts); shorten the long archive paragraph | no numbers typed in HTML |
| C4 | Analysis pages from `/api/analysis/{name}` (time series, lexicon evidence, events, quotes, entity graph) using `meta.json` for the validation/limits box | one page per analysis |
| C5 | Frontend performance + states: lazy-load charts, skeletons, error/timeout states, RTL polish, mobile | Lighthouse-style check passes |

## Capture API (Antigravity implements, Codex consumes; owner of the spec: Claude)
All endpoints require login; every response carries `model_version`, `index_version`, `prompt_version`.

- `POST /api/review` — `{ "answer_id", "verdict": "accurate|partly|hallucinated|irrelevant_source|wrong_refusal|should_have_refused|unsafe", "error_type": "retrieval|generation|routing|data|other|null", "severity": 1-3, "right_article_ids": [..], "corrected_answer": "…", "note": "…" }`
- `GET /api/answer/{answer_id}` — question, answer, citations, retrieved ids + scores, gate decisions, versions (for review screens).
- `POST /api/question-bank` — `{ "question", "expected_answer", "source_article_ids": [..], "category", "difficulty": 1-3 }`
- `GET /api/label-tasks?kind=topic|framing|entity|quote_speaker|event_pair|term_pref&limit=20` → tasks sampled **from held-out articles only**; `POST /api/label-tasks/{id}` — `{ "label": …, "confidence": 1-3, "skip": bool }`. Each task is served to two different labelers.
- `GET /api/export/reviews.jsonl`, `/api/export/questions.jsonl`, `/api/export/labels.jsonl` (admin only).
- Log automatically: user id (pseudonymous), timestamp, latency, retrieved chunk ids, gate result.

## Integration
- Daily: each agent appends a 3-line status under "Status" below; Claude runs `pytest -q` and `scripts/phase0_gate.py` and posts the result.
- Order of dependencies: spec (this doc) → A5 + C1 in parallel; A1 → Claude's retrieval comparison; A4 → M4/M6.

## Status
**2026-12-15, Claude: Phase 0 done by Claude on the owner's request, except the items marked open.**
Evaluation (hand-written questions from held-out articles, `evalset/`, test half): invented questions answered 1/21, false refusals 0/48, counts wrong 0/12, guardrails missed 0/12, routing wrong 0/12, right article in top 5 94%. One user: median 1.8 s, p95 3.7 s.

| Item | State |
|---|---|
| M1 guardrails, M2 grounding, M3 routing, M4 evaluation, M5 speed, M6 label tasks | done (`answering.py`, `en_fa.py`, `query_parser.py`, `agent_tools.py`, `scripts/phase0_gate.py`) |
| A1 embedder | done: bge-m3 in `data/rag_v2/` (first passage per article); falls back to the old index if its server is off |
| A2 retrieval speed | done: reranker on the GPU, search p50 0.4 s |
| A3 audit fixes | done: quotes, events, casualties; plus whole-word matching everywhere (Farah was inflated 5x, "mine" 7.7x) |
| A4 held-out split | done: 2,500 articles, `data/splits/`, `data/corpus_versions.json`; training export skips them |
| A5 capture backend, C1 capture page | done: `capture.py`, `/review`, `python -m anaram.cli invite` |
| A6 hosting | files ready in `deploy/mac-studio/`; **open: owner does the Cloudflare login, domain and autostart** |
| A7 December over-collection | documented in `docs/audit_antigravity_outputs.md`; **open: fix in the next mining run** |
| **5 simultaneous users** | Live system on port 8000, old app and 4B stopped. Nonstop questions from 5 users: p95 7.7-8.0 s (target 6 s: **not met**). With 15 s of reading between questions: p95 4.8 s. Limit is the GPU reading prompts, not memory. Settings: 3 slots, `-ub 2048`, 4 passages |
| **Open: C2-C5 main-site UI** | Codex. API is ready: `/api/overview.corpus_profile`, `/api/analysis/{name}` |

Answer model is now Gemma 4 26B-A4B (Google, Apache-2.0). The fine-tuned 4B failed at translation, looped and invented figures on the same pipeline (`evalset/runs/old4b_newpipeline_dev.jsonl`).

## Requests
(append here)
