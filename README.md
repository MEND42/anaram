<p align="center">
  <img src="src/anaram/static/anaram-logo.png" alt="آنارام (Anaram) Logo" width="140" />
</p>

# آنارام (Anaram) — Media Intelligence for Afghanistan, 34-Province Atlas, Hybrid RAG + LangGraph & Fine-Tuning

**آنارام (Anaram)** is an end-to-end Applied AI & Data Engineering platform for **Persian (Afghanistan) (`فارسی افغانستان`)** media. It mines historical archives (2014–2026) from the **Wayback Machine** and outlet REST APIs across 7 major Persian-language outlets in Afghanistan, normalizes Persian script and Afghanistan’s Solar Hijri (*Shamsi*) dates into a DuckDB/Parquet lakehouse, indexes chunks with **disk-backed FAISS HNSW + SQLite FTS5 Hybrid RAG** inside a **LangGraph Analytics Router & Dialect-Aware Agent**, serves an interactive **34-Province Media Atlas**, and exports clean CPT / SFT / DPO JSONL datasets for fine-tuning.

## Covered Persian-language Outlets in Afghanistan (2014–2026)
- **Etilaatroz (اطلاعات روز)** — `etilaatroz.com`
- **Hasht-e Subh / 8am (روزنامه ۸صبح)** — `8am.af` & `8am.media/fa/`
- **TOLOnews Persian (طلوع‌نیوز)** — `tolonews.com/fa/`
- **Pajhwok Afghan News Persian (پژواک)** — `pajhwok.com/dr/` & `/fa/`
- **BBC Persian — Afghanistan (بی‌بی‌سی فارسی)** — `bbc.com/persian/afghanistan*` & `bbc.co.uk`
- **Radio Azadi Persian (رادیو آزادی)** — `da.azadiradio.com` & `da.azadiradio.org`
- **Afghanistan International (افغانستان اینترنشنال)** — `afintl.com` (2021–2026)

## Architecture

```mermaid
flowchart LR
    SRC["Wayback CDX + WP REST API"] --> NORM["1. Persian (Afghanistan) Normalizer & Shamsi Dates"]
    NORM --> LK["2. Parquet + DuckDB Lakehouse"]
    LK --> IDX["3a. FAISS HNSW (multilingual-e5-large) + SQLite FTS5"]
    IDX --> LG["LangGraph Router: DuckDB Analytics + Hybrid RAG + Dialect Critic"]
    LG --> WEB["FastAPI + Interactive 34-Province Atlas UI"]
    LK --> FT["3b. CPT / SFT / DPO JSONL Export"]
    FT --> COLAB["Colab QLoRA + DPO (Qwen4-35B-A3B & Anaram-4B GGUF)"]
    LK --> GD["Google Drive Archival Sync"]
```

## Key Production Engineering Highlights
- **Scalable Disk-Backed Hybrid Retrieval ([rag.py](src/anaram/rag.py)):** Uses **FAISS HNSW** (`vectors.faiss`) + **SQLite FTS5 BM25** (`chunks_fts.db`) fused with Reciprocal Rank Fusion (RRF). Never loads all chunk dicts or rebuilds BM25 in RAM at startup. Default embedder: **`intfloat/multilingual-e5-large`** (1024-dim, strong Persian performance; override with `--model`).
- **Model-Agnostic Relevance Grading ([graph.py](src/anaram/graph.py)):** Grades retrieved chunks using relative RRF ratio, within-pool dense z-score separation, and normalized token overlap—works cleanly across MiniLM, E5-Large, or BGE-M3 without brittle hard-coded score thresholds.
- **Interactive 34-Province Afghanistan Atlas & Researcher Workbench ([web.py](src/anaram/web.py)):** Real ADM1 GeoJSON choropleth map, pre/post-August 2021 era-shift analytics, outlet framing breakdown, slide-over article viewer with APA/BibTeX citations, metadata-only CSV exports, and full `فارسی افغانستان` (RTL) ↔ English (LTR) switching.
- **Computational NLP Intelligence Suite (`anaram build-nlp`):**
  - **Learned Topics ([nlp_topics.py](src/anaram/nlp_topics.py)):** BERTopic-architecture UMAP (FAISS exact k-NN) + HDBSCAN + c-TF-IDF topic discovery over corpus embeddings with yearly evolution (2014–2026) and pre/post-2021 era-shift tracking.
  - **NER & Entity Co-occurrence Network ([nlp_ner.py](src/anaram/nlp_ner.py)):** Extracts `PERSON`, `ORG`, `LOC`, and `DATE` entities across the archive into DuckDB-queryable Parquet tables and an interactive D3 co-occurrence graph comparing pre- vs. post-2021 alliances and prominence.
  - **Sentiment, Stance & Editorial Framing ([nlp_framing.py](src/anaram/nlp_framing.py)):** Lightweight embedding-based multi-class classifier (supports teacher-student LLM gold samples via `anaram label-framing-sample`) comparing Security, Rights, Economy, Governance & Humanitarian framing and editorial tone across all 7 outlets and both eras.
  - **Cross-Outlet Event Clustering & Timelines ([nlp_events.py](src/anaram/nlp_events.py)):** FAISS cosine + 5-day temporal window + lexical confirmation clustering that surfaces who broke each story first and compares how every newsroom framed it side-by-side.
  - **Structured Claim Extraction & Verification ([graph.py](src/anaram/graph.py)):** `verify` mode extracts atomic claims, runs dual-stance retrieval (supporting vs. contradicting/denial evidence), and returns grounded verdicts (`SUPPORTED`, `CONTESTED`, `REFUTED`, `INSUFFICIENT_EVIDENCE`) with citations.
  - **Persian Lexicon Observatory for Afghanistan ([lexicon.py](src/anaram/lexicon.py)):** 88 Persian word pairs from Afghanistan and Iran + 35 Pashto administrative loanwords measuring authenticity and lexical shift by outlet and year.
  - **Keyness & Collocations ([nlp_keyness.py](src/anaram/nlp_keyness.py)):** Dunning's Log-Likelihood ($G^2$) "Words That Rose or Fell" (2014–21 vs. 2021–26), distinctive TF-IDF vocabulary per outlet and province, and PMI bigram collocations.
  - **Grounded AI Summaries ([nlp_summaries.py](src/anaram/nlp_summaries.py)):** Cached per-province, per-period, and per-event Persian (Afghanistan) summaries generated by the fine-tuned model (with transparent grounded extractive fallback when offline).
- **Researcher Pro & SaaS Platform Capabilities:**
  - **Accounts, API Keys & Plan Quotas ([auth.py](src/anaram/auth.py)):** SQLite-backed user accounts, `X-API-Key` (`anaram_pk_...`) authentication, Free tier (Atlas + multi-filter search + 3 `/api/ask` calls/day + 500-row CSV) vs. Pro tier (unlimited asks, NLP endpoints, 25,000-row CSV/JSONL exports, custom analysis, spike alerts, and PDF/Word reports). Controlled via `ANARAM_ENFORCE_PLANS` and `ANARAM_ALLOW_DEMO_UPGRADE`.
  - **Tool-Using LangGraph Agent ([agent_tools.py](src/anaram/agent_tools.py), [graph.py](src/anaram/graph.py)):** Replaces single-regex routing with 8 callable analytics tools (`get_learned_topics`, `get_entity_cooccurrence`, `get_sentiment_and_framing`, `compare_cohorts`, `get_province_analysis`, `get_keyword_trend`, `get_event_timelines`, `get_lexicon_analysis`) supporting multi-tool chaining via OpenAI function-calling or semantic schema planning.
  - **Bring-Your-Own Multi-Filters & Bulk Exports ([analytics.py](src/anaram/analytics.py)):** Combine `outlet`, `province`, `learned_topic_id`, `entity`, `framing`, `tone`, `keyword`, and year range simultaneously in Search, CSV, and Pro JSONL exports.
  - **Custom Analysis & Coverage Spike Alerts ([custom_analysis.py](src/anaram/custom_analysis.py), [alerts.py](src/anaram/alerts.py)):** Saved queries, custom Persian (Afghanistan) keyword dictionaries, Cohort A vs. Cohort B comparisons, and statistical coverage-spike alert rules (`anaram run-alerts`) with optional webhook delivery.
  - **PDF & Word (`.docx`) Policy Briefs ([reports.py](src/anaram/reports.py)):** Generates publication-ready PDF and Word reports with RTL Persian shaping, embedded charts, metrics tables, and permanent Wayback Machine citations (`POST /api/reports/generate`).
- **Real Training Logs Only:** Training curves in the UI are loaded strictly from `data/training/training_logs.json` imported via `anaram import-training-log <trainer_state.json>` (never hard-coded in source).

## Quickstart

```bash
# 1. Install in editable mode
pip install -e ".[dev]"

# 2. Discover archived article URLs across all 7 outlets (2014–present)
anaram -v cdx --outlets all --start-year 2014 --end-year 2026 --limit 300

# 3a. Extract Wayback snapshots for archived outlets
anaram -v extract --outlets all --max-per-manifest 50

# 3b. High-speed WordPress REST API mining for Etilaatroz & Hasht-e Subh
anaram -v wp-mine --outlets all --start-year 2014 --end-year 2026 --per-year 850

# 4. Build disk-backed FAISS HNSW + SQLite FTS5 Hybrid RAG index (multilingual-e5-large)
anaram -v embed --model intfloat/multilingual-e5-large

# 4b. Build full Computational NLP Intelligence Suite (learned topics, NER, framing, events, keyness, lexicon)
anaram -v build-nlp

# 5. Launch the interactive 34-Province Atlas, Events, NLP Observatory & LangGraph Web App
anaram serve --host 127.0.0.1 --port 8000

# 6. Export CPT, SFT & DPO datasets for fine-tuning
anaram prep-finetune

# 7. Import real Hugging Face trainer_state.json logs into the UI
anaram import-training-log path/to/trainer_state.json --model-name "Anaram-Qwen4-35B-A3B" --stage SFT

# 8. Run full unit & API test suite
pytest -v
```

## Adding articles and refreshing the charts

1. `python scripts/thin_days_probe.py` counts what the two newspapers published on days with fewer than 10 archived articles.
2. `python scripts/fill_thin_days.py` collects the missing ones into `data/staging/thin_days/`.
3. `python scripts/add_articles.py data/staging/thin_days` adds them to the archive and the search index (the old index is kept in `data/backups/`).
4. `python scripts/build_explore.py` recounts the numbers behind Explore > Charts and Explore > 3D network.
5. Restart the web app and run the accuracy tests again (`scripts/phase0_gate.py`, `scripts/check_day_questions.py`).

## Fine-Tuning & VPS Deployment
- **Flagship Model (`Qwen4-35B-A3B`, SFT + DPO):** [notebooks/train_anaram_dari_qlora.ipynb](notebooks/train_anaram_dari_qlora.ipynb)
- **Compact 2.5 GB VPS Model (`Anaram-4B` merged Q4_K_M GGUF):** [notebooks/train_anaram_4b_vps_gguf.ipynb](notebooks/train_anaram_4b_vps_gguf.ipynb)
- **Hostinger KVM 2 (8 GB RAM) Production Deployment:** See [deploy/HOSTINGER_KVM2_DEPLOY.md](deploy/HOSTINGER_KVM2_DEPLOY.md), [Dockerfile](Dockerfile), and [docker-compose.yml](docker-compose.yml).

## Copyright, Fair Use & Data Licensing
- **Public Repository:** Contains only pipeline code, Persian (Afghanistan) normalizer, LangGraph/RAG engine, 34-province GeoJSON boundaries (CC-BY 4.0 via geoBoundaries), tests, and training notebooks. Raw publisher articles are gitignored.
- **Fair-Use Display Default (`ANARAM_ARTICLE_DISPLAY_MODE=snippet`):** By default, `/api/article/{id}` displays only a short fair-use excerpt (~460 characters) with full publisher attribution, APA/BibTeX citations, and a permanent link to the original publisher / Wayback Machine snapshot. CSV exports contain **metadata and archival URLs only** (never full article body text). Full-text viewing requires explicit opt-in (`ANARAM_ARTICLE_DISPLAY_MODE=full`) for private offline academic research. Before offering paid commercial access to publisher-derived content, obtain appropriate publisher licensing or legal counsel for your jurisdiction.
