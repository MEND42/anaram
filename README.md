# Anaram (انارم) — Afghan Dari Media Archive, Hybrid RAG + LangGraph & Fine-Tuning Pipeline

**Anaram** is an end-to-end Applied AI & Data Engineering suite for **Afghan Dari (Persian of Afghanistan)** media. It mines historical snapshots from the **Wayback Machine** across major Afghan outlets, normalizes Dari script and Solar Hijri (*Shamsi*) dates into a Parquet/DuckDB lakehouse, indexes them with multilingual **Hybrid RAG (Dense + BM25 RRF)** inside a **LangGraph Corrective & Dialect-Aware Agent**, and exports clean JSONL datasets for **QLoRA fine-tuning** of Afghan Dari language models.

## Covered Afghan Dari Outlets
- **Etilaatroz** (`etilaatroz.com`)
- **Hasht-e Subh / 8am** (`8am.af` & `8am.media`)
- **TOLOnews Dari** (`tolonews.com/fa/`)
- **Pajhwok Afghan News Dari** (`pajhwok.com/dr/`)
- **BBC Persian — Afghanistan** (`bbc.com/persian/afghanistan*` & `bbc.co.uk`)
- **Radio Azadi Dari** (`da.azadiradio.com` & `da.azadiradio.org`)
- **Afghanistan International** (`afintl.com`)

## Architecture

```mermaid
flowchart LR
    WB["Wayback Machine CDX & Snapshots"] --> CDX["1. Polite CDX Manifest Miner"]
    CDX --> EXT["2. Trafilatura + Afghan Dari Normalizer"]
    EXT --> LK["3. Parquet + DuckDB Lakehouse"]
    LK --> EMB["4a. Multilingual-E5 + BM25 Hybrid RAG"]
    EMB --> LG["LangGraph Corrective + Dari Dialect Critic"]
    LK --> FT["4b. CPT & SFT JSONL Export"]
    FT --> COLAB["Colab QLoRA Fine-Tuning (Unsloth/TRL)"]
    LK --> GD["Google Drive Archival Sync"]
```

## Quickstart

```bash
# 1. Install in editable mode
pip install -e ".[dev]"

# 2. Discover archived article URLs across all 7 outlets (2014–present)
anaram -v cdx --outlets all --start-year 2014 --end-year 2026 --limit 300

# 3a. Extract Wayback snapshots for archived outlets (BBC Dari, Azadi, Pajhwok, TOLOnews, AfIntl)
anaram -v extract --outlets all --max-per-manifest 50

# 3b. High-speed WordPress REST API mining for Etilaatroz & Hasht-e Subh (2014–2026, ~22K+ articles)
anaram -v wp-mine --outlets all --start-year 2014 --end-year 2026 --per-year 850

# 4. Build multilingual embeddings + BM25 Hybrid RAG index
anaram -v embed

# 5. Ask the LangGraph Corrective & Dialect-Aware RAG agent
anaram ask "وضعیت معارف و پوهنتون‌ها در افغانستان چگونه گزارش شده است؟"

# 6. Export fine-tuning datasets (CPT + SFT JSONL)
anaram prep-finetune

# 7. Sync datasets, embeddings, and Colab training notebook to Google Drive
anaram -v sync-drive
```

## Fine-Tuning Your Afghan Dari Model (`Qwen4-35B-A3B`)
Open `notebooks/train_anaram_dari_qlora.ipynb` in Google Colab (A100/L4 recommended; auto-falls back to GGUF-packed training on free T4) to fine-tune **`unsloth/Qwen4-35B-A3B`** with **Stage 1 SFT + Stage 2 DPO** directly from `MyDrive/Anaram/04_training_sets/` (`anaram_dari_sft.jsonl` + `anaram_dari_dpo.jsonl`).

Once trained (or hosted locally via Ollama/vLLM), point `anaram ask` to your fine-tuned model:
```bash
export ANARAM_BASE_URL="http://localhost:11434/v1"
export ANARAM_MODEL="anaram-qwen4-35b-dari"
anaram ask "گزارش رسانه‌ها درباره وضعیت اقتصادی کابل چه بوده است؟"
```

## Data Ethics & Copyright Note
This repository publishes **only** the archival mining pipeline, Afghan Dari normalization library, LangGraph/RAG application, and fine-tuning scripts. Raw scraped publisher articles are excluded via `.gitignore` and stored privately for research and model training.
