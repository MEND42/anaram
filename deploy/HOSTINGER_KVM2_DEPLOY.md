# Deploying آنارام (Anaram) on Hostinger KVM 2 (2 vCPU · 8 GB RAM)

This production stack runs **the entire آنارام platform + your fine-tuned `Anaram-4B` Persian-language LLM for Afghanistan** inside your existing Hostinger KVM 2 VPS with **$0/month extra GPU costs**:

| Service | RAM Budget | Role |
|---|---|---|
| `anaram-llm` (`llama.cpp` server) | ~2.6 GB | Serves your standalone `anaram-4b-q4_k_m.gguf` Persian-language model for Afghanistan |
| `anaram-web` (FastAPI + DuckDB + LangGraph) | ~1.5 GB | 34-Province Atlas, 22,408-article archive, 81,669-chunk Hybrid RAG |
| `caddy` | ~60 MB | Reverse proxy + automatic free HTTPS |

---

## Step 1 — Train & Export `anaram-4b-q4_k_m.gguf` (~10–15 min on Colab)
1. Open `notebooks/train_anaram_4b_vps_gguf.ipynb` in Google Colab (A100/L4/T4).
2. Run Cells **1 → 6** to train Stage 1 SFT + Stage 2 DPO and export `anaram-4b-q4_k_m.gguf` (~2.5 GB) to Google Drive + Hugging Face (`MEND42/anaram-4b-afghan-persian-gguf`).

## Step 2 — Prepare Your Hostinger KVM 2 VPS
SSH into your Hostinger KVM 2 (Ubuntu 24.04) and install Docker:
```bash
sudo apt update && sudo apt install -y git curl docker.io docker-compose-v2
sudo systemctl enable --now docker
```

## Step 3 — Clone `آنارام` & Download Your Model + Archive Data
```bash
git clone https://github.com/MEND42/anaram.git
cd anaram
mkdir -p models data/articles/bundle data/rag data/training

# 1) Download your standalone 2.5 GB fine-tuned Persian-language model for Afghanistan from Hugging Face
curl -L -o models/anaram-4b-q4_k_m.gguf \
  https://huggingface.co/MEND42/anaram-4b-afghan-persian-gguf/resolve/main/anaram-4b-q4_k_m.gguf

# 2) Copy your archived Parquet + RAG embeddings from your Mac (run from your Mac):
# scp data/bundles/anaram_articles_all.parquet root@YOUR_VPS_IP:~/anaram/data/articles/bundle/
# scp data/rag/* root@YOUR_VPS_IP:~/anaram/data/rag/
# scp data/training/dataset_summary.json data/training/anaram_dari_dpo.jsonl root@YOUR_VPS_IP:~/anaram/data/training/
```

## Step 4 — Enable Automatic HTTPS (Optional Custom Domain)
Point your domain's `A` record (e.g., `anaram.org`) to your Hostinger VPS IP, then edit `deploy/Caddyfile`:
```caddyfile
anaram.org {
    encode gzip zstd
    reverse_proxy anaram-web:8000
}
```

## Step 5 — Launch `آنارام` 24/7!
```bash
docker compose up -d --build
docker compose logs -f anaram-llm anaram-web
```

## Optional: Nightly Automated News Update (Cron)
Keep your archive fresh every morning at 03:00 UTC:
```bash
crontab -e
# Add this line:
0 3 * * * cd ~/anaram && docker compose exec -T anaram-web anaram wp-mine --start-year 2026 --end-year 2026 --per-year 100 && docker compose exec -T anaram-web anaram embed
```
