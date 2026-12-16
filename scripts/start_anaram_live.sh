#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_BIN="$ROOT_DIR/models/llama_bin/llama-b13269/llama-server"
MODEL_PATH="$ROOT_DIR/models/anaram-4b-q4_k_m.gguf"

if [[ ! -f "$MODEL_PATH" ]]; then
  echo "Model not found at $MODEL_PATH"
  exit 1
fi

echo "Starting Anaram-4B (Metal GPU) on http://127.0.0.1:8081 ..."
"$LLAMA_BIN" \
  --model "$MODEL_PATH" \
  --alias anaram-4b \
  --host 127.0.0.1 \
  --port 8081 \
  --ctx-size 8192 \
  --n-gpu-layers 99 \
  --threads 8 &
LLAMA_PID=$!
trap 'kill $LLAMA_PID 2>/dev/null || true' EXIT

for _ in $(seq 1 30); do
  if curl -sf http://127.0.0.1:8081/health >/dev/null 2>&1; then
    break
  fi
  sleep 0.5
done

echo "Starting آنارام (Anaram) web server on http://127.0.0.1:8000 ..."
exec "$ROOT_DIR/.venv/bin/python" -m anaram.cli --data-dir "$ROOT_DIR/data" serve \
  --host 127.0.0.1 \
  --port 8000 \
  --llm-base-url http://127.0.0.1:8081/v1 \
  --llm-model anaram-4b
