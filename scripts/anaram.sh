#!/usr/bin/env bash
# Run Anaram on this Mac.   scripts/anaram.sh start|stop|status|restart [port]
# Starts: answer model (8084), reranker (8082), embedder (8083), web app (default 8000). Stops only what it started.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
RUN="$ROOT/data/run"; LOG="$ROOT/data/logs"; mkdir -p "$RUN" "$LOG"
LLAMA="$ROOT/models/llama_bin/llama-b13269/llama-server"; PORT="${2:-8000}"; SLOTS="${ANARAM_SLOTS:-3}"  # 3 slots gave the best slow-end time with 5 people asking at once
up(){ curl -sf -m 2 "http://127.0.0.1:$1/$2" >/dev/null 2>&1; }
launch(){ # name port healthpath command...
  local n=$1 p=$2 h=$3; shift 3
  if up "$p" "$h"; then echo "$n: already running on $p"; return; fi
  if lsof -nP -iTCP:"$p" -sTCP:LISTEN >/dev/null 2>&1; then echo "$n: port $p is used by another program" >&2; exit 1; fi
  nohup "$@" >"$LOG/$n.log" 2>&1 & echo $! >"$RUN/$n.pid"
  for _ in $(seq 1 120); do up "$p" "$h" && { echo "$n: ready on $p"; return; }; sleep 1; done
  echo "$n: did not start, see $LOG/$n.log" >&2; exit 1; }
start(){
  launch llm 8084 health "$LLAMA" -m models/gemma4/gemma-4-26B_q4_0-it.gguf --alias gemma-4-26b --host 127.0.0.1 --port 8084 -ngl 99 -c $((SLOTS*6144)) -np "$SLOTS" -ub 2048 -b 4096 -fa on --jinja --reasoning-budget 0
  launch rerank 8082 health "$LLAMA" -m models/bge/bge-reranker-v2-m3-Q8_0.gguf --reranking --host 127.0.0.1 --port 8082 -ngl 99 -c 16384 -b 8192 -ub 8192 -np 4
  launch embed 8083 health "$LLAMA" -m models/bge/bge-m3-Q8_0.gguf --embedding --pooling cls --host 127.0.0.1 --port 8083 -ngl 99 -c 8192 -b 8192 -ub 8192 -np 4
  export ANARAM_BASE_URL=http://127.0.0.1:8084/v1 ANARAM_MODEL=gemma-4-26b ANARAM_PRIVATE="${ANARAM_PRIVATE:-true}" ANARAM_ENFORCE_PLANS="${ANARAM_ENFORCE_PLANS:-false}" PYTHONPATH="$ROOT/src" PYTHONDONTWRITEBYTECODE=1
  # caffeinate keeps the Mac awake while the app runs
  launch web "$PORT" healthz /usr/bin/caffeinate -s /usr/bin/sandbox-exec -D ROOT="$ROOT" -f deploy/mac-studio/app.sb "$ROOT/.venv/bin/python" -m anaram.cli --data-dir "$ROOT/data" serve --host 127.0.0.1 --port "$PORT" --llm-base-url "$ANARAM_BASE_URL" --llm-model "$ANARAM_MODEL"
}
stop(){ for n in web embed rerank llm; do f="$RUN/$n.pid"; if [[ -f $f ]]; then p=$(cat "$f"); pkill -P "$p" 2>/dev/null || true; kill "$p" 2>/dev/null && echo "$n: stopped" || echo "$n: was not running"; rm -f "$f"; fi; done; }
status(){ for x in "llm 8084 health" "rerank 8082 health" "embed 8083 health" "web $PORT healthz"; do set -- $x; up "$2" "$3" && echo "$1: up ($2)" || echo "$1: DOWN ($2)"; done; }
case "${1:-}" in start) start;; stop) stop;; restart) stop; sleep 2; start;; status) status;; *) sed -n 2,3p "$0"; exit 2;; esac
