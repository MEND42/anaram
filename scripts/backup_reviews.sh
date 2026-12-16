#!/usr/bin/env bash
# Safe nightly copy of everything the experts wrote. Keeps 30 days. Optional off-site copy: ANARAM_BACKUP_TARGET=user@vps:/path
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; OUT="$ROOT/data/backups"; mkdir -p "$OUT"; D=$(date +%Y-%m-%d)
for db in anaram_capture anaram_accounts anaram_expert_reviews; do
  [[ -f "$ROOT/data/$db.db" ]] || continue
  sqlite3 "$ROOT/data/$db.db" ".backup '$OUT/$db-$D.db'"
  [[ "$(sqlite3 "$OUT/$db-$D.db" 'PRAGMA integrity_check')" == ok ]] || { echo "backup of $db is damaged" >&2; exit 1; }
done
find "$OUT" -name '*.db' -mtime +30 -delete
if [[ -n "${ANARAM_BACKUP_TARGET:-}" ]]; then scp -q "$OUT"/*-"$D".db "$ANARAM_BACKUP_TARGET/"; fi
echo "backup done: $D"
