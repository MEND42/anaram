#!/usr/bin/env bash
# Put Anaram online at a temporary Cloudflare address, and take it offline again.
#   scripts/online.sh start                          invited people only (personal links)
#   scripts/online.sh start a@x.com b@y.com          invited people only, and Cloudflare first emails them a one-time code
#   scripts/online.sh domain anaram.example.com     the permanent address (needs "cloudflared tunnel login" once)
#   scripts/online.sh stop | status
# The temporary address changes every time it is started; the permanent one does not.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
PID=data/run/online.pid; LOG=data/logs/online.log; CF=tools/cloudflared/cloudflared; mkdir -p data/run data/logs
running(){ [[ -f $PID ]] && kill -0 "$(cat $PID)" 2>/dev/null; }
private(){ # never publish an app that answers strangers
  local code; code=$(curl -s -o /dev/null -w '%{http_code}' -H 'Cf-Connecting-Ip: 192.0.2.1' http://127.0.0.1:8000/ || true)
  [[ $code == 401 ]] || { echo "Not going online: the app is not running in private mode (got $code). Run scripts/anaram.sh start" >&2; exit 1; }
}
url(){ [[ -f data/run/online.host ]] && { echo "https://$(cat data/run/online.host)"; return; }; grep -oE 'https://[a-z0-9-]+\.trycloudflare\.(com|app)' "$LOG" 2>/dev/null | head -1; }
case "${1:-}" in
  start) shift
    if running; then echo "already online: $(url)"; exit; fi
    private; rm -f data/run/online.host
    mail=(); for a in "$@"; do mail+=(--allowed-mail "$a"); done
    : >"$LOG"; nohup "$CF" tunnel --no-autoupdate --management-diagnostics=false --edge-ip-version 4 --url http://127.0.0.1:8000 ${mail[@]+"${mail[@]}"} >"$LOG" 2>&1 & echo $! >"$PID"
    for _ in $(seq 1 40); do u=$(url || true); [[ -n $u ]] && break; sleep 1; done
    [[ -n ${u:-} ]] || { echo "No address received, see $LOG" >&2; exit 1; }
    # an address is only useful once the internet can open it
    h=${u#https://}; ok=; echo "address: $u   (waiting until it opens, up to 3 minutes)"
    for _ in $(seq 1 18); do
      ip=$(dig +short @1.1.1.1 "$h" A | head -1 || true)
      if [[ -n $ip ]]; then c=$(curl -s -m 15 -o /dev/null -w '%{http_code}' --resolve "$h:443:$ip" "$u/" || true); [[ $c == 401 || $c == 302 || $c == 403 ]] && { ok=1; break; }; fi
      sleep 10
    done
    [[ -n $ok ]] || { kill "$(cat $PID)"; rm -f "$PID"; echo "Cloudflare did not publish the address. Offline again; try later." >&2; exit 1; }
    echo "online: $u"; echo "new link for a person:  .venv/bin/python -m anaram.cli invite \"Name\" --base-url $u" ;;
  domain) h="${2:-}"; [[ $h =~ ^[a-z0-9-]+(\.[a-z0-9-]+)+$ ]] || { echo "Give the full address, e.g. anaram.example.com" >&2; exit 2; }
    if running; then echo "already online: $(url)"; exit; fi
    private
    [[ -f ~/.cloudflared/cert.pem ]] || { echo "First run: $CF tunnel login" >&2; exit 1; }
    "$CF" tunnel info anaram >/dev/null 2>&1 || "$CF" tunnel create anaram
    "$CF" tunnel route dns anaram "$h"   # refuses to replace a record that already exists
    : >"$LOG"; nohup "$CF" tunnel --no-autoupdate --management-diagnostics=false --edge-ip-version 4 --url http://127.0.0.1:8000 run anaram >"$LOG" 2>&1 & echo $! >"$PID"
    echo "$h" | tee data/run/online.host >data/run/public_host; c=
    for _ in $(seq 1 30); do
      ip=$(dig +short @1.1.1.1 "$h" A | head -1 || true)
      [[ -n $ip ]] && c=$(curl -s -m 15 -o /dev/null -w '%{http_code}' --resolve "$h:443:$ip" "https://$h/" || true)
      [[ $c == 401 ]] && break; sleep 10
    done
    [[ $c == 401 ]] || { kill "$(cat $PID)"; rm -f "$PID" data/run/online.host; echo "The address did not open (last answer: ${c:-none}). Offline again, see $LOG" >&2; exit 1; }
    echo "online: https://$h"; echo "new link for a person:  .venv/bin/python -m anaram.cli invite \"Name\" --base-url https://$h" ;;
  stop) if running; then kill "$(cat $PID)"; echo "offline"; else echo "was not online"; fi; rm -f "$PID" data/run/online.host ;;
  status) running && echo "online: $(url)" || echo "offline" ;;
  *) sed -n 2,7p "$0"; exit 2 ;;
esac
