#!/usr/bin/env bash
# Starts Anaram at login and backs up expert reviews every night at 03:30. Remove with:  install_autostart.sh --remove
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; LA="$HOME/Library/LaunchAgents"; mkdir -p "$LA" "$ROOT/data/logs"
A="$LA/ai.gandom.anaram.app.plist"; B="$LA/ai.gandom.anaram.backup.plist"
if [[ "${1:-}" == --remove ]]; then for f in "$A" "$B"; do launchctl bootout "gui/$UID" "$f" 2>/dev/null || true; rm -f "$f"; done; echo removed; exit; fi
plist(){ cat <<P
<?xml version="1.0" encoding="UTF-8"?><!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict><key>Label</key><string>$1</string>
<key>ProgramArguments</key><array><string>/bin/bash</string><string>$ROOT/scripts/$2</string>$3</array>
$4<key>StandardOutPath</key><string>$ROOT/data/logs/$1.log</string><key>StandardErrorPath</key><string>$ROOT/data/logs/$1.log</string>
<key>AbandonProcessGroup</key><true/></dict></plist>
P
}
# every 2 minutes "start" is run again: it does nothing when all is well and restarts whatever has died
plist ai.gandom.anaram.app anaram.sh "<string>start</string>" "<key>RunAtLoad</key><true/><key>StartInterval</key><integer>120</integer>" >"$A"
plist ai.gandom.anaram.backup backup_reviews.sh "" "<key>StartCalendarInterval</key><dict><key>Hour</key><integer>3</integer><key>Minute</key><integer>30</integer></dict>" >"$B"
for f in "$A" "$B"; do plutil -lint "$f"; launchctl bootout "gui/$UID" "$f" 2>/dev/null || true; launchctl bootstrap "gui/$UID" "$f"; done
echo "installed"
