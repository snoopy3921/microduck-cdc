#!/usr/bin/env bash
# Switch parts of the robot's software on and off. Nothing is deleted.
# Usage: parts.sh status | bare | on PART | off PART    (robot: $DUCK_HOST, default duck-cb6b)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; HOST="${DUCK_HOST:-duck-cb6b}"
[ $# -ge 1 ] || { sed -n 2,3p "$0"; exit 1; }
F="$(ssh "$HOST" 'mktemp /tmp/cdc-parts.XXXXXX')"
scp -q "$HERE/parts-on-robot.sh" "$HOST:$F"
if [ -n "${DUCK_SUDO_PASS:-}" ]; then
  printf '%s\n' "$DUCK_SUDO_PASS" | ssh "$HOST" "sudo -S -p '' bash $F $*; r=\$?; rm -f $F; exit \$r"
else
  ssh -t "$HOST" "sudo bash $F $*; r=\$?; rm -f $F; exit \$r"
fi
