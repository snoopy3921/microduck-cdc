#!/usr/bin/env bash
# Put the stock robotd, its robotd.toml, and on a fresh image its calibration mode back.
# Usage: rollback.sh [host]   (default duck-cb6b). Lay the duck down with balance off first.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; HOST="${1:-duck-cb6b}"
STAGE="$(ssh "$HOST" 'mktemp -d /tmp/cdc-rollback.XXXXXX')"
scp -q "$HERE"/{on-robot.sh,rpc.py} "$HOST:$STAGE/"
# DUCK_SUDO_PASS is optional; without it sudo asks.
if [ -n "${DUCK_SUDO_PASS:-}" ]; then
  printf '%s\n' "$DUCK_SUDO_PASS" | ssh "$HOST" "sudo -S -p '' bash $STAGE/on-robot.sh rollback; r=\$?; rm -rf $STAGE; exit \$r"
else
  ssh -t "$HOST" "sudo bash $STAGE/on-robot.sh rollback; r=\$?; rm -rf $STAGE; exit \$r"
fi
