#!/usr/bin/env bash
# Let our robotd start after an install with LOCKED=1. Battery and servos connected, duck lying down.
# Locks again if it does not see 15 servos and the IMU. Does not make the duck stand.
# Usage: unlock.sh [host]   (default duck-cb6b).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; HOST="${1:-duck-cb6b}"
STAGE="$(ssh "$HOST" 'mktemp -d /tmp/cdc-unlock.XXXXXX')"
scp -q "$HERE"/{on-robot.sh,rpc.py} "$HOST:$STAGE/"
# DUCK_SUDO_PASS is optional; without it sudo asks.
if [ -n "${DUCK_SUDO_PASS:-}" ]; then
  printf '%s\n' "$DUCK_SUDO_PASS" | ssh "$HOST" "sudo -S -p '' bash $STAGE/on-robot.sh unlock; r=\$?; rm -rf $STAGE; exit \$r"
else
  ssh -t "$HOST" "sudo bash $STAGE/on-robot.sh unlock; r=\$?; rm -rf $STAGE; exit \$r"
fi
