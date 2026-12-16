#!/usr/bin/env bash
# Put studio/ on the robot (port 8000), or go back to the stock Studio. Never touches robotd or the motors.
# Usage: studio.sh install|rollback [host]   (default duck-cb6b)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; DO="${1:-}"; HOST="${2:-duck-cb6b}"
[[ "$DO" = install || "$DO" = rollback ]] || { echo "usage: studio.sh install|rollback [host]" >&2; exit 1; }
STAGE="$(ssh "$HOST" 'mktemp -d /tmp/cdc-studio.XXXXXX')"
if [ "$DO" = install ]; then
  tar -C "$HERE/../studio" -cz --exclude=__pycache__ run.py studio web deps deploy | ssh "$HOST" "cat > $STAGE/studio.tgz"
fi
scp -q "$HERE/studio-on-robot.sh" "$HERE/systemd/zzzzzzzzz-studio-cdc.conf" "$HOST:$STAGE/"
# DUCK_SUDO_PASS is optional; without it sudo asks.
if [ -n "${DUCK_SUDO_PASS:-}" ]; then
  printf '%s\n' "$DUCK_SUDO_PASS" | ssh "$HOST" "sudo -S -p '' bash $STAGE/studio-on-robot.sh $DO; r=\$?; rm -rf $STAGE; exit \$r"
else
  ssh -t "$HOST" "sudo bash $STAGE/studio-on-robot.sh $DO; r=\$?; rm -rf $STAGE; exit \$r"
fi
