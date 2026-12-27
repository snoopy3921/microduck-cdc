#!/usr/bin/env bash
# Install deploy/out/ and config/robotd.toml on the robot; goes back by itself if robotd is not healthy.
# Usage: install.sh [host]   (default duck-cb6b). Lay the duck down with balance off first.
# LOCKED=1: install without servos or battery. robotd stays off, also after a reboot, until unlock.sh.
# Stops if the robot's config differs from config/robotd.toml: `config.sh pull` keeps the robot's, USE_REPO_CONFIG=1 keeps ours.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; HOST="${1:-duck-cb6b}"
[ -f "$HERE/out/robotd" ] || { echo "run build.sh first" >&2; exit 1; }
if [ -z "${USE_REPO_CONFIG:-}" ] && ! "$HERE/config.sh" diff "$HOST"; then
  echo "The robot's config differs (above: < config/robotd.toml, > robot), so nothing was installed." >&2
  echo "Keep the robot's: deploy/config.sh pull    Use ours: USE_REPO_CONFIG=1 deploy/install.sh" >&2; exit 1
fi
STAGE="$(ssh "$HOST" 'mktemp -d /tmp/cdc-install.XXXXXX')"
scp -q "$HERE"/out/{robotd,robotctl,configd,SHA256SUMS} "$HERE"/{on-robot.sh,rpc.py} \
  "$HERE/systemd/zzzz-r17-cdc.conf" "$HERE/../config/"{robotd.toml,hd1910-calibration.toml} "$HOST:$STAGE/"
# Servo P/D/torque limit: only if config/servo-test-parameters.json exists; without it the robot
# runs robotd's own arm values (P from the walk contract, D0, limit 1000), as the replica does.
if [ -f "$HERE/../config/servo-test-parameters.json" ]; then scp -q "$HERE/../config/servo-test-parameters.json" "$HOST:$STAGE/"; fi
scp -qr "$HERE/../behavior/getup" "$HOST:$STAGE/"
# DUCK_SUDO_PASS is optional; without it sudo asks.
if [ -n "${DUCK_SUDO_PASS:-}" ]; then
  printf '%s\n' "$DUCK_SUDO_PASS" | ssh "$HOST" "sudo -S -p '' env LOCKED=${LOCKED:+1} bash $STAGE/on-robot.sh install; r=\$?; rm -rf $STAGE; exit \$r"
else
  ssh -t "$HOST" "sudo env LOCKED=${LOCKED:+1} bash $STAGE/on-robot.sh install; r=\$?; rm -rf $STAGE; exit \$r"
fi
