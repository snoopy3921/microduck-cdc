#!/usr/bin/env bash
# Install deploy/out/ and config/robotd.toml on the robot; goes back by itself if robotd is not healthy.
# Usage: install.sh [host]   (default duck-cb6b). Lay the duck down with balance off first.
# Stops if the robot's config differs from config/robotd.toml: `config.sh pull` keeps the robot's, USE_REPO_CONFIG=1 keeps ours.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; HOST="${1:-duck-cb6b}"
[ -f "$HERE/out/robotd" ] || { echo "run build.sh first" >&2; exit 1; }
if [ -z "${USE_REPO_CONFIG:-}" ] && ! "$HERE/config.sh" diff "$HOST"; then
  echo "The robot's config differs (above: < robot, > config/robotd.toml), so nothing was installed." >&2
  echo "Keep the robot's: deploy/config.sh pull    Use ours: USE_REPO_CONFIG=1 deploy/install.sh" >&2; exit 1
fi
STAGE="$(ssh "$HOST" 'mktemp -d /tmp/cdc-install.XXXXXX')"
scp -q "$HERE"/out/{robotd,robotctl,configd,SHA256SUMS} "$HERE"/{on-robot.sh,rpc.py} \
  "$HERE/systemd/zzzz-r17-cdc.conf" "$HERE/../config/robotd.toml" "$HOST:$STAGE/"
# DUCK_SUDO_PASS is optional; without it sudo asks.
if [ -n "${DUCK_SUDO_PASS:-}" ]; then
  printf '%s\n' "$DUCK_SUDO_PASS" | ssh "$HOST" "sudo -S -p '' bash $STAGE/on-robot.sh install; r=\$?; rm -rf $STAGE; exit \$r"
else
  ssh -t "$HOST" "sudo bash $STAGE/on-robot.sh install; r=\$?; rm -rf $STAGE; exit \$r"
fi
