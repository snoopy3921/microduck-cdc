#!/usr/bin/env bash
# Set how far the head camera picture is turned: mediad tells this angle to every viewer.
# Usage: camera.sh 0|90|180|270|default [host]   (default host duck-cb6b). Restarts the video for a few seconds.
#   0 = landscape, as the sensor sends it. default = the stock setting (90 on the Zero 3W).
set -euo pipefail
ANGLE="${1:-}"; HOST="${2:-duck-cb6b}"
[[ "$ANGLE" =~ ^(0|90|180|270|default)$ ]] || { echo "usage: camera.sh 0|90|180|270|default [host]" >&2; exit 1; }
REMOTE='set -e
CONF=/etc/systemd/system/mediad.service.d/zzzzzzzzz-camera-cdc.conf
rm -f "$CONF"; systemctl daemon-reload
if [ "$1" != default ]; then
  CMD="$(systemctl cat mediad | sed -n "s/^ExecStart=\(..*\)/\1/p" | tail -1)"     # the line in force now
  printf "[Service]\nExecStart=\nExecStart=%s --rotate %s\n" "$CMD" "$1" >"$CONF"; chmod 644 "$CONF"; systemctl daemon-reload
fi
systemctl restart mediad; sleep 6
systemctl is-active --quiet mediad || { rm -f "$CONF"; systemctl daemon-reload; systemctl restart mediad; echo "mediad did not start: setting removed" >&2; exit 1; }
echo "camera turn: $1"; systemctl show mediad -p ExecStart | grep -o "argv\[\]=[^;]*"'
# DUCK_SUDO_PASS is optional; without it sudo asks.
if [ -n "${DUCK_SUDO_PASS:-}" ]; then
  printf '%s\n' "$DUCK_SUDO_PASS" | ssh "$HOST" "sudo -S -p '' bash -c $(printf %q "$REMOTE") camera $ANGLE"
else
  ssh -t "$HOST" "sudo bash -c $(printf %q "$REMOTE") camera $ANGLE"
fi
