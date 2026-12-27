#!/usr/bin/env bash
# Step and chirp test of the HD-1910 servos (deploy/servo_step.py) with the duck held by the neck,
# feet in the air. Stops robotd for the test and starts it again afterwards, whatever happens.
# Usage: servo_step.sh <out.jsonl> [host] [-- servo_step.py options, e.g. --joints left_knee --amp 0.2]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:?usage: servo_step.sh <out.jsonl> [host] [-- options]}"; shift
HOST=duck-cb6b
if [ $# -gt 0 ] && [ "$1" != "--" ]; then HOST="$1"; shift; fi
[ "${1:-}" = "--" ] && shift
ARGS=""; [ $# -gt 0 ] && ARGS="$(printf '%q ' "$@")"
STAGE="$(ssh "$HOST" 'mktemp -d /tmp/cdc-servo-step.XXXXXX')"
# pyserial is not installed system-wide on the duck: take the copy Studio ships.
scp -qr "$HERE/servo_step.py" "$HERE/../studio/studio/bus/feetech.py" "$HERE/../studio/deps/serial" "$HOST:$STAGE/"
REMOTE="trap 'systemctl start robotd' EXIT; systemctl stop robotd; sleep 1; python3 -I -B $STAGE/servo_step.py $ARGS > $STAGE/out.jsonl"
# DUCK_SUDO_PASS is optional; without it sudo asks.
if [ -n "${DUCK_SUDO_PASS:-}" ]; then
  printf '%s\n' "$DUCK_SUDO_PASS" | ssh "$HOST" "sudo -S -p '' bash -c $(printf %q "$REMOTE")" || r=$?
else
  ssh -t "$HOST" "sudo bash -c $(printf %q "$REMOTE")" || r=$?
fi
scp -q "$HOST:$STAGE/out.jsonl" "$OUT"; ssh "$HOST" "rm -rf $STAGE" || true
echo "$(grep -c '"q"' "$OUT") samples in $OUT; robotd started again"
exit "${r:-0}"
