#!/usr/bin/env bash
# Scripted face-up flip test (deploy/flip_test.py) with the duck lying on its back and side.
# Stops robotd for the test and starts it again afterwards, whatever happens.
# Usage: flip_test.sh <out.jsonl> [host] [-- flip_test.py options, e.g. --side left --cycles 4]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:?usage: flip_test.sh <out.jsonl> [host] [-- options]}"; shift
HOST=duck-cb6b
if [ $# -gt 0 ] && [ "$1" != "--" ]; then HOST="$1"; shift; fi
[ "${1:-}" = "--" ] && shift
ARGS=""; [ $# -gt 0 ] && ARGS="$(printf '%q ' "$@")"
STAGE="$(ssh "$HOST" 'mktemp -d /tmp/cdc-flip.XXXXXX')"
scp -qr "$HERE/flip_test.py" "$HERE"/flip_*.json "$HERE/../studio/studio/bus/feetech.py" "$HERE/../studio/deps/serial" "$HOST:$STAGE/"
REMOTE="trap 'systemctl start robotd' EXIT; systemctl stop robotd; sleep 1; python3 -I -B $STAGE/flip_test.py $ARGS > $STAGE/out.jsonl"
if [ -n "${DUCK_SUDO_PASS:-}" ]; then
  printf '%s\n' "$DUCK_SUDO_PASS" | ssh "$HOST" "sudo -S -p '' bash -c $(printf %q "$REMOTE")" || r=$?
else
  ssh -t "$HOST" "sudo bash -c $(printf %q "$REMOTE")" || r=$?
fi
scp -q "$HOST:$STAGE/out.jsonl" "$OUT"; ssh "$HOST" "rm -rf $STAGE" || true
echo "$(grep -c '"q"' "$OUT") samples in $OUT; robotd started again"
exit "${r:-0}"
