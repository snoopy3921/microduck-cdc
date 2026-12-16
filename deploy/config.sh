#!/usr/bin/env bash
# Compare the robot's robotd.toml and servo calibration with config/, or copy them here.
# Usage: config.sh diff|pull [host]   (default duck-cb6b)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; DO="${1:-}"; HOST="${2:-duck-cb6b}"
TMP="$(mktemp)"; trap 'rm -f "$TMP"' EXIT
[[ "$DO" = diff || "$DO" = pull ]] || { echo "usage: config.sh diff|pull [host]" >&2; exit 1; }
CHANGED=0
for FILE in robotd.toml hd1910-calibration.toml; do
  OURS="$HERE/../config/$FILE"
  scp -q "$HOST:/etc/robot/feetech-ft5/$FILE" "$TMP"
  if cmp -s "$TMP" "$OURS"; then echo "$FILE: the same"; continue; fi
  CHANGED=1; diff "$OURS" "$TMP" || true         # < config/   > robot
  if [ "$DO" = pull ]; then cat "$TMP" >"$OURS"; echo "config/$FILE updated"; fi
done
[ "$DO" = pull ] || exit "$CHANGED"
