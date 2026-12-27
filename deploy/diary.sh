#!/usr/bin/env bash
# Install diary/diary.py: the duck writes what it does (battery, policy, falls, warnings) to its SD card,
# one file per power-on, read in Studio's "Nhật ký" tab. Or remove it. Never moves the duck.
# Usage: diary.sh install|remove|pull [host]   (default duck-cb6b)
#   pull: copy every diary file to deploy/out/diary/
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; DO="${1:-}"; HOST="${2:-duck-cb6b}"
[[ "$DO" = install || "$DO" = remove || "$DO" = pull ]] || { echo "usage: diary.sh install|remove|pull [host]" >&2; exit 1; }
if [ "$DO" = pull ]; then
  mkdir -p "$HERE/out/diary"; scp -q "$HOST:/var/lib/microduck-cdc-diary/*.jsonl" "$HERE/out/diary/"; ls -l "$HERE/out/diary" | tail -5; exit
fi
STAGE="$(ssh "$HOST" 'mktemp -d /tmp/cdc-diary.XXXXXX')"
scp -q "$HERE/diary-on-robot.sh" "$HERE/../diary/diary.py" "$HERE/../diary/microduck-cdc-diary.service" "$HOST:$STAGE/"
if [ -n "${DUCK_SUDO_PASS:-}" ]; then
  printf '%s\n' "$DUCK_SUDO_PASS" | ssh "$HOST" "sudo -S -p '' bash $STAGE/diary-on-robot.sh $DO; r=\$?; rm -rf $STAGE; exit \$r"
else
  ssh -t "$HOST" "sudo bash $STAGE/diary-on-robot.sh $DO; r=\$?; rm -rf $STAGE; exit \$r"
fi
