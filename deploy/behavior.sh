#!/usr/bin/env bash
# Install behavior/standup.py: the duck stands up by itself after power-on and after a fall. Or remove it.
# Usage: behavior.sh install|remove|check [host]   (default duck-cb6b)
# Installing moves nothing: the duck stands at the NEXT power-on. check says what it would do right now.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; DO="${1:-}"; HOST="${2:-duck-cb6b}"
[[ "$DO" = install || "$DO" = remove || "$DO" = check ]] || { echo "usage: behavior.sh install|remove|check [host]" >&2; exit 1; }
if [ "$DO" = check ]; then ssh "$HOST" python3 -I - --check <"$HERE/../behavior/standup.py"; exit; fi
STAGE="$(ssh "$HOST" 'mktemp -d /tmp/cdc-behavior.XXXXXX')"
scp -q "$HERE/behavior-on-robot.sh" "$HERE/../config/robotd.toml" "$HERE/../behavior/standup.py" "$HERE/../behavior/microduck-cdc-behavior.service" \
  "$HERE/../studio/deploy/microduck-cdc-config" "$HOST:$STAGE/"
if [ -n "${DUCK_SUDO_PASS:-}" ]; then
  printf '%s\n' "$DUCK_SUDO_PASS" | ssh "$HOST" "sudo -S -p '' bash $STAGE/behavior-on-robot.sh $DO; r=\$?; rm -rf $STAGE; exit \$r"
else
  ssh -t "$HOST" "sudo bash $STAGE/behavior-on-robot.sh $DO; r=\$?; rm -rf $STAGE; exit \$r"
fi
