#!/bin/bash
# Faster boot on the duck (2026-12-28). Usage: boot-speed.sh install|rollback [host]   (default duck-cb6b)
#  - aic3104-init: same mixer levels, no fixed sleep, one amixer batch: robotd starts ~3 s sooner.
# Needs DUCK_SUDO_PASS in the environment.
set -euo pipefail
DO=${1:?install|rollback}; HOST=${2:-duck-cb6b}; HERE=$(cd "$(dirname "$0")" && pwd)
: "${DUCK_SUDO_PASS:?set DUCK_SUDO_PASS}"
if [ "$DO" = install ]; then
  scp -q "$HERE/audio/microduck-aic3104-init.sh" "$HERE/audio/aic3104-init.service" "$HOST:/tmp/"
  printf '%s\n' "$DUCK_SUDO_PASS" | ssh "$HOST" "sudo -S -p '' sh -ec '
    [ -f /etc/systemd/system/aic3104-init.service.stock ] || cp -a /etc/systemd/system/aic3104-init.service /etc/systemd/system/aic3104-init.service.stock
    install -m 755 /tmp/microduck-aic3104-init.sh /usr/local/bin/
    install -m 644 /tmp/aic3104-init.service /etc/systemd/system/
    systemctl daemon-reload; echo installed'"
elif [ "$DO" = rollback ]; then
  printf '%s\n' "$DUCK_SUDO_PASS" | ssh "$HOST" "sudo -S -p '' sh -ec '
    mv /etc/systemd/system/aic3104-init.service.stock /etc/systemd/system/aic3104-init.service
    systemctl daemon-reload; echo rolled back'"
else echo "usage: boot-speed.sh install|rollback [host]" >&2; exit 1; fi
