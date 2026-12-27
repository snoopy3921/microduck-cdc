#!/usr/bin/env bash
# Runs on the robot as root, started by diary.sh.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
UNIT=microduck-cdc-diary.service; DIR=/opt/robot/microduck-cdc/diary

case "$1" in
  install)
    install -D -o root -g root -m 644 "$HERE/diary.py" "$DIR/diary.py"
    install -o root -g root -m 644 "$HERE/$UNIT" "/etc/systemd/system/$UNIT"
    systemctl daemon-reload; systemctl enable "$UNIT" 2>/dev/null; systemctl restart "$UNIT"; sleep 3
    systemctl is-active "$UNIT"; ls -l /var/lib/microduck-cdc-diary | tail -3 ;;
  remove)
    # the diary files stay in /var/lib/microduck-cdc-diary; delete them by hand if wanted
    systemctl disable --now "$UNIT" 2>/dev/null || true
    rm -rf "/etc/systemd/system/$UNIT" "$DIR"; systemctl daemon-reload; echo "removed" ;;
  *) exit 1 ;;
esac
