#!/usr/bin/env bash
# Install or remove the camera watchdog on the duck. Usage: camera-watchdog.sh install|remove [host]   Needs DUCK_SUDO_PASS.
# See what it did: ssh duck-cb6b journalctl -u camera-watchdog
set -euo pipefail
DO=${1:?install|remove}; HOST=${2:-duck-cb6b}; HERE="$(cd "$(dirname "$0")" && pwd)"
: "${DUCK_SUDO_PASS:?set DUCK_SUDO_PASS}"
sudo_duck() { printf '%s\n' "$DUCK_SUDO_PASS" | ssh "$HOST" "sudo -S -p '' bash -ec '$1'"; }
case "$DO" in
  install)
    STAGE=$(ssh "$HOST" 'mktemp -d /tmp/camera-watchdog.XXXXXX')
    scp -q "$HERE/camera-watchdog" "$HERE/systemd/camera-watchdog.service" "$HOST:$STAGE/"
    sudo_duck "install -o root -g root -m 755 $STAGE/camera-watchdog /opt/robot/microduck-cdc/camera-watchdog
      install -m 644 $STAGE/camera-watchdog.service /etc/systemd/system/camera-watchdog.service
      systemctl daemon-reload; systemctl enable camera-watchdog >/dev/null 2>&1; systemctl restart camera-watchdog
      rm -rf $STAGE; sleep 1; systemctl is-active camera-watchdog" ;;
  remove) sudo_duck "systemctl disable --now camera-watchdog; rm -f /etc/systemd/system/camera-watchdog.service /opt/robot/microduck-cdc/camera-watchdog; systemctl daemon-reload; echo removed" ;;
  *) echo "usage: camera-watchdog.sh install|remove [host]" >&2; exit 1 ;;
esac
