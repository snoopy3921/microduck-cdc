#!/bin/bash
# The duck's half of deploy/mediad.sh, run as root there. Usage: mediad-on-robot.sh install STAGE | stock
#   install: STAGE holds mediad and intrinsics.toml. Puts mediad in a new release, runs it in place of Pollen's
#            (a mediad.service drop-in), writes the whole picture's intrinsics into /etc/robot/robotd.toml for
#            detectd, and restarts detectd. A mediad whose picture does not arrive within 25 s is replaced by
#            the release before it, or by Pollen's.
#   stock:   back to Pollen's mediad (its 1080p crop), the intrinsics taken out again.
set -euo pipefail
BASE=/opt/robot/microduck-cdc/mediad
DROPS=/etc/systemd/system/mediad.service.d
# Sorts before deploy/camera.sh's zzzzzzzzz-camera-cdc.conf, so the angle set there wins; that one names a binary
# too (the one in force when it was written), which is moved to ours or back to Pollen's here.
DROP=$DROPS/zzzzzzzz-mediad-cdc.conf
TURN=$DROPS/zzzzzzzzz-camera-cdc.conf
POLLEN=/opt/robot/feetech-ft5-r5/mediad
CONF=/etc/robot/robotd.toml
BEGIN='# >>> microduck-cdc mediad intrinsics'
END='# <<< microduck-cdc mediad intrinsics'
ROTATE=${ROTATE:-90}
PIN=/usr/local/bin/rkaiq-pin-sensor-mode   # Pollen's: pins the sensor's mode before rkaiq_3A reads it

strip_intrinsics() { sed -i "/^$BEGIN\$/,/^$END\$/d" "$CONF"; }

streaming() {
  for _ in $(seq 1 50); do
    grep -q '"active":true' /run/mediad/capture.json 2>/dev/null && return 0
    sleep 0.5
  done
  return 1
}

stock() {
  rm -f "$DROP" "$DROPS/zzzzzzzzzz-mediad-cdc.conf"; strip_intrinsics
  [ -f "$TURN" ] && sed -i "s|^ExecStart=$BASE/current/mediad |ExecStart=$POLLEN |" "$TURN"
  systemctl daemon-reload
  [ -f "$PIN.before-mediad-cdc" ] && cp "$PIN.before-mediad-cdc" "$PIN"
  systemctl stop mediad detectd
  # Pollen's mediad pins the sensor to 1080p itself; the capture nodes' crops are put back to match.
  for v in /dev/video0 /dev/video1; do v4l2-ctl -d "$v" --set-selection target=crop,left=0,top=0,width=1920,height=1080 >/dev/null 2>&1 || true; done
  systemctl restart rkaiq_3A; sleep 2; systemctl start mediad; sleep 3; systemctl start detectd
}

case "${1:-}" in
install)
  STAGE=${2:?stage}
  REL=$BASE/$(date +%Y%m%d-%H%M%S); mkdir -p "$REL"
  install -o root -g root -m 755 "$STAGE/mediad" "$REL/mediad"
  OLD=$(readlink -f "$BASE/current" || true)
  ln -sfn "$REL" "$BASE/current"
  cp -n "$CONF" "$CONF.before-mediad-cdc"
  strip_intrinsics; cat "$STAGE/intrinsics.toml" >> "$CONF"
  mkdir -p "$DROPS"; rm -f "$DROPS/zzzzzzzzzz-mediad-cdc.conf"
  printf '[Service]\nExecStart=\nExecStart=%s/current/mediad --rotate %s\nCacheDirectory=mediad\n' "$BASE" "$ROTATE" > "$DROP"
  [ -f "$TURN" ] && sed -i "s|^ExecStart=\"\\?$POLLEN\"\\? |ExecStart=$BASE/current/mediad |" "$TURN"
  chmod 644 "$DROP"; systemctl daemon-reload
  cp -n "$PIN" "$PIN.before-mediad-cdc"; sed -i 's/^WANT="1920x1080"/WANT="1640x1232"/' "$PIN"
  systemctl restart rkaiq_3A; sleep 2; systemctl restart mediad
  if streaming; then
    systemctl restart detectd; echo "installed: $REL"; cat /run/mediad/capture.json; echo
  else
    echo "the new mediad sends no picture, going back" >&2; journalctl -u mediad -n 25 --no-pager >&2
    if [ -n "$OLD" ] && [ -d "$OLD" ] && [ "$OLD" != "$REL" ]; then
      ln -sfn "$OLD" "$BASE/current"; systemctl restart mediad; streaming && systemctl restart detectd
    else stock; fi
    exit 1
  fi
  rm -rf "$STAGE";;
stock) stock; echo "Pollen's mediad again";;
*) echo "usage: mediad-on-robot.sh install STAGE | stock" >&2; exit 1;;
esac
