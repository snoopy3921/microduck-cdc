#!/usr/bin/env bash
# Runs on the robot as root, started by install.sh / rollback.sh. Not meant to be run by hand.
set -euo pipefail
ACTION="$1"; STAGE="$(cd "$(dirname "$0")" && pwd)"
BASE=/opt/robot/microduck-cdc
ETC=/etc/robot/feetech-ft5
DROPIN=/etc/systemd/system/robotd.service.d/zzzz-r17-cdc.conf   # sorts after control.48's, before Studio's
rpc() { python3 -I "$STAGE/rpc.py" "$@"; }
field() { python3 -I -c 'import json,sys; print(json.load(sys.stdin).get(sys.argv[1]))' "$1"; }

healthy() {   # up to 40 s: robotd answers, is healthy, IMU ready, every joint fresh
  for _ in $(seq 40); do
    if rpc robot.health >"$STAGE/health" 2>/dev/null && rpc robot.busStatus >"$STAGE/bus" 2>/dev/null \
       && python3 -I - "$STAGE" <<'PY'
import json, sys
h = json.load(open(sys.argv[1] + "/health")); b = json.load(open(sys.argv[1] + "/bus"))
sys.exit(not (h["healthy"] and h["imu"]["ready"] and b["all_joints_fresh"]))
PY
    then echo "robotd ok: $(field build <"$STAGE/bus")"; return 0; fi
    sleep 1
  done
  echo "robotd is not healthy after 40 s" >&2; journalctl -u robotd -n 25 -o cat --no-pager >&2; return 1
}

relaxed() {   # restarting robotd lets go of the servos, so a standing duck would drop
  # Not running at all (parts.sh bare): nothing holds the servos.
  if ! systemctl is-active --quiet robotd; then return 0; fi
  local on; on="$(rpc robot.busStatus | field policy_enabled)"
  [ "$on" = False ] || { echo "balance is on (policy_enabled=$on): lay the duck down and turn it off first" >&2; exit 1; }
}

go_back() {
  rm -f "$DROPIN"
  if [ -f "$BASE/robotd.toml.before" ]; then cp -p "$BASE/robotd.toml.before" "$ETC/robotd.toml"; fi
  systemctl daemon-reload; systemctl restart robotd
}

case "$ACTION" in
install)
  (cd "$STAGE" && sha256sum -c --quiet SHA256SUMS)
  relaxed
  REL="$BASE/releases/$(date +%Y%m%d-%H%M%S)-$(sha256sum "$STAGE/robotd" | cut -c1-8)"
  install -d -m 755 "$REL"
  install -m 755 "$STAGE/robotd" "$STAGE/robotctl" "$STAGE/configd" "$REL/"
  # The first install keeps control.48's config; later ones must not overwrite that copy with ours.
  [ -f "$BASE/robotd.toml.before" ] || cp -p "$ETC/robotd.toml" "$BASE/robotd.toml.before"
  cp -p "$ETC/robotd.toml" "$REL/robotd.toml.replaced"
  install -o root -g robot -m 644 "$STAGE/robotd.toml" "$ETC/robotd.toml"
  sed "s|@RELEASE@|$REL|" "$STAGE/zzzz-r17-cdc.conf" >"$DROPIN"; chmod 644 "$DROPIN"
  systemctl daemon-reload; systemctl enable --quiet robotd; systemctl restart robotd
  if healthy; then echo "installed: $REL"; else
    echo "going back to control.48" >&2; go_back; healthy || true; exit 1
  fi ;;
rollback)
  # A robotd that no longer answers must not block the way back.
  if rpc robot.health >/dev/null 2>&1; then relaxed; fi
  go_back; healthy ;;
esac
