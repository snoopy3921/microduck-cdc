#!/usr/bin/env bash
# Runs on the robot as root, started by install.sh / unlock.sh / rollback.sh. Not meant to be run by hand.
set -euo pipefail
ACTION="$1"; STAGE="$(cd "$(dirname "$0")" && pwd)"
BASE=/opt/robot/microduck-cdc
ETC=/etc/robot/feetech-ft5
DROPIN=/etc/systemd/system/robotd.service.d/zzzz-r17-cdc.conf   # sorts after the stock one, before Studio's
# A fresh image starts robotd with --commissioning through this file, which sorts after ours and would win.
COMMISSIONING=/etc/systemd/system/robotd.service.d/zzzz-zz-microduck-commissioning.conf
CALIB="$ETC/hd1910-calibration.toml"
SERVO_PARAMS="$ETC/servo-test-parameters.json"   # servo P/D/torque limit, written at every torque-on
LOCK=/etc/robot/microduck-cdc-locked                   # exists: robotd does not start (see the drop-in)
STANDUP_OFF=/etc/robot/microduck-cdc-standup-off       # exists: no automatic stand-up (Config tab)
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
  # Never the stock robotd in motion mode with our calibration on an image that came in calibration mode.
  if [ -f "$BASE/commissioning.conf.before" ]; then cp -p "$BASE/commissioning.conf.before" "$COMMISSIONING"; fi
  if [ -f "$BASE/calibration.toml.before" ]; then
    cp -p "$CALIB" "$BASE/calibration.toml.last"; cp -p "$BASE/calibration.toml.before" "$CALIB"
  fi
  # Servo P/D/torque limit: back to what the stock robotd had (none on a fresh image).
  if [ -f "$BASE/servo-parameters.before" ]; then cp -p "$BASE/servo-parameters.before" "$SERVO_PARAMS"
  elif [ -f "$BASE/servo-parameters.none" ]; then rm -f "$SERVO_PARAMS"; fi
  rm -f "$LOCK"
  systemctl daemon-reload; systemctl restart robotd
}

case "$ACTION" in
install)
  (cd "$STAGE" && sha256sum -c --quiet SHA256SUMS)
  # A config the new robotd refuses would only be found by the restart, whose way back is the stock
  # robotd (12-29: follow.search_hz 30 over a cap of 15). Asked first, nothing on the robot changes.
  "$STAGE/robotd" validate-config "$STAGE/robotd.toml" || { echo "config/robotd.toml refused by this robotd: nothing installed" >&2; exit 1; }
  relaxed
  REL="$BASE/releases/$(date +%Y%m%d-%H%M%S)-$(sha256sum "$STAGE/robotd" | cut -c1-8)"
  # Our get-up network. Its folder is named after its content, so an older one is never overwritten.
  SHA="$(sha256sum "$STAGE/getup/policy.onnx" | cut -c1-32)"; MODEL="$BASE/models/$SHA"
  # Optional since 2026-12-23 (the walk policy gets up by itself): installed only while the config names it.
  if grep -qF "\"$MODEL/policy.onnx\"" "$STAGE/robotd.toml"; then GETUP=1; else GETUP=; fi
  python3 -I - "$STAGE/robotd.toml" "$MODEL/policy.onnx" <<'PY'
import os, sys, tomllib
p = tomllib.load(open(sys.argv[1], "rb"))["policy"]
paths = [v for v in p.values() if isinstance(v, str) and v.startswith("/")] + [s["path"] for s in p.get("skill", []) if "path" in s]
missing = sorted({x for x in paths if x != sys.argv[2] and not os.path.isfile(x)})
sys.exit("config/robotd.toml names models this robot does not have:\n  " + "\n  ".join(missing) if missing else 0)
PY
  if [ -n "$GETUP" ]; then
    install -d -m 755 "$MODEL"
    install -m 644 "$STAGE"/getup/{policy.onnx,manifest.json,deployment-contract.json} "$MODEL/"
  fi
  install -d -m 755 "$REL"
  install -m 755 "$STAGE/robotd" "$STAGE/robotctl" "$STAGE/configd" "$REL/"
  # The first install keeps the stock config; later ones must not overwrite that copy with ours.
  [ -f "$BASE/robotd.toml.before" ] || cp -p "$ETC/robotd.toml" "$BASE/robotd.toml.before"
  cp -p "$ETC/robotd.toml" "$REL/robotd.toml.replaced"
  install -o root -g robot -m 644 "$STAGE/robotd.toml" "$ETC/robotd.toml"
  sed "s|@RELEASE@|$REL|" "$STAGE/zzzz-r17-cdc.conf" >"$DROPIN"; chmod 644 "$DROPIN"
  # Fresh image: our calibration replaces the factory one. A calibrated robot keeps its own.
  if grep -q '^motion_enabled = false' "$CALIB"; then
    cp -p "$CALIB" "$BASE/calibration.toml.before"
    install -o root -g robot -m 644 "$STAGE/hd1910-calibration.toml" "$CALIB"; echo "calibration: ours"
  fi
  # Servo P/D/torque limit (config/servo-test-parameters.json); the first install remembers the robot's.
  if [ ! -f "$BASE/servo-parameters.before" ] && [ ! -f "$BASE/servo-parameters.none" ]; then
    # One that already matches ours was put there by hand from this repo (2026-12-18), not the robot's own.
    if [ -f "$SERVO_PARAMS" ] && ! cmp -s "$SERVO_PARAMS" "$STAGE/servo-test-parameters.json"; then
      cp -p "$SERVO_PARAMS" "$BASE/servo-parameters.before"
    else touch "$BASE/servo-parameters.none"; fi
  fi
  # None in the repo: none on the robot, so robotd arms as the replica does.
  if [ -f "$STAGE/servo-test-parameters.json" ]; then install -o root -g robot -m 644 "$STAGE/servo-test-parameters.json" "$SERVO_PARAMS"
  else rm -f "$SERVO_PARAMS"; fi
  if [ -n "${LOCKED:-}" ] || [ -e "$LOCK" ]; then touch "$LOCK" "$STANDUP_OFF"; fi      # before anything can start it
  if [ -f "$COMMISSIONING" ]; then mv "$COMMISSIONING" "$BASE/commissioning.conf.before"; fi
  systemctl daemon-reload; systemctl enable --quiet robotd
  ORT_DYLIB_PATH="$(systemctl show robotd -p Environment --value | tr ' ' '\n' | sed -n 's/^ORT_DYLIB_PATH=//p')" \
    "$REL/robotd" validate-policy "$MODEL/policy.onnx"
  if [ -e "$LOCK" ]; then
    systemctl stop robotd
    echo "installed and LOCKED: $REL"; echo "robotd does not start and the duck does not stand up by itself. Next: unlock.sh"; exit 0
  fi
  systemctl restart robotd
  if healthy; then echo "installed: $REL"; else
    echo "going back to the stock robotd" >&2; go_back; healthy || true; exit 1
  fi ;;
unlock)   # needs the battery, 15 servos and the IMU
  [ -f "$DROPIN" ] || { echo "ours is not installed: run install.sh first" >&2; exit 1; }
  rm -f "$LOCK"; systemctl restart robotd
  if healthy; then echo "unlocked; automatic stand-up is still $([ -e "$STANDUP_OFF" ] && echo off || echo on)"; else
    touch "$LOCK"; systemctl stop robotd; echo "locked again" >&2; exit 1
  fi ;;
rollback)
  # A robotd that no longer answers must not block the way back.
  if rpc robot.health >/dev/null 2>&1; then relaxed; fi
  go_back; healthy ;;
esac
