#!/bin/sh
# Run Studio on this computer with a simulated duck: http://127.0.0.1:8000
set -e
cd "$(dirname "$0")"
PORT="${PORT:-8000}"
mkdir -p state-dev logs-dev
python3 -I dev/duckfs.py state-dev/duck >/dev/null
python3 -I dev/fake_robotd.py --fixture tests/fixtures/now-20261018.jsonl --posture "${POSTURE:-holding}" >logs-dev/fake.log 2>&1 &
FAKE=$!
trap 'kill $FAKE 2>/dev/null' EXIT INT TERM
sleep 1
# Config tab and servo zeros: edit a copy of config/*.toml, restart nothing
CFG="$PWD/state-dev/config-root"; mkdir -p "$CFG/etc/robot/feetech-ft5"
[ -f "$CFG/etc/robot/feetech-ft5/robotd.toml" ] || cp ../config/robotd.toml "$CFG/etc/robot/feetech-ft5/"
[ -f "$CFG/etc/robot/feetech-ft5/hd1910-calibration.toml" ] || cp ../config/hd1910-calibration.toml "$CFG/etc/robot/feetech-ft5/"
export CDC_CONFIG_TOOL="$PWD/deploy/microduck-cdc-config" CDC_CONFIG_ROOT="$CFG"
python3 -I run.py --listen "127.0.0.1:$PORT" --robotd tcp:127.0.0.1:17001 --configd tcp:127.0.0.1:17002 \
  --dev-duck-root state-dev/duck --servo-sim --dev-autologin --tof "${TOF:-none}" --camera-socket none \
  --state-dir state-dev/state --log-dir logs-dev --duck-label "VIT GIA"
