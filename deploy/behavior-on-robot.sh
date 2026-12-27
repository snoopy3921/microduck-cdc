#!/usr/bin/env bash
# Runs on the robot as root, started by behavior.sh.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
UNIT=microduck-cdc-behavior.service; DIR=/opt/robot/microduck-cdc/behavior

case "$1" in
  install)
    # robotd needs the "stand_test" skill. Only that block is added, so settings changed on the page stay.
    python3 -IB - "$HERE" <<'PY'
import importlib.machinery, importlib.util, os, sys, tomllib
here = sys.argv[1]
loader = importlib.machinery.SourceFileLoader("tool", here + "/microduck-cdc-config")
tool = importlib.util.module_from_spec(importlib.util.spec_from_loader("tool", loader)); loader.exec_module(tool)
MARK = "# The get-up network again"
block = MARK + open(here + "/robotd.toml", encoding="utf-8").read().split(MARK)[1]
locked = os.path.exists("/etc/robot/microduck-cdc-locked")     # robotd is kept off (install.sh with LOCKED=1)
try:
    before = tool.read(tool.ROBOT)
    if any(s["name"] == "stand_test" for s in tomllib.loads(before)["policy"]["skill"]):
        print("robotd already has stand_test")
    else:
        tool.check_limp()
        with tool.lock():
            after = before.rstrip("\n") + "\n\n" + block
            tool.check_toml(after)
            tool.write(tool.ROBOT, after)
        tool.restart(tool.ROBOT, before, "robotd")
        print("robotd: stand_test added")
    if not locked and "stand_test" not in [s["name"] for s in tool.rpc("robot.skills")["skills"]]:
        raise tool.Refused("robotd did not load stand_test, see journalctl -u robotd")
except tool.Refused as e:
    sys.exit(str(e))
PY
    install -D -o root -g root -m 644 "$HERE/standup.py" "$DIR/standup.py"
    install -o root -g root -m 644 "$HERE/$UNIT" "/etc/systemd/system/$UNIT"
    # already "stood" since this power-on: starting the service now must not move the duck
    install -d -o radxa -g radxa /run/microduck-cdc
    touch /run/microduck-cdc/stood-since-boot; chown radxa: /run/microduck-cdc/stood-since-boot
    systemctl daemon-reload; systemctl enable "$UNIT" 2>/dev/null; systemctl restart "$UNIT"; sleep 3
    systemctl is-active "$UNIT"; cat /run/microduck-cdc/standup.json; echo ;;
  remove)
    systemctl disable --now "$UNIT" 2>/dev/null || true
    rm -rf "/etc/systemd/system/$UNIT" "$DIR" /run/microduck-cdc /var/lib/microduck-cdc /etc/robot/microduck-cdc-standup-off; systemctl daemon-reload
    echo "removed (robotd keeps the stand_test skill; nothing uses it)" ;;
  *) exit 1 ;;
esac
