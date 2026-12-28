"""/api/config for the Config, Servo and Action tabs: runs deploy/microduck-cdc-config, as root on the robot."""
import json
import os
import subprocess
import tomllib
import asyncio

TOOL = "/usr/local/sbin/microduck-cdc-config"
STAND_NOW = "/run/microduck-cdc/stand-now"        # read by behavior/standup.py


def call(verb, change=None):
    if verb == "set" and change["key"] == "standup.now":
        try:
            open(STAND_NOW, "w").close()
            return {"ok": True}
        except OSError:
            return {"ok": False, "error": "Vịt chưa cài phần tự đứng dậy (deploy/behavior.sh install)."}
    dev = os.environ.get("CDC_CONFIG_TOOL")                  # dev.sh: edits a fake robot's files, without sudo
    if not dev and not os.path.exists(TOOL):
        return {"ok": False, "error": "Máy này chưa cài phần chỉnh cấu hình (deploy/studio.sh install)."}
    cmd = [dev, verb] if dev else [TOOL, "get"] if verb == "get" else ["sudo", "-n", TOOL, "set"]
    try:
        done = subprocess.run(cmd, input=json.dumps(change), capture_output=True, text=True, timeout=120)
        return json.loads(done.stdout)
    except (OSError, ValueError, subprocess.SubprocessError) as e:
        return {"ok": False, "error": f"Không chạy được phần chỉnh cấu hình: {type(e).__name__}"}


ROBOT_TOML = "/etc/robot/feetech-ft5/robotd.toml"
THERMAL = "/sys/class/thermal"
FOLLOW_HOT_C = 95.0        # follow's detectors took the board to 100 C on 2026-12-28; above this it is switched off


def board_temp(root=THERMAL):
    temps = []
    for zone in os.listdir(root) if os.path.isdir(root) else []:
        try:
            with open(f"{root}/{zone}/temp") as f:
                t = int(f.read()) / 1000
            if t > 0:
                temps.append(t)
        except (OSError, ValueError):
            pass
    return max(temps) if temps else None


def follow_on(path=ROBOT_TOML):
    try:
        with open(path, "rb") as f:
            return tomllib.load(f).get("follow", {}).get("enabled") is True
    except (OSError, ValueError):
        return False


async def follow_guard_loop(log, every_s=5.0):
    """Follow (robotd [follow]) on and the board at FOLLOW_HOT_C or more: switch it off, whoever turned it on."""
    while True:
        await asyncio.sleep(every_s)
        try:
            if not await asyncio.to_thread(follow_on):
                continue
            t = await asyncio.to_thread(board_temp)
            if t is None or t < FOLLOW_HOT_C:
                continue
            r = await asyncio.to_thread(call, "set", {"key": "follow.enabled", "value": False})
            if r.get("ok"):
                log.warn(f"Bo mạch {t:.0f} °C: đã tự tắt Follow để chip nguội", cat="传感器")
            else:
                log.error("Bo mạch quá nóng nhưng chưa tắt được Follow", cat="传感器", raw=str(r.get("error")))
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            log.error("Lỗi khi canh nhiệt cho Follow", cat="传感器", raw=f"{type(e).__name__}: {e}")
            await asyncio.sleep(30.0)
