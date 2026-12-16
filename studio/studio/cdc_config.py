"""/api/config for the Config, Servo and Action tabs: runs deploy/microduck-cdc-config, as root on the robot."""
import json
import os
import subprocess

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
