"""Record robotd's state at 50 Hz on the duck, one JSON line per sample (read-only).

Runs on the robot with only the standard library; the lines go to stdout:

    ssh duck-cb6b python3 -I - --seconds 120 < deploy/record.py > run.jsonl

Fields as in the 2026-12-18 recordings (training worktree _local/robot-recordings-20261218):
t, policy, fallen, limp, gain, g (projected gravity), gyro, q, tgt, v. Joint order (15):
Lyaw Lroll LhipP Lknee Lank neck_pitch head_pitch head_yaw head_roll mouth Ryaw Rroll RhipP Rknee Rank.
follow: robotd's follower block while following is on (target_m, velocity_mps, off_centre_deg, tof_m, twist...).
Also volts (battery) every second, as {"t": ..., "volts": ...}.
It sends nothing that moves the duck.
"""
import argparse
import json
import socket
import sys
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--socket", default="/run/robotd.sock")
    ap.add_argument("--seconds", type=float, default=120.0)
    args = ap.parse_args()

    s = socket.socket(socket.AF_UNIX)
    s.settimeout(5.0)
    s.connect(args.socket)
    s.sendall((json.dumps({"jsonrpc": "2.0", "id": 1, "method": "robot.subscribe",
                           "params": {"hz": 50}}) + "\n").encode())
    f = s.makefile("rb")
    end = time.monotonic() + args.seconds
    next_volts = 0.0
    out = sys.stdout
    for line in f:
        if time.monotonic() > end:
            break
        m = json.loads(line)
        if m.get("method") != "robot.state":
            continue
        p = m["params"]
        safety, imu = p.get("safety") or {}, p.get("imu") or {}
        out.write(json.dumps({
            "t": p.get("t"), "policy": p.get("policy"), "fallen": safety.get("fallen"),
            "limp": safety.get("limp"), "gain": safety.get("gain"), "g": safety.get("gravity"),
            "gyro": imu.get("gyro"), "q": p.get("joints"), "tgt": p.get("targets"),
            "v": p.get("velocities"),
            "move": (p.get("move") or {}).get("applied"), "head": p.get("head"),
            "follow": p.get("follow"),
        }) + "\n")
        if time.monotonic() > next_volts:
            next_volts = time.monotonic() + 1.0
            try:
                out.write(json.dumps({"t": p.get("t"), "volts": battery_volts(args.socket)}) + "\n")
            except Exception:
                pass
        out.flush()


def battery_volts(path):
    c = socket.socket(socket.AF_UNIX)
    c.settimeout(1.0)
    c.connect(path)
    c.sendall((json.dumps({"jsonrpc": "2.0", "id": 2, "method": "robot.health", "params": {}}) + "\n").encode())
    reply = json.loads(c.makefile("rb").readline(1 << 22))
    c.close()
    return ((reply.get("result") or {}).get("battery") or {}).get("volts")


if __name__ == "__main__":
    main()
