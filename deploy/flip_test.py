"""Scripted face-up flip test on the duck, with robotd stopped.

The duck lies on its back and one side (as it gets stuck). Every joint holds where it lies (P5 / D0 / torque
limit 1000 in RAM, as robotd), and only the top leg moves, a few times over:

  strike   0.08 s  hip pitch +90, knee folded -90, hip yaw/roll out
  swing    0.36 s  hip pitch +90, hip yaw/roll swept across, knee opened to +42
  back     0.6 s   ramp to where it lay
  rest     0.6 s

The angles are the right leg's, found in sim (CEM from the real stuck pose, 92 % flipped with no roll drag);
--side left mirrors them onto the left leg (every left leg joint is the right one negated). The other leg and
the head hold. Ends holding 1 s, then torque off: the duck stays limp where it ends.

Run through deploy/flip_test.sh (copies this file and Studio's Feetech driver, stops robotd for the test).
Output: one JSON line per sample on stdout (all joints).
"""
import argparse
import json
import math
import os
import struct
import sys
import time
import tomllib

CALIBRATION = "/etc/robot/feetech-ft5/hd1910-calibration.toml"
NAMES = ["left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle", "neck_pitch", "head_pitch",
         "head_yaw", "head_roll", "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle"]
LEG = ["hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle"]
STRIKE = {"hip_yaw": 25, "hip_roll": 20, "hip_pitch": 90, "knee": -90, "ankle": -41}  # right leg, deg
SWING = {"hip_yaw": -30, "hip_roll": -22, "hip_pitch": 90, "knee": 42, "ankle": 25}
TICK = 0.02
STEPS = 2 * math.pi / 4096


def say(text):
    print(text, file=sys.stderr, flush=True)


def main():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import feetech  # noqa: PLC0415
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/ttyS2")
    ap.add_argument("--side", choices=("right", "left"), default="right", help="the top leg, the one that swings")
    ap.add_argument("--cycles", type=int, default=4)
    ap.add_argument("--strike-s", type=float, default=0.08)
    ap.add_argument("--swing-s", type=float, default=0.36)
    ap.add_argument("--p", type=int, default=5)
    ap.add_argument("--d", type=int, default=0)
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--wait", type=float, default=3.0)
    ap.add_argument("--free", action="store_true",
                    help="with --replay: widen each joint's range to cover the frames (moved there by hand, so reachable)")
    ap.add_argument("--mirror", action="store_true", help="replay mirrored (the duck on its other side)")
    ap.add_argument("--replay", default=None,
                    help="JSON {frames: [[t, {joint: rad}], ...]}: each cycle ramps all joints to the first frame (1 s), "
                         "holds 0.5 s, plays the frames (linear between them), holds the last 1 s")
    args = ap.parse_args()

    cal = {j["name"]: j for j in tomllib.load(open(CALIBRATION, "rb"))["joints"]}
    ids = {n: cal[n]["id"] for n in NAMES}
    sgn = 1.0 if args.side == "right" else -1.0

    widen = {}

    def raw_of(n, rad):
        j = cal[n]
        lo, hi = widen.get(n, (j.get("min_rad", -1.5) + 0.02, j.get("max_rad", 1.5) - 0.02))
        rad = min(max(rad, lo), hi)
        return int(round(j["zero_raw"] + j["direction"] * rad / STEPS))

    def rad_of(n, raw):
        j = cal[n]
        return j["direction"] * (raw - j["zero_raw"]) * STEPS

    bus = feetech.FeetechBus(args.port)
    out = sys.stdout

    def emit(row):
        out.write(json.dumps(row) + "\n")

    def goals(t):
        bus.sync_write(42, 2, [(ids[n], list(struct.pack("<H", raw_of(n, r) & 0xFFFF))) for n, r in t.items()])

    def torque(on):
        bus.sync_write(40, 1, [(i, [1 if on else 0]) for i in ids.values()])

    def read_all():
        q = {}
        replies = bus.sync_read(list(ids.values()), 56, 2)
        for n, i in ids.items():
            r = replies.get(i)
            if r is not None:
                q[n] = rad_of(n, feetech.sign15(struct.unpack("<H", r[1][:2])[0]))
        return q

    try:
        torque(False)
        start = {n: rad_of(n, feetech.sign15(bus.read_u16(i, 56))) for n, i in ids.items()}
        for i in ids.values():
            bus.write(i, 48, list(struct.pack("<H", args.limit)) + [args.p, args.d])
        goals(start)
        torque(True)
        leg = {k: f"{args.side}_{k}" for k in LEG}
        strike = {leg[k]: sgn * math.radians(v) for k, v in STRIKE.items()}
        swing = {leg[k]: sgn * math.radians(v) for k, v in SWING.items()}
        emit({"meta": {"side": args.side, "cycles": args.cycles, "p": args.p, "d": args.d, "limit": args.limit,
                       "start": start, "strike": strike, "swing": swing,
                       "strike_s": args.strike_s, "swing_s": args.swing_s}})
        say(f"Giữ nguyên tư thế. Bắt đầu sau {args.wait:.0f} s ({args.cycles} lần, chân {args.side})...")
        t_end = time.monotonic() + args.wait
        while time.monotonic() < t_end:
            emit({"t": -1, "q": read_all()})
            time.sleep(TICK)
        if args.replay:
            path = args.replay if os.path.isabs(args.replay) else os.path.join(os.path.dirname(os.path.abspath(__file__)), args.replay)
            frames = json.load(open(path))["frames"]
            if args.mirror:  # the other side up: left and right swapped, every leg joint and head yaw/roll negated
                def mir(f):
                    m = {}
                    for n, v in f.items():
                        if n.startswith("left_"):
                            m["right_" + n[5:]] = -v
                        elif n.startswith("right_"):
                            m["left_" + n[6:]] = -v
                        elif n in ("head_yaw", "head_roll"):
                            m[n] = -v
                        else:
                            m[n] = v
                    return m
                frames = [[t, mir(f)] for t, f in frames]
            f0 = frames[0][1]
            if args.free:
                for n in f0:
                    vs = [f[n] for _, f in frames]
                    widen[n] = (min(cal[n].get("min_rad", -1.5) + 0.02, min(vs)), max(cal[n].get("max_rad", 1.5) - 0.02, max(vs)))

            def at(t):
                for (ta, fa), (tb, fb) in zip(frames, frames[1:]):
                    if t <= tb:
                        a = (t - ta) / (tb - ta) if tb > ta else 1.0
                        return {n: fa[n] + (fb[n] - fa[n]) * a for n in fa}
                return frames[-1][1]
            span = frames[-1][0]
            t0 = time.monotonic()
            for c in range(args.cycles):
                q0 = read_all()
                plan = [(1.0, lambda t, q0=q0: {n: q0.get(n, f0[n]) + (f0[n] - q0.get(n, f0[n])) * t for n in f0}, "ramp"),
                        (0.5, lambda t: f0, "prep"), (span, lambda t: at(t), "play"), (1.0, lambda t: frames[-1][1], "hold")]
                for length, f, seg in plan:
                    s0 = time.monotonic(); nxt = s0
                    while (t := time.monotonic() - s0) < length:
                        if time.monotonic() >= nxt:
                            g = f(t / length if seg == "ramp" else t)
                            goals(g)
                            emit({"t": time.monotonic() - t0, "cycle": c, "seg": seg, "goal": g})
                            nxt += TICK
                        emit({"t": time.monotonic() - t0, "q": read_all()})
            say("Xong, thả lỏng.")
            return
        t0 = time.monotonic()
        cyc = args.strike_s + args.swing_s + 0.6 + 0.6
        next_goal = t0
        while (t := time.monotonic() - t0) < args.cycles * cyc:
            if time.monotonic() >= next_goal:
                ph = t % cyc
                if ph < args.strike_s:
                    tgt, seg = strike, "strike"
                elif ph < args.strike_s + args.swing_s:
                    tgt, seg = swing, "swing"
                elif ph < args.strike_s + args.swing_s + 0.6:
                    a = (ph - args.strike_s - args.swing_s) / 0.6
                    tgt = {n: swing[n] + (start[n] - swing[n]) * a for n in swing}
                    seg = "back"
                else:
                    tgt, seg = {n: start[n] for n in swing}, "rest"
                goals(tgt)
                emit({"t": t, "seg": seg, "goal": tgt})
                next_goal += TICK
            emit({"t": time.monotonic() - t0, "q": read_all()})
        say("Xong, giữ 1 s rồi thả lỏng.")
        goals({n: start[n] for n in leg.values()})
        t1 = time.monotonic()
        while time.monotonic() - t1 < 1.0:
            emit({"t": time.monotonic() - t0, "q": read_all()})
            time.sleep(TICK)
    finally:
        torque(False)
        bus.close()


if __name__ == "__main__":
    main()
