"""Step and chirp test of the HD-1910 servos, on the duck, with robotd stopped.

Someone holds the duck by the neck, feet in the air. All 15 joints go to HOME
and hold there, with the gains robotd uses (P5 / D0 / torque limit 1000 in
RAM, nothing written to EEPROM). Then each tested joint, one at a time, gets:

  home 1 s, +amp 1 s, home 1 s, -amp 1 s, home 1 s,
  chirp 0.5 -> 6 Hz at amp/2 for 6 s, home 1 s

Goals are sent every 20 ms like robotd's 50 Hz loop. Between goals the tested
joint's position, speed, load and voltage are read as fast as the bus allows
(~2 ms each). Ends at HOME, then torque off: hold the duck.

Run through deploy/servo_step.sh, which copies this file and Studio's Feetech
driver to the duck and stops robotd for the time of the test. Output: one JSON
line per sample on stdout.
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
HOME = {"left_hip_yaw": 0.0, "left_hip_roll": -0.0873, "left_hip_pitch": -0.4579, "left_knee": -0.0049,
        "left_ankle": 0.453, "neck_pitch": 0.3491, "head_pitch": 0.3491, "head_yaw": 0.0, "head_roll": 0.0,
        "mouth": 0.0, "right_hip_yaw": 0.0, "right_hip_roll": 0.0873, "right_hip_pitch": 0.4579,
        "right_knee": 0.0049, "right_ankle": -0.453}
TICK = 0.02
STEPS = 2 * math.pi / 4096


def plan(amp):
    """(seconds, function of time in the segment -> offset from home in rad)."""
    def chirp(t, f0=0.5, f1=6.0, T=6.0):
        return amp / 2 * math.sin(2 * math.pi * (f0 * t + (f1 - f0) * t * t / (2 * T)))
    return [(1.0, lambda t: 0.0), (1.0, lambda t: amp), (1.0, lambda t: 0.0), (1.0, lambda t: -amp),
            (1.0, lambda t: 0.0), (6.0, chirp), (1.0, lambda t: 0.0)]


# Standing test: the duck on the floor at HOME, both legs moved together, slowly.
# Each segment: (seconds, function of time in the segment -> {joint: offset from HOME, rad}).
ROLL_SIGN = 1  # right_hip_roll moves ROLL_SIGN * left_hip_roll: a sideways sway (checked in sim)


def plan_stand(knee=0.12, roll=0.06):
    def knees(a, hz):
        return lambda t: {"left_knee": -a * math.sin(2 * math.pi * hz * t),
                          "right_knee": a * math.sin(2 * math.pi * hz * t)}

    def sway(b, hz):
        return lambda t: {"left_hip_roll": b * math.sin(2 * math.pi * hz * t),
                          "right_hip_roll": ROLL_SIGN * b * math.sin(2 * math.pi * hz * t)}

    hold = lambda t: {}  # noqa: E731
    return [(3.0, hold), (4.0, knees(knee, 0.5)), (1.5, hold), (2.0, knees(knee / 2, 1.5)),
            (1.5, hold), (4.0, sway(roll, 0.5)), (2.0, hold)]


def say(text):
    """To the person running the test: stderr reaches their terminal, stdout is the log."""
    print(text, file=sys.stderr, flush=True)


def stand_test(bus, ids, goals, rad_of, emit):
    """plan_stand on the floor; all 15 joints read with one sync read between goals."""
    names = list(ids)
    say("Vịt đang ở HOME. Đặt vịt đứng trên sàn, buông tay trong 5 s (để tay hờ hai bên)...")
    for k in range(5, 0, -1):
        say(f"  {k}")
        time.sleep(1.0)
    say("Bắt đầu (18 s).")
    t_start = time.monotonic()
    next_goal = t_start
    for seg, (length, f) in enumerate(plan_stand()):
        seg_start = time.monotonic()
        while (t := time.monotonic()) - seg_start < length:
            if t >= next_goal:
                offsets = f(t - seg_start)
                target = {n: HOME[n] + offsets.get(n, 0.0) for n in names}
                goals(target)
                emit({"t": t - t_start, "seg": seg, "goal": {n: target[n] for n in offsets} or {}})
                next_goal += TICK
            replies = bus.sync_read(list(ids.values()), 56, 8)
            q, volts = {}, []
            for n, i in ids.items():
                r = replies.get(i)
                if r is None:
                    continue
                pos = struct.unpack("<H", r[1][:2])[0]
                q[n] = rad_of(n, feetech.sign15(pos))
                volts.append(r[1][6] / 10)
            if q:
                emit({"t": time.monotonic() - t_start, "q": q,
                      "volts": sum(volts) / len(volts) if volts else None})
    say("Xong. Đỡ vịt: servo thả lỏng sau 3 s.")
    goals({n: HOME[n] for n in names})
    time.sleep(3.0)


LEGS = {side: [f"{side}_{j}" for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")] for side in ("left", "right")}


def wiggle_test(bus, ids, rad_of, emit, seconds):
    """Joint play: the duck held in the air at HOME; one leg at a time, the person wiggles the foot by hand
    (forward/back, sideways, twist). All ten leg joints read: position, speed and load, as fast as the bus
    allows. Play shows as position moving away from the goal while the load stays near zero."""
    leg_ids = {n: ids[n] for side in LEGS.values() for n in side}
    for side, label in (("left", "TRÁI"), ("right", "PHẢI")):
        say(f"Chân {label}: cầm bàn chân, lắc nhẹ tới lui, sang hai bên, vặn qua lại, trong {seconds:.0f} s. Bắt đầu sau 3 s...")
        time.sleep(3.0)
        say("  Lắc!")
        t_start = time.monotonic()
        while time.monotonic() - t_start < seconds:
            replies = bus.sync_read(list(leg_ids.values()), 56, 6)
            row = {"t": time.monotonic() - t_start, "leg": side, "q": {}, "load": {}}
            for n, i in leg_ids.items():
                r = replies.get(i)
                if r is None:
                    continue
                pos, _, load = struct.unpack("<HHH", r[1][:6])
                row["q"][n] = rad_of(n, feetech.sign15(pos))
                # load is the motor's effort, signed like the raw position: turned into the joint's direction
                row["load"][n] = ids_dir[n] * feetech.sign10(load)
            emit(row)
        say("  Dừng, buông chân.")
        time.sleep(1.0)
    say("Xong. Đỡ vịt: servo thả lỏng sau 3 s.")
    time.sleep(3.0)


def main():
    # Studio's Feetech driver and pyserial, copied next to this file by servo_step.sh. Imported
    # here so that the plans above can be imported on a computer without them.
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    global feetech
    import feetech  # noqa: PLC0415
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/ttyS2")
    ap.add_argument("--joints", default="left_hip_pitch,left_knee,left_ankle,left_hip_roll,left_hip_yaw")
    ap.add_argument("--amp", type=float, default=0.3, help="step size in rad (chirp uses half)")
    ap.add_argument("--p", type=int, default=5)
    ap.add_argument("--d", type=int, default=0)
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--wiggle", type=float, default=0,
                    help="joint-play test: hold at HOME, the person wiggles each leg for this many seconds")
    ap.add_argument("--accel", type=int, default=None,
                    help="RAM acceleration (register 41) for the test, e.g. 0 = none as kryakva's robotd sets it; "
                         "each servo's own value is read first and written back at the end")
    ap.add_argument("--stand", action="store_true",
                    help="standing test (plan_stand) instead of the one-joint steps: duck on the floor")
    args = ap.parse_args()

    cal = tomllib.load(open(CALIBRATION, "rb"))["joints"]
    joints = {j["name"]: j for j in cal}
    global ids_dir
    ids_dir = {j["name"]: j["direction"] for j in cal}
    tested = args.joints.split(",")
    # Each joint's step: --amp, made smaller where HOME ± amp would leave the joint's range
    # (hip_roll: ±0.38 rad, HOME -0.087), keeping 0.03 rad clear of the limit.
    amps = {}
    for name in tested:
        j = joints[name]
        lo, hi = j.get("min_rad", -1.5), j.get("max_rad", 1.5)
        amps[name] = round(min(args.amp, HOME[name] - lo - 0.03, hi - HOME[name] - 0.03), 3)
        if amps[name] < 0.05:
            sys.exit(f"{name}: no room for a step around HOME in [{lo:.2f}, {hi:.2f}]")

    def raw_of(name, rad):
        j = joints[name]
        return int(round(j["zero_raw"] + j["direction"] * rad / STEPS))

    def rad_of(name, raw):
        j = joints[name]
        return j["direction"] * (raw - j["zero_raw"]) * STEPS

    bus = feetech.FeetechBus(args.port)
    ids = {n: joints[n]["id"] for n in HOME if n in joints}
    out = sys.stdout
    accel0 = {}  # id -> register 41 before the test, written back in the finally

    def emit(row):
        out.write(json.dumps(row) + "\n")

    def goals(targets):
        bus.sync_write(42, 2, [(ids[n], list(struct.pack("<H", raw_of(n, r) & 0xFFFF))) for n, r in targets.items()])

    def torque(on):
        bus.sync_write(40, 1, [(i, [1 if on else 0]) for i in ids.values()])

    try:
        torque(False)
        now = {}
        for n, i in ids.items():
            now[n] = rad_of(n, feetech.sign15(bus.read_u16(i, 56)))
        # robotd's arm: torque limit, P, D in RAM (48..51), goal = present, then torque on.
        for i in ids.values():
            bus.write(i, 48, list(struct.pack("<H", args.limit)) + [args.p, args.d])
        for n, i in ids.items():
            accel0[i] = bus.read(i, 41, 1)[1][0]
        if args.accel is not None:
            for i in ids.values():
                bus.write(i, 41, [args.accel])
        goals(now)
        torque(True)
        emit({"meta": {"accel": args.accel, "accel_before": {n: accel0[i] for n, i in ids.items()},
                       "p": args.p, "d": args.d, "limit": args.limit, "amp": args.amp, "amps": amps, "stand": args.stand,
                       "wiggle": args.wiggle,
                       "tick": TICK, "tested": tested, "home": HOME, "start": now}})
        # 2 s ramp to HOME, all joints together.
        t0 = time.monotonic()
        while (s := time.monotonic() - t0) < 2.0:
            a = s / 2.0
            goals({n: now[n] + (HOME[n] - now[n]) * a for n in ids})
            time.sleep(TICK)
        goals({n: HOME[n] for n in ids})
        time.sleep(1.0)

        if args.stand:
            stand_test(bus, ids, goals, rad_of, emit)
            tested = []
        if args.wiggle:
            wiggle_test(bus, ids, rad_of, emit, args.wiggle)
            tested = []
        for name in tested:
            sid, home = ids[name], HOME[name]
            t_start = time.monotonic()
            next_goal = t_start
            goal = home
            for seg, (length, f) in enumerate(plan(amps[name])):
                seg_start = time.monotonic()
                while (t := time.monotonic()) - seg_start < length:
                    if t >= next_goal:
                        goal = home + f(t - seg_start)
                        goals({name: goal})
                        emit({"joint": name, "t": t - t_start, "seg": seg, "goal": goal})
                        next_goal += TICK
                    try:
                        _, data = bus.read(sid, 56, 7)
                    except feetech.BusError:
                        continue  # a missed reply: the next read comes ~2 ms later
                    pos, spd, load = struct.unpack("<HHH", data[:6])
                    emit({"joint": name, "t": time.monotonic() - t_start,
                          "q": rad_of(name, feetech.sign15(pos)),
                          "speed": joints[name]["direction"] * feetech.sign15(spd) * STEPS,
                          "load": feetech.sign10(load), "volts": data[6] / 10})
            goals({name: home})
            time.sleep(0.5)
    finally:
        try:
            goals({n: HOME[n] for n in ids})
            time.sleep(0.5)
        finally:
            torque(False)
            for i, v in accel0.items():
                try:
                    bus.write(i, 41, [v])
                except feetech.BusError:
                    print(f"servo {i}: register 41 not written back to {v}", file=sys.stderr)
            bus.close()


if __name__ == "__main__":
    main()
