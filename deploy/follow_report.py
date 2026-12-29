"""How well Follow kept a person: a deploy/record.py recording in, a few lines out.

    ssh duck-cb6b python3 -I - --seconds 90 < deploy/record.py > run.jsonl
    python3 deploy/follow_report.py run.jsonl

Off centre: where each look saw the target in the picture, degrees off the middle (the head's
job is 0; past about 19 across it leaves the picture). Lost: stretches with no target, or one
unseen for more than 300 ms. ToF: the share of looks where the ToF measured the distance.
"""
import json
import math
import sys


def stats(v):
    v = sorted(v)
    rms = math.sqrt(sum(x * x for x in v) / len(v))
    lo, hi = v[len(v) // 20], v[-len(v) // 20 - 1]
    return f"rms {rms:.1f}, median {v[len(v) // 2]:+.1f}, 5-95 % {lo:+.1f}..{hi:+.1f}, worst {max(map(abs, v)):.1f}"


def main(path):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    on = [r for r in rows if "q" in r and r.get("follow")]
    if not on:
        print("no follow block: following was off")
        return
    scale = 1e9 if on[0]["t"] > 1e12 else 1.0  # robot.state t is nanoseconds
    secs = lambda r: (r["t"] - on[0]["t"]) / scale
    seen = [r["follow"] for r in on if r["follow"].get("off_centre_deg")]
    print(f"{len(on)} samples following over {secs(on[-1]):.0f} s; a target in view in {100 * len(seen) / len(on):.0f} % of them")
    if seen:
        xs = [f["off_centre_deg"][0] for f in seen]
        ys = [f["off_centre_deg"][1] for f in seen]
        print(f"off centre across (+ right): {stats(xs)} deg")
        print(f"off centre up/down (+ down): {stats(ys)} deg")
        print(f"past 15 deg across: {100 * sum(abs(x) > 15 for x in xs) / len(xs):.1f} % of the samples")
        tof = [f["tof_m"] for f in seen if f.get("tof_m") is not None]
        print(f"ToF had the distance on {100 * len(tof) / len(seen):.0f} % of them" +
              (f", {min(tof):.2f}-{max(tof):.2f} m" if tof else ""))
    lost, start = [], None
    for r in on:
        f = r["follow"]
        gone = not f.get("target") or (f.get("age_ms") or 0) > 300
        if gone and start is None:
            start = secs(r)
        elif not gone and start is not None:
            lost.append((start, secs(r) - start))
            start = None
    print(f"lost {len(lost)} times" + (f", longest {max(d for _, d in lost):.1f} s, at " +
                                        ", ".join(f"{t:.0f}s" for t, _ in lost[:12]) if lost else ""))
    speeds = [math.hypot(*r["follow"]["velocity_mps"]) for r in on if r["follow"].get("velocity_mps")]
    if speeds:
        print(f"target speed: median {sorted(speeds)[len(speeds) // 2]:.2f}, max {max(speeds):.2f} m/s")
    tw = [r["follow"]["twist"] for r in on if r["follow"].get("twist")]
    if tw:
        print(f"twist asked: vx {min(t[0] for t in tw):+.2f}..{max(t[0] for t in tw):+.2f} m/s, "
              f"vyaw {min(t[2] for t in tw):+.2f}..{max(t[2] for t in tw):+.2f} rad/s")
    falls = sum(1 for a, b in zip(on, on[1:]) if b.get("fallen") and not a.get("fallen"))
    if falls:
        print(f"fell {falls} times")


if __name__ == "__main__":
    main(sys.argv[1])
