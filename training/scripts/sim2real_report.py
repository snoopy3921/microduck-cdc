"""One report per checkpoint: what it does in sim, and how sim compares with the real duck.

  python scripts/sim2real_report.py <model.pt> [--label NAME] [--rec real.jsonl ...] [--quick]

Writes ../_local/reports/<label>.md (and prints it). Sim part, always:
  1. get-up rate per start pose (eval_standup.py)
  2. falls under hand pushes on head and trunk (eval_push.py)
  3. standing 20 s and walking at 0.2 m/s (sim_walk.py, 40 ms command lag, real obs lag)
Real part, for each --rec (a deploy/record.py recording of the duck running THIS policy):
  4. pipeline: the ONNX fed the recorded observations gives the targets robotd sent (real_obs_check.py)
  5. servo: the recorded targets replayed open-loop in sim, luwu and Feetech fits (replay_targets.py)
  6. get-ups: real time to upright per start pose, against sim
  7. hands-off standing: sway, gyro, target chatter, real against sim (stand_compare.py)
Sim runs use the recording's median battery voltage. Pass/fail limits are in LIMITS.
Checklist and reasons: memory note sim2real-report, and the 2026-12-24 session.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parent
LOCAL = TRAIN.parent / "_local"
TASK = "Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910"
PY = [sys.executable]
LIMITS = {
    "getup_rate": 95.0,       # % per pose in sim
    "pipeline_corr": 0.99,    # legs, predicted vs sent targets
    "servo_rms_deg": 5.0,     # open-loop replay, mean over joints
    "getup_time_ratio": 1.3,  # real / sim time to upright
    "stand_gyro_dps": 3.0,    # hands-off standing, pitch-rate rms, real
    "foot_stagger_mm": 10.0,  # standing still, left foot ahead of right (push 3000: 1, hand 6249: 8, step 5000: 37)
    "neck_lifted_deg": 0.0,   # neck_pitch 3 s after starting at -70 from home (home +20); hand_faceup 6249: -43
}
FLAT = ("down", "up")
# Feetech's HD-1910 fit: it reproduces the real neck stalling under the head's weight (luwu lifts it), 2026-12-24
FTSERVO = str(TRAIN / "src/mjlab_microduck/robot/hd1910/ftservo_hd1910_m6.json")


def foot_stagger_mm(q14):
    """How far the left ankle stands ahead of the right (mm) for a 14-joint pose, trunk level."""
    import mujoco
    sys.path.insert(0, str(TRAIN / "src"))
    from mjlab_microduck.robot.microduck_constants import MICRODUCK_WALK_XML
    m = mujoco.MjModel.from_xml_path(str(MICRODUCK_WALK_XML))
    d = mujoco.MjData(m)
    names = [m.joint(i).name for i in range(m.njnt)
             if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE and not m.joint(i).name.startswith("passive_")]
    for n, v in zip(names, q14):
        d.qpos[m.joint(n).qposadr[0]] = v
    mujoco.mj_kinematics(m, d)
    return float((d.xpos[m.body("ankle_left").id][0] - d.xpos[m.body("ankle_right").id][0]) * 1000)


def run(cmd, env=None, timeout=3600):
    e = dict(os.environ)
    e.pop("PYTHONPATH", None)
    if env:
        e.update(env)
    r = subprocess.run(cmd, cwd=TRAIN, env=e, capture_output=True, text=True, timeout=timeout)
    if r.returncode:
        raise RuntimeError(f"{' '.join(map(str, cmd))} failed:\n{r.stderr[-2000:]}")
    return r.stdout + r.stderr


def pitch(g):
    return math.degrees(math.atan2(-g[0], -g[2]))


def load_rec(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    volts = [r["volts"] for r in rows if "volts" in r]
    ticks = [r for r in rows if "policy" in r]
    return ticks, (float(np.median(volts)) if volts else 7.8)


def real_getups(ticks):
    """Each stand_test (button) start: start pose and seconds until |pitch| < 15 for good (0.5 s)."""
    t0, out, i = ticks[0]["t"], [], 0
    while i < len(ticks):
        if ticks[i]["policy"] == "stand_test" and (i == 0 or ticks[i - 1]["policy"] != "stand_test"):
            start = ticks[i]
            p0 = pitch(start["g"])
            pose = "face_down" if p0 < -45 else "face_up" if p0 > 45 else "sitting/standing"
            up, j = None, i
            while j < len(ticks) and ticks[j]["t"] - start["t"] < 8.0:
                if abs(pitch(ticks[j]["g"])) < 15:
                    k = j
                    while k < len(ticks) and ticks[k]["t"] - ticks[j]["t"] < 0.5 and abs(pitch(ticks[k]["g"])) < 15:
                        k += 1
                    if k < len(ticks) and ticks[k]["t"] - ticks[j]["t"] >= 0.5:
                        up = ticks[j]["t"] - start["t"]
                        break
                j += 1
            out.append((start["t"] - t0, pose, up))
            i = j
        i += 1
    return out


def quiet_window(ticks, seconds=10.0):
    """Longest hands-off standing stretch: walk policy, no command, |pitch| < 8, gyro < 20 deg/s."""
    t0, best, start = ticks[0]["t"], None, None
    for r in ticks:
        ok = (r["policy"] == "walk" and max(abs(m) for m in r["move"]) < 0.02 and abs(pitch(r["g"])) < 8
              and max(abs(math.degrees(x)) for x in r["gyro"]) < 20)
        if ok and start is None:
            start = r["t"]
        if not ok and start is not None:
            if best is None or r["t"] - start > best[1] - best[0]:
                best = (start, r["t"])
            start = None
    if start is not None and (best is None or ticks[-1]["t"] - start > best[1] - best[0]):
        best = (start, ticks[-1]["t"])
    if best is None or best[1] - best[0] < seconds:
        return None
    return best[0] - t0 + 1.0, best[1] - t0 - 0.5


def replay_rms(path):
    d = json.load(open(path))
    rt = np.array([r["t"] for r in d["real"]]); rq = np.array([r["q"] for r in d["real"]])
    st = np.array([s["t"] for s in d["sim"]]); sq = np.array([s["q"] for s in d["sim"]])
    m = (rt > 0.05) & (rt < st[-1])
    qi = np.array([np.interp(rt[m], st, sq[:, i]) for i in range(sq.shape[1])]).T
    return float(np.degrees(np.sqrt(((qi - rq[m]) ** 2).mean(0))).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--label")
    ap.add_argument("--rec", action="append", default=[])
    ap.add_argument("--volts", type=float, default=7.6, help="sim battery when no --rec is given")
    ap.add_argument("--quick", action="store_true", help="fewer envs, no push table")
    args = ap.parse_args()
    ckpt = Path(args.checkpoint).resolve()
    label = args.label or f"{ckpt.parent.name}_{ckpt.stem}"
    exp = LOCAL / "export" / label
    exp.mkdir(parents=True, exist_ok=True)
    onnx = exp / "policy.onnx"
    lines = [f"# sim2real report: {label}", "", f"checkpoint `{ckpt}`", ""]
    fails = []

    if not onnx.exists():
        run(PY + ["scripts/export.py", TASK, "--checkpoint-file", str(ckpt), "--onnx-file", str(onnx),
                  "--num-envs", "1", "--device", "cpu"])
    lines += [f"ONNX `{onnx}`", ""]

    # 1. get-up in sim
    out = run(PY + ["scripts/eval_standup.py", str(ckpt), "--num-envs", "128" if args.quick else "256"])
    res = next(l for l in out.splitlines() if l.startswith("RESULT"))
    lines += ["## 1. Get-up in sim", "", "| pose | rate | time s | shake |", "|---|---|---|---|"]
    sim_time = {}
    for m in re.finditer(r"(\w+) ([\d.]+)% \(start tilt [^,]+, time ([\w.]+), shake ([\w.]+)", res):
        pose, rate, t, sh = m.group(1), float(m.group(2)), m.group(3), m.group(4)
        sim_time[pose] = float(t) if t != "nan" else None
        mark = "" if rate >= LIMITS["getup_rate"] else " **FAIL**"
        if mark:
            fails.append(f"get-up {pose} {rate}%")
        lines.append(f"| {pose} | {rate:.1f}%{mark} | {t} | {sh} |")
    lines.append("")

    # 2. pushes
    if not args.quick:
        out = run(PY + ["scripts/eval_push.py", str(ckpt)])
        lines += ["## 2. Falls under a 0.2 s push (sim)", "", "| where | dir | force | fell |", "|---|---|---|---|"]
        for m in re.finditer(r"(head|trunk) (back|front|side) (\d+)N: fell (\d+)%", out):
            lines.append(f"| {m.group(1)} | {m.group(2)} | {m.group(3)} N | {m.group(4)}% |")
        lines.append("")

    # 3. stand and walk in sim
    volts = args.volts
    recs = [(p, *load_rec(p)) for p in args.rec]
    if recs:
        volts = float(np.median([v for _, _, v in recs]))
    lines += [f"## 3. Standing and walking in sim ({volts:.2f} V, 40 ms lag, obs lag)", ""]
    for name, vx in (("stand", 0.0), ("walk", 0.2)):
        f = exp / f"sim_{name}.jsonl"
        run(PY + ["scripts/sim_walk.py", "--onnx", str(onnx), "--servo-json", FTSERVO, "--vx", str(vx), "--delay-steps", "8",
                  "--vel-lag", "2", "--imu-lag", "1", "--no-filter", "--seconds", "20", "--volts", f"{volts:.2f}",
                  "--out", str(f)])
        r = [json.loads(l) for l in open(f)][101:]
        p = np.array([pitch(x["g"]) for x in r]); tg = np.array([x["tgt"] for x in r]); q = np.array([x["q"] for x in r])
        gy = np.degrees(np.sqrt((np.array([x["gyro"] for x in r]) ** 2).mean(0)))
        legs = np.degrees(np.ptp(q[:, [2, 3, 11, 12]], axis=0)).mean()
        lines.append(f"- {name}: pitch {p.mean():+.1f}±{p.std():.1f}°, max |pitch| {np.abs(p).max():.1f}°, "
                     f"gyro rms {gy[0]:.1f}/{gy[1]:.1f}°/s, chatter {np.degrees(np.abs(np.diff(tg, axis=0)).mean()):.2f}°/step, "
                     f"hip/knee swing {legs:.0f}°" + ("  (does not step)" if vx and legs < 8 else ""))
        if not vx:
            st = foot_stagger_mm(q[-50:].mean(0))
            mark = "" if abs(st) <= LIMITS["foot_stagger_mm"] else " **FAIL**"
            if mark:
                fails.append(f"split stance {st:+.0f} mm")
            lines.append(f"- stand: left foot {st:+.0f} mm ahead of the right{mark}")
    # 3b. a lowered head must come back up (hand_faceup 6249 kept it down on the real duck)
    f = exp / "sim_neck_down.jsonl"
    run(PY + ["scripts/sim_walk.py", "--onnx", str(onnx), "--servo-json", FTSERVO, "--vx", "0", "--delay-steps", "8", "--vel-lag", "2",
              "--imu-lag", "1", "--no-filter", "--seconds", "4", "--volts", f"{volts:.2f}", "--neck", "-70", "--out", str(f)])
    r = [json.loads(l) for l in open(f)][1:]
    neck = math.degrees(np.mean([x["q"][5] for x in r if x["t"] >= 3.0]))
    mark = "" if neck >= LIMITS["neck_lifted_deg"] else " **FAIL**"
    if mark:
        fails.append(f"neck stays down ({neck:.0f} deg)")
    lines += [f"- neck started 70 deg down: at 3-4 s {neck:+.0f} deg (home +20){mark}", ""]

    # 4-7. against the real duck
    for path, ticks, v in recs:
        lines += [f"## Real: `{path}` ({(ticks[-1]['t'] - ticks[0]['t']):.0f} s, battery median {v:.2f} V)", ""]
        # 4. pipeline
        for pol in ("stand_test", "walk"):
            try:
                o = run(PY + ["-I", "scripts/real_obs_check.py", str(onnx), path, "--policy", pol])
                c = float(re.search(r"legs: corr ([\d.]+)", o).group(1))
                s = re.search(r"fitted action scale ([\d.]+)", o).group(1)
                mark = "" if c >= LIMITS["pipeline_corr"] else " **FAIL**"
                if mark:
                    fails.append(f"pipeline {pol} corr {c}")
                lines.append(f"- 4. pipeline ({pol}): legs corr {c:.3f}{mark}, robotd action scale {s}")
            except Exception as e:  # no ticks of that policy
                lines.append(f"- 4. pipeline ({pol}): not checked ({str(e).splitlines()[-1][:80]})")
        # 5. servo replay of the first button get-up
        if any(t["policy"] == "stand_test" for t in ticks):
            for servo in ("luwu", "ftservo"):
                out_json = exp / f"replay_{Path(path).stem}_{servo}.json"
                try:
                    run(PY + [str(HERE / "replay_targets.py"), path, servo, "8", "--out", str(out_json)],
                        env={"SIM_VOLTS": f"{v:.2f}"})
                    rms = replay_rms(out_json)
                    mark = "" if rms <= LIMITS["servo_rms_deg"] else " **FAIL**"
                    if mark:
                        fails.append(f"servo {servo} {rms:.1f}°")
                    lines.append(f"- 5. servo replay, first get-up, {servo}: joint RMS {rms:.1f}°{mark}")
                except Exception as e:
                    lines.append(f"- 5. servo replay {servo}: failed ({str(e).splitlines()[-1][:80]})")
        # 6. get-ups
        for t, pose, up in real_getups(ticks):
            st = sim_time.get(pose)
            ratio = (up / st) if (up and st) else None
            mark = ""
            if up is None or (ratio and ratio > LIMITS["getup_time_ratio"]):
                mark = " **FAIL**"
                fails.append(f"real get-up {pose} at {t:.0f}s")
            lines.append(f"- 6. get-up at {t:.0f} s from {pose}: real {('%.2f s' % up) if up else 'not up in 8 s'}"
                         f", sim {('%.2f s' % st) if st else '-'}" + (f", ratio {ratio:.1f}" if ratio else "") + mark)
        # 7. hands-off standing
        w = quiet_window(ticks)
        if w:
            o = run(PY + [str(HERE / "stand_compare.py"), path, f"{w[0]:.1f}", f"{w[1]:.1f}", str(exp / "sim_stand.jsonl")])
            real_line = next(l for l in o.splitlines() if l.startswith("real"))
            gy = float(re.search(r"([\d.]+)/\s*([\d.]+)", real_line).group(2))
            mark = "" if gy <= LIMITS["stand_gyro_dps"] else " **FAIL**"
            if mark:
                fails.append(f"standing gyro {gy}")
            lines += [f"- 7. hands-off standing {w[0]:.0f}-{w[1]:.0f} s{mark}:", "```", o.strip(), "```"]
            t0 = ticks[0]["t"]
            qs = np.array([[r["q"][k] for k in range(15) if k != 9] for r in ticks if w[0] <= r["t"] - t0 <= w[1]])
            st = foot_stagger_mm(qs.mean(0))
            mark = "" if abs(st) <= LIMITS["foot_stagger_mm"] else " **FAIL**"
            if mark:
                fails.append(f"real split stance {st:+.0f} mm")
            lines.append(f"- 7. real standing: left foot {st:+.0f} mm ahead of the right{mark}")
        else:
            lines.append("- 7. no hands-off standing stretch of 10 s in this recording")
        lines.append("")

    lines += ["## Verdict", "", ("all checks passed" if not fails else "failed: " + "; ".join(fails)), ""]
    rep = LOCAL / "reports"
    rep.mkdir(parents=True, exist_ok=True)
    (rep / f"{label}.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"written {rep / (label + '.md')}")


if __name__ == "__main__":
    main()
