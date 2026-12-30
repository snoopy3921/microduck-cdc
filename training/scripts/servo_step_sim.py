"""Replay the real servo step/chirp test in simulation and compare joint by joint.

  python scripts/servo_step_sim.py <real.jsonl> [--servo luwu ftservo] [--lag 0 1] [--png out.png]

<real.jsonl> comes from deploy/servo_step.sh in the main repo: the duck held by
the neck, feet in the air, one joint at a time stepped and chirped from HOME at
P5 / D0, goals every 20 ms, the joint's position read every ~2 ms.

Here the same goals go to the same joint of the simulated duck, whose trunk is
held still in the air (rewritten every 5 ms physics step), all other joints
holding HOME. One run per servo model and command latency. For each joint it
prints, real and sim side by side:

  rise    10-90 % rise time of the +step, ms
  over    overshoot of the +step, % of the step
  err     position error 0.5-1 s after the +step, deg (P5 is soft)
  lag     how far q trails the goal over the chirp, ms (cross-correlation)
  gain    q amplitude / goal amplitude in the chirp, at 1, 3 and 5 Hz

and saves a PNG per joint (real q, sim q per variant, goal).
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from twin_view import nominal_cfg  # noqa: E402  (same nominal simulation as the live view)

from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab_microduck.tasks.microduck_hd1910_standup_env_cfg import FTSERVO_HD1910_JSON  # noqa: E402
from mjlab_microduck.tasks.microduck_hd1910_env_cfg import HD1910_M6_JSON  # noqa: E402

NECK30_JSON = str(Path(HD1910_M6_JSON).parent / "ftservo_hd1910_m6_neck30.json")
SERVOS = {"luwu": {"servo_json": str(HD1910_M6_JSON)}, "ftservo": {"servo_json": FTSERVO_HD1910_JSON},
          # luwu everywhere but the neck on its own servo-30 fit (as walk8+ and roulade-n train)
          "luneck": {"servo_json": str(HD1910_M6_JSON), "neck_servo_json": NECK30_JSON}}
PHYS_DT = 0.005
HOLD_Z = 0.40  # trunk height while held, m (feet well clear of the floor)


def load_real(path):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    meta = next(r["meta"] for r in rows if "meta" in r)
    per_joint = {}
    for r in rows:
        if "joint" not in r:
            continue
        d = per_joint.setdefault(r["joint"], {"goal_t": [], "goal": [], "t": [], "q": [], "volts": []})
        if "goal" in r:
            d["goal_t"].append(r["t"]); d["goal"].append(r["goal"])
        else:
            d["t"].append(r["t"]); d["q"].append(r["q"]); d["volts"].append(r["volts"])
    for d in per_joint.values():
        for k in d:
            d[k] = np.array(d[k])
    return meta, per_joint


def simulate(meta, per_joint, servo, lag):
    """Sim q of each tested joint on a 5 ms grid, for one servo model and latency."""
    cfg = nominal_cfg(dict(SERVOS[servo]), lag)
    cfg.scene.num_envs = 1
    cfg.decimation = 1  # one env step = one 5 ms physics step
    cfg.actions["joint_pos"].scale = 1.0
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    env.reset()
    robot = env.scene["robot"]
    names = robot.joint_names
    servo_names = [n for n in names if not n.startswith("passive_")]
    default = robot.data.default_joint_pos[0].clone()
    servo_ids = torch.tensor([names.index(n) for n in servo_names], device=env.device)
    play = {n: names.index(f"passive_{n}_backlash") for n in servo_names if f"passive_{n}_backlash" in names}
    pose = torch.tensor([[0.0, 0.0, HOLD_Z, 1.0, 0.0, 0.0, 0.0]], device=env.device)
    pose[:, :2] = env.scene.env_origins[:, :2]

    def hold_trunk():
        robot.write_root_link_pose_to_sim(pose)
        robot.write_root_link_velocity_to_sim(torch.zeros(1, 6, device=env.device))

    out = {}
    for joint, d in per_joint.items():
        # Start every joint test from HOME, settled.
        q0 = default.clone()
        robot.write_joint_state_to_sim(q0[None], torch.zeros_like(q0)[None])
        robot.reset()
        action = torch.zeros(1, len(servo_names), device=env.device)
        for _ in range(200):
            hold_trunk(); env.step(action)
        k = servo_names.index(joint)
        t_end = d["t"][-1]
        ts = np.arange(0.0, t_end, PHYS_DT)
        goals = np.interp(ts, d["goal_t"], d["goal"], left=d["goal"][0])
        # The goal holds between the 20 ms writes (zero-order hold), as on the bus.
        idx = np.searchsorted(d["goal_t"], ts, side="right") - 1
        goals = np.where(idx >= 0, d["goal"][np.clip(idx, 0, None)], d["goal"][0])
        q = np.empty_like(ts)
        for i, g in enumerate(goals):
            action[0, k] = float(g) - float(default[servo_ids[k]])
            hold_trunk()
            env.step(action)
            jq = robot.data.joint_pos[0]
            q[i] = float(jq[servo_ids[k]] + (jq[play[joint]] if joint in play else 0.0))
        out[joint] = (ts, q)
    env.close()
    return out


def step_measures(t, q, t_step, size, home):
    """Rise time, overshoot and settled error of the step starting at t_step."""
    m = (t >= t_step) & (t < t_step + 1.0)
    tt, y = t[m] - t_step, (q[m] - home) / size
    def first(level):
        hit = np.nonzero(y >= level)[0]
        return tt[hit[0]] if len(hit) else np.nan
    late = (tt >= 0.5)
    return {"rise": 1000 * (first(0.9) - first(0.1)), "over": 100 * max(0.0, y.max() - 1.0),
            "err": math.degrees(size * (1.0 - y[late].mean())) if late.any() else np.nan}


def chirp_measures(t, q, goal_t, goal, t0, home, f0=0.5, f1=6.0, T=6.0):
    grid = np.arange(t0, t0 + T, 0.002)
    u = np.interp(grid, goal_t, goal) - home
    y = np.interp(grid, t, q) - home
    lags = np.arange(0, 151)
    c = [np.dot(u[: len(u) - k], y[k:]) for k in lags]
    res = {"lag": 2 * int(np.argmax(c))}
    tc = grid - t0
    f = f0 + (f1 - f0) * tc / T  # instantaneous chirp frequency
    for hz in (1, 3, 5):
        w = np.abs(f - hz) < 0.4
        res[f"gain{hz}"] = np.ptp(y[w]) / max(np.ptp(u[w]), 1e-9) if w.any() else np.nan
    return res


def measures(t, q, d, amp):
    home = d["goal"][0]
    # Segments: home 1 s, +amp 1 s, home 1 s, -amp 1 s, home 1 s, chirp 6 s, home 1 s
    res = step_measures(t, q, 1.0, amp, home)
    res.update(chirp_measures(t, q, d["goal_t"], d["goal"], 5.0, home))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("real")
    ap.add_argument("--servo", nargs="+", default=["luwu", "ftservo"], choices=sorted(SERVOS))
    ap.add_argument("--lag", nargs="+", type=int, default=[1], help="command latency, 5 ms steps")
    ap.add_argument("--png", default=None)
    args = ap.parse_args()

    meta, real = load_real(args.real)
    amp = meta["amp"]
    runs = {}
    for servo in args.servo:
        for lag in args.lag:
            runs[f"{servo} L{lag}"] = simulate(meta, real, servo, lag)

    keys = ["rise", "over", "err", "lag", "gain1", "gain3", "gain5"]
    print(f"P{meta['p']} D{meta['d']} limit {meta['limit']}, step {amp} rad; "
          f"(smaller where the range is short: {meta.get('amps')}); battery {np.mean(np.concatenate([d['volts'] for d in real.values()])):.2f} V")
    print(f"{'joint':16} {'source':14} " + " ".join(f"{k:>6}" for k in keys))
    for joint, d in real.items():
        a = meta.get("amps", {}).get(joint, amp)  # the step each joint really got
        rows = [("real", measures(d["t"], d["q"], d, a))]
        rows += [(name, measures(*run[joint], d, a)) for name, run in runs.items()]
        for name, m in rows:
            print(f"{joint:16} {name:14} " + " ".join(f"{m[k]:6.2f}" if k.startswith("gain") else f"{m[k]:6.0f}"
                                                       for k in keys))

    if args.png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(len(real), 1, figsize=(14, 3.2 * len(real)), squeeze=False)
        for ax, (joint, d) in zip(axes[:, 0], real.items()):
            ax.step(d["goal_t"], np.degrees(d["goal"]), where="post", color="0.6", lw=1, label="goal")
            ax.plot(d["t"], np.degrees(d["q"]), color="k", lw=1.2, label="real q")
            for name, run in runs.items():
                ax.plot(run[joint][0], np.degrees(run[joint][1]), lw=1, label=f"sim q {name}")
            ax.set_title(joint); ax.set_ylabel("deg"); ax.grid(alpha=0.3)
        axes[0, 0].legend(ncol=4, fontsize=8)
        axes[-1, 0].set_xlabel("s")
        fig.tight_layout(); fig.savefig(args.png, dpi=110)
        print("saved", args.png)


if __name__ == "__main__":
    main()
