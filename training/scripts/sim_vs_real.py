"""Replay the real duck's get-up attempts in simulation and compare them.

Two steps:

  # 1) Simulate: one world per real stand_test attempt, from the same start pose.
  python scripts/sim_vs_real.py sim <policy.onnx> <recording.jsonl> \
      --servo luwu --lag 8 --out _local/sim-vs-real/v1_luwu_L8.npz

  # 2) Compare: metrics table for real and each sim run, plus a PNG.
  python scripts/sim_vs_real.py compare <recording.jsonl> runs/*.npz --png out.png

Simulation is nominal: no randomization, no observation noise, no IMU
misalignment, battery fixed at 7.8 V, a fixed command latency of LAG physics
steps (5 ms each), and robotd's action scale 0.955 (robotd adapts the scale to
the battery; the previous-action observation is still the raw network output,
as on robotd). Each world starts with the real joint angles and the real trunk
tilt, dropped from a few centimetres, held there for 0.5 s, then the policy
runs for the attempt's length.

The real recordings (robot.subscribe at 50 Hz) skip ticks; for the chatter
measures their targets are interpolated to a 20 ms grid, only inside upright
stretches.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

# Recording order has 15 joints with the mouth at index 9; the policy has 14.
POLICY_JOINTS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14]
SERVO_NAMES = (
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
)
LEGS = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13]
L_HIP_PITCH, L_KNEE, R_HIP_PITCH, R_KNEE = 2, 3, 11, 12
DT = 0.02
ROBOTD_SCALE = 0.955
SETTLE_S = 0.5
UP_DEG, FALL_DEG = 30.0, 60.0


# ── Real recording ───────────────────────────────────────────────────────────


def load_attempts(path: str, policy: str = "stand_test") -> list[dict]:
    """Each run of `policy` rows, with the row before it as the start state."""
    rows = [json.loads(line) for line in open(path) if line.strip()]
    rows = [r for r in rows if "q" in r]
    attempts, i = [], 0
    while i < len(rows):
        if rows[i]["policy"] != policy:
            i += 1
            continue
        start = rows[i - 1] if i > 0 else rows[i]
        j = i
        while j < len(rows) and rows[j]["policy"] == policy:
            j += 1
        seg = rows[i:j]
        t0 = seg[0]["t"]
        attempts.append({
            "start_q": np.array(start["q"])[POLICY_JOINTS],
            "start_g": np.array(start["g"]),
            "t": np.array([r["t"] - t0 for r in seg]),
            "tilt": np.array([tilt_deg(r["g"]) for r in seg]),
            "q": np.array([np.array(r["q"])[POLICY_JOINTS] for r in seg]),
            "tgt": np.array([np.array(r["tgt"])[POLICY_JOINTS] for r in seg]),
            # Length of the attempt, to one tick after its last sample.
            "seconds": min(5.0, seg[-1]["t"] - t0 + DT),
        })
        i = j
    return attempts


def tilt_deg(g) -> float:
    """Angle between the trunk's up axis and the world's up, from projected gravity."""
    return math.degrees(math.acos(max(-1.0, min(1.0, -g[2]))))


# ── Simulation ───────────────────────────────────────────────────────────────


def quat_from_gravity(g: np.ndarray) -> np.ndarray:
    """Smallest rotation (w, x, y, z), body to world, taking body-frame g to (0, 0, -1)."""
    g = g / np.linalg.norm(g)
    down = np.array([0.0, 0.0, -1.0])
    axis = np.cross(g, down)
    s, c = np.linalg.norm(axis), float(np.dot(g, down))
    if s < 1e-6:
        if c > 0:
            return np.array([1.0, 0.0, 0.0, 0.0])
        return np.array([0.0, 1.0, 0.0, 0.0])  # upside down: half a turn about x
    angle = math.atan2(s, c)
    axis /= s
    return np.concatenate([[math.cos(angle / 2)], axis * math.sin(angle / 2)])


def simulate(args) -> None:
    import onnxruntime as ort
    import torch
    from mjlab.envs import ManagerBasedRlEnv

    from mjlab_microduck.tasks.microduck_hd1910_standup_env_cfg import (
        FTSERVO_HD1910_JSON,
        make_microduck_hd1910_standup_env_cfg,
    )
    from mjlab_microduck.tasks.microduck_hd1910_env_cfg import HD1910_M6_JSON

    attempts = load_attempts(args.recording)
    n = len(attempts)
    servo_json = {"luwu": str(HD1910_M6_JSON), "ftservo": FTSERVO_HD1910_JSON}[args.servo]
    cfg = make_microduck_hd1910_standup_env_cfg(
        play=True, backlash=True, servo_json=servo_json, steady=args.steady, obs_lag=args.obs_lag
    )
    cfg.scene.num_envs = n
    if args.vel_lag is not None:  # fixed joint_vel observation lag, 20 ms policy steps
        from copy import deepcopy
        term = deepcopy(cfg.observations["actor"].terms["joint_vel"])
        term.delay_min_lag = term.delay_max_lag = args.vel_lag
        term.delay_update_period = 0
        cfg.observations["actor"].terms["joint_vel"] = term

    # Nominal robot: no randomization at all.
    for name in (
        "push_robot", "foot_friction", "base_com", "randomize_com", "randomize_head_com",
        "randomize_armature", "randomize_mass_inertia", "randomize_joint_friction",
        "randomize_head_load",
    ):
        cfg.events.pop(name, None)
    if "encoder_bias" in cfg.events:  # the biased joint observation needs the buffer
        cfg.events["encoder_bias"].params["bias_range"] = (0.0, 0.0)
    cfg.curriculum = {}
    for name in ("head_pose", "body_pose"):
        cfg.commands[name].ranges = tuple((0.0, 0.0) for _ in cfg.commands[name].ranges)
    twist = cfg.commands["twist"]
    for field in ("lin_vel_x", "lin_vel_y", "ang_vel_z", "heading"):
        if hasattr(twist.ranges, field) and getattr(twist.ranges, field) is not None:
            setattr(twist.ranges, field, (0.0, 0.0))
    actor = cfg.observations["actor"]
    actor.enable_corruption = False
    for term in actor.terms.values():
        if "max_angle_deg" in term.params:
            term.params["max_angle_deg"] = 0.0
    cfg.terminations = {}
    cfg.episode_length_s = 1e6

    # Servo: fixed battery and a fixed command latency of `lag` physics steps.
    actuator = cfg.scene.entities["robot"].articulation.actuators[0]
    actuator.vin_range = (7.8, 7.8)
    actuator.vin_drop_gain_range = (0.1, 0.1)
    actuator.delay_min_lag = actuator.delay_max_lag = args.lag
    cfg.actions["joint_pos"].scale = args.scale

    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    robot = env.scene["robot"]
    names = list(robot.joint_names)
    servo = [names.index(s) for s in SERVO_NAMES]
    backlash = [names.index(f"passive_{s}_backlash") for s in SERVO_NAMES]
    default = robot.data.default_joint_pos[0, servo].cpu().numpy()

    net = ort.InferenceSession(args.onnx)
    net_in = net.get_inputs()[0].name

    def run_policy(obs: torch.Tensor) -> torch.Tensor:
        # The export takes one observation at a time.
        x = obs.cpu().numpy().astype(np.float32)
        out = np.concatenate([net.run(None, {net_in: x[i : i + 1]})[0] for i in range(len(x))])
        return torch.tensor(out, device=env.device)

    obs = env.reset(seed=0)[0]["actor"]
    assert obs.shape[1] == net.get_inputs()[0].shape[1] == 61, obs.shape

    # Start pose: real joints and real tilt, first high up, then lowered so the
    # lowest collision geom is 5 mm above the floor.
    ids = torch.arange(n, device=env.device)
    q0 = torch.tensor(np.stack([a["start_q"] for a in attempts]), dtype=torch.float32,
                      device=env.device)
    joint_pos = robot.data.default_joint_pos.clone()
    joint_pos[:, servo] = q0
    joint_pos[:, backlash] = 0.0
    pose = torch.zeros(n, 7, device=env.device)
    pose[:, :3] = env.scene.env_origins[:n]
    pose[:, 2] += 0.3
    pose[:, 3:] = torch.tensor(np.stack([quat_from_gravity(a["start_g"]) for a in attempts]),
                               dtype=torch.float32, device=env.device)

    def place() -> None:
        robot.write_root_link_pose_to_sim(pose, ids)
        robot.write_root_link_velocity_to_sim(torch.zeros(n, 6, device=env.device), ids)
        robot.write_joint_state_to_sim(joint_pos, torch.zeros_like(joint_pos), env_ids=ids)
        env.sim.forward()

    place()
    mj = env.sim.mj_model
    geoms = robot.indexing.geom_ids.cpu().numpy()
    geoms = geoms[(mj.geom_contype[geoms] != 0) | (mj.geom_conaffinity[geoms] != 0)]
    rbound = torch.tensor(mj.geom_rbound[geoms], device=env.device, dtype=torch.float32)
    lowest = (env.sim.data.geom_xpos[:n][:, geoms, 2] - rbound).min(dim=1).values
    pose[:, 2] -= lowest - env.scene.env_origins[:n, 2] - 0.005
    place()

    hold = ((q0 - torch.tensor(default, device=env.device)) / args.scale).float()
    with torch.inference_mode():
        for _ in range(round(SETTLE_S / DT)):
            obs = env.step(hold)[0]["actor"]
        env.action_manager.reset()
        obs = env.observation_manager.compute()["actor"]

        steps = round(max(a["seconds"] for a in attempts) / DT)
        log = {k: [] for k in ("tilt", "q", "tgt", "gyro")}
        for _ in range(steps):
            action = run_policy(obs)
            obs = env.step(action)[0]["actor"]
            g = robot.data.projected_gravity_b
            log["tilt"].append(torch.rad2deg(torch.acos((-g[:, 2]).clamp(-1, 1))).cpu().numpy())
            q = robot.data.joint_pos[:, servo] + robot.data.joint_pos[:, backlash]
            log["q"].append(q.cpu().numpy())
            log["tgt"].append(default + args.scale * action.cpu().numpy())
            log["gyro"].append(robot.data.root_link_ang_vel_b.cpu().numpy())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        t=np.arange(1, steps + 1) * DT,
        seconds=np.array([a["seconds"] for a in attempts]),
        label=args.label or out.stem,
        **{k: np.stack(v, axis=1) for k, v in log.items()},  # (world, step, ...)
    )
    print(f"saved {out}")
    env.close()


# ── Measures, the same for real and sim ──────────────────────────────────────


def measures(t, tilt, q, tgt) -> dict:
    """Get-up time, upright time, fall, and leg chatter and lag while upright."""
    up = np.flatnonzero(tilt < UP_DEG)
    m = {"t_up": np.nan, "up_s": 0.0, "fell": False, "chatter_hz": np.nan,
         "step_deg": np.nan, "lag_ms": np.nan}
    if not len(up):
        return m
    i0 = up[0]
    m["t_up"] = t[i0]
    after = np.flatnonzero(tilt[i0:] > FALL_DEG)
    i1 = i0 + after[0] if len(after) else len(t) - 1
    m["fell"] = bool(len(after))
    m["up_s"] = t[i1] - t[i0]
    # Upright stretch: from first upright to the fall (or the end), trimmed to tilt < 30.
    keep = np.arange(i0, i1 + 1)
    keep = keep[tilt[keep] < UP_DEG]
    if len(keep) < 2 or t[keep[-1]] - t[keep[0]] < 0.5:
        return m
    a, b = t[keep[0]], t[keep[-1]]
    grid = np.arange(a, b, DT)
    u = np.stack([np.interp(grid, t, tgt[:, j]) for j in LEGS], axis=1)
    m["step_deg"] = float(np.degrees(np.abs(np.diff(u, axis=0)).mean()))
    du = _detrend(grid, u)
    spec = (np.abs(np.fft.rfft(du * np.hanning(len(grid))[:, None], axis=0)) ** 2).sum(axis=1)
    freqs = np.fft.rfftfreq(len(grid), DT)
    band = (freqs >= 2) & (freqs <= 15)
    if band.any() and spec[band].max() > 0:
        m["chatter_hz"] = float(freqs[band][np.argmax(spec[band])])
    # Lag of q behind tgt, as lag.py: 2 ms grid, 0-300 ms, weighted by target spread.
    fine = np.arange(a, b, 0.002)
    lags, weights = [], []
    for j in LEGS:
        uq = np.interp(fine, t, q[:, j]); ut = np.interp(fine, t, tgt[:, j])
        uq -= uq.mean(); ut -= ut.mean()
        if ut.std() < 0.02:
            continue
        ks = np.arange(0, min(151, len(fine) // 2))
        c = [np.dot(ut[: len(ut) - k], uq[k:]) / (len(ut) - k) for k in ks]
        lags.append(int(np.argmax(c)) * 2); weights.append(ut.std())
    if lags:
        m["lag_ms"] = float(np.average(lags, weights=weights))
    return m


def _detrend(x, y):
    """Remove each column's straight-line trend."""
    xc = x - x.mean()
    slope = (xc[:, None] * (y - y.mean(axis=0))).sum(axis=0) / (xc ** 2).sum()
    return y - y.mean(axis=0) - xc[:, None] * slope


def compare(args) -> None:
    attempts = load_attempts(args.recording)
    runs = [dict(np.load(p, allow_pickle=True)) for p in args.runs]
    for r, p in zip(runs, args.runs):
        r["label"] = str(r["label"])
        r["path"] = p

    def fmt(m):
        f = lambda v, s: "  -  " if v is None or (isinstance(v, float) and np.isnan(v)) else s % v
        return (f"{f(m['t_up'], '%4.2f')} {f(m['up_s'], '%4.2f')} {'fell' if m['fell'] else ' -  '} "
                f"{f(m['chatter_hz'], '%4.1f')} {f(m['step_deg'], '%4.2f')} {f(m['lag_ms'], '%4.0f')}")

    print("per attempt: t_up(s) up_s(s) fell chatter(Hz) step(deg/20ms) lag(ms)")
    real_m = [measures(a["t"], a["tilt"], a["q"], a["tgt"]) for a in attempts]
    scores = {}
    rows = []
    for k, a in enumerate(attempts):
        rows.append(f"attempt {k + 1} (start tilt {tilt_deg(a['start_g']):3.0f}°)")
        rows.append(f"  {'real':24} {fmt(real_m[k])}")
        for r in runs:
            n = round(a["seconds"] / DT)
            m = measures(r["t"][:n], r["tilt"][k, :n], r["q"][k, :n], r["tgt"][k, :n])
            rows.append(f"  {r['label']:24} {fmt(m)}")
            # Closeness: mean |tilt difference| over the attempt.
            real_tilt = np.interp(r["t"][:n], a["t"], a["tilt"])
            scores.setdefault(r["label"], []).append(np.abs(r["tilt"][k, :n] - real_tilt).mean())
    print("\n".join(rows))
    print("\nmean |tilt sim - tilt real| over all attempts (deg):")
    for label, s in sorted(scores.items(), key=lambda kv: np.mean(kv[1])):
        print(f"  {label:24} {np.mean(s):5.1f}   per attempt " + " ".join(f"{x:4.0f}" for x in s))
    if args.png:
        best = min(scores, key=lambda lb: np.mean(scores[lb]))
        plot(attempts, runs, best, args.png, args.title)
        print(f"saved {args.png} (joints: real vs {best})")


def plot(attempts, runs, best, png, title) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(attempts)
    fig, axes = plt.subplots(5, n, figsize=(4.2 * n, 13), sharex=True, squeeze=False)
    best_run = next(r for r in runs if r["label"] == best)
    joints = ((L_HIP_PITCH, "left hip_pitch"), (L_KNEE, "left knee"),
              (R_HIP_PITCH, "right hip_pitch"), (R_KNEE, "right knee"))
    for k, a in enumerate(attempts):
        steps = round(a["seconds"] / DT)
        ax = axes[0, k]
        ax.plot(a["t"], a["tilt"], "k", lw=2, label="real")
        for r in runs:
            ax.plot(r["t"][:steps], r["tilt"][k, :steps], lw=1, label=r["label"])
        ax.axhline(UP_DEG, color="0.7", ls=":"); ax.axhline(FALL_DEG, color="0.7", ls=":")
        ax.set_title(f"attempt {k + 1}"); ax.set_ylim(0, 180)
        if k == 0:
            ax.set_ylabel("tilt (deg)"); ax.legend(fontsize=7)
        for row, (j, name) in enumerate(joints, start=1):
            ax = axes[row, k]
            ax.plot(a["t"], a["tgt"][:, j], "k", lw=1.5, label="real target")
            ax.plot(a["t"], a["q"][:, j], "k--", lw=1, label="real q")
            ax.plot(best_run["t"][:steps], best_run["tgt"][k, :steps, j], "C3", lw=1.2,
                    label=f"{best} target")
            ax.plot(best_run["t"][:steps], best_run["q"][k, :steps, j], "C3--", lw=1,
                    label=f"{best} q")
            if k == 0:
                ax.set_ylabel(f"{name} (rad)")
                if row == 1:
                    ax.legend(fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("time since stand_test start (s)")
    fig.suptitle(title or "sim vs real get-up")
    fig.tight_layout()
    fig.savefig(png, dpi=90)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sim")
    s.add_argument("onnx")
    s.add_argument("recording")
    s.add_argument("--servo", choices=("luwu", "ftservo"), default="luwu")
    s.add_argument("--lag", type=int, default=4, help="command latency in 5 ms physics steps")
    s.add_argument("--scale", type=float, default=ROBOTD_SCALE)
    s.add_argument("--steady", action="store_true")
    s.add_argument("--obs-lag", action="store_true")
    s.add_argument("--vel-lag", type=int, help="fixed joint_vel lag in 20 ms policy steps (training: 1)")
    s.add_argument("--label")
    s.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("recording")
    c.add_argument("runs", nargs="+")
    c.add_argument("--png")
    c.add_argument("--title")
    args = ap.parse_args()
    simulate(args) if args.cmd == "sim" else compare(args)


if __name__ == "__main__":
    main()
