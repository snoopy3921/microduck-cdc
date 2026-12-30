"""An episodic skill ONNX (phase-encoded, e.g. Hugging Face HD-1910 ground_pick / spin / expressive, or a
constant-command one like roulade) on our duck in sim, then our walk policy for a few seconds.

    uv run python scripts/sim_skill.py --skill X/policy.onnx --period 4.0 --end-phase 0.7 --walk Y/policy.onnx

Same plant as sim_walk.py (1910_m6 servo, P5, backlash, CDC_DUCK masses, unfiltered, action scale 0.955).
--phase: twist.vx, vy = cos, sin(2 pi phi), phi = t / period, for end_phase * period seconds; without it the
command stays 0 for --seconds. Several runs with observation noise; prints per run the skill's max tilt,
whether it fell (tilt > 60 deg during or after) and the tilt and trunk height at the end.
"""
import argparse, json, math, sys
from pathlib import Path
import numpy as np, onnxruntime, torch
sys.path.insert(0, str(Path(__file__).parent))
from sim_walk import make_cfg, ROBOTD_ACTION_SCALE, LAST_ACTION  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv
from mjlab_microduck.tasks.microduck_hd1910_env_cfg import HD1910_M6_JSON

ap = argparse.ArgumentParser(); ap.add_argument("--skill", required=True); ap.add_argument("--walk", required=True)
ap.add_argument("--phase", action="store_true"); ap.add_argument("--period", type=float, default=4.0)
ap.add_argument("--end-phase", type=float, default=0.7); ap.add_argument("--seconds", type=float, default=2.5)
ap.add_argument("--after", type=float, default=3.0); ap.add_argument("--runs", type=int, default=4)
ap.add_argument("--delay-steps", type=int, default=2); ap.add_argument("--volts", type=float, default=7.6)
ap.add_argument("--out"); args = ap.parse_args()
cfg = make_cfg(0.0, 0.0, 0.0, args.delay_steps, str(HD1910_M6_JSON), 2, 1, True, args.volts)
env = ManagerBasedRlEnv(cfg, device="cuda:0")
robot = env.scene["robot"]; names = robot.joint_names
servo = [i for i, n in enumerate(names) if not n.startswith("passive_")]
print("our HOME", np.round(robot.data.default_joint_pos[0, servo].cpu().numpy(), 3).tolist())
skill = onnxruntime.InferenceSession(args.skill); walk = onnxruntime.InferenceSession(args.walk)
dt = env.step_dt
T_skill = args.end_phase * args.period if args.phase else args.seconds
out = open(args.out, "w") if args.out else None
for run in range(args.runs):
    torch.manual_seed(run); obs, _ = env.reset(seed=run); obs = obs["actor"]
    for _ in range(round(1.0 / dt)):  # settle standing with the walk policy
        raw = walk.run(None, {"obs": obs[0].cpu().numpy()[None].astype(np.float32)})[0][0]
        obs, *_ = env.step(torch.tensor(raw[None], device=env.device)); obs = obs["actor"]; obs[0, LAST_ACTION] = torch.tensor(raw, device=env.device)
    tilt_max = 0.0; fell = False; t = 0.0; last = torch.zeros(14, device=env.device)
    obs[0, LAST_ACTION] = 0.0  # robotd starts a skill with a fresh history
    for k in range(round((T_skill + args.after) / dt)):
        t = k * dt; in_skill = t < T_skill
        o = obs[0].clone()
        if in_skill:
            o[48:61] = 0.0
            if args.phase:
                phi = t / args.period; o[48] = math.cos(2 * math.pi * phi); o[49] = math.sin(2 * math.pi * phi)
        sess = skill if in_skill else walk
        raw = sess.run(None, {"obs": o.cpu().numpy()[None].astype(np.float32)})[0][0]
        obs, *_ = env.step(torch.tensor(raw[None], device=env.device)); obs = obs["actor"]
        obs[0, LAST_ACTION] = torch.tensor(raw, device=env.device)
        g = robot.data.projected_gravity_b[0]; tilt = math.degrees(math.acos(max(-1.0, min(1.0, -g[2].item()))))
        tilt_max = max(tilt_max, tilt) if in_skill else tilt_max
        if tilt > 60 and not in_skill: fell = True
        if out: out.write(json.dumps({"run": run, "t": round(t, 3), "skill": in_skill, "tilt": tilt, "z": robot.data.root_link_pos_w[0, 2].item(),
                                      "q": robot.data.joint_pos[0, servo].tolist()}) + "\n")
    print(f"run {run}: skill max tilt {tilt_max:.0f} | after hand-back fell {fell} | end tilt {tilt:.0f} z {robot.data.root_link_pos_w[0, 2].item():.3f}", flush=True)
