"""Knock the standing duck onto its back and time how long it takes to stand again.

  python scripts/eval_fallback.py <model.pt> [...] [--num-envs 256] [--force 8 12]

The real duck's slow face-up get-ups (calm 8249, 2026-12-25: 3-9 s) mostly began mid-fall after a hard push
backwards, not from rest on the back as eval_faceup.py starts. Each duck stands 2 s in the velstand env (luwu
servo model, 10-50 ms command lag), gets F newtons backwards on the head for 0.3 s, then has 8 s. Counted:
ducks that went past 70 deg of back tilt, and of those, % standing for good by 1/2/4/8 s after the push and
the median time.
"""
import argparse, math, torch
from dataclasses import asdict
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg, load_runner_cls
from mjlab_microduck.tasks.microduck_hd1910_env_cfg import HD1910_M6_JSON
from mjlab_microduck.tasks.microduck_hd1910_velstand_env_cfg import make_microduck_hd1910_velstand_env_cfg
TASK = "Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910"
ap = argparse.ArgumentParser(); ap.add_argument("checkpoints", nargs="+"); ap.add_argument("--num-envs", type=int, default=256)
ap.add_argument("--force", type=float, nargs="+", default=[8, 12]); ap.add_argument("--lags", type=int, nargs=2, default=(2, 10))
args = ap.parse_args(); N = args.num_envs
cfg = make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(HD1910_M6_JSON), delay_lags=tuple(args.lags))
cfg.scene.num_envs = N
cfg.events.pop("push_robot", None)
cfg.events["random_prone_init"].params.update(prone_prob=0.0, crouch_prob=0.0)
cfg.curriculum = {}
cfg.terminations = {k: v for k, v in cfg.terminations.items() if k in ("nan_state",)}
cfg.episode_length_s = 1e6
tw = cfg.commands["twist"]; tw.ranges.lin_vel_x = (0, 0); tw.ranges.lin_vel_y = (0, 0); tw.ranges.ang_vel_z = (0, 0)
tw.heading_command = False; tw.ranges.heading = None; tw.resampling_time_range = (1e6, 1e6)
for name in ("head_pose", "body_pose"):
    cfg.commands[name].ranges = tuple((0.0, 0.0) for _ in cfg.commands[name].ranges)
env = ManagerBasedRlEnv(cfg, device="cuda:0")
agent = load_rl_cfg(TASK); w = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
runner = load_runner_cls(TASK)(w, asdict(agent), device="cuda:0")
robot = env.scene["robot"]; b = robot.body_names.index("jaw_soft")
dt = env.step_dt; t_push, t_len, t_after = round(2.0 / dt), round(0.3 / dt), round(8.0 / dt)
for path in args.checkpoints:
    runner.load(path, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
    pol = runner.get_inference_policy(device="cuda:0"); out = []
    for F in args.force:
        torch.manual_seed(0)
        with torch.inference_mode():
            env.reset(seed=0); obs = w.get_observations()
            back = torch.zeros(N, dtype=torch.bool, device=env.device); last_down = torch.zeros(N, device=env.device)
            for s in range(t_push + t_after):
                if s == t_push:
                    q = robot.data.root_link_quat_w
                    yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
                    f = torch.zeros(N, 1, 3, device=env.device); f[:, 0, 0] = -F * torch.cos(yaw); f[:, 0, 1] = -F * torch.sin(yaw)
                    robot.write_external_wrench_to_sim(f, torch.zeros_like(f), body_ids=[b])
                if s == t_push + t_len:
                    z = torch.zeros(N, 1, 3, device=env.device); robot.write_external_wrench_to_sim(z, z, body_ids=[b])
                obs, *_ = w.step(pol(obs))
                if s >= t_push:
                    g = robot.data.projected_gravity_b
                    back |= torch.rad2deg(torch.atan2(-g[:, 0], -g[:, 2])) > 70
                    up = (-g[:, 2] > 0.866) & (robot.data.root_link_pos_w[:, 2] > 0.09)
                    last_down[~up] = s - t_push + 1
            ok = back & (last_down < t_after); t = last_down * dt
            by = " ".join(f"{100 * (ok & (t <= k)).float().sum() / back.float().sum().clamp(min=1):.0f}" for k in (1, 2, 4, 8))
            med = t[ok].median().item() if ok.any() else float("nan")
            out.append(f"{F:.0f}N on back {100 * back.float().mean():.0f}% -> %up@1/2/4/8s {by} med {med:.2f}")
    print(f"FALLBACK {path.split('/')[-2]}/{path.split('/')[-1]}: " + " | ".join(out), flush=True)
env.close()
