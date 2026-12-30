"""Velocity tracking in the velstand training env (luwu servo, 10-50 ms lag), torch policy, many envs.

  python scripts/eval_track.py <model.pt> [...] [--num-envs 64]

For each fixed command: 2 s to settle, then the mean body-frame vx, vy and yaw rate over 4 s, the share of
ducks that fell (tilt > 50 deg) and the trunk wobble (rms roll/pitch rate, deg/s).
"""
import argparse, math, torch
from dataclasses import asdict
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg, load_runner_cls
from mjlab_microduck.tasks.microduck_hd1910_env_cfg import HD1910_M6_JSON
from mjlab_microduck.tasks.microduck_hd1910_velstand_env_cfg import make_microduck_hd1910_velstand_env_cfg
TASK = "Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910"
CMDS = [(0.2, 0, 0), (0.3, 0, 0), (-0.2, 0, 0), (0, 0.2, 0), (0, -0.2, 0), (0, 0, 0.8), (0, 0, -0.8), (0.2, 0, 0.5), (0, 0, 0)]
ap = argparse.ArgumentParser(); ap.add_argument("checkpoints", nargs="+"); ap.add_argument("--num-envs", type=int, default=64)
ap.add_argument("--lags", type=int, nargs=2, default=(2, 10)); args = ap.parse_args(); N = args.num_envs
cfg = make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(HD1910_M6_JSON), delay_lags=tuple(args.lags))
cfg.scene.num_envs = N
cfg.events.pop("push_robot", None)
cfg.events["random_prone_init"].params.update(prone_prob=0.0, crouch_prob=0.0)
cfg.curriculum = {}
cfg.terminations = {k: v for k, v in cfg.terminations.items() if k in ("nan_state",)}
cfg.episode_length_s = 1e6
tw = cfg.commands["twist"]; tw.heading_command = False; tw.ranges.heading = None; tw.resampling_time_range = (1e6, 1e6)
tw.rel_standing_envs = 0.0
for name in ("head_pose", "body_pose"):
    cfg.commands[name].ranges = tuple((0.0, 0.0) for _ in cfg.commands[name].ranges)
env = ManagerBasedRlEnv(cfg, device="cuda:0")
agent = load_rl_cfg(TASK); w = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
runner = load_runner_cls(TASK)(w, asdict(agent), device="cuda:0")
robot = env.scene["robot"]; term = env.command_manager.get_term("twist"); dt = env.step_dt
for path in args.checkpoints:
    runner.load(path, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
    pol = runner.get_inference_policy(device="cuda:0"); out = []
    for c in CMDS:
        torch.manual_seed(0)
        with torch.inference_mode():
            env.reset(seed=0); obs = w.get_observations()
            cmd = torch.tensor(c, device=env.device, dtype=torch.float32)
            acc = torch.zeros(N, 3, device=env.device); wob = torch.zeros(N, device=env.device); fell = torch.zeros(N, dtype=torch.bool, device=env.device); n = 0
            for s in range(round(6.0 / dt)):
                term.vel_command_b[:] = cmd
                if hasattr(term, "is_standing_env"): term.is_standing_env[:] = False
                obs = w.get_observations() if s == 0 else obs
                obs, *_ = w.step(pol(obs))
                g = robot.data.projected_gravity_b; fell |= -g[:, 2] < math.cos(math.radians(50))
                if s >= round(2.0 / dt):
                    v = robot.data.root_link_lin_vel_b; wv = robot.data.root_link_ang_vel_b
                    acc += torch.stack([v[:, 0], v[:, 1], wv[:, 2]], 1); wob += wv[:, 0] ** 2 + wv[:, 1] ** 2; n += 1
            m = (acc / n)[~fell].mean(0) if (~fell).any() else torch.full((3,), float("nan"))
            out.append(f"({c[0]:+.1f},{c[1]:+.1f},{c[2]:+.1f})->({m[0]:+.2f},{m[1]:+.2f},{m[2]:+.2f}) wob {math.degrees((wob / n).mean().sqrt()):.0f} fell {100 * fell.float().mean():.0f}%")
    print(f"TRACK {path.split('/')[-2]}/{path.split('/')[-1]}: " + " | ".join(out), flush=True)
env.close()
