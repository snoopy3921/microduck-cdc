"""How well a walk policy follows Follow's twists: yaw rate reached for turns on the spot and turns while walking.

  python scripts/eval_follow_turn.py <model.pt> [...] [--num-envs 64]

Same env as eval_walk7h.py, but the command-set events are removed: fixed_twist_keep would swap any command outside the
trained set for a random one. The run prints the command the policy was really given ("seen") so that shows.
2 s to settle, then 4 s of mean body vx and yaw rate; fell = tilt > 50 deg.
"""
import argparse, math, torch
from dataclasses import asdict
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg, load_runner_cls
from mjlab_microduck.tasks.microduck_hd1910_env_cfg import HD1910_M6_JSON
from mjlab_microduck.tasks.microduck_hd1910_velstand_env_cfg import make_microduck_hd1910_velstand_env_cfg

TASK = "Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910"
WZ = (0.2, 0.4, 0.6, 0.8, 1.0, 2.0)
CMDS = [(vx, 0.0, s * wz) for vx in (0.0, 0.15, 0.3, -0.2, -0.3) for wz in WZ for s in (1, -1)] + [(0.3, 0.0, 0.0), (0.15, 0.0, 0.0), (-0.2, 0.0, 0.0), (-0.3, 0.0, 0.0)]
ap = argparse.ArgumentParser(); ap.add_argument("checkpoints", nargs="+"); ap.add_argument("--num-envs", type=int, default=64)
ap.add_argument("--spot", action="store_true", help="turns on the spot only"); args = ap.parse_args(); N = args.num_envs
if args.spot: CMDS = [(0.0, 0.0, s * wz) for wz in WZ[:5] for s in (1, -1)]
cfg = make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(HD1910_M6_JSON), delay_lags=(2, 10), limb_floor=True, run_speed=True)
cfg.scene.num_envs = N
for name in ("push_robot", "fixed_twist", "fixed_twist_keep", "fixed_twist_reset"):
    print("event", name, "was" if cfg.events.pop(name, None) is not None else "not", "present")
cfg.events["random_prone_init"].params.update(prone_prob=0.0, crouch_prob=0.0)
cfg.curriculum = {}
cfg.terminations = {k: v for k, v in cfg.terminations.items() if k in ("nan_state",)}
cfg.episode_length_s = 1e6
tw = cfg.commands["twist"]; tw.heading_command = False; tw.ranges.heading = None; tw.resampling_time_range = (1e6, 1e6)
tw.rel_standing_envs = 0.0
for name in ("head_pose", "body_pose"):
    cfg.commands[name].ranges = tuple((0.0, 0.0) for _ in cfg.commands[name].ranges)
    cfg.commands[name].resampling_time_range = (1e6, 1e6)
env = ManagerBasedRlEnv(cfg, device="cuda:0")
agent = load_rl_cfg(TASK); w = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
runner = load_runner_cls(TASK)(w, asdict(agent), device="cuda:0")
robot = env.scene["robot"]; term = env.command_manager.get_term("twist"); dt = env.step_dt
for path in args.checkpoints:
    runner.load(path, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
    pol = runner.get_inference_policy(device="cuda:0")
    with torch.inference_mode():
        for cmd in CMDS:
            torch.manual_seed(0); env.reset(seed=0); obs = w.get_observations()
            c = torch.tensor(cmd, device=env.device)
            acc = torch.zeros(N, 2, device=env.device); seen = torch.zeros(3, device=env.device); n = 0
            fell = torch.zeros(N, dtype=torch.bool, device=env.device)
            for s in range(round(6.0 / dt)):
                term.vel_command_b[:] = c
                if hasattr(term, "is_standing_env"): term.is_standing_env[:] = False
                obs, *_ = w.step(pol(obs))
                fell |= -robot.data.projected_gravity_b[:, 2] < math.cos(math.radians(50))
                if s >= round(2.0 / dt):
                    acc[:, 0] += robot.data.root_link_lin_vel_b[:, 0]; acc[:, 1] += robot.data.root_link_ang_vel_b[:, 2]
                    seen += term.vel_command_b[:, :3].mean(0); n += 1
            m = (acc / n)[~fell].mean(0).tolist(); q = (seen / n).tolist()
            print(f"TURN {path.split('/')[-1]} cmd({cmd[0]:+.2f},{cmd[2]:+.1f}) seen({q[0]:+.2f},{q[2]:+.2f}) -> vx {m[0]:+.2f} wz {m[1]:+.2f} fell {100 * fell.float().mean():.0f}%", flush=True)
env.close()
