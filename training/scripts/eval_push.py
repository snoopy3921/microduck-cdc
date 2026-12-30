"""How often a policy falls when its head or trunk is pushed.

  python scripts/eval_push.py <model.pt> [...] [--num-envs 128] [--head 1 2 3] [--trunk 2 3 4]

Each duck stands for 2 s, then gets a horizontal force of F newtons for 0.2 s on
the head (jaw_soft) or the trunk (trunk_base), backwards, forwards or sideways
in its own heading. A fall is a tilt past 50 degrees in the next 3 s. Servo
model: the velstand task's default (Feetech's HD-1910 fit).
"""
import argparse, math, torch
from dataclasses import asdict
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg, load_runner_cls
from mjlab_microduck.tasks.microduck_hd1910_velstand_env_cfg import make_microduck_hd1910_velstand_env_cfg
TASK = "Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910"
ap = argparse.ArgumentParser(); ap.add_argument("checkpoints", nargs="+"); ap.add_argument("--num-envs", type=int, default=128)
ap.add_argument("--head", type=float, nargs="+", default=[1, 2, 3]); ap.add_argument("--trunk", type=float, nargs="+", default=[2, 3, 4])
ap.add_argument("--lags", type=int, nargs=2, default=None, help="command lag range, 5 ms steps (default: the task's)")
ap.add_argument("--luwu", action="store_true", help="luwu 1910_m6 servo model instead of the Feetech fit")
args = ap.parse_args()
N = args.num_envs
from mjlab_microduck.tasks.microduck_hd1910_env_cfg import HD1910_M6_JSON
kw = {}
if args.lags: kw["delay_lags"] = tuple(args.lags)
if args.luwu: kw["servo_json"] = str(HD1910_M6_JSON)
cfg = make_microduck_hd1910_velstand_env_cfg(play=True, **kw)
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
robot = env.scene["robot"]
bodies = {"head": robot.body_names.index("jaw_soft"), "trunk": robot.body_names.index("trunk_base")}
for path in args.checkpoints:
    runner.load(path, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
    pol = runner.get_inference_policy(device="cuda:0")
    out = []
    for where, b in bodies.items():
        for F in (args.head if where == "head" else args.trunk):
            for d in ("back", "front", "side"):
                torch.manual_seed(0)
                with torch.inference_mode():
                    env.reset(seed=0); obs = w.get_observations()
                    ang = {"back": math.pi, "front": 0.0, "side": math.pi / 2}[d]
                    fell = torch.zeros(N, dtype=torch.bool, device=env.device)
                    for s in range(250):
                        if s == 100:
                            # direction in the duck's heading frame
                            q = robot.data.root_link_quat_w
                            yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
                            f = torch.zeros(N, 1, 3, device=env.device)
                            f[:, 0, 0] = F * torch.cos(yaw + ang); f[:, 0, 1] = F * torch.sin(yaw + ang)
                            robot.write_external_wrench_to_sim(f, torch.zeros_like(f), body_ids=[b])
                        if s == 110:
                            z = torch.zeros(N, 1, 3, device=env.device)
                            robot.write_external_wrench_to_sim(z, z, body_ids=[b])
                        obs, *_ = w.step(pol(obs))
                        g = robot.data.projected_gravity_b
                        if s > 100:
                            fell |= -g[:, 2] < math.cos(math.radians(50))
                out.append(f"{where} {d} {F:.0f}N: fell {100 * fell.float().mean():.0f}%")
    print("RESULT", path.split('/')[-1]); print("\n".join(out), flush=True)
env.close()
