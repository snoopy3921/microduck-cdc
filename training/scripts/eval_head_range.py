"""Walk7h checks in the velstand play env (luwu servo, 10-50 ms lag, limb floor), torch policy, many envs.

  python scripts/eval_walk7h.py <model.pt> [...] [--num-envs 128]

1. Speed: each fixed command with the head at home: 2 s to settle, then over 4 s the mean body-frame vx, vy and yaw
   rate, the share of ducks that fell (tilt > 50 deg) and the trunk wobble (rms roll/pitch rate, deg/s).
2. Head anywhere: standing, then walking forward 0.3, turning 1.5 and backing 0.3, with a new random head target
   (the full trained ranges) every 2 s for 12 s. Per joint, the mean |error| over the last 0.5 s of each target
   (settled), the fall share, how far the feet carry the duck while it should stand (cm), the speed reached while
   walking, and the head shake: rms second difference of the head joint angles, deg per (20 ms)^2.
3. Follow-like: standing, head yaw sweeping +-0.8 rad at 0.25 Hz: rms yaw error and lag.
"""
import argparse, math, torch
from dataclasses import asdict
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg, load_runner_cls
from mjlab_microduck.tasks.microduck_hd1910_env_cfg import HD1910_M6_JSON
from mjlab_microduck.tasks.microduck_hd1910_velstand_env_cfg import make_microduck_hd1910_velstand_env_cfg, HEAD_FULL_RANGES

TASK = "Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910"
SPEED_CMDS = [(0.0, 0, 0), (0.3, 0, 0), (0.6, 0, 0), (-0.3, 0, 0), (-0.4, 0, 0), (0, 0, 1.0), (0, 0, 1.5), (0, 0, 2.0), (0, 0, -2.0)]
HEAD_CMDS = [(0.0, 0, 0), (0.3, 0, 0), (0, 0, 1.5), (-0.3, 0, 0)]
NECK = [r".*neck_pitch.*", r".*head_pitch.*", r".*head_yaw.*", r".*head_roll.*"]
ap = argparse.ArgumentParser(); ap.add_argument("checkpoints", nargs="+"); ap.add_argument("--num-envs", type=int, default=128)
args = ap.parse_args(); N = args.num_envs
cfg = make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(HD1910_M6_JSON), delay_lags=(2, 10), limb_floor=True, run_speed=True)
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
    cfg.commands[name].resampling_time_range = (1e6, 1e6)
env = ManagerBasedRlEnv(cfg, device="cuda:0")
agent = load_rl_cfg(TASK); w = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
runner = load_runner_cls(TASK)(w, asdict(agent), device="cuda:0")
robot = env.scene["robot"]; term = env.command_manager.get_term("twist"); hterm = env.command_manager.get_term("head_pose"); dt = env.step_dt
ids, names = robot.find_joints_by_actuator_names(NECK)
jn = {n: i for i, n in enumerate(robot.joint_names)}
bl = [jn.get(f"passive_{n}_backlash") for n in names]
ids = torch.tensor(ids, device=env.device); blm = torch.tensor([0.0 if b is None else 1.0 for b in bl], device=env.device)
bl = torch.tensor([0 if b is None else b for b in bl], device=env.device)
cam = robot.body_names.index("jaw_soft")
lo = torch.tensor([r[0] for r in HEAD_FULL_RANGES], device=env.device); hi = torch.tensor([r[1] for r in HEAD_FULL_RANGES], device=env.device)


def head_rel():
    jp = robot.data.joint_pos
    return jp[:, ids] + jp[:, bl] * blm - robot.data.default_joint_pos[:, ids]


def tilt_fell():
    g = robot.data.projected_gravity_b
    return -g[:, 2] < math.cos(math.radians(50))


def run(pol, cmd, seconds, head_fn, on_step):
    torch.manual_seed(0)
    env.reset(seed=0); obs = w.get_observations()
    c = torch.tensor(cmd, device=env.device, dtype=torch.float32)
    fell = torch.zeros(N, dtype=torch.bool, device=env.device)
    for s in range(round(seconds / dt)):
        term.vel_command_b[:] = c
        if hasattr(term, "is_standing_env"): term.is_standing_env[:] = cmd == (0.0, 0, 0)
        hterm._command[:] = head_fn(s)
        obs, *_ = w.step(pol(obs))
        fell |= tilt_fell()
        on_step(s, fell)
    return fell


import sys
for path in args.checkpoints:
    runner.load(path, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
    pol = runner.get_inference_policy(device="cuda:0")
    with torch.inference_mode():
        for j,name,angs in((2,"yaw",(40,60,80,100,120,140)),(1,"hpitch",(-60,-40,-20,20,40,60))):
          for cmd in((0.,0.,0.),(.3,0.,0.),(.2,0.,1.0)):
            A=torch.tensor(angs,device=env.device,dtype=torch.float32)[torch.arange(N,device=env.device)%len(angs)]
            T=torch.zeros(N,4,device=env.device); T[:,j]=torch.deg2rad(A); acc=torch.zeros(N,device=env.device); n=[0]
            def st(s,fell):
                if s>=round(3/dt): acc.add_(torch.rad2deg(head_rel()[:,j])); n[0]+=1
            fell=run(pol,cmd,5.0,lambda s:T*min(1.0,max(0.0,(s*dt-1)/0.5)),st); m=acc/n[0]
            print("RANGE",path.split("/")[-2],name,cmd,"| "+" | ".join(f"{a}->{m[(A==a)&~fell].mean():.0f} fell {100*fell[A==a].float().mean():.0f}%" for a in angs),flush=True)
env.close()
