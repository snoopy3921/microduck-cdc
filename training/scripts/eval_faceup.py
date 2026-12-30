"""How fast a policy gets the duck up from its back, in the velstand training env.

  python scripts/eval_faceup.py <model.pt> [...] [--num-envs 256] [--lags 2 10]

eval_standup.py uses the old StandUp env (Feetech servo fit, its own lags) and
fixed poses, where every recent checkpoint scores 100% face-up in 0.42 s while
the real duck takes 0.6-9.3 s. This one uses the velstand env with the luwu
servo model and the given command lag, and three face-up starts:
  plain   flat on the back, default joints
  rolled  on the back, rolled about the body axis by up to +-90 deg
  random  rolled, and every servo joint random in 90% of its range
A duck is up from the step it last stands (tilt < 30 deg, trunk > 9 cm) to the
end of the 8 s episode. Prints % up by 1, 2, 4 and 8 s and the median time.
"""
import argparse, math, torch
from dataclasses import asdict, replace
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg, load_runner_cls
from mjlab_microduck.tasks.microduck_hd1910_env_cfg import HD1910_M6_JSON
from mjlab_microduck.tasks.microduck_hd1910_velstand_env_cfg import (
    make_microduck_hd1910_velstand_env_cfg, prone_init_back_mix)

TASK = "Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910"
STARTS = {"plain": (0.0, 0.0), "rolled": (math.pi / 2, 0.0), "random": (math.pi / 2, 1.0)}
SECONDS = 8.0
ap = argparse.ArgumentParser(); ap.add_argument("checkpoints", nargs="+")
ap.add_argument("--num-envs", type=int, default=256)
ap.add_argument("--lags", type=int, nargs=2, default=(2, 10))
ap.add_argument("--no-shell", dest="shell", action="store_false", help="old model: trunk shells visual only (default: they collide)")
args = ap.parse_args()
N = args.num_envs
cfg = make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(HD1910_M6_JSON), delay_lags=tuple(args.lags), shell_collision=args.shell)
cfg.scene.num_envs = N
if _os.environ.get("CRADLE") if "_os" in dir() else __import__("os").environ.get("CRADLE"):
    import mjlab_microduck.tasks.microduck_hd1910_velstand_env_cfg as _V
    _c = float(__import__("os").environ["CRADLE"]); _V.CRADLE_TORQUE = (_c, _c); _V.CRADLE_PROB = 1.0; _V._cradle(cfg)
import os as _os
if _os.environ.get("SIM_COMX") or _os.environ.get("SIM_COMZ"):  # fixed trunk COM offset, m (x forward, z up)
    _cx, _cz = float(_os.environ.get("SIM_COMX", "0")), float(_os.environ.get("SIM_COMZ", "0"))
    cfg.events["base_com"].params["ranges"] = {0: (_cx, _cx), 1: (0.0, 0.0), 2: (_cz, _cz)}
cfg.events.pop("push_robot", None)
ev = cfg.events["random_prone_init"]
cfg.events["random_prone_init"] = replace(ev, func=prone_init_back_mix, params={
    **ev.params, "prone_prob": 1.0, "face_down_prob": 0.0, "crouch_prob": 0.0,
    "roll_max": 0.0, "joint_frac": 0.0, "joint_span": 0.9})
cfg.curriculum = {}
cfg.terminations = {k: v for k, v in cfg.terminations.items() if k in ("nan_state",)}
cfg.episode_length_s = 1e6
tw = cfg.commands["twist"]; tw.ranges.lin_vel_x = (0, 0); tw.ranges.lin_vel_y = (0, 0); tw.ranges.ang_vel_z = (0, 0)
tw.heading_command = False; tw.ranges.heading = None; tw.resampling_time_range = (1e6, 1e6)
for name in ("head_pose", "body_pose"):
    cfg.commands[name].ranges = tuple((0.0, 0.0) for _ in cfg.commands[name].ranges)
if _os.environ.get("DEADBAND"):  # servo dead band, deg (fixed, every joint)
    import mjlab_microduck.tasks.microduck_hd1910_velstand_env_cfg as _V
    _d = float(_os.environ["DEADBAND"]); _V.DEADBAND_DEG = (_d, _d)
    cfg.events["servo_deadband"] = _V.EventTermCfg(func=_V.randomize_deadband, mode="reset", params={"deg": (_d, _d)})
if _os.environ.get("ROLLDRAG"):  # trunk roll drag cap, N m, every env
    import mjlab_microduck.tasks.microduck_hd1910_velstand_env_cfg as _V
    _r = float(_os.environ["ROLLDRAG"])
    cfg.events["roll_drag"] = _V.EventTermCfg(func=_V.roll_drag_step, mode="step", params={"torque": (_r, _r), "prob": 1.0})
env = ManagerBasedRlEnv(cfg, device="cuda:0")
agent = load_rl_cfg(TASK); w = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
runner = load_runner_cls(TASK)(w, asdict(agent), device="cuda:0")
robot = env.scene["robot"]
spawn = env.event_manager.get_term_cfg("random_prone_init").params
steps = round(SECONDS / env.step_dt)
for path in args.checkpoints:
    runner.load(path, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
    pol = runner.get_inference_policy(device="cuda:0")
    out = []
    for name, (roll, frac) in STARTS.items():
        spawn.update(roll_max=roll, joint_frac=frac)
        torch.manual_seed(0)
        with torch.inference_mode():
            env.reset(seed=0); obs = w.get_observations()
            last_down = torch.zeros(N, device=env.device)
            for s in range(steps):
                obs, *_ = w.step(pol(obs))
                up = (-robot.data.projected_gravity_b[:, 2] > 0.866) & (robot.data.root_link_pos_w[:, 2] > 0.09)
                last_down[~up] = s + 1
            up_end = last_down < steps
            t = last_down * env.step_dt
            by = " ".join(f"{100 * (up_end & (t <= k)).float().mean():.0f}" for k in (1, 2, 4, 8))
            med = t[up_end].median().item() if up_end.any() else float("nan")
            out.append(f"{name} %up@1/2/4/8s {by} med {med:.2f}")
    print(f"FACEUP {path.split('/')[-2]}/{path.split('/')[-1]}: " + " | ".join(out), flush=True)
env.close()
