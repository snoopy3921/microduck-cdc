"""Skill -> walk hand-over, as robotd does it, in the velstand env (our duck, shells, 10-50 ms lag, luwu servo).

  python scripts/eval_handoff.py <walk model.pt> --skill <skill policy.onnx> --durations 0.5 1.0 2.0
        [--phase PERIOD END_PHASE] [--num-envs 128]

Each env stands 2 s on the walk, runs the skill network for the duration (commands zero, or the ground_pick phase
cos/sin in obs[48:50] with --phase), then the walk again for 4 s. robotd feeds back the raw output of whichever
network runs as the last action. Reports % fallen (tilt > 60 deg) at the hand-over, % fallen 4 s later, % up at the
end, and the max tilt during the skill.
"""
import argparse, math, onnx, torch
from onnx import numpy_helper
from dataclasses import asdict
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg, load_runner_cls
from mjlab_microduck.tasks.microduck_hd1910_env_cfg import HD1910_M6_JSON
from mjlab_microduck.tasks.microduck_hd1910_velstand_env_cfg import make_microduck_hd1910_velstand_env_cfg
TASK = "Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910"
ap = argparse.ArgumentParser(); ap.add_argument("walk"); ap.add_argument("--skill", required=True)
ap.add_argument("--durations", type=float, nargs="+", default=[0.5, 1.0, 2.0]); ap.add_argument("--num-envs", type=int, default=128)
ap.add_argument("--phase", type=float, nargs=2, default=None); ap.add_argument("--lags", type=int, nargs=2, default=(2, 10))
args = ap.parse_args(); N = args.num_envs
cfg = make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(HD1910_M6_JSON), delay_lags=tuple(args.lags))
cfg.scene.num_envs = N
cfg.events.pop("push_robot", None)
cfg.events["random_prone_init"].params.update(prone_prob=0.0, crouch_prob=0.0)
cfg.curriculum = {}
cfg.terminations = {k: v for k, v in cfg.terminations.items() if k in ("nan_state",)}
cfg.episode_length_s = 1e6
tw = cfg.commands["twist"]; tw.heading_command = False; tw.ranges.heading = None; tw.resampling_time_range = (1e6, 1e6)
tw.rel_standing_envs = 1.0
tw.ranges.lin_vel_x = tw.ranges.lin_vel_y = tw.ranges.ang_vel_z = (0.0, 0.0)
for name in ("head_pose", "body_pose"):
    cfg.commands[name].ranges = tuple((0.0, 0.0) for _ in cfg.commands[name].ranges)
env = ManagerBasedRlEnv(cfg, device="cuda:0")
agent = load_rl_cfg(TASK); w = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
runner = load_runner_cls(TASK)(w, asdict(agent), device="cuda:0")
runner.load(args.walk, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
walk = runner.get_inference_policy(device="cuda:0")
m = onnx.load(args.skill); W = {t.name: torch.tensor(numpy_helper.to_array(t).copy(), device="cuda:0") for t in m.graph.initializer}
def skill(o):
    x = (o - W["obs_normalizer._mean"]) / W["onnx::Div_24"]
    for i in (0, 2, 4):
        x = torch.nn.functional.elu(x @ W[f"mlp.{i}.weight"].T + W[f"mlp.{i}.bias"])
    return x @ W["mlp.6.weight"].T + W["mlp.6.bias"]
robot = env.scene["robot"]; dt = env.step_dt
def tilt(): return torch.rad2deg(torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1, 1)))
out = []
for D in args.durations:
    torch.manual_seed(0)
    with torch.inference_mode():
        env.reset(seed=0); obs = w.get_observations()
        for s in range(round(2.0 / dt)):
            obs, *_ = w.step(walk(obs))
        fell0 = tilt() > 60
        mx = torch.zeros(N, device=env.device); amax = torch.zeros(N, device=env.device)
        z0 = robot.data.root_link_pos_w[:, 2].clone(); zup = torch.zeros(N, device=env.device); air = torch.zeros(N, device=env.device)
        for s in range(round(D / dt)):
            o = obs["actor"].clone()
            o[:, 48:61] = 0.0
            if args.phase:
                ph = min(s * dt / args.phase[0], args.phase[1])
                o[:, 48] = math.cos(2 * math.pi * ph); o[:, 49] = math.sin(2 * math.pi * ph)
            a = skill(o); amax = torch.maximum(amax, a.abs().amax(1))
            obs, *_ = w.step(a); mx = torch.maximum(mx, tilt())
            zup = torch.maximum(zup, robot.data.root_link_pos_w[:, 2] - z0)
            air += (env.scene['feet_ground_contact'].data.current_air_time > 0).all(1).float() * dt
        at_hand = tilt() > 60
        fell_after = torch.zeros(N, dtype=torch.bool, device=env.device)
        for s in range(round(4.0 / dt)):
            obs, *_ = w.step(walk(obs)); fell_after |= tilt() > 60
        up = (tilt() < 30) & (robot.data.root_link_pos_w[:, 2] > 0.09)
        ok = ~fell0
        out.append(f"D={D:.1f}s: down at hand-over {100*at_hand[ok].float().mean():.0f}% | fell in 4 s after {100*fell_after[ok].float().mean():.0f}% | up at end {100*up[ok].float().mean():.0f}% | skill max tilt med {mx[ok].median():.0f} p90 {mx[ok].quantile(.9):.0f} | max |action| med {amax[ok].median():.2f} max {amax[ok].max():.2f} rad | trunk rise med {100*zup[ok].median():.1f} cm | airborne med {air[ok].median():.2f} s")
print(f"HANDOFF {args.skill.split('/')[-2]} -> {args.walk.split('/')[-2]}/{args.walk.split('/')[-1]}:\n  " + "\n  ".join(out), flush=True)
env.close()
