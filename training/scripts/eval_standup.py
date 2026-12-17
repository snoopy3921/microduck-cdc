"""Measure how often a policy gets our HD-1910 duck up, per starting pose.

  python scripts/eval_standup.py <model.pt> [...] [--num-envs 512]

A duck counts as standing if, during the whole last second of a 6 s episode,
the trunk tilts less than 30 degrees and stays above 9 cm. No pushes, all
commands at zero. Masses, battery voltage and friction vary as in training.

Also prints, for the ducks that got up:
  time    median seconds until the duck stands for good
  shake   mean change of the servo targets per step in the last second (degrees)
  torque  95th percentile of servo torque while getting up (Nm)
With --push, each duck gets a sideways shove (m/s) at second 4.
"""

import argparse
from dataclasses import asdict, replace

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg, load_runner_cls

from mjlab_microduck.robot.cdc_duck_profile import CDC_DUCK
from mjlab_microduck.tasks.microduck_hd1910_standup_env_cfg import (
    make_microduck_hd1910_standup_env_cfg,
)

TASK = "Mjlab-StandUp-Flat-Backlash-MicroDuck-HD1910"
POSES = ("face_up", "face_down", "sitting", "standing")
TUMBLED = "tumbled"  # any orientation, random joint angles
SECONDS = 6.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+")
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--push", type=float, default=0.0)
    parser.add_argument("--head-load-g", type=float, default=CDC_DUCK.head_load_g)
    parser.add_argument(
        "--head-load-forward-mm", type=float, default=CDC_DUCK.head_load_forward_mm
    )
    args = parser.parse_args()

    profile = replace(
        CDC_DUCK,
        head_load_g=args.head_load_g,
        head_load_forward_mm=args.head_load_forward_mm,
    )
    cfg = make_microduck_hd1910_standup_env_cfg(play=True, backlash=True, profile=profile)
    cfg.scene.num_envs = args.num_envs
    cfg.events.pop("push_robot", None)
    cfg.curriculum = {}
    for name in ("head_pose", "body_pose"):
        cfg.commands[name].ranges = tuple((0.0, 0.0) for _ in cfg.commands[name].ranges)
    cfg.episode_length_s = 1e6  # reset by hand
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    agent = load_rl_cfg(TASK)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner = load_runner_cls(TASK)(wrapped, asdict(agent), device="cuda:0")
    spawn = env.event_manager.get_term_cfg("set_ground_state").params
    robot = env.scene["robot"]
    steps, last_second = round(SECONDS / env.step_dt), round(1.0 / env.step_dt)

    for path in args.checkpoints:
        runner.load(path, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
        policy = runner.get_inference_policy(device="cuda:0")
        result = []
        for pose in (*POSES, TUMBLED):
            spawn.update({f"{p}_prob": float(p == pose) for p in POSES})
            spawn["tumbled_prob"] = float(pose == TUMBLED)
            if pose == TUMBLED:
                spawn["face_down_prob"] = 1.0  # overwritten by the tumble
            torch.manual_seed(0)
            with torch.inference_mode():
                env.reset(seed=0)
                obs = wrapped.get_observations()
                tilt = torch.rad2deg(torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1, 1)))
                start = f"start tilt {tilt.min():.0f}-{tilt.max():.0f}"
                standing = torch.ones(args.num_envs, dtype=torch.bool, device=env.device)
                last_down = torch.zeros(args.num_envs, device=env.device)
                shake, torques, previous = [], [], None
                for step in range(steps):
                    if args.push and step == round(4.0 / env.step_dt):
                        velocity = robot.data.root_link_vel_w.clone()
                        angle = 2 * torch.pi * torch.rand(args.num_envs, device=env.device)
                        velocity[:, 0] += args.push * angle.cos()
                        velocity[:, 1] += args.push * angle.sin()
                        robot.write_root_link_velocity_to_sim(velocity)
                    action = policy(obs)
                    obs, *_ = wrapped.step(action)
                    upright = -robot.data.projected_gravity_b[:, 2] > 0.866
                    up_now = upright & (robot.data.root_link_pos_w[:, 2] > 0.09)
                    last_down[~up_now] = step + 1
                    if step < round(2.0 / env.step_dt):
                        torques.append(robot.data.actuator_force.abs().flatten())
                    if step >= steps - last_second:
                        standing &= up_now
                        shake.append((action - previous).abs().mean(dim=1))
                    previous = action.clone()
                seconds = last_down[standing].median() * env.step_dt
                wobble = torch.rad2deg(torch.stack(shake).mean(dim=0)[standing].mean())
                force = torch.cat(torques).float()
                force = force[:: max(1, len(force) // 1_000_000)].quantile(0.95)
                start += f", time {seconds:.2f}, shake {wobble:.2f}, torque {force:.2f}"
            result.append(f"{pose} {100 * standing.float().mean():.1f}% ({start})")
        print(f"RESULT {path.split('/')[-2]}/{path.split('/')[-1]}: " + ", ".join(result), flush=True)
    env.close()


if __name__ == "__main__":
    main()
