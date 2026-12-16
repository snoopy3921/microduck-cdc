"""Measure how often a policy gets our HD-1910 duck up, per starting pose.

  python scripts/eval_standup.py <model.pt> [...] [--num-envs 512]

A duck counts as standing if, during the whole last second of a 6 s episode,
the trunk tilts less than 30 degrees and stays above 9 cm. No pushes, all
commands at zero. Masses, battery voltage and friction vary as in training.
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
                for step in range(steps):
                    obs, *_ = wrapped.step(policy(obs))
                    if step >= steps - last_second:
                        upright = -robot.data.projected_gravity_b[:, 2] > 0.866
                        standing &= upright & (robot.data.root_link_pos_w[:, 2] > 0.09)
            result.append(f"{pose} {100 * standing.float().mean():.1f}% ({start})")
        print(f"RESULT {path.split('/')[-2]}/{path.split('/')[-1]}: " + ", ".join(result), flush=True)
    env.close()


if __name__ == "__main__":
    main()
