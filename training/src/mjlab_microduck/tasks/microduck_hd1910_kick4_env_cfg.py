"""Kick v4: trained on the window robotd gives it.

Kick v2 and v3 fell on the real duck right after the kick (12-25): robotd runs a kick for 0.5 s and then hands to the
walk, but the kick was trained in 5 s episodes, so at 0.5 s it was mid-motion with targets far past the range
(v3: 164-3185 deg) and the walk took over a duck mid-kick with that action in its observation. Here the episode is the
window (0.6 s, 0.1 s of margin over robotd's 0.5), the target-range penalty is back, and the last 0.2 s pay a duck
that is back at HOME, still, upright and with a small action, which is what the walk should inherit.
"""

import torch
from mjlab.managers.reward_manager import RewardTermCfg

from .microduck_ball_kick_env_cfg import make_microduck_ball_kick_env_cfg
from .microduck_hd1910_skills_env_cfg import make_hd1910_skill

WINDOW_S = 0.6
END_FROM_S = 0.4
LEG_JOINT_RE = r"^(left|right)_(hip_yaw|hip_roll|hip_pitch|knee|ankle)$"


def _end(env) -> torch.Tensor:
    return (env.episode_length_buf.float() * env.step_dt >= END_FROM_S).float()


def _legs(env):
    robot = env.scene["robot"]
    if not hasattr(env, "_kick4_legs"):
        env._kick4_legs = robot.find_joints(LEG_JOINT_RE)[0]
    return robot, env._kick4_legs


def end_home_legs(env, std: float = 0.15) -> torch.Tensor:
    robot, legs = _legs(env)
    err = (robot.data.joint_pos[:, legs] - robot.data.default_joint_pos[:, legs]).square().mean(dim=1)
    return torch.exp(-err / std**2) * _end(env)


def end_still(env) -> torch.Tensor:
    robot, legs = _legs(env)
    w = robot.data.root_link_ang_vel_b.square().sum(dim=1)
    v = robot.data.joint_vel[:, legs].square().mean(dim=1)
    return torch.exp(-w / 1.0 - v / 4.0) * _end(env)


def end_small_action(env) -> torch.Tensor:
    return env.action_manager.action.square().mean(dim=1) * _end(env)


def make_hd1910_kick4_env_cfg(side: str, play: bool = False):
    cfg = make_hd1910_skill(make_microduck_ball_kick_env_cfg, play=play, beyond_range=True, kick_foot=side)
    if not play:
        cfg.episode_length_s = WINDOW_S
        cfg.rewards["end_home_legs"] = RewardTermCfg(func=end_home_legs, weight=6.0)
        cfg.rewards["end_still"] = RewardTermCfg(func=end_still, weight=3.0)
        cfg.rewards["end_small_action"] = RewardTermCfg(func=end_small_action, weight=-4.0)
    return cfg
