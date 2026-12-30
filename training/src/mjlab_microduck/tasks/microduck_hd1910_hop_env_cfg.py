"""Hop on our duck (2026-12-25, user: "train run or jump"). An episodic skill like the kicks: it starts standing at
HOME (as robotd hands over from the walk), hops once (both feet off the ground, trunk up, a little forward) within
the first second, lands, and stands still by 1.5 s so the walk can take over. No clock in the observation (like the
kick): obs and actions are the walk's 61/14 layout, command zero. Built on our velstand env (backlash, luwu servo,
our masses, 10-50 ms lag, shells colliding).
"""
from dataclasses import replace

import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp import is_terminated
from mjlab.managers.reward_manager import RewardTermCfg

from .microduck_hd1910_standup_env_cfg import HD1910_M6_JSON
from .microduck_hd1910_velstand_env_cfg import make_microduck_hd1910_velstand_env_cfg

HOP_WINDOW_S = (0.0, 1.0)
LAND_BY_S = 1.2           # airborne after this costs
SETTLE_FROM_S = 1.5       # stand at HOME, still, from here
Z_STAND = 0.113           # trunk height standing at HOME, m
HOP_HEIGHT_CAP = 0.04     # m above standing that still pays
EPISODE_S = 3.0
KEEP = ("upright", "action_rate_l2", "dof_pos_limits", "self_collisions", "joint_torque_rate_l2", "target_beyond_range")


def _t(env: ManagerBasedRlEnv) -> torch.Tensor:
    return env.episode_length_buf.float() * env.step_dt


def _both_air(env: ManagerBasedRlEnv) -> torch.Tensor:
    air = env.scene["feet_ground_contact"].data.current_air_time
    return (air > 0).all(dim=1).float()


def hop_airborne(env: ManagerBasedRlEnv) -> torch.Tensor:
    t = _t(env)
    return _both_air(env) * ((t >= HOP_WINDOW_S[0]) & (t < HOP_WINDOW_S[1])).float()


def hop_height(env: ManagerBasedRlEnv) -> torch.Tensor:
    t = _t(env); z = env.scene["robot"].data.root_link_pos_w[:, 2]
    win = ((t >= HOP_WINDOW_S[0]) & (t < HOP_WINDOW_S[1])).float()
    return torch.clamp(z - Z_STAND, 0.0, HOP_HEIGHT_CAP) / HOP_HEIGHT_CAP * win


def hop_forward(env: ManagerBasedRlEnv) -> torch.Tensor:
    t = _t(env); vx = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    win = ((t >= HOP_WINDOW_S[0]) & (t < HOP_WINDOW_S[1])).float()
    return torch.clamp(vx, 0.0, 0.4) / 0.4 * win


def late_airborne(env: ManagerBasedRlEnv) -> torch.Tensor:
    return _both_air(env) * (_t(env) >= LAND_BY_S).float()


def settle_pose(env: ManagerBasedRlEnv, std: float = 0.3) -> torch.Tensor:
    r = env.scene["robot"]
    servo = [i for i, n in enumerate(r.joint_names) if not n.startswith("passive_")]
    d = r.data.joint_pos[:, servo] - r.data.default_joint_pos[:, servo]
    return torch.exp(-d.square().sum(1) / std**2) * (_t(env) >= SETTLE_FROM_S).float()


def settle_still(env: ManagerBasedRlEnv) -> torch.Tensor:
    d = env.scene["robot"].data
    e = d.root_link_lin_vel_b.square().sum(1) + 0.05 * d.root_link_ang_vel_b.square().sum(1)
    return torch.exp(-e / 0.02) * (_t(env) >= SETTLE_FROM_S).float()


def make_hd1910_hop_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_hd1910_velstand_env_cfg(play=play, hand_pushes=False, servo_json=str(HD1910_M6_JSON),
                                                 delay_lags=(2, 10), shell_collision=True)
    cfg.curriculum = {}
    cfg.episode_length_s = EPISODE_S
    for name in ("push_robot", "push_head", "push_trunk"):
        cfg.events.pop(name, None)
    cfg.events["random_prone_init"].params.update(prone_prob=0.0, crouch_prob=0.0, face_down_prob=0.0)
    tw = cfg.commands["twist"]
    tw.ranges.lin_vel_x = tw.ranges.lin_vel_y = tw.ranges.ang_vel_z = (0.0, 0.0)
    tw.heading_command = False; tw.ranges.heading = None; tw.rel_standing_envs = 1.0
    for name in ("head_pose", "body_pose"):
        if name in cfg.commands:
            cfg.commands[name].ranges = tuple((0.0, 0.0) for _ in cfg.commands[name].ranges)
    cfg.terminations.pop("fallen_too_long", None)
    if "fell_over" in cfg.terminations:
        cfg.terminations["fell_over"] = replace(cfg.terminations["fell_over"], params={**cfg.terminations["fell_over"].params, "limit_angle": 1.0})
    kept = {k: v for k, v in cfg.rewards.items() if k in KEEP}
    cfg.rewards = {
        **kept,
        "hop_airborne": RewardTermCfg(func=hop_airborne, weight=8.0),
        "hop_height": RewardTermCfg(func=hop_height, weight=6.0),
        "hop_forward": RewardTermCfg(func=hop_forward, weight=1.0),
        "late_airborne": RewardTermCfg(func=late_airborne, weight=-8.0),
        "settle_pose": RewardTermCfg(func=settle_pose, weight=3.0),
        "settle_still": RewardTermCfg(func=settle_still, weight=2.0),
        "fell": RewardTermCfg(func=is_terminated, weight=-50.0),
    }
    return cfg
