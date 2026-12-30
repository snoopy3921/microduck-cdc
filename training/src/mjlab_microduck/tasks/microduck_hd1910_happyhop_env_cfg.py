"""Happy hop on our duck (2026-12-25 evening, user: learn Pollen's hop, our model and setup, their policy).

The policy starts from Pollen's joanfox/microduck-happy-hop (Apache-2.0; same 61/14 MLP, trained on the XL330 duck,
validated on a real one). Run on our duck as it is, it falls 79 % of the time (sim, eval_handoff.py), so it is
fine-tuned here on our model: our hop env (velstand duck: backlash, luwu servo, our masses, 10-50 ms lag, shells),
with the reward written after their card instead of ours:
  - a short vertical two-foot hop: both feet at least 30 mm up, 35 mm paid in full (their bilateral clearance);
  - landing absorbed: foot force above 20 N costs 0.1 per newton (as witcheer's hop on the same family);
  - one hop: flights after LAND_BY_S cost; from SETTLE_FROM_S stand at HOME, still;
  - 3 s episode, the one-shot window on their card; zero command; no clock in the observation (their trigger is
    external too). Entry is HOME standing, as robotd hands over from the walk standing still.
Our hop v1 (from the walk's actor) learned to thrash its legs ±80 deg every 50-100 ms and flipped the real duck over;
their policy crouches and extends cleanly, which is why it is the starting point.
"""
import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp import is_terminated
from mjlab.managers.reward_manager import RewardTermCfg

from .microduck_hd1910_hop_env_cfg import KEEP, _t, make_hd1910_hop_env_cfg, settle_pose, settle_still

HOP_BY_S = 1.6
LAND_BY_S = 1.6
SETTLE_FROM_S = 2.0
FOOT_Z0 = 0.025          # ankle body height standing at HOME, m
CLEAR_TARGET = 0.035     # m, paid in full (theirs)
CLEAR_MIN = 0.030        # m, counts as a flight (theirs)
LANDING_FREE_N = 20.0


def _feet_up(env):
    r = env.scene["robot"]
    ids = [r.body_names.index("ankle_left"), r.body_names.index("ankle_right")]
    return r.data.body_link_pos_w[:, ids, 2] - FOOT_Z0


def bilateral_clearance(env: ManagerBasedRlEnv) -> torch.Tensor:
    up = _feet_up(env).min(dim=1).values
    return torch.clamp(up, 0.0, CLEAR_TARGET) / CLEAR_TARGET * (_t(env) < HOP_BY_S).float()


def flight(env: ManagerBasedRlEnv) -> torch.Tensor:
    up = _feet_up(env).min(dim=1).values
    return (up > CLEAR_MIN).float() * (_t(env) < HOP_BY_S).float()


def late_flight(env: ManagerBasedRlEnv) -> torch.Tensor:
    f = env.scene["feet_ground_contact"].data.force.norm(dim=-1)
    return (f < 0.5).all(dim=1).float() * (_t(env) >= LAND_BY_S).float()


def hard_landing(env: ManagerBasedRlEnv) -> torch.Tensor:
    f = env.scene["feet_ground_contact"].data.force.norm(dim=-1)
    return torch.relu(f - LANDING_FREE_N).sum(dim=1)


def settle_pose_late(env):
    return settle_pose(env) * (_t(env) >= SETTLE_FROM_S).float()


def settle_still_late(env):
    return settle_still(env) * (_t(env) >= SETTLE_FROM_S).float()


def make_hd1910_happyhop_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_hd1910_hop_env_cfg(play=play)
    kept = {k: v for k, v in cfg.rewards.items() if k in KEEP}
    cfg.rewards = {
        **kept,
        "bilateral_clearance": RewardTermCfg(func=bilateral_clearance, weight=10.0),
        "flight": RewardTermCfg(func=flight, weight=4.0),
        "late_flight": RewardTermCfg(func=late_flight, weight=-8.0),
        "hard_landing": RewardTermCfg(func=hard_landing, weight=-0.1),
        "settle_pose": RewardTermCfg(func=settle_pose_late, weight=3.0),
        "settle_still": RewardTermCfg(func=settle_still_late, weight=2.0),
        "fell": RewardTermCfg(func=is_terminated, weight=-50.0),
    }
    return cfg


# ── v2, 2026-12-25 21:00 ────────────────────────────────────────────────────────────────────────────────────────────
# Run happyhop (3000 it from Pollen's actor) never hopped: trunk rise 0.1-0.3 cm, both feet up 0.04 s. The ankle
# bodies stand at 33 mm in sim, not FOOT_Z0 = 25, so bilateral_clearance paid 23 % of its full value to a duck
# standing still (2.1 of 16 per episode, with flight 0.001): standing was the optimum. v2 measures clearance from each
# duck's own feet at the start of the episode, pays the flight from the foot contact sensors (only upright, and only
# the first FLIGHT_CAP_S of it, so one hop and not a dance), pays the push-off (upward trunk speed) as a dense lead-in,
# and the fall costs 30, not 50, to leave room to try.
HOP_FROM_S = 0.3
FLIGHT_CAP_S = 0.25


def _upright(env) -> torch.Tensor:
    return (-env.scene["robot"].data.projected_gravity_b[:, 2] > 0.87).float()  # < 30 deg tilt


def _feet_up_rel(env) -> torch.Tensor:
    r = env.scene["robot"]
    ids = [r.body_names.index("ankle_left"), r.body_names.index("ankle_right")]
    z = r.data.body_link_pos_w[:, ids, 2]
    if not hasattr(env, "_hh_z0") or env._hh_z0.shape != z.shape:
        env._hh_z0 = z.clone()
    fresh = env.episode_length_buf <= 12  # baseline follows the feet until 0.24 s, after the spawn settles
    env._hh_z0[fresh] = z[fresh]
    return z - env._hh_z0


def _window(env) -> torch.Tensor:
    t = _t(env)
    return ((t >= HOP_FROM_S) & (t < HOP_BY_S)).float()


def clearance_v2(env: ManagerBasedRlEnv) -> torch.Tensor:
    up = _feet_up_rel(env).min(dim=1).values - 0.003  # standing drifts ~1 mm
    return torch.clamp(up, 0.0, CLEAR_TARGET) / CLEAR_TARGET * _window(env) * _upright(env)


def flight_v2(env: ManagerBasedRlEnv) -> torch.Tensor:
    air = (env.scene["feet_ground_contact"].data.current_air_time > 0).all(dim=1).float() * _upright(env) * _window(env)
    if not hasattr(env, "_hh_flight") or env._hh_flight.shape[0] != env.num_envs:
        env._hh_flight = torch.zeros(env.num_envs, device=env.device)
    env._hh_flight[env.episode_length_buf <= 1] = 0.0
    pay = air * (env._hh_flight < FLIGHT_CAP_S).float()
    env._hh_flight += air * env.step_dt
    return pay


def push_off(env: ManagerBasedRlEnv) -> torch.Tensor:
    vz = env.scene["robot"].data.root_link_lin_vel_w[:, 2]
    return torch.clamp(vz, 0.0, 0.5) / 0.5 * _window(env) * _upright(env)


def settle_pose_mean(env: ManagerBasedRlEnv, std: float = 0.25) -> torch.Tensor:
    r = env.scene["robot"]
    servo = [i for i, n in enumerate(r.joint_names) if not n.startswith("passive_")]
    d = r.data.joint_pos[:, servo] - r.data.default_joint_pos[:, servo]
    return torch.exp(-d.square().mean(1) / std**2) * (_t(env) >= SETTLE_FROM_S).float()


def make_hd1910_happyhop2_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_hd1910_happyhop_env_cfg(play=play)
    for k in ("bilateral_clearance", "flight", "settle_pose"):
        cfg.rewards.pop(k, None)
    cfg.rewards.update({
        "clearance": RewardTermCfg(func=clearance_v2, weight=10.0),
        "flight": RewardTermCfg(func=flight_v2, weight=40.0),
        "push_off": RewardTermCfg(func=push_off, weight=4.0),
        "settle_pose": RewardTermCfg(func=settle_pose_mean, weight=3.0),
    })
    cfg.rewards["fell"] = RewardTermCfg(func=is_terminated, weight=-30.0)
    return cfg
