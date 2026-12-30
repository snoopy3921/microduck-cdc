"""Walk, stand and get up with one network, for our HD-1910 duck.

The stock velstand task (walking plus fall recovery) with the changes the
HD-1910 stand-up tasks make: HD-1910 servos with backlash, our masses and fan
(robot/cdc_duck_profile.py), the robust randomisation, 15-80 ms command
latency and the observation lag measured on the real duck. Observations (61),
actions (14) and the 50 Hz rate are those of the stand-up task, so a stand-up
network can be the starting point (MicroduckOnPolicyRunner.load in tasks/__init__.py takes its actor).

Real get-up of 2026-12-23 replayed in sim: the servo model matched the real
joints within about 5 degrees; the real duck shook once upright, which sim only
reproduced with the real latencies. Hence steady and obs_lag on by default.
"""

import inspect
from pathlib import Path
import math
import os
from copy import deepcopy
from dataclasses import replace

import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .backlash import make_backlash_variant
from .microduck_hd1910_standup_env_cfg import FTSERVO_HD1910_JSON, apply_hd1910_duck
from .microduck_velstand_env_cfg import (
    NUM_STEPS_PER_ENV,
    MicroduckVelStandRlCfg,
    make_microduck_velstand_env_cfg,
)

# Started from a stand-up network, the stock schedule (walking only until
# iteration 1500) erased the get-up: run velstand_v1init of 2026-12-23 at
# iteration 2000 got up from face up / face down 0% of the time (v1: 100%) and
# recovery_success never paid. So the get-up is practised from iteration 0:
# falls stay in the episode, 30% of starts lie on the ground, and getting up
# pays at once. Only the fallen tax waits (500), as taxing falls from the start
# taught the stock run to freeze in a crouch.
EARLY_FALLEN_TAX_ITER = 500
EARLY_PRONE_STAGES = [
    {"step": 0, "params": {"prone_prob": 0.30, "face_down_prob": 0.60, "crouch_prob": 0.15}},
    {"step": 1500 * NUM_STEPS_PER_ENV,
     "params": {"prone_prob": 0.40, "face_down_prob": 0.50, "crouch_prob": 0.15}},
]


# Run velstand_early_2gpu of 2026-12-23 still forgot the get-up by iteration
# ~50: the tracking rewards (velocity, head pose, posture) pay a duck lying
# still on the ground with zero commands, about as well as a standing one. In
# sim over 5 s from the ground: lying still 25.9, getting up with v1 18.6
# (it pays target_beyond_range and loses tracking while it rises). So these
# rewards only pay a duck that stands, and the steady penalties only charge it.
UPRIGHT_GATED_REWARDS = (
    "track_linear_velocity",
    "track_angular_velocity",
    "head_pose_tracking",
    "pose",
    "head_action_rate",
    "target_beyond_range",
)
GATE_Z = (0.08, 0.10)  # trunk height, m: sitting ~0.07, standing ~0.113
GATE_TILT_DEG = (20.0, 40.0)  # full below 20, zero above 40 (REWARD_GATE_TILT_DEG)


def upright_gate(env: ManagerBasedRlEnv) -> torch.Tensor:
    """1 for a standing duck, 0 for one on the ground; smooth in height and tilt."""
    robot = env.scene["robot"]
    z = torch.nan_to_num(
        robot.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    t = ((z - GATE_Z[0]) / (GATE_Z[1] - GATE_Z[0])).clamp(0.0, 1.0)
    quat = robot.data.root_link_quat_w
    cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    tilt = torch.rad2deg(torch.acos(cos_tilt.clamp(-1.0, 1.0)))
    s = ((GATE_TILT_DEG[1] - tilt) / (GATE_TILT_DEG[1] - GATE_TILT_DEG[0])).clamp(0.0, 1.0)
    return t * t * (3 - 2 * t) * s * s * (3 - 2 * s)


class upright_gated:
    """A reward term multiplied by upright_gate. params["inner"] is the term's
    own function or class; its other params go to it unchanged."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        inner = cfg.params["inner"]
        params = {k: v for k, v in cfg.params.items() if k != "inner"}
        if inspect.isclass(inner):
            inner = inner(cfg=replace(cfg, func=inner, params=params), env=env)
        self._inner = inner

    def __call__(self, env: ManagerBasedRlEnv, inner, **params) -> torch.Tensor:
        del inner
        return self._inner(env, **params) * upright_gate(env)

    def reset(self, env_ids=None) -> None:
        if hasattr(self._inner, "reset"):
            self._inner.reset(env_ids=env_ids)


def _gate_rewards_on_standing(cfg: ManagerBasedRlEnvCfg) -> None:
    for name in UPRIGHT_GATED_REWARDS:
        term = cfg.rewards[name]
        cfg.rewards[name] = replace(
            term, func=upright_gated, params={**term.params, "inner": term.func}
        )


# Real duck of 2026-12-24 (iteration 1250): stood well but could not catch a
# hand push backwards. Training pushed only by +-0.3 m/s of trunk velocity
# every 3-6 s; a push on the chest also tips the trunk. So pushes are larger
# and also turn the trunk about pitch and roll.
PUSH_INTERVAL_S = (2.0, 5.0)
PUSH_VELOCITY_RANGE = {
    "x": (-0.5, 0.5),
    "y": (-0.4, 0.4),
    "roll": (-1.0, 1.0),  # rad/s
    "pitch": (-1.5, 1.5),
}


def _push_harder(cfg: ManagerBasedRlEnvCfg) -> None:
    push = cfg.events["push_robot"]
    cfg.events["push_robot"] = replace(
        push,
        interval_range_s=PUSH_INTERVAL_S,
        params={**push.params, "velocity_range": dict(PUSH_VELOCITY_RANGE)},
    )


# User, 2026-12-24: hand pushes on the head and the trunk, back and forth,
# random. A force acts on one body for a short time, in a random horizontal
# direction, at a random point of it, every few seconds. Forces measured
# against iteration 3000 in sim (eval_push.py) set the range.
HAND_PUSHES = {
    "push_head": dict(body="jaw_soft", force_n=(0.5, 3.0), offset_m=0.02),
    "push_trunk": dict(body="trunk_base", force_n=(0.5, 5.0), offset_m=0.03),
}
HAND_PUSH_DURATION_S = (0.05, 0.4)
HAND_PUSH_COOLDOWN_S = (1.5, 5.0)


class hand_push:
    """Random horizontal force on one body for a while, then a pause, per env."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv):
        self._robot = env.scene[cfg.params["asset_cfg"].name]
        self._body = cfg.params["asset_cfg"].body_ids
        n, dev = env.num_envs, env.device
        self._left = torch.zeros(n, device=dev)  # push time left
        self._wait = torch.empty(n, device=dev).uniform_(*cfg.params["cooldown_s"])
        self._force = torch.zeros(n, 1, 3, device=dev)
        self._torque = torch.zeros(n, 1, 3, device=dev)
        self._dt = env.step_dt

    def __call__(self, env, env_ids, asset_cfg, force_n, offset_m, duration_s, cooldown_s, axis_prob=0.0):
        del env_ids, asset_cfg
        dev = env.device
        pushing = self._left > 0
        self._left -= self._dt
        self._wait -= torch.where(pushing, 0.0, self._dt)
        ended = pushing & (self._left <= 0)
        if ended.any():
            self._force[ended] = 0.0
            self._torque[ended] = 0.0
            self._wait[ended] = torch.empty(int(ended.sum()), device=dev).uniform_(*cooldown_s)
        start = ~pushing & (self._wait <= 0) & (self._left <= 0)
        if start.any():
            k = int(start.sum())
            angle = torch.empty(k, device=dev).uniform_(0, 2 * math.pi)
            # some pushes straight to the front or the back of the duck, give or take 17 degrees
            along = torch.rand(k, device=dev) < axis_prob
            if along.any():
                heading = self._robot.data.heading_w[start][along]
                flip = (torch.rand_like(heading) < 0.5).float() * math.pi
                angle[along] = heading + flip + 0.3 * torch.randn_like(heading)
            size = torch.empty(k, device=dev).uniform_(*force_n)
            force = torch.stack([size * angle.cos(), size * angle.sin(), torch.zeros_like(size)], -1)
            # a push off the centre of mass also turns the body
            arm = torch.empty(k, 3, device=dev).uniform_(-offset_m, offset_m)
            self._force[start, 0] = force
            self._torque[start, 0] = torch.cross(arm, force, dim=-1)
            self._left[start] = torch.empty(k, device=dev).uniform_(*duration_s)
            self._wait[start] = 1e9
        self._robot.write_external_wrench_to_sim(self._force, self._torque, body_ids=self._body)


def _push_by_hand(cfg: ManagerBasedRlEnvCfg, axis_prob: float = 0.0) -> None:
    for name, push in HAND_PUSHES.items():
        cfg.events[name] = EventTermCfg(
            func=hand_push,
            mode="step",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=(push["body"],)),
                "force_n": push["force_n"],
                "offset_m": push["offset_m"],
                "duration_s": HAND_PUSH_DURATION_S,
                "cooldown_s": HAND_PUSH_COOLDOWN_S,
                "axis_prob": axis_prob,
            },
        )


# Face-up get-up is slow on the real duck (2.6 s, rolling over first; sim 0.5 s),
# so a variant lies on its back in most ground starts.
FACE_UP_PRONE_STAGES = [
    {"step": 0, "params": {"prone_prob": 0.45, "face_down_prob": 0.25, "crouch_prob": 0.10}},
]


def _practise_getup_from_start(cfg: ManagerBasedRlEnvCfg) -> None:
    curriculum = cfg.curriculum
    if "fell_over_disable" in curriculum:
        curriculum["fell_over_disable"].params["param_stages"] = [
            {"step": 0, "params": {"limit_angle": math.pi}}
        ]
    curriculum["prone_init_prob"].params["param_stages"] = EARLY_PRONE_STAGES
    for name, weight in (("recovery_success_weight", 10.0), ("com_upward_weight", 2.0)):
        curriculum[name].params["weight_stages"] = [{"step": 0, "weight": weight}]
    curriculum["fallen_tax_weight"].params["weight_stages"] = [
        {"step": 0, "weight": 0.0},
        {"step": EARLY_FALLEN_TAX_ITER * NUM_STEPS_PER_ENV, "weight": -0.5},
    ]


# User, 2026-12-24 13:00: "the neck must be high", and "step back and forth".
# hand_faceup 6249 kept its head down after getting up on the real duck, and in
# sim it stays at about -43 degrees when it starts standing with the neck at -70
# (sim_walk.py --neck -70); push 3000 lifts it to +6. So: a charge for the neck
# more than NECK_LOW_RAD under home while upright, and resets with the neck
# lowered. No policy stepped any more (air time 0.13 s against 1.25 s in run
# v1init): standing still earned 67% of the tracking reward at 0.2 m/s with
# std 0.32, so the tracking is sharper and weighs more, and most hand pushes go
# to the front or the back, the way a duck must step to catch them.
NECK_LOW_RAD = 0.35
NECK_LOW_WEIGHT = -5.0
NECK_DOWN_RESET_PROB = 0.4
NECK_DOWN_RESET_RAD = (-1.6, 0.2)
STEP_TRACK_STD = 0.18
STEP_TRACK_WEIGHT = 3.0
STEP_PUSH_AXIS_PROB = 0.7


def neck_low(env: ManagerBasedRlEnv) -> torch.Tensor:
    """How far (rad) the neck is under home minus NECK_LOW_RAD, only while upright."""
    robot = env.scene["robot"]
    j = robot.joint_names.index("neck_pitch")
    low = robot.data.default_joint_pos[:, j] - NECK_LOW_RAD - robot.data.joint_pos[:, j]
    return torch.relu(low) * upright_gate(env)


def lower_neck_on_reset(env: ManagerBasedRlEnv, env_ids, prob: float, offset_rad: tuple[float, float]) -> None:
    robot = env.scene["robot"]
    j = robot.joint_names.index("neck_pitch")
    ids = env_ids[torch.rand(len(env_ids), device=env.device) < prob]
    if len(ids) == 0:
        return
    pos = robot.data.joint_pos[ids].clone()
    vel = robot.data.joint_vel[ids].clone()
    pos[:, j] = robot.data.default_joint_pos[ids, j] + torch.empty(len(ids), device=env.device).uniform_(*offset_rad)
    lo, hi = robot.data.soft_joint_pos_limits[ids, j, 0], robot.data.soft_joint_pos_limits[ids, j, 1]
    pos[:, j] = torch.maximum(torch.minimum(pos[:, j], hi), lo)
    vel[:, j] = 0.0
    robot.write_joint_state_to_sim(pos, vel, env_ids=ids)


def _neck_up(cfg: ManagerBasedRlEnvCfg) -> None:
    cfg.rewards["neck_low"] = RewardTermCfg(func=neck_low, weight=NECK_LOW_WEIGHT)
    cfg.events["lower_neck"] = EventTermCfg(
        func=lower_neck_on_reset,
        mode="reset",
        params={"prob": NECK_DOWN_RESET_PROB, "offset_rad": NECK_DOWN_RESET_RAD},
    )


# User, 2026-12-24 17:30 on lu_hand_neck 4250: back pushes are caught well, but a push to the front makes the legs
# splay out and the duck squats (neck -150..-180, knees ~99 deg with the trunk only 10 deg off) and gets up again,
# instead of stepping; and it sways a lot standing still. So, from 4250: feet wider than home cost, a low neck costs
# while not lying down (not only while upright: the squat dropped the trunk under the height gate), leg action
# changes cost while the trunk is calm (catch steps after a push stay free), and most pushes along the heading.
FEET_HOME_WIDTH_M = 0.0836  # left_foot to right_foot site, sideways in the trunk frame, at HOME (mujoco FK)
FEET_SPLAY_MARGIN_M = 0.02
FEET_SPLAY_WEIGHT = -40.0
NECK_LOW_ANY_WEIGHT = -5.0
CALM_LEG_RATE_WEIGHT = -2.0
CALM_ANG_VEL = 1.0  # rad/s of trunk pitch/roll rate at which the calm gate is exp(-1)
LEG_ACTIONS = (0, 1, 2, 3, 4, 9, 10, 11, 12, 13)
_FEET_SITES = SceneEntityCfg("robot", site_names=("left_foot", "right_foot"))


def _tilt_gate(env: ManagerBasedRlEnv) -> torch.Tensor:
    """1 below GATE_TILT_DEG[0] of trunk tilt, 0 above GATE_TILT_DEG[1]; no height condition."""
    quat = env.scene["robot"].data.root_link_quat_w
    cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    tilt = torch.rad2deg(torch.acos(cos_tilt.clamp(-1.0, 1.0)))
    s = ((GATE_TILT_DEG[1] - tilt) / (GATE_TILT_DEG[1] - GATE_TILT_DEG[0])).clamp(0.0, 1.0)
    return s * s * (3 - 2 * s)


def feet_splay(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _FEET_SITES) -> torch.Tensor:
    """Metres the feet stand wider apart than at HOME plus a margin, sideways to the trunk, while not fallen."""
    from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

    robot = env.scene[asset_cfg.name]
    feet = robot.data.site_pos_w[:, asset_cfg.site_ids, :]
    gap = quat_apply_inverse(yaw_quat(robot.data.root_link_quat_w), feet[:, 0, :] - feet[:, 1, :])
    return torch.relu(gap[:, 1].abs() - FEET_HOME_WIDTH_M - FEET_SPLAY_MARGIN_M) * _tilt_gate(env)


def neck_low_any(env: ManagerBasedRlEnv) -> torch.Tensor:
    """neck_low, gated on tilt only, so a squat is charged too."""
    robot = env.scene["robot"]
    j = robot.joint_names.index("neck_pitch")
    low = robot.data.default_joint_pos[:, j] - NECK_LOW_RAD - robot.data.joint_pos[:, j]
    return torch.relu(low) * _tilt_gate(env)


def calm_leg_action_rate(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Squared leg action change, weighed by how calm the upright trunk is."""
    idx = list(LEG_ACTIONS)
    change = env.action_manager.action[:, idx] - env.action_manager.prev_action[:, idx]
    w = env.scene["robot"].data.root_link_ang_vel_b[:, :2]
    calm = torch.exp(-torch.sum(torch.square(w), dim=1) / CALM_ANG_VEL**2)
    return torch.sum(torch.square(change), dim=1) * calm * upright_gate(env)


# 2026-12-25: midlag_calm 8249 stands very well on the real duck but does not walk: in sim a 0.2 m/s
# command gives ~0 m/s. Standing still under a 0.2 m/s command still earned exp(-0.04/0.1) = 67 % of
# the tracking reward, and the calm leg penalty charged every step. So: sharper tracking, and the
# calm penalty only when the command is "stand still".
WALK_LIN_STD = 0.15  # m/s (was sqrt(0.1) = 0.32): standing under 0.2 m/s earns 17 %
WALK_ANG_STD = 0.4  # rad/s (was 0.71)
WALK_TRACK_WEIGHT = 3.0  # was 2.0
STILL_CMD = 0.05  # |command| below this (m/s, rad/s) counts as "stand still"


def still_leg_action_rate(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Leg action change, squared, charged only while upright and commanded to stand still."""
    from .microduck_hd1910_standup_env_cfg import joint_action_rate_l2
    cmd = env.command_manager.get_command("twist")
    still = (cmd[:, :3].abs().amax(dim=1) < STILL_CMD).float()
    return joint_action_rate_l2(env, LEG_ACTIONS) * still * upright_gate(env)


# 2026-12-25 04:50: walk run 1 (above stds) walked forward at ~0.25 m/s but never turned or stepped sideways:
# mjlab's track_angular_velocity also charges the trunk's roll and pitch rate, and at std 0.4 a gait wobbling
# ~50 deg/s earns ~1 % of it, so turning paid nothing. v2 tracks the yaw rate alone (body_ang_vel already
# charges the wobble), and the linear std is a bit looser.
WALK2_LIN_STD = 0.2
WALK2_YAW_STD = 0.5


def yaw_rate_tracking(env: ManagerBasedRlEnv, std: float, command_name: str, **_) -> torch.Tensor:
    """exp(-(commanded - actual yaw rate)^2 / std^2), the trunk's roll and pitch rate left out."""
    cmd = env.command_manager.get_command(command_name)
    wz = env.scene["robot"].data.root_link_ang_vel_b[:, 2]
    return torch.exp(-torch.square(cmd[:, 2] - wz) / std**2)


def _walk_focus_v2(cfg: ManagerBasedRlEnvCfg) -> None:
    lin = cfg.rewards["track_linear_velocity"]
    cfg.rewards["track_linear_velocity"] = replace(lin, params={**lin.params, "std": WALK2_LIN_STD})
    ang = cfg.rewards["track_angular_velocity"]
    params = {**ang.params, "std": WALK2_YAW_STD}
    if "inner" in params:
        params["inner"] = yaw_rate_tracking
        cfg.rewards["track_angular_velocity"] = replace(ang, params=params)
    else:
        cfg.rewards["track_angular_velocity"] = replace(ang, func=yaw_rate_tracking, params=params)


# 2026-12-25 07:00: yanke_ft 2999 walks every way from a reset, but from a calm stand it often stays put:
# a 0.1 m/s, sideways or turn-only command moved 0-50 % of the ducks (eval_start.py). mjlab samples all three
# axes at once, so a lone sideways or turn command is rare, a stand-to-walk change only comes at a resample, and
# at std 0.2 standing still under 0.1 m/s still earns 78 % of the tracking reward. v3 re-draws the command every
# 1.5-4 s: 30 % stand, 45 % one axis (|x| 0.05-0.35, |y| 0.05-0.25, |yaw| 0.2-1.0), 25 % mjlab's mix; tighter stds.
WALK3_LIN_STD = 0.12
WALK3_YAW_STD = 0.35


def mixed_twist(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, stand_prob: float = 0.3,
                axis_prob: float = 0.45) -> None:
    term = env.command_manager.get_term("twist")
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    n = len(env_ids)
    if n == 0:
        return
    dev = env.device
    r = term.cfg.ranges
    u = torch.rand(n, device=dev)
    stand = u < stand_prob
    one = (u >= stand_prob) & (u < stand_prob + axis_prob)
    cmd = torch.stack([torch.empty(n, device=dev).uniform_(*r.lin_vel_x),
                       torch.empty(n, device=dev).uniform_(*r.lin_vel_y),
                       torch.empty(n, device=dev).uniform_(*r.ang_vel_z)], 1)
    axis = torch.multinomial(torch.tensor([0.4, 0.3, 0.3], device=dev), n, replacement=True)
    lo = torch.tensor([0.05, 0.05, 0.2], device=dev)[axis]
    hi = torch.tensor([0.35, 0.25, 1.0], device=dev)[axis]
    mag = lo + (hi - lo) * torch.rand(n, device=dev)
    sign = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
    single = torch.zeros(n, 3, device=dev)
    single[torch.arange(n, device=dev), axis] = mag * sign
    cmd = torch.where(one[:, None], single, cmd)
    cmd[stand] = 0.0
    term.vel_command_b[env_ids] = cmd
    term.vel_command_w[env_ids] = cmd
    term.is_standing_env[env_ids] = stand
    if hasattr(term, "is_world_env"):
        term.is_world_env[env_ids] = False
    if hasattr(term, "is_heading_env"):
        term.is_heading_env[env_ids] = False


def _walk_focus_v3(cfg: ManagerBasedRlEnvCfg) -> None:
    lin = cfg.rewards["track_linear_velocity"]
    cfg.rewards["track_linear_velocity"] = replace(lin, params={**lin.params, "std": WALK3_LIN_STD})
    ang = cfg.rewards["track_angular_velocity"]
    cfg.rewards["track_angular_velocity"] = replace(ang, params={**ang.params, "std": WALK3_YAW_STD})
    cfg.events["mixed_twist"] = EventTermCfg(func=mixed_twist, mode="interval", interval_range_s=(1.5, 4.0))
    cfg.curriculum.pop("standing_envs", None)


# 2026-12-25 08:35: v3 made it worse: from 2999 the tracking fell to ~0.12 m/s at 0.2 and turning died (walk3), and
# with hand pushes it barely walked (walk3p 4498: 0.06 m/s) though it took pushes like 8249. v4 keeps v2's stds and
# only mixes the commands, less often (3-8 s) and with fewer stands (mjlab's standing envs stay on).
def _walk_mix_v4(cfg: ManagerBasedRlEnvCfg) -> None:
    cfg.events["mixed_twist"] = EventTermCfg(func=mixed_twist, mode="interval", interval_range_s=(3.0, 8.0),
                                             params={"stand_prob": 0.1, "axis_prob": 0.5})


def _walk_focus(cfg: ManagerBasedRlEnvCfg, leg_rate_weight: float) -> None:
    for name, std in (("track_linear_velocity", WALK_LIN_STD), ("track_angular_velocity", WALK_ANG_STD)):
        term = cfg.rewards[name]
        cfg.rewards[name] = replace(term, weight=WALK_TRACK_WEIGHT, params={**term.params, "std": std})
    cfg.rewards["leg_action_rate"] = RewardTermCfg(func=still_leg_action_rate, weight=leg_rate_weight)


# 2026-12-25: the real duck gets up from its back in 0.6-9.3 s (calm 8249, 7 tries; mostly by rolling onto
# the belly first), sim in 0.44 s. Others' recipes (Pollen velstand v8, the HD-1910 Yanke01 card): face-up
# starts partway along the roll, random-joint starts so it never learns one frozen-on-the-back pose, and a
# potential paid for rolling off the back (cos tilt and height do not change along that roll).
BACK_ROLL_MAX = math.pi / 2
BACK_RANDOM_JOINT_FRAC = 0.5  # of the lying starts
BACK_RANDOM_JOINT_SPAN = 0.9  # of each joint's range
ROLL_PROGRESS_WEIGHT = 5.0
SHELL_FRICTION = ""  # see the shell block in the builder


def prone_init_back_mix(env: ManagerBasedRlEnv, env_ids: torch.Tensor, roll_max: float, joint_frac: float,
                        joint_span: float, **params) -> None:
    from .mdp import maybe_set_random_prone_orientation
    maybe_set_random_prone_orientation(env, env_ids, **params)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    ids = env_ids.to(env.device, dtype=torch.long)
    if len(ids) == 0:
        return
    q = env.sim.data.qpos[ids, 3:7].clone()  # w x y z
    w, x, y, z = q.unbind(1)
    # body x axis in world: its z component is 2(xz - wy); face-up leaves body x pointing up.
    nose_up = 2 * (x * z - w * y)
    lying = nose_up.abs() > 0.7
    back = ids[nose_up > 0.7]
    if len(back):
        qb = env.sim.data.qpos[back, 3:7]
        w, x, y, z = qb.unbind(1)
        th = (torch.rand(len(back), device=env.device) * 2 - 1) * roll_max
        ct, st = torch.cos(th / 2), torch.sin(th / 2)
        env.sim.data.qpos[back, 3:7] = torch.stack([w * ct - z * st, x * ct + y * st, y * ct - x * st, w * st + z * ct], 1)
    pick = ids[lying & (torch.rand(len(ids), device=env.device) < joint_frac)]
    if len(pick):
        robot = env.scene["robot"]
        lim = robot.data.soft_joint_pos_limits[pick]
        mid, half = lim.mean(-1), (lim[..., 1] - lim[..., 0]) / 2 * joint_span
        pos = robot.data.default_joint_pos[pick].clone()
        servo = torch.tensor([not n.startswith("passive_") for n in robot.joint_names], device=env.device)
        rnd = mid + (torch.rand_like(mid) * 2 - 1) * half
        pos[:, servo] = rnd[:, servo]
        robot.write_joint_state_to_sim(pos, torch.zeros_like(pos), env_ids=pick)


# 2026-12-25 15:30: the real duck lay still on its back after the kicks: tilted over the head (g_z > 0, 89 % of real
# fallen samples) and rolled, legs in odd poses. The back starts above only roll about the body x axis (g_x = -1,
# g_z = 0), so training never saw those. A share of the resets now takes a pose from real recordings
# (data/real_fallen_poses.npz: projected gravity + joint angles), random yaw, +-5 deg joint noise, dropped from 15-20 cm.
REAL_POSES_NPZ = Path(__file__).parent / "data" / "real_fallen_poses.npz"
REAL_POSE_PROB = 0.25
_REAL_JOINTS = ["left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle", "neck_pitch",
                "head_pitch", "head_yaw", "head_roll", None, "right_hip_yaw", "right_hip_roll", "right_hip_pitch",
                "right_knee", "right_ankle"]


def real_pose_init(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, prob: float = REAL_POSE_PROB,
                   joint_noise_deg: float = 5.0) -> None:
    import numpy as np
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    ids = env_ids.to(env.device, dtype=torch.long)
    ids = ids[torch.rand(len(ids), device=env.device) < prob]
    if len(ids) == 0:
        return
    if not hasattr(env, "_real_pose_bank"):
        d = np.load(REAL_POSES_NPZ)
        env._real_pose_bank = (torch.tensor(d["g"], device=env.device), torch.tensor(d["q"], device=env.device))
    G, Q = env._real_pose_bank
    k = torch.randint(0, len(G), (len(ids),), device=env.device)
    g = G[k] / G[k].norm(dim=1, keepdim=True)
    down = torch.tensor([0.0, 0.0, -1.0], device=env.device).expand_as(g)
    ax = torch.linalg.cross(g, down, dim=1); sn = ax.norm(dim=1, keepdim=True).clamp(min=1e-6)
    ang = torch.atan2(sn[:, 0], (g * down).sum(1))
    ax = ax / sn
    qb = torch.cat([torch.cos(ang / 2)[:, None], ax * torch.sin(ang / 2)[:, None]], 1)
    yaw = torch.rand(len(ids), device=env.device) * 2 * math.pi
    w1, z1 = torch.cos(yaw / 2), torch.sin(yaw / 2)
    w2, x2, y2, z2 = qb.unbind(1)
    quat = torch.stack([w1 * w2 - z1 * z2, w1 * x2 - z1 * y2, w1 * y2 + z1 * x2, w1 * z2 + z1 * w2], 1)
    env.sim.data.qpos[ids, 3:7] = quat
    env.sim.data.qpos[ids, 2] = 0.15 + 0.05 * torch.rand(len(ids), device=env.device)
    env.sim.data.qvel[ids, :6] = 0.0
    robot = env.scene["robot"]
    names = robot.joint_names
    pos = robot.data.default_joint_pos[ids].clone()
    for j, n in enumerate(_REAL_JOINTS):
        if n is not None and n in names:
            pos[:, names.index(n)] = Q[k, j]
    servo = torch.tensor([not n.startswith("passive_") for n in names], device=env.device)
    pos[:, servo] += torch.randn_like(pos[:, servo]) * math.radians(joint_noise_deg)
    lim = robot.data.soft_joint_pos_limits[ids]
    pos = torch.maximum(torch.minimum(pos, lim[..., 1]), lim[..., 0])
    robot.write_joint_state_to_sim(pos, torch.zeros_like(pos), env_ids=ids)


def _real_poses(cfg: ManagerBasedRlEnvCfg) -> None:
    cfg.events["real_pose_init"] = EventTermCfg(func=real_pose_init, mode="reset")


# 2026-12-25 19:30: get-up teacher. Every policy of ours lay still face-up on the real duck (walk5/walk6 froze at
# pitch 107-134, roll 110-120 with all joints on target), while our first stand-up, standup_hd1910_v1
# (behavior/getup, 6b12ce1a...), rolled the real duck over from the same poses on 12-23: it tips the neck back
# (+50 deg), then whips it forward with targets far past the range (-119..-164 deg) and the head up (+72), with a
# hip kick, and goes over onto the belly (user: "it flips, the servos are a bit harsh"). The user wants one network,
# no switching to v1 in robotd, so v1 teaches: while the duck is down, actions close to v1's on the same observation
# pay (target_beyond_range is gated on standing, so the whip past the range is free while down), and half the resets
# start from the real duck's fallen poses.
GETUP_TEACHER_ONNX = Path(__file__).parent / "data" / "getup_v1_policy.onnx"
TEACHER_DOWN_COS = 0.5          # down when the trunk tilts more than 60 deg
TEACHER_STD = 0.5               # rad, rms action difference at which the pay falls to exp(-1)
TEACHER_WEIGHT = 3.0
_HEAD_JOINTS = ("neck_pitch", "head_pitch", "head_yaw", "head_roll")


class _OnnxMlp(torch.nn.Module):
    """The 61-512-256-128-14 ELU MLP with its baked normalizer, read from the ONNX initializers."""

    def __init__(self, path):
        super().__init__()
        import onnx
        from onnx import numpy_helper
        w = {i.name: torch.tensor(numpy_helper.to_array(i)) for i in onnx.load(str(path)).graph.initializer}
        self.register_buffer("mean", w["obs_normalizer._mean"].reshape(-1))
        self.register_buffer("std", w["onnx::Div_24"].reshape(-1))
        self.layers = torch.nn.ModuleList()
        for k in (0, 2, 4, 6):
            lin = torch.nn.Linear(w[f"mlp.{k}.weight"].shape[1], w[f"mlp.{k}.weight"].shape[0])
            lin.weight.data, lin.bias.data = w[f"mlp.{k}.weight"], w[f"mlp.{k}.bias"]
            self.layers.append(lin)

    def forward(self, x):
        x = (x - self.mean) / self.std
        for i, lin in enumerate(self.layers):
            x = lin(x)
            if i < 3:
                x = torch.nn.functional.elu(x)
        return x


def _down(env) -> torch.Tensor:
    return -env.scene["robot"].data.projected_gravity_b[:, 2] < TEACHER_DOWN_COS


def getup_teacher(env: ManagerBasedRlEnv) -> torch.Tensor:
    """exp(-mean squared (action - v1 action) / std^2) while down, 0 upright. The observation is the one the action
    was taken on (env.obs_buf is refreshed after the rewards)."""
    if not hasattr(env, "_getup_teacher"):
        env._getup_teacher = _OnnxMlp(GETUP_TEACHER_ONNX).to(env.device).eval()
    obs = env.obs_buf.get("actor") if isinstance(env.obs_buf, dict) else None
    if obs is None:
        return torch.zeros(env.num_envs, device=env.device)
    with torch.no_grad():
        a_t = env._getup_teacher(obs)
    a = env.action_manager.action
    pay = torch.exp(-(a - a_t).square().mean(dim=1) / TEACHER_STD ** 2)
    return pay * _down(env).float()


def _getup_teacher(cfg: ManagerBasedRlEnvCfg) -> None:
    cfg.rewards["getup_teacher"] = RewardTermCfg(func=getup_teacher, weight=TEACHER_WEIGHT)
    # target_beyond_range already pays only upright (UPRIGHT_GATED_REWARDS): nothing stops a whip while down.
    if "real_pose_init" in cfg.events:
        cfg.events["real_pose_init"].params = {**(cfg.events["real_pose_init"].params or {}), "prob": 0.5}


# 2026-12-25 20:40, walk8: the user moved the neck zero 2-5 deg up to get the head higher on the real duck; the right
# way is to train it ("cách đúng hơn là train cho đầu nó ngửa ra"). Standing in sim, walk6 holds the neck at 16 deg,
# 4 deg under HOME (20), and the real duck at ~20; neck_low only charges 20 deg under HOME. So while standing, a neck
# near NECK_HIGH_TARGET_RAD pays.
NECK_HIGH_TARGET_RAD = 0.3491 + 0.07  # HOME + 4 deg
NECK_HIGH_STD = 0.07
NECK_HIGH_WEIGHT = 2.0


def neck_high_reward(env: ManagerBasedRlEnv) -> torch.Tensor:
    robot = env.scene["robot"]
    j = robot.joint_names.index("neck_pitch")
    err = robot.data.joint_pos[:, j] - NECK_HIGH_TARGET_RAD
    return torch.exp(-err.square() / NECK_HIGH_STD**2) * upright_gate(env)


# 2026-12-25 21:20, walk8 (user: "walk7 still cannot get up from face-up; drop the head's limit, reward it, when it
# tries to get up lying on its back"). On the real duck walk7 rolled from the side but not from flat on the back.
# joint_pos_limits (weight -1, every step, not gated) charges the neck at its soft limit, which is where v1's whip
# goes (targets -119..-164 deg, neck at -88). While the duck lies on its back the head joints are exempt, and a
# forward neck swing pays.
HEAD_JOINT_NAMES = ("neck_pitch", "head_pitch", "head_yaw", "head_roll")
FACEUP_GX = 0.5          # on its back: gravity along -x of the trunk (pitch > 30 deg back while down)
WHIP_SPEED = 8.0         # rad/s of neck speed forward paid in full
WHIP_WEIGHT = 2.0


def _on_back(env) -> torch.Tensor:
    g = env.scene["robot"].data.projected_gravity_b
    return (g[:, 0] < -FACEUP_GX) & (-g[:, 2] < TEACHER_DOWN_COS)


def joint_pos_limits_head_free_on_back(env: ManagerBasedRlEnv) -> torch.Tensor:
    robot = env.scene["robot"]
    if not hasattr(env, "_jpl_ids"):
        servo = [i for i, n in enumerate(robot.joint_names) if not n.startswith("passive_")]
        env._jpl_ids = torch.tensor(servo, device=env.device)
        env._jpl_head = torch.tensor([robot.joint_names[i] in HEAD_JOINT_NAMES for i in servo], device=env.device)
    q = robot.data.joint_pos[:, env._jpl_ids]
    lim = robot.data.soft_joint_pos_limits[:, env._jpl_ids]
    out = (lim[..., 0] - q).clip(min=0.0) + (q - lim[..., 1]).clip(min=0.0)
    out = torch.where(env._jpl_head[None, :] & _on_back(env)[:, None], torch.zeros_like(out), out)
    return out.sum(dim=1)


def neck_whip_on_back(env: ManagerBasedRlEnv) -> torch.Tensor:
    robot = env.scene["robot"]
    j = robot.joint_names.index("neck_pitch")
    v = -robot.data.joint_vel[:, j]  # forward (towards -range) is negative in the joint
    return torch.clamp(v, 0.0, WHIP_SPEED) / WHIP_SPEED * _on_back(env).float()


def _faceup_whip(cfg: ManagerBasedRlEnvCfg) -> None:
    if "dof_pos_limits" in cfg.rewards:
        cfg.rewards["dof_pos_limits"] = RewardTermCfg(func=joint_pos_limits_head_free_on_back, weight=cfg.rewards["dof_pos_limits"].weight)
    cfg.rewards["neck_whip"] = RewardTermCfg(func=neck_whip_on_back, weight=WHIP_WEIGHT)


# 2026-12-25 20:45, walk9 (from walk8). Real duck, 8249 / walk4 / walk7 alike: at a stop it either stands dead still
# (targets constant, 0.4 deg/s) or falls into a 2-3 Hz leg cycle (30-75 deg/s) it never leaves; the user sees the
# still case with the feet a little apart front/back and the cycle with the feet level. The sim never shows the cycle
# (it needs >= 60 ms lag). A delay loop with stiction and play makes exactly that pair of states, and the sim's legs
# had friction within +-10 % and 2 deg of play. So: servo friction x0.8-1.6, leg play up to x2.5 (+-2.5 deg), and
# leg motion costs at a stop whatever the trunk does (calm_leg_rate lets the cycle off: the trunk is not calm in it).
STILL_LEG_RATE_WEIGHT = -2.0
STILL_LEG_VEL_WEIGHT = -0.02
LEG_PLAY_SCALE = (1.0, 2.5)
JOINT_FRICTION_SCALE = (0.8, 1.6)


def still_leg_vel(env: ManagerBasedRlEnv) -> torch.Tensor:
    robot = env.scene["robot"]
    if not hasattr(env, "_still_leg_ids"):
        env._still_leg_ids = robot.find_joints(r"^(left|right)_(hip_yaw|hip_roll|hip_pitch|knee|ankle)$")[0]
    cmd = env.command_manager.get_command("twist")
    still = (cmd[:, :3].abs().amax(dim=1) < STILL_CMD).float()
    return robot.data.joint_vel[:, env._still_leg_ids].square().sum(dim=1) * still * upright_gate(env)


def _stand_still_cycle(cfg: ManagerBasedRlEnvCfg) -> None:
    from mjlab.envs.mdp import dr
    cfg.rewards["still_leg_rate"] = RewardTermCfg(func=still_leg_action_rate, weight=STILL_LEG_RATE_WEIGHT)
    cfg.rewards["still_leg_vel"] = RewardTermCfg(func=still_leg_vel, weight=STILL_LEG_VEL_WEIGHT)
    if "randomize_joint_friction" in cfg.events:
        cfg.events["randomize_joint_friction"].params["scale_range"] = JOINT_FRICTION_SCALE
    cfg.events["leg_play"] = EventTermCfg(
        func=dr.joint_limits, mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=(r"^passive_(left|right)_(hip_yaw|hip_roll|hip_pitch|knee|ankle)_backlash$",)),
                "ranges": LEG_PLAY_SCALE, "operation": "scale", "shared_random": False},
    )


# 2026-12-25 23:20, walk10. Real duck (walk8, 12-25 evening): lying back-and-side (g = [-0.83, 0.55, 0.09]) it sends
# the same targets for 90 s and nothing moves; the ONNX on the recorded observation gives those targets again, so it
# is a fixed point of the policy. In sim the same joint angles cannot rest there: held still, the trunk rolls onto its
# side within 0.5 s (g -> [-0.27, 0.96, 0]) and getting up from the side is easy, so sim never asked for the whip.
# The real shell rests in that groove. Cradle: once the duck lies still on its back half, a torque holds the trunk's
# gravity direction where it settled (a spring capped at a per-episode torque, 0 in some episodes), and lets go when
# it has turned 40 deg away or stands. Only a real effort (head and neck whip, hip kick) gets it out.
CRADLE_PROB = 0.7
CRADLE_TORQUE = (0.1, 0.45)     # N m cap; gravity rolls the 0.82 kg duck with ~0.2 N m
CRADLE_FULL_DEG = 10.0          # spring reaches the cap 10 deg from where it settled
CRADLE_RELEASE_DEG = 40.0
CRADLE_STILL = 0.6              # rad/s trunk rate below which it settles
CRADLE_DAMP = 0.02              # N m s/rad


def _qrot(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    w, xyz = q[:, :1], q[:, 1:]
    t = 2.0 * torch.linalg.cross(xyz, v, dim=1)
    return v + w * t + torch.linalg.cross(xyz, t, dim=1)


def cradle_step(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, torque: tuple[float, float] | None = None,
                prob: float | None = None, release_deg: float | None = None) -> None:
    torque = CRADLE_TORQUE if torque is None else torque
    prob = CRADLE_PROB if prob is None else prob
    release_deg = CRADLE_RELEASE_DEG if release_deg is None else release_deg
    robot = env.scene["robot"]
    n, dev = env.num_envs, env.device
    if not hasattr(env, "_cradle_cap"):
        env._cradle_cap = torch.zeros(n, device=dev)
        env._cradle_anchor = torch.zeros(n, 3, device=dev)
        env._cradle_on = torch.zeros(n, dtype=torch.bool, device=dev)
        env._cradle_body = robot.find_bodies("trunk_base")[0]
    fresh = env.episode_length_buf <= 1
    if fresh.any():
        k = fresh.nonzero()[:, 0]
        lo, hi = torque
        cap = lo + (hi - lo) * torch.rand(len(k), device=dev)
        env._cradle_cap[k] = cap * (torch.rand(len(k), device=dev) < prob)
        env._cradle_on[k] = False
    g = robot.data.projected_gravity_b
    w = robot.data.root_link_ang_vel_b
    down = -g[:, 2] < TEACHER_DOWN_COS
    back = g[:, 0] < -0.3
    settle = down & back & (w.norm(dim=1) < CRADLE_STILL) & ~env._cradle_on & (env._cradle_cap > 0)
    env._cradle_anchor[settle] = g[settle]
    env._cradle_on |= settle
    cosd = (g * env._cradle_anchor).sum(1)
    env._cradle_on &= down & (cosd > math.cos(math.radians(release_deg)))
    kspr = env._cradle_cap / math.sin(math.radians(CRADLE_FULL_DEG))
    tb = kspr[:, None] * torch.linalg.cross(env._cradle_anchor, g, dim=1) - CRADLE_DAMP * w
    norm = tb.norm(dim=1, keepdim=True).clamp(min=1e-9)
    tb = tb * torch.clamp(env._cradle_cap[:, None] / norm, max=1.0)
    tb = tb * env._cradle_on[:, None]
    tw = _qrot(robot.data.root_link_quat_w, tb)
    nb = len(env._cradle_body)
    robot.write_external_wrench_to_sim(torch.zeros(n, nb, 3, device=dev), tw[:, None, :].expand(n, nb, 3).contiguous(),
                                       body_ids=env._cradle_body)


def _cradle(cfg: ManagerBasedRlEnvCfg) -> None:
    cfg.events["cradle"] = EventTermCfg(func=cradle_step, mode="step")


# 2026-12-26 00:40, walk11 (from walk10). Real duck on walk10: got over a few times, but at back-side
# (g = [-0.76, 0.64, 0.11]) it froze again for 15 s, the ONNX on the recorded observation giving the same targets.
# In sim, cradle or not, it gets up from that very state, because the sim trunk never rests dead still: it keeps
# moving, so the observation keeps changing. The real duck rests still, servos on target, and a policy with a fixed
# point there stays. Two things: (1) trunk lock: once in a down episode, lying on its back half, the trunk is pinned
# where it is for 0.6-2 s (zero velocity), so the policy sees a dead-still trunk whatever it does; (2) lying down with
# the joints still costs, so no still pose while down pays.
LOCK_PROB = 0.6
LOCK_S = (0.6, 2.0)
STILL_DOWN_RAD_S = 0.3
STILL_DOWN_WEIGHT = -3.0


def trunk_lock_step(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, prob: float | None = None,
                    secs: tuple[float, float] | None = None, rearm: float = 0.0, back_only: bool = True) -> None:
    prob = LOCK_PROB if prob is None else prob
    secs = LOCK_S if secs is None else secs
    robot = env.scene["robot"]
    n, dev = env.num_envs, env.device
    if not hasattr(env, "_lock_left"):
        env._lock_left = torch.zeros(n, device=dev)
        env._lock_armed = torch.zeros(n, dtype=torch.bool, device=dev)
        env._lock_pose = torch.zeros(n, 7, device=dev)
    fresh = env.episode_length_buf <= 1
    env._lock_armed[fresh] = torch.rand(int(fresh.sum()), device=dev) < prob
    env._lock_left[fresh] = 0.0
    g = robot.data.projected_gravity_b
    down = -g[:, 2] < TEACHER_DOWN_COS
    back = g[:, 0] < -0.3 if back_only else torch.ones_like(down)
    slow = robot.data.root_link_ang_vel_b.norm(dim=1) < 1.5
    start = env._lock_armed & down & back & slow & (env._lock_left <= 0)
    if start.any():
        k = start.nonzero()[:, 0]
        lo, hi = secs
        env._lock_left[k] = lo + (hi - lo) * torch.rand(len(k), device=dev)
        env._lock_pose[k] = robot.data.root_link_pose_w[k]
        env._lock_armed[k] = False
    on = env._lock_left > 0
    if on.any():
        k = on.nonzero()[:, 0]
        state = torch.cat([env._lock_pose[k], torch.zeros(len(k), 6, device=dev)], 1)
        robot.write_root_state_to_sim(state, env_ids=k)
        env._lock_left[k] -= env.step_dt
        done = k[env._lock_left[k] <= 0]
        if rearm > 0 and len(done):
            env._lock_armed[done] = torch.rand(len(done), device=dev) < rearm
        env.sim.forward()  # step events run after the env forward(): refresh so the obs sees the still trunk


def still_while_down(env: ManagerBasedRlEnv) -> torch.Tensor:
    robot = env.scene["robot"]
    if not hasattr(env, "_servo_joint_ids"):
        env._servo_joint_ids = [i for i, nme in enumerate(robot.joint_names) if not nme.startswith("passive_")]
    g = robot.data.projected_gravity_b
    down = -g[:, 2] < TEACHER_DOWN_COS
    vmax = robot.data.joint_vel[:, env._servo_joint_ids].abs().amax(dim=1)
    return (down & (vmax < STILL_DOWN_RAD_S)).float()


def _down_lock(cfg: ManagerBasedRlEnvCfg) -> None:
    cfg.events["trunk_lock"] = EventTermCfg(func=trunk_lock_step, mode="step")
    cfg.rewards["still_while_down"] = RewardTermCfg(func=still_while_down, weight=STILL_DOWN_WEIGHT)


# 2026-12-26 02:00, walk4d (from walk4 4250; the walk5-11 line set aside). Why our policies get up in sim and not on
# the duck while Pollen's / HF's do at the same P5/D0: lying down, our targets sit 1-4 deg from the joints (median),
# theirs 13-43 deg, so their servos push near full torque and ours barely (walk10 at P7 got over at once). In sim the
# BAM servo pushes at any error; the real one does nothing for a few degrees under load. So: a servo dead band in sim
# (1-4 deg, per env and joint), the action-rate costs only while upright (a big fast move while down is free), plus the
# trunk lock and the lying-still cost from walk11.
DEADBAND_DEG = (1.0, 4.0)


def randomize_deadband(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, deg: tuple[float, float] = DEADBAND_DEG) -> None:
    from mjlab_microduck.actuator.feetech_bam import FeetechBamActuator
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    ids = env_ids.to(env.device, dtype=torch.long)
    lo, hi = math.radians(deg[0]), math.radians(deg[1])
    for act in env.scene["robot"].actuators:
        if isinstance(act, FeetechBamActuator):
            act.deadband[ids] = lo + (hi - lo) * torch.rand(len(ids), act.deadband.shape[1], device=env.device)


def _gated_upright(func):
    def f(env, **kw):
        return func(env, **kw) * upright_gate(env)
    f.__name__ = getattr(func, "__name__", "f") + "_upright"
    return f


def _servo_deadband(cfg: ManagerBasedRlEnvCfg) -> None:
    cfg.events["servo_deadband"] = EventTermCfg(func=randomize_deadband, mode="reset")
    for k in ("action_rate_l2", "joint_torque_rate_l2"):  # head_action_rate is already upright_gated
        t = cfg.rewards.get(k)
        if t is not None and t.func is not upright_gated:
            cfg.rewards[k] = replace(t, func=upright_gated, params={**t.params, "inner": t.func})


# 2026-12-26 03:40, walk4e (from walk4dlag). walk4dlag on the duck: 1 of 6 face-up tries up; the other 5 rolled onto
# back-and-side (g ~ [-0.45, 0.69, 0.57]) and froze there, targets ~1 deg from the joints (the ONNX on the recorded obs
# gives the same targets: a fixed point). In sim that pose with those targets held rolls fully onto the side in 0.5 s,
# so the sim never shows the still pose and the policy never learnt to leave it. So: the trunk lock on any down pose,
# more often, longer and again after release; a cost for keeping still while not upright (tilt > 30 deg), and a cost
# for weak commands then: the larger half of |target - joint| must reach 35 deg (user: "tầm 35-42 độ"); dead band 2-8 deg.
WEAK_CMD_RAD = math.radians(35.0)
WEAK_CMD_WEIGHT = -4.0
NOT_UPRIGHT_COS = 0.866
STILL_TRUNK_RAD_S = 0.6
STILL_NOTUP_WEIGHT = -5.0


def _servo_ids(env: ManagerBasedRlEnv) -> list[int]:
    if not hasattr(env, "_servo_joint_ids"):
        env._servo_joint_ids = [i for i, nme in enumerate(env.scene["robot"].joint_names) if not nme.startswith("passive_")]
    return env._servo_joint_ids


def _still_not_upright_mask(env: ManagerBasedRlEnv) -> torch.Tensor:
    robot = env.scene["robot"]
    notup = -robot.data.projected_gravity_b[:, 2] < NOT_UPRIGHT_COS
    return notup & (robot.data.root_link_ang_vel_b.norm(dim=1) < STILL_TRUNK_RAD_S)


def still_not_upright(env: ManagerBasedRlEnv) -> torch.Tensor:
    """1 while tilted > 30 deg, the trunk slow and every servo joint still."""
    vmax = env.scene["robot"].data.joint_vel[:, _servo_ids(env)].abs().amax(dim=1)
    return (_still_not_upright_mask(env) & (vmax < STILL_DOWN_RAD_S)).float()


def weak_cmd_not_upright(env: ManagerBasedRlEnv, deg: float = 35.0) -> torch.Tensor:
    """While tilted > 30 deg with the trunk slow: how far the larger half of |target - joint| falls short of 35 deg (0..1)."""
    robot = env.scene["robot"]
    ids = _servo_ids(env)
    e = (robot.data.joint_pos_target[:, ids] - robot.data.joint_pos[:, ids]).abs()
    top = e.topk(max(1, e.shape[1] // 2), dim=1).values.mean(dim=1)
    want = math.radians(deg)
    short = torch.clamp(want - torch.nan_to_num(top), min=0.0) / want
    return short * _still_not_upright_mask(env).float()


def _walk4e(cfg: ManagerBasedRlEnvCfg, level: int = 1) -> None:
    """level 1: 35 deg, weight -4, dead band 2-8 deg; level 2: 42 deg, weight -8, dead band 3-10 deg."""
    cfg.events["trunk_lock"] = EventTermCfg(func=trunk_lock_step, mode="step",
                                            params={"prob": 0.9, "secs": (1.0, 4.0), "rearm": 0.5, "back_only": False})
    cfg.rewards.pop("still_while_down", None)
    cfg.rewards["still_not_upright"] = RewardTermCfg(func=still_not_upright, weight=STILL_NOTUP_WEIGHT)
    strong = level >= 2
    cfg.rewards["weak_cmd_not_upright"] = RewardTermCfg(func=weak_cmd_not_upright, weight=-8.0 if strong else WEAK_CMD_WEIGHT,
                                                        params={"deg": 42.0 if strong else 35.0})
    cfg.events["servo_deadband"] = EventTermCfg(func=randomize_deadband, mode="reset",
                                                params={"deg": (3.0, 10.0) if strong else (2.0, 8.0)})


# 2026-12-26 12:45, walk4f (from walk4e 9749). walk4e/4e2 get up from the back on the duck but shake standing (walk4e2
# 30 deg/s median, 75 rms). The replica walk (Pollen microduck_rl velstand 9599, HD-1910, P5, same 61 obs and HOME)
# stood dead still on this duck (stock_ours_2: 0.4 deg/s median), as did Yanke01. User: "pollen đứng sao ko train theo
# nó". So the replica is the teacher while upright and told to stand still: pay exp(-mean sq (a - a_replica) / std^2).
STAND_TEACHER_ONNX = Path(__file__).parent / "data" / "replica_walk_9599_policy.onnx"
STAND_TEACHER_STD = 0.15
STAND_TEACHER_WEIGHT = 4.0


def stand_teacher(env: ManagerBasedRlEnv) -> torch.Tensor:
    if not hasattr(env, "_stand_teacher"):
        env._stand_teacher = _OnnxMlp(STAND_TEACHER_ONNX).to(env.device).eval()
    obs = env.obs_buf.get("actor") if isinstance(env.obs_buf, dict) else None
    if obs is None:
        return torch.zeros(env.num_envs, device=env.device)
    with torch.no_grad():
        a_t = env._stand_teacher(obs)
    a = env.action_manager.action
    cmd = env.command_manager.get_command("twist")
    still = (cmd[:, :3].abs().amax(dim=1) < STILL_CMD).float()
    pay = torch.exp(-(a - a_t).square().mean(dim=1) / STAND_TEACHER_STD ** 2)
    return pay * still * upright_gate(env)


def _stand_teacher(cfg: ManagerBasedRlEnvCfg) -> None:
    cfg.rewards["stand_teacher"] = RewardTermCfg(func=stand_teacher, weight=STAND_TEACHER_WEIGHT)


# 2026-12-26 13:20, walk4g (from walk4e2 9749, with the walk4f stand teacher). User, watching face-up get-ups: the head
# is fine, the legs do not swing hard enough nor reach out fully, so there is too little moment to roll over. Real
# face-up logs: hip pitch swings over -65..+28 deg and knee -16..+79 deg of their +-90. The sim duck rolls over far
# too easily, so it never had to. A cradle that resists the roll off the settled pose, stronger (0.3-0.8 N m, gravity
# rolls the duck with ~0.2) and held for longer (70 deg), in 80 % of episodes: only a full, hard leg swing gets over.
# 13:30: the cradle only engages once the trunk has settled (< 0.6 rad/s), and a policy that keeps moving never lets it
# (walk4e2 got up 98 % from the real stuck poses even at 1 N m). So instead a drag on the trunk's rotation, on whenever
# it is down and on its back half: -min(cap, k |w|) w/|w|, the cap reached at 1 rad/s. Rolling over then costs work.
ROLL_DRAG_FULL_RAD_S = 1.0


def roll_drag_step(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, torque: tuple[float, float] = (0.2, 0.5),
                   prob: float = 0.8) -> None:
    robot = env.scene["robot"]
    n, dev = env.num_envs, env.device
    if not hasattr(env, "_drag_cap"):
        env._drag_cap = torch.zeros(n, device=dev)
        env._drag_body = robot.find_bodies("trunk_base")[0]
    fresh = env.episode_length_buf <= 1
    if fresh.any():
        k = fresh.nonzero()[:, 0]
        lo, hi = torque
        env._drag_cap[k] = (lo + (hi - lo) * torch.rand(len(k), device=dev)) * (torch.rand(len(k), device=dev) < prob)
    g = robot.data.projected_gravity_b
    on = (-g[:, 2] < TEACHER_DOWN_COS) & (g[:, 0] < -0.3) & (env._drag_cap > 0)
    w = robot.data.root_link_ang_vel_b
    wn = w.norm(dim=1, keepdim=True).clamp(min=1e-6)
    mag = torch.minimum(env._drag_cap[:, None], env._drag_cap[:, None] * wn / ROLL_DRAG_FULL_RAD_S)
    tb = -mag * w / wn * on[:, None]
    tw = _qrot(robot.data.root_link_quat_w, tb)
    nb = len(env._drag_body)
    robot.write_external_wrench_to_sim(torch.zeros(n, nb, 3, device=dev), tw[:, None, :].expand(n, nb, 3).contiguous(),
                                       body_ids=env._drag_body)


def _walk4g(cfg: ManagerBasedRlEnvCfg, torque: tuple[float, float] = (0.3, 0.8)) -> None:
    cfg.events["roll_drag"] = EventTermCfg(func=roll_drag_step, mode="step", params={"torque": torque, "prob": 0.8})


# 2026-12-26 14:30, walk5p (from walk5 5500; user: walk5 is the best of ours). Our policies shake standing still while
# Pollen's replica walk and Yanke01 (same servo file hd1910_m6, P5, 50 Hz, HOME, obs) stand dead still on this duck.
# Their training (replica contract) vs walk5: action rate -1.0 whenever upright (ours -0.1/-0.2), servo acceleration
# spike and stall costs (ours none), 25 % standing envs from the start (ours ramped from 2 %, and mixed commands), and
# milder randomization (push +-0.3 m/s, foot friction 0.7-1.3, encoder bias +-1.5 deg; Pollen +-0.9). Those, Pollen's way: the
# smoothness costs drop to 0.1 when the trunk tilts past 40 deg, so the get-up keeps its free whip.
POLLEN_GATE_DEG = 40.0
POLLEN_FALLEN_SCALE = 0.1


def _pollen_tilt_scale(env: ManagerBasedRlEnv) -> torch.Tensor:
    up = -env.scene["robot"].data.projected_gravity_b[:, 2] > math.cos(math.radians(POLLEN_GATE_DEG))
    return torch.where(up, 1.0, POLLEN_FALLEN_SCALE)


def action_rate_fallen_scaled(env: ManagerBasedRlEnv) -> torch.Tensor:
    from mjlab.envs.mdp.rewards import action_rate_l2
    return action_rate_l2(env) * _pollen_tilt_scale(env)


def joint_torque_rate_fallen_scaled(env: ManagerBasedRlEnv) -> torch.Tensor:
    from .mdp import joint_torque_rate_l2
    return joint_torque_rate_l2(env) * _pollen_tilt_scale(env)


def servo_acc_spike(env: ManagerBasedRlEnv, acc_thresh: float = 300.0) -> torch.Tensor:
    """Sum over servo joints of how far |joint acceleration| (rad/s^2, from the step's velocity change) exceeds acc_thresh."""
    v = env.scene["robot"].data.joint_vel[:, _servo_ids(env)]
    if not hasattr(env, "_acc_prev_v"):
        env._acc_prev_v = v.clone()
    fresh = env.episode_length_buf <= 1
    env._acc_prev_v[fresh] = v[fresh]
    acc = (v - env._acc_prev_v) / env.step_dt
    env._acc_prev_v = v.clone()
    return torch.clamp(acc.abs() - acc_thresh, min=0.0).sum(dim=1) * _pollen_tilt_scale(env)


def servo_stall(env: ManagerBasedRlEnv, torque_thresh: float = 0.4, vel_thresh: float = 0.5) -> torch.Tensor:
    """Sum of |torque| over servos pushing more than torque_thresh N m while turning slower than vel_thresh rad/s."""
    robot = env.scene["robot"]
    tau = robot.data.actuator_force.abs()
    v = robot.data.joint_vel[:, _servo_ids(env)].abs()
    stall = (tau > torque_thresh) & (v < vel_thresh)
    return (tau * stall).sum(dim=1) * _pollen_tilt_scale(env)


def _pollen_like(cfg: ManagerBasedRlEnvCfg) -> None:
    cfg.rewards["action_rate_l2"] = RewardTermCfg(func=action_rate_fallen_scaled, weight=-1.0)
    if "joint_torque_rate_l2" in cfg.rewards:
        cfg.rewards["joint_torque_rate_l2"] = RewardTermCfg(func=joint_torque_rate_fallen_scaled,
                                                            weight=cfg.rewards["joint_torque_rate_l2"].weight)
    cfg.rewards["servo_acc_spike"] = RewardTermCfg(func=servo_acc_spike, weight=-0.001, params={"acc_thresh": 300.0})
    cfg.rewards["servo_stall"] = RewardTermCfg(func=servo_stall, weight=-0.05, params={"torque_thresh": 0.4, "vel_thresh": 0.5})
    if "action_rate_weight" in cfg.curriculum:
        c = cfg.curriculum["action_rate_weight"]
        cfg.curriculum["action_rate_weight"] = replace(c, params={**c.params, "weight_stages": [{"step": 0, "weight": -1.0}]})
    if "standing_envs" in cfg.curriculum:
        c = cfg.curriculum["standing_envs"]
        cfg.curriculum["standing_envs"] = replace(c, params={**c.params, "standing_stages": [{"step": 0, "rel_standing_envs": 0.25}]})
    cfg.commands["twist"].rel_standing_envs = 0.25
    if "mixed_twist" in cfg.events:
        e = cfg.events["mixed_twist"]
        cfg.events["mixed_twist"] = replace(e, params={**e.params, "stand_prob": 0.25})
    if "push_robot" in cfg.events:
        e = cfg.events["push_robot"]
        cfg.events["push_robot"] = replace(e, params={**e.params, "velocity_range": {"x": (-0.3, 0.3), "y": (-0.3, 0.3)}})
    if "foot_friction" in cfg.events:
        e = cfg.events["foot_friction"]
        cfg.events["foot_friction"] = replace(e, params={**e.params, "ranges": (0.7, 1.3)})
    if "encoder_bias" in cfg.events:
        e = cfg.events["encoder_bias"]
        cfg.events["encoder_bias"] = replace(e, params={**e.params, "bias_range": (-math.radians(1.5), math.radians(1.5))})  # user: 1.5 deg (Pollen 0.9, walk5 2.9)


# 2026-12-26 15:40, walk5q (from walk5p). walk5p stands still on the duck (user: "ko lắc, ngon lắm") but walking it
# whips the neck: commands -81..35 deg (sd 22) against walk5's sd 8, while in sim the neck barely moves (sd 1.8): a
# balance reflex (pushes in training) set off by the real duck's pitch swings. User: head a bit higher, and charge
# head shaking while moving; keep the backward walk as it is.
HEAD_UP_TARGET_RAD = 0.3491 + math.radians(5.0)   # neck at HOME + 5 deg
HEAD_UP_STD = 0.08
HEAD_UP_WEIGHT = 2.0
HEAD_SHAKE_WEIGHT = -0.1
_HEAD_NAMES = ("neck_pitch", "head_pitch", "head_yaw", "head_roll")


def head_up_reward(env: ManagerBasedRlEnv) -> torch.Tensor:
    robot = env.scene["robot"]
    j = robot.joint_names.index("neck_pitch")
    err = robot.data.joint_pos[:, j] - HEAD_UP_TARGET_RAD
    return torch.exp(-err.square() / HEAD_UP_STD ** 2) * upright_gate(env)


def head_shake_moving(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Sum of squared neck/head joint velocities while upright and told to move."""
    robot = env.scene["robot"]
    if not hasattr(env, "_head_joint_ids"):
        env._head_joint_ids = [robot.joint_names.index(n) for n in _HEAD_NAMES]
    cmd = env.command_manager.get_command("twist")
    moving = (cmd[:, :3].abs().amax(dim=1) >= STILL_CMD).float()
    return robot.data.joint_vel[:, env._head_joint_ids].square().sum(dim=1) * moving * upright_gate(env)


def _walk5q(cfg: ManagerBasedRlEnvCfg) -> None:
    cfg.rewards.pop("neck_high", None)
    cfg.rewards["head_up"] = RewardTermCfg(func=head_up_reward, weight=HEAD_UP_WEIGHT)
    cfg.rewards["head_shake_moving"] = RewardTermCfg(func=head_shake_moving, weight=HEAD_SHAKE_WEIGHT)


# 2026-12-26 17:00, walk5y (from walk5q). Yanke01 (HF duckyduck369 velstand-Yanke01, HD-1910, trained at kp_fw 5 with
# servo model m6 and no D, as our sim) got the real duck up from flat on its back 3 of 3 times in 1.1-1.3 s
# (yanke01_st_1), where none of ours ever has. User: learn its get-up only, its reactions upright are harsh. So
# Yanke01 teaches while the duck is down, on the same observation. Its HOME differs from ours (neck 0.569, hip pitch
# 0.428): its joint and last-action observations are shifted by HOME - HOME_Y, its head/body commands are 0 (trained
# so), and its target HOME_Y + a is compared with ours HOME + a in joint space. Checked against robotd on the real duck
# (yanke01_st_1, stand_test rows): HOME_Y + a reproduces robotd's targets within 1 deg per joint.
YANKE_TEACHER_ONNX = Path(__file__).parent / "data" / "yanke01_policy.onnx"
YANKE_HOME = (0.0, -0.087, -0.428, -0.005, 0.453, 0.569, 0.349, 0.0, 0.0, 0.0, 0.087, 0.428, 0.005, -0.453)
# 17:00: at 3.0 / 0.4 the term was 0.003 per episode (the duck is down ~3 % of the time and gets up in sim anyway),
# and walk5y 8300 lay exactly like walk5q (|tgt-q| down median 10 deg, Yanke's real ~30). Ten times the weight and a
# wider std so far-off actions still feel the pull.
# 17:10: as a pay, 30 made lying down worth more than standing: walk5y2 8500 froze on its back (0 % up from every
# pose, 6.7 s frozen) and fell walking. So it is a cost now: (1 - pay) while down, weight -10. Being down never pays,
# getting up fast still does, and while down the way out is Yanke's.
YANKE_TEACHER_STD = 0.6
YANKE_TEACHER_WEIGHT = -10.0


def yanke_teacher(env: ManagerBasedRlEnv) -> torch.Tensor:
    if not hasattr(env, "_yanke_teacher"):
        env._yanke_teacher = _OnnxMlp(YANKE_TEACHER_ONNX).to(env.device).eval()
        robot = env.scene["robot"]
        ids = _servo_ids(env)
        home = robot.data.default_joint_pos[0, ids]
        env._yanke_home = torch.tensor(YANKE_HOME, device=env.device)
        env._yanke_shift = home - env._yanke_home
        env._yanke_ours_home = home
    obs = env.obs_buf.get("actor") if isinstance(env.obs_buf, dict) else None
    if obs is None:
        return torch.zeros(env.num_envs, device=env.device)
    o = obs.clone()
    o[:, 6:20] += env._yanke_shift
    o[:, 34:48] += env._yanke_shift
    o[:, 51:61] = 0.0
    with torch.no_grad():
        a_t = env._yanke_teacher(o)
    tgt_t = env._yanke_home + a_t
    tgt = env._yanke_ours_home + env.action_manager.action
    pay = torch.exp(-(tgt - tgt_t).square().mean(dim=1) / YANKE_TEACHER_STD ** 2)
    return (1.0 - pay) * _down(env).float()


def _yanke_teacher_cfg(cfg: ManagerBasedRlEnvCfg) -> None:
    cfg.rewards["yanke_teacher"] = RewardTermCfg(func=yanke_teacher, weight=YANKE_TEACHER_WEIGHT)
    cfg.rewards.pop("getup_teacher", None)
    if "real_pose_init" in cfg.events:
        cfg.events["real_pose_init"].params = {**(cfg.events["real_pose_init"].params or {}), "prob": 0.5}



# 2026-12-26 23:10, walk6y (from walk5q 8000; user: "thầy yanke dạy getup vs walk, còn model vẫn giống chúng ta").
# walk5y3 (teacher as a cost only while down) learnt to crouch knock-kneed so as to fall less (knees 7 deg at 8550,
# 36-42 at 9450) and never got up on the real duck. Now Yanke teaches everywhere, as a pay: legs always, head joints
# only while down (upright, our head follows the head command, Yanke's never saw one). Paid in every state, being down
# is never worth more than standing, and nothing pays avoiding falls in itself. No straight-drift cost (user: walk5q
# walks fine, do not force dead-straight walking).
YANKE_IMITATE_STD = 0.5
YANKE_IMITATE_WEIGHT = 5.0
_LEG_P = (0, 1, 2, 3, 4, 9, 10, 11, 12, 13)
_HEAD_P = (5, 6, 7, 8)


def yanke_imitate(env: ManagerBasedRlEnv) -> torch.Tensor:
    yanke_teacher(env)  # builds the teacher on first call
    obs = env.obs_buf.get("actor") if isinstance(env.obs_buf, dict) else None
    if obs is None:
        return torch.zeros(env.num_envs, device=env.device)
    o = obs.clone()
    o[:, 6:20] += env._yanke_shift
    o[:, 34:48] += env._yanke_shift
    o[:, 51:61] = 0.0
    with torch.no_grad():
        tgt_t = env._yanke_home + env._yanke_teacher(o)
    err = (env._yanke_ours_home + env.action_manager.action - tgt_t).square()
    down = _down(env).float()
    leg = err[:, list(_LEG_P)].sum(dim=1)
    head = err[:, list(_HEAD_P)].sum(dim=1)
    mse = (leg + down * head) / (len(_LEG_P) + down * len(_HEAD_P))
    pay = torch.exp(-mse / YANKE_IMITATE_STD ** 2)
    if getattr(env, "_run_neutral", False):
        running = env.command_manager.get_command("twist")[:, 0] > FIXED_VX + 0.05
        pay = torch.where(running & (down < 0.5), torch.ones_like(pay), pay)
    return pay


def _yanke_full(cfg: ManagerBasedRlEnvCfg) -> None:
    cfg.rewards["yanke_imitate"] = RewardTermCfg(func=yanke_imitate, weight=YANKE_IMITATE_WEIGHT)
    cfg.rewards.pop("yanke_teacher", None)
    cfg.rewards.pop("getup_teacher", None)
    cfg.rewards.pop("straight_drift", None)
    if "real_pose_init" in cfg.events:
        cfg.events["real_pose_init"].params = {**(cfg.events["real_pose_init"].params or {}), "prob": 0.5}


# 2026-12-26 23:30: the sim's legs went through the floor. Only the thin shin (9 mm), the hip bracket, the soles,
# the shells, the battery and the head shells collided; the thighs (upper_leg, 29x53x65 mm with two servos, 58 g),
# the hip yaw/roll blocks, the ankle servo housings, the knee servo and the neck were visual only. On its back-side
# the real duck lies on a thigh and stays (walk5q 8000 stuck 5-6 s, user: "tư thế lưng nghiêng mắc cái chân nên nó
# kẹt thật"), the sim one rolled through it (walk5q 100 % up in 0.6 s, Yanke, who flips over its head, 25 %).
# These geoms now touch the floor only (contype 0, conaffinity 4; the floor gets bit 4), so walking and the
# self-collision term are as before. No mass: the bodies keep their inertials.
LIMB_FLOOR_MESHES = {
    "upper_leg_left": ("upper_leg_left", "xl330"), "upper_leg_right": ("upper_leg_right", "xl330"),
    "yaw2roll": ("yaw2roll", "xl330"), "bearing_roll": ("yaw2roll", "xl330"),
    # 22:30: not the ankle housings (6 mm above the sole standing) nor the shin servo (10 mm): walking, they scraped
    # the floor (walk5q 8000 upright 78-94 % walking, 100 % before) and their sizes are the XL330 model's, not the
    # HD-1910's. The thighs and hip blocks (47+ mm up standing) are what the real duck lies on.
    "neck": ("xl330",), "yaw_roll_motion": ("yaw_roll_motion", "xl330"), "neck_pitch": ("neck_pitch",),
}


def add_limb_floor_contacts(spec) -> None:
    import mujoco as _mj
    added = 0
    for b in spec.bodies:
        short = b.name.split("/")[-1]
        want = LIMB_FLOOR_MESHES.get(short)
        _only = os.environ.get("MICRODUCK_LIMB_ONLY")  # debug: comma list of body names
        if _only and short not in _only.split(","):
            continue
        if not want or not b.name.startswith("robot/"):
            continue
        for g in list(b.geoms):
            mesh = (g.meshname or "").split("/")[-1]
            if g.type != _mj.mjtGeom.mjGEOM_MESH or mesh not in want or g.contype or g.conaffinity:
                continue
            c = b.add_geom()
            c.type = _mj.mjtGeom.mjGEOM_MESH
            c.meshname = g.meshname
            c.pos = g.pos
            c.quat = g.quat
            c.contype = 0
            c.conaffinity = 4  # bit 4: only the floor has it (the power support geom has contype 2: it hit the thighs)
            c.condim = 3
            c.friction = [1.0, 0.005, 0.0001]
            c.group = 3
            c.mass = 0.0
            c.density = 0.0
            added += 1
    floor = 0
    for g in spec.geoms:
        if g.type == _mj.mjtGeom.mjGEOM_PLANE or (g.name or "") == "terrain":
            g.contype = int(g.contype) | 4
            floor += 1
    if (added < 12 and not os.environ.get("MICRODUCK_LIMB_ONLY")) or floor < 1:
        raise ValueError(f"limb floor contacts: added {added} geoms, floor geoms {floor}")


def _limb_floor(cfg: ManagerBasedRlEnvCfg) -> None:
    prev = cfg.scene.spec_fn

    def fn(spec, _prev=prev):
        if _prev is not None:
            _prev(spec)
        add_limb_floor_contacts(spec)

    cfg.scene.spec_fn = fn
    # lying down, many more geoms touch the floor (mesh-plane gives up to 4 contacts each)
    if getattr(cfg.sim, "nconmax", None) is not None:
        cfg.sim.nconmax = max(int(cfg.sim.nconmax), 96)

# 2026-12-26 18:00, walk5y also: one speed (user: "đi bộ nên theo 1 vận tốc thôi, sẽ làm vịt di chuyển êm hơn", the
# web's speed scale is not nice). The web (our Di chuyển tab) now sends only these: forward / back FIXED_VX m/s, turn
# FIXED_WZ rad/s (the web at 100 %: padd limits 0.3 m/s, 1.5 rad/s), never sideways, never mixed. Training draws only from that set, at reset and every 3-8 s, and
# mjlab's own resampling is off.
FIXED_VX = 0.3
FIXED_WZ = 1.5
FIXED_PROBS = (0.25, 0.25, 0.2, 0.15, 0.15)  # stand, forward, back, turn left, turn right


# 2026-12-27 02:50, walk6r (user: "setup tiếp cho t chạy, vận tốc nào đó cao hơn nhưng cố định 1 vận tốc"): one more
# command in the set, forward at RUN_VX (the web's run button). No teacher runs: Yanke01 at 0.5 m/s made 0.27 m/s and
# fell 48 % in our sim, so while told to run and upright, yanke_imitate pays in full (neutral), it teaches only down.
RUN_VX = 0.5
RUN_PROBS = (0.2, 0.2, 0.15, 0.1, 0.1, 0.25)  # stand, forward, back, turn left, turn right, run


def _twist_table(dev, run_vx: float = 0.0, probs: tuple[float, ...] | None = None,
                 back_vx: float = FIXED_VX, wz: float = FIXED_WZ, half_turn: bool = False):
    rows = [[0.0, 0.0, 0.0], [FIXED_VX, 0.0, 0.0], [-back_vx, 0.0, 0.0], [0.0, 0.0, wz], [0.0, 0.0, -wz]]
    if run_vx > 0:
        rows.append([run_vx, 0.0, 0.0])
    if half_turn:
        rows += [[0.0, 0.0, wz / 2], [0.0, 0.0, -wz / 2]]
    if probs is None:
        probs = RUN_PROBS if run_vx > 0 else FIXED_PROBS
    return torch.tensor(rows, device=dev), torch.tensor(probs, device=dev)


def fixed_twist(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, run_vx: float = 0.0,
                probs: tuple[float, ...] | None = None, back_vx: float = FIXED_VX, wz: float = FIXED_WZ,
                half_turn: bool = False) -> None:
    term = env.command_manager.get_term("twist")
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    n = len(env_ids)
    if n == 0:
        return
    dev = env.device
    table, p = _twist_table(dev, run_vx, probs, back_vx, wz, half_turn)
    k = torch.multinomial(p, n, replacement=True)
    cmd = table[k]
    term.vel_command_b[env_ids] = cmd
    term.vel_command_w[env_ids] = cmd
    term.is_standing_env[env_ids] = k == 0
    if hasattr(term, "is_world_env"):
        term.is_world_env[env_ids] = False
    if hasattr(term, "is_heading_env"):
        term.is_heading_env[env_ids] = False


def fixed_twist_keep(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, run_vx: float = 0.0,
                     probs: tuple[float, ...] | None = None, back_vx: float = FIXED_VX, wz: float = FIXED_WZ,
                     half_turn: bool = False) -> None:
    """Every step: an env whose command is not one of the set (mjlab's reset draws its own) gets one from the set."""
    cmd = env.command_manager.get_term("twist").vel_command_b[:, :3]
    table, _ = _twist_table(env.device, run_vx, probs, back_vx, wz, half_turn)
    ok = ((cmd[:, None, :] - table[None]).abs().amax(dim=2) < 1e-4).any(dim=1)
    bad = (~ok).nonzero()[:, 0]
    if len(bad):
        fixed_twist(env, bad, run_vx, probs, back_vx, wz, half_turn)


# User: "phạt khi đi thẳng mà bị lệch". Told to walk straight (forward or back, no turn): the trunk's yaw rate and
# sideways speed cost, upright only. 0.3 rad/s of yaw or 0.1 m/s sideways costs 1 (before the weight).
DRIFT_WZ = 0.3
DRIFT_VY = 0.1
DRIFT_WEIGHT = -1.0


def straight_drift(env: ManagerBasedRlEnv) -> torch.Tensor:
    robot = env.scene["robot"]
    cmd = env.command_manager.get_command("twist")
    straight = (cmd[:, 0].abs() > 0.05) & (cmd[:, 2].abs() < 0.05)
    wz = robot.data.root_link_ang_vel_b[:, 2]
    vy = robot.data.root_link_lin_vel_b[:, 1]
    cost = (wz / DRIFT_WZ).square() + (vy / DRIFT_VY).square()
    return torch.nan_to_num(cost).clamp(max=10.0) * straight.float() * upright_gate(env)


def _set_run_neutral(env: ManagerBasedRlEnv, env_ids) -> None:
    env._run_neutral = True


# 2026-12-27 14:10 walk6r2 (user: "train cho nó chạy nhanh hơn nữa đc k"). walk6r at RUN_VX 0.5 ran 0.32 m/s in sim: the
# tracking bell (std 0.15) gives almost no pull that far below the command. Run command 0.6 (the web/contract ceiling),
# a linear reward on forward speed while told to run (min(vx, cmd)/cmd, upright), leg jerk cost x0.25 while running.
RUN_FAST_VX = 0.6
RUN_FAST_WEIGHT = 3.0
RUN_FAST_JERK_SCALE = 0.25


def run_progress(env: ManagerBasedRlEnv) -> torch.Tensor:
    cmd = env.command_manager.get_command("twist")
    run = cmd[:, 0] > FIXED_VX + 0.05
    vx = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    r = torch.clamp(vx, min=0.0) / cmd[:, 0].clamp(min=0.1)
    return torch.nan_to_num(r).clamp(max=1.0) * run.float() * upright_gate(env)


def _run_fast(cfg: ManagerBasedRlEnvCfg) -> None:
    """After _run_speed and _even_legs."""
    cfg.events["fixed_twist"].params = {"run_vx": RUN_FAST_VX}
    cfg.events["fixed_twist_keep"].params = {"run_vx": RUN_FAST_VX}
    cfg.rewards["run_progress"] = RewardTermCfg(func=run_progress, weight=RUN_FAST_WEIGHT)
    if "leg_jerk" in cfg.rewards:
        cfg.rewards["leg_jerk"].params = {"run_scale": RUN_FAST_JERK_SCALE}


# 2026-12-27 18:00 walk6r3 (user: "vận tốc ko cần sát quá, quan trọng pose chạy ok, với ko vấp nhiều"). On the real duck
# walk6r2 14997 ran (0.6 cmd) with ~20 forward stumbles a minute and 2 falls: the trunk pitched nose-down (g_x 0.1 -> 0.9
# in 0.3 s) after a toe caught, knee target-vs-real ~40 deg while running (25 walking), targets swinging 80-110 deg in
# 0.1 s. So while running: leg jerk cost back to x0.6, feet lifted to 3.5 cm while they swing, a cost on leaning nose-down
# past ~6 deg, and the speed pay halved (speed is not the point).
RUN_CALM_JERK_SCALE = 0.6
RUN_CALM_PROGRESS_WEIGHT = 1.5
RUN_CLEAR_HEIGHT = 0.035
RUN_CLEAR_WEIGHT = -4.0
RUN_LEAN_GX = 0.1
RUN_LEAN_WEIGHT = -20.0


def _running(env: ManagerBasedRlEnv) -> torch.Tensor:
    return (env.command_manager.get_command("twist")[:, 0] > FIXED_VX + 0.05).float()


def run_clearance(env: ManagerBasedRlEnv) -> torch.Tensor:
    robot = env.scene["robot"]
    if not hasattr(env, "_run_feet_ids"):
        env._run_feet_ids = [robot.site_names.index(n) for n in ("left_foot", "right_foot")]
    h = env.scene["foot_height_scan"].data.heights
    v = robot.data.site_lin_vel_w[:, env._run_feet_ids, :2].norm(dim=-1)
    cost = (torch.clamp(RUN_CLEAR_HEIGHT - h, min=0.0) * v).sum(dim=1)
    return torch.nan_to_num(cost) * _running(env) * upright_gate(env)


def run_lean(env: ManagerBasedRlEnv) -> torch.Tensor:
    gx = env.scene["robot"].data.projected_gravity_b[:, 0]
    return torch.nan_to_num(torch.clamp(gx - RUN_LEAN_GX, min=0.0).square()) * _running(env) * upright_gate(env)


def _run_calm(cfg: ManagerBasedRlEnvCfg) -> None:
    """After _run_fast."""
    cfg.rewards["leg_jerk"].params = {"run_scale": RUN_CALM_JERK_SCALE}
    cfg.rewards["run_progress"].weight = RUN_CALM_PROGRESS_WEIGHT
    cfg.rewards["run_clearance"] = RewardTermCfg(func=run_clearance, weight=RUN_CLEAR_WEIGHT)
    cfg.rewards["run_lean"] = RewardTermCfg(func=run_lean, weight=RUN_LEAN_WEIGHT)


# 2026-12-29 00:40 walk7h (user: "cho đứng mà đầu vẫn di chuyển, tức là cho đứng ở mọi tư thế đầu"). Follow turns the head
# while the duck stands; walk6r3 does not: its head_pose_range curriculum restarts at +-0.07 rad yaw on every resume and only
# reaches the full range in a run's last iterations, and the shipped contract kept stage 0 (robotd clamped to it). Here the
# whole range from the start, a new head target every 1-4 s, and more standing in the command set (follow stands).
HEAD_FULL_RANGES = ((-1.1, 1.1), (-1.1, 1.1), (-1.4, 1.4), (-0.31, 0.31))  # neck pitch, head pitch, head yaw, head roll
HEAD_RESAMPLE_S = (1.0, 4.0)
HEAD_STAND_PROBS = (0.35, 0.18, 0.12, 0.08, 0.08, 0.19)  # stand, forward, back, turn left, turn right, run


def _head_anywhere(cfg: ManagerBasedRlEnvCfg) -> None:
    """After _run_speed (the run command is in the set)."""
    head = cfg.commands["head_pose"]
    head.ranges = HEAD_FULL_RANGES
    head.resampling_time_range = HEAD_RESAMPLE_S
    if "head_pose_range" in cfg.curriculum:
        c = cfg.curriculum["head_pose_range"]
        cfg.curriculum["head_pose_range"] = replace(c, params={**c.params, "range_stages": [{"step": 0, "ranges": HEAD_FULL_RANGES}]})
    for name in ("fixed_twist", "fixed_twist_keep"):
        cfg.events[name].params = {**cfg.events[name].params, "probs": HEAD_STAND_PROBS}


# Same evening (user: "vận tốc xoay cũng nhanh lên nha, và êm ... tới đủ nhanh r, còn xoay với lui chưa dc nhanh"; no sidestep):
# turning at 2.0 rad/s instead of 1.5, backing at 0.4 m/s instead of 0.3, forward and run unchanged, and the leg jerk cost
# 1.5x while walking (running keeps its RUN_CALM_JERK_SCALE share of the new weight, i.e. the old running cost x1.5 too).
TURN_FAST_WZ = 2.0
BACK_FAST_VX = 0.4


def _turn_back_fast(cfg: ManagerBasedRlEnvCfg) -> None:
    """After _run_speed."""
    for name in ("fixed_twist", "fixed_twist_keep"):
        cfg.events[name].params = {**cfg.events[name].params, "back_vx": BACK_FAST_VX, "wz": TURN_FAST_WZ}
    cfg.commands["twist"].ranges.ang_vel_z = (-TURN_FAST_WZ, TURN_FAST_WZ)
    cfg.rewards["leg_jerk"].weight = -0.75


# Same evening (user: "phạt cái đầu bị lắc á, t muốn cái đầu êm hơn"): with head targets jumping every 1-4 s the head must
# move, so its speed is not what to charge but the shake: the second difference of the head actions (neck, head pitch,
# yaw, roll), standing or walking, upright only, and the head action rate 1.5x. A clean glide to a new target costs little.
HEAD_ACTIONS = (5, 6, 7, 8)
HEAD_JERK_WEIGHT = -0.5
HEAD_RATE_SCALE = 1.5


def head_action_jerk(env: ManagerBasedRlEnv) -> torch.Tensor:
    idx = list(HEAD_ACTIONS)
    a = env.action_manager.action[:, idx]
    p = env.action_manager.prev_action[:, idx]
    if not hasattr(env, "_hjerk_pp"):
        env._hjerk_pp = p.clone()
    fresh = env.episode_length_buf <= 1
    env._hjerk_pp[fresh] = p[fresh]
    j = (a - 2 * p + env._hjerk_pp).square().sum(dim=1)
    env._hjerk_pp = p.clone()
    return j * upright_gate(env)


def _head_smooth(cfg: ManagerBasedRlEnvCfg, weight: float = HEAD_JERK_WEIGHT) -> None:
    cfg.rewards["head_jerk"] = RewardTermCfg(func=head_action_jerk, weight=weight)
    if "head_action_rate" in cfg.rewards:
        cfg.rewards["head_action_rate"].weight *= HEAD_RATE_SCALE



# 2026-12-29 04:40 walk7hb (overnight, after the walk7h evals): told to back at 0.4 every walk7 checkpoint backs at
# 0.21-0.25 m/s in sim (walk6r3: 0.23), so backing was no faster. Same cause as the run before walk6r2: the tracking bell
# (std 0.15) barely pulls 0.16 m/s short of the command. A linear pay on backing speed while told to back,
# min(-vx, cmd)/cmd, upright, weighted like the calm run's (1.5).
BACK_PROGRESS_WEIGHT = 1.5
# walk7hbt: and the turn at half speed (+-1.0) in the set too: told 1.0 the walk7 policies turn 0.2-0.7 rad/s, since
# they only ever saw 0 and +-2.0; a pad stick half over (or Follow's turns) asks for something in between.
HALF_TURN_PROBS = HEAD_STAND_PROBS + (0.04, 0.04)


def back_progress(env: ManagerBasedRlEnv) -> torch.Tensor:
    cmd = env.command_manager.get_command("twist")
    back = cmd[:, 0] < -0.05
    vx = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    r = torch.clamp(-vx, min=0.0) / (-cmd[:, 0]).clamp(min=0.1)
    return torch.nan_to_num(r).clamp(max=1.0) * back.float() * upright_gate(env)


def _back_fast(cfg: ManagerBasedRlEnvCfg, half_turn: bool = False) -> None:
    """After _turn_back_fast and _head_anywhere."""
    cfg.rewards["back_progress"] = RewardTermCfg(func=back_progress, weight=BACK_PROGRESS_WEIGHT)
    if half_turn:
        for name in ("fixed_twist", "fixed_twist_keep"):
            cfg.events[name].params = {**cfg.events[name].params, "probs": HALF_TURN_PROBS, "half_turn": True}


# 2026-12-29 08:30 walk7hg (user: "thiếu compensate imu đầu vs camera nên ảnh lắc vãi"): on the duck with walk7hbt the camera
# shakes with the gait while Follow walks, and the head lags its command ~280 ms. A cost on the camera body's (jaw_soft) angular
# velocity in the world, less the commanded turn, while walking and upright: the head holds its gaze against the trunk's
# sway and bob, like a bird's. Not while standing, where head targets must be moved to; a turn's own yaw rate is free.
GAZE_BODY = "jaw_soft"
GAZE_WEIGHT = -0.05


def gaze_steady(env: ManagerBasedRlEnv) -> torch.Tensor:
    robot = env.scene["robot"]
    if not hasattr(env, "_gaze_body"):
        env._gaze_body = robot.body_names.index(GAZE_BODY)
    w = robot.data.body_link_ang_vel_w[:, env._gaze_body, :].clone()
    cmd = env.command_manager.get_command("twist")
    w[:, 2] -= cmd[:, 2]
    moving = (cmd[:, 0].abs() > 0.05) | (cmd[:, 2].abs() > 0.05)
    cost = torch.nan_to_num(w.square().sum(dim=1)).clamp(max=20.0)
    return cost * moving.float() * upright_gate(env)


def _gaze(cfg: ManagerBasedRlEnvCfg, weight: float) -> None:
    cfg.rewards["gaze_steady"] = RewardTermCfg(func=gaze_steady, weight=weight)


# 2026-12-29 22:20 walk7i (user: "hay bị ngã ra trước quá", "train đầu ngước hơn tí cho đảm bảo vịt getup ok", "có thể
# trọng lượng mỏ nặng thêm vài chục gram"). Upright, the neck is paid at HOME + 12 deg (32 deg, was + 5): in the stock model
# each 5 deg takes the centre of mass 2.5 mm back, and Yanke's own HOME neck is 32.6 deg. A wider bell than HEAD_UP_STD, so
# the 7 deg step still pulls. The beak: the random head load goes from 0-80 g to 30-110 g (+30 g), further forward.
NECK_BACK_TARGET_RAD = 0.3491 + math.radians(12.0)
NECK_BACK_STD = 0.12
NECK_BACK_WEIGHT = 3.0
BEAK_EXTRA_G = (8.0, 88.0)
BEAK_FORWARD_MM = (0.0, 65.0)


def neck_back_reward(env: ManagerBasedRlEnv) -> torch.Tensor:
    robot = env.scene["robot"]
    j = robot.joint_names.index("neck_pitch")
    err = robot.data.joint_pos[:, j] - NECK_BACK_TARGET_RAD
    return torch.exp(-err.square() / NECK_BACK_STD ** 2) * upright_gate(env)


# 22:35 (user: "đầu ngửa ra một tí ... hay là cổ khép hơn 1 tí, để trọng tâm bớt dồn về phía trước ... getup thấy chúi đầu
# quá"). The real get-up (walk_follow_7hg2_1229_2.jsonl, 42.6 s): with the trunk at 67 -> 16 deg the head was told 82 deg and
# sat at 50-59 (HOME 20), the neck at 17; the head pays above all need an upright trunk, so nothing charged it. From
# RISE_TILT_DEG of trunk tilt down to standing, at any height: a head further down than HOME + RISE_SLACK, or a neck further
# forward than HOME + RISE_SLACK, costs per rad. A head or neck command that asks for it is free (Follow looks down). On its
# back the neck may still whip.
RISE_TILT_DEG = (50.0, 75.0)  # full below, nothing above
RISE_SLACK = math.radians(5.0)
RISE_HEAD_WEIGHT = -5.0


def rise_head_forward(env: ManagerBasedRlEnv) -> torch.Tensor:
    robot = env.scene["robot"]
    n, h = robot.joint_names.index("neck_pitch"), robot.joint_names.index("head_pitch")
    d = robot.data.joint_pos - robot.data.default_joint_pos
    cmd = env.command_manager.get_command("head_pose")
    low = torch.relu(d[:, h] - RISE_SLACK - cmd[:, 1].clamp(min=0.0)) + torch.relu(RISE_SLACK + cmd[:, 0].clamp(max=0.0) - d[:, n])
    tilt = torch.rad2deg(torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0)))
    s = ((RISE_TILT_DEG[1] - tilt) / (RISE_TILT_DEG[1] - RISE_TILT_DEG[0])).clamp(0.0, 1.0)
    return torch.nan_to_num(low) * s * s * (3 - 2 * s)


def _neck_back(cfg: ManagerBasedRlEnvCfg) -> None:
    """After _walk5q."""
    cfg.rewards["rise_head_forward"] = RewardTermCfg(func=rise_head_forward, weight=RISE_HEAD_WEIGHT)
    cfg.rewards["head_up"] = RewardTermCfg(func=neck_back_reward, weight=NECK_BACK_WEIGHT)
    load = cfg.events["randomize_head_load"]
    load.params = {**load.params, "extra_g": BEAK_EXTRA_G, "forward_mm": BEAK_FORWARD_MM}


# Same run: Follow's twists (user: "vịt đầu xoay ok mà thân ko xoay kịp"). walk7hg2 in sim (eval_follow_turn.py) told to turn
# on the spot at 0.2-0.6 rad/s hardly moves, 0.8 -> 0.3; the set only had 0, +-1 and +-2. FOLLOW_PROB of the draws are now
# Follow's: a turn of any speed up to FOLLOW_WZ, on the spot or while walking up to FIXED_VX.
# The tracking bell (std 0.5) gives most of its pay for standing still under a small turn, hence the linear pay.
# 22:25 (user: "xoay thì ok, mà lệnh chưa combine dc, tới lui xoay trái phải chưa kết hợp dc mượt"): the draws are mostly
# walking and turning together, forward or back; the real duck (walk_follow_7hg2_1229_2.jsonl) reached ~0.55 of the turn
# while walking, 0.9 on the spot at 2.0. A new command every 1.5-5 s, so changes on the move are practised too.
FOLLOW_PROB = 0.5
FOLLOW_MIX = (0.5, 0.3)  # forward + turn, back + turn; the rest turn on the spot
FOLLOW_WZ = (0.15, 1.5)
FOLLOW_VX = (0.08, FIXED_VX)
FOLLOW_INTERVAL_S = (1.5, 5.0)
TURN_PROGRESS_WEIGHT = 2.0


def follow_twist(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, **table) -> None:
    """fixed_twist, with FOLLOW_PROB of the draws a Follow twist. Remembers each env's draw for follow_twist_keep."""
    term = env.command_manager.get_term("twist")
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    if len(env_ids) == 0:
        return
    fixed_twist(env, env_ids, **table)
    ids = env_ids[torch.rand(len(env_ids), device=env.device) < FOLLOW_PROB]
    n = len(ids)
    if n:
        u = torch.rand(n, 4, device=env.device)
        wz = (FOLLOW_WZ[0] + (FOLLOW_WZ[1] - FOLLOW_WZ[0]) * u[:, 0]) * torch.where(u[:, 1] < 0.5, -1.0, 1.0)
        way = (u[:, 2] < FOLLOW_MIX[0]).float() - (u[:, 2] > 1.0 - FOLLOW_MIX[1]).float()
        vx = way * (FOLLOW_VX[0] + (FOLLOW_VX[1] - FOLLOW_VX[0]) * u[:, 3])
        cmd = torch.stack([vx, torch.zeros_like(vx), wz], dim=1)
        term.vel_command_b[ids] = cmd
        term.vel_command_w[ids] = cmd
        term.is_standing_env[ids] = False
    if not hasattr(env, "_follow_draw"):
        env._follow_draw = torch.full((env.num_envs, 3), float("nan"), device=env.device)
    env._follow_draw[env_ids] = term.vel_command_b[env_ids, :3]


def follow_twist_keep(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, **table) -> None:
    """Every step: an env whose command is not its own last draw (mjlab's reset draws its own) gets a new one."""
    cmd = env.command_manager.get_term("twist").vel_command_b[:, :3]
    if not hasattr(env, "_follow_draw"):
        bad = torch.arange(env.num_envs, device=env.device)
    else:
        bad = (~((cmd - env._follow_draw).abs().amax(dim=1) < 1e-4)).nonzero()[:, 0]
    if len(bad):
        follow_twist(env, bad, **table)


def turn_progress(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Told to turn: the share of the commanded yaw rate reached, linear, never more than 1, upright."""
    cmd = env.command_manager.get_command("twist")[:, 2]
    wz = env.scene["robot"].data.root_link_ang_vel_b[:, 2]
    r = torch.clamp(wz * torch.sign(cmd), min=0.0) / cmd.abs().clamp(min=0.1)
    return torch.nan_to_num(r).clamp(max=1.0) * (cmd.abs() > STILL_CMD).float() * upright_gate(env)


def _follow_turns(cfg: ManagerBasedRlEnvCfg) -> None:
    """After _back_fast: the same table, Follow's twists on top. mixed_twist's own draws only fought with the set."""
    cfg.events["fixed_twist"].func = follow_twist
    cfg.events["fixed_twist"].interval_range_s = FOLLOW_INTERVAL_S
    cfg.events["fixed_twist_keep"].func = follow_twist_keep
    cfg.events.pop("mixed_twist", None)
    cfg.rewards["turn_progress"] = RewardTermCfg(func=turn_progress, weight=TURN_PROGRESS_WEIGHT)


def _run_speed(cfg: ManagerBasedRlEnvCfg) -> None:
    """After _fixed_speed: the run command joins the set; command ranges wide enough for the deployment contract."""
    cfg.events["fixed_twist"].params = {"run_vx": RUN_VX}
    cfg.events["fixed_twist_keep"].params = {"run_vx": RUN_VX}
    cfg.commands["twist"].ranges.lin_vel_x = (-0.6, 0.6)


def _fixed_speed(cfg: ManagerBasedRlEnvCfg) -> None:
    cfg.rewards["straight_drift"] = RewardTermCfg(func=straight_drift, weight=DRIFT_WEIGHT)
    tw = cfg.commands["twist"]
    tw.resampling_time_range = (1e6, 1e6)
    tw.heading_command = False
    tw.ranges.heading = None
    tw.rel_heading_envs = 0.0
    cfg.events.pop("mixed_twist", None)
    cfg.events["fixed_twist"] = EventTermCfg(func=fixed_twist, mode="interval", interval_range_s=(3.0, 8.0))
    cfg.events["fixed_twist_keep"] = EventTermCfg(func=fixed_twist_keep, mode="step")
    cfg.curriculum.pop("standing_envs", None)


def roll_progress(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Potential min(g_x, 0): -1 lying on the back, 0 on a side, on the belly or upright. Pays rolling
    (or sitting up) off the back, charges falling onto it, pays nothing for holding a pose."""
    g = env.scene["robot"].data.projected_gravity_b
    phi = torch.clamp(torch.nan_to_num(g[:, 0]), max=0.0)
    if not hasattr(env, "_roll_phi_prev"):
        env._roll_phi_prev = phi.clone()
    fresh = env.episode_length_buf <= 1
    env._roll_phi_prev[fresh] = phi[fresh]
    d = phi - env._roll_phi_prev
    env._roll_phi_prev = phi.clone()
    return d


def _back_getup(cfg: ManagerBasedRlEnvCfg) -> None:
    ev = cfg.events["random_prone_init"]
    cfg.events["random_prone_init"] = replace(
        ev, func=prone_init_back_mix,
        params={**ev.params, "roll_max": BACK_ROLL_MAX, "joint_frac": BACK_RANDOM_JOINT_FRAC,
                "joint_span": BACK_RANDOM_JOINT_SPAN},
    )
    cfg.rewards["roll_progress"] = RewardTermCfg(func=roll_progress, weight=ROLL_PROGRESS_WEIGHT)


def _front_step(cfg: ManagerBasedRlEnvCfg) -> None:
    cfg.rewards.pop("neck_low", None)
    cfg.rewards["neck_low_any"] = RewardTermCfg(func=neck_low_any, weight=NECK_LOW_ANY_WEIGHT)
    cfg.rewards["feet_splay"] = RewardTermCfg(func=feet_splay, weight=FEET_SPLAY_WEIGHT)
    cfg.rewards["calm_leg_rate"] = RewardTermCfg(func=calm_leg_action_rate, weight=CALM_LEG_RATE_WEIGHT)


def _neck_up_and_step(cfg: ManagerBasedRlEnvCfg) -> None:
    _neck_up(cfg)
    track = cfg.rewards["track_linear_velocity"]
    track.weight = STEP_TRACK_WEIGHT
    track.params["std"] = STEP_TRACK_STD


# User, 2026-12-24: hip-roll zeros moved 57 counts (5 deg) so the legs stand
# narrower (calibration: left 2035 -> 2092, right 2103 -> 2046). A policy commanding
# home now has each foot 5 deg further in than sim thinks: an encoder offset
# (read = true + bias, sent = wanted - bias), on top of the random one.
HIP_ROLL_ZERO_SHIFT_RAD = {"left_hip_roll": math.radians(5.0), "right_hip_roll": -math.radians(5.0)}


def shift_hip_roll_zeros(env: ManagerBasedRlEnv, env_ids, shift: dict) -> None:
    robot = env.scene["robot"]
    ids = slice(None) if env_ids is None else env_ids
    for name, rad in shift.items():
        robot.data.encoder_bias[ids, robot.joint_names.index(name)] += rad


# 2026-12-27 02:20, walk6z (from walk6y3 9000; user: "train từ bản này vốn getup ngon, cho hai chân khép lại ±2 và
# phạt lệch chân"). On the real duck walk6y3 9000 and walk5q 8000 both step unevenly walking forward: right knee/ankle
# swing ~10 deg less than the left (knee 44/35, ankle 39/29 deg p95-p5; the policy sends the right ankle 47 vs 79),
# while in sim both legs swing alike (44/44, 35/34). The sim legs are exact mirrors and the duck's hip roll zeros still
# hold part of the 12-24 narrowing (left 2058 = +2 deg). Sim reproduced the real pattern only with a hip pitch offset.
# A fixed +5 hip-roll offset once made a policy throw itself down on the real duck (p3k_narrow 4500, 12-24), so the
# offsets are random per leg, not fixed: hip roll +-2 deg, hip pitch +-3 deg, each leg on its own, on top of the
# +-1.5 deg per joint. And uneven steps cost: per leg, a 1 s running mean and spread of hip pitch, knee and ankle
# (true joint angles, right mirrored), compared left against right while told to walk straight and upright.
LEG_SIDE_BIAS_DEG = {"left_hip_roll": 2.0, "right_hip_roll": 2.0, "left_hip_pitch": 3.0, "right_hip_pitch": 3.0}
LEG_EVEN_WEIGHT = -10.0
LEG_EVEN_TAU_S = 1.0
LEG_JERK_WEIGHT = -0.5


def leg_side_bias(env: ManagerBasedRlEnv, env_ids, ranges_deg: dict) -> None:
    robot = env.scene["robot"]
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    for name, deg in ranges_deg.items():
        j = robot.joint_names.index(name)
        robot.data.encoder_bias[ids, j] += (torch.rand(len(ids), device=env.device) * 2 - 1) * math.radians(deg)


def leg_even(env: ManagerBasedRlEnv) -> torch.Tensor:
    robot = env.scene["robot"]
    ids = _servo_ids(env)
    if not hasattr(env, "_even_home"):
        env._even_home = robot.data.default_joint_pos[0, ids].clone()
    q = robot.data.joint_pos[:, ids] - env._even_home
    x = torch.cat([q[:, [2, 3, 4]], -q[:, [11, 12, 13]]], dim=1)  # L hipP knee ank | R mirrored
    fresh = env.episode_length_buf <= 1
    if not hasattr(env, "_even_m"):
        env._even_m = x.clone()
        env._even_s2 = x.square()
    env._even_m[fresh] = x[fresh]
    env._even_s2[fresh] = x[fresh].square()
    a = env.step_dt / LEG_EVEN_TAU_S
    env._even_m += a * (x - env._even_m)
    env._even_s2 += a * (x.square() - env._even_s2)
    sd = (env._even_s2 - env._even_m.square()).clamp(min=0.0).sqrt()
    cost = 4.0 * (sd[:, :3] - sd[:, 3:]).square().sum(dim=1) + (env._even_m[:, :3] - env._even_m[:, 3:]).square().sum(dim=1)
    cmd = env.command_manager.get_command("twist")
    straight = ((cmd[:, :2].norm(dim=1) >= STILL_CMD) & (cmd[:, 2].abs() < STILL_CMD)).float()
    warm = (env.episode_length_buf * env.step_dt > LEG_EVEN_TAU_S).float()
    return cost * straight * warm * upright_gate(env)


def leg_action_jerk(env: ManagerBasedRlEnv, run_scale: float = 1.0) -> torch.Tensor:
    idx = list(LEG_ACTIONS)
    a = env.action_manager.action[:, idx]
    p = env.action_manager.prev_action[:, idx]
    if not hasattr(env, "_jerk_pp"):
        env._jerk_pp = p.clone()
    fresh = env.episode_length_buf <= 1
    env._jerk_pp[fresh] = p[fresh]
    j = (a - 2 * p + env._jerk_pp).square().sum(dim=1)
    env._jerk_pp = p.clone()
    cmd = env.command_manager.get_command("twist")
    moving = (cmd[:, :3].abs().amax(dim=1) >= STILL_CMD).float()
    if run_scale != 1.0:  # walk6r2: running needs quicker leg moves; walking keeps the full cost
        moving = moving * torch.where(cmd[:, 0] > FIXED_VX + 0.05, run_scale, 1.0)
    return j * moving * upright_gate(env)


def _even_legs(cfg: ManagerBasedRlEnvCfg) -> None:
    cfg.events["leg_side_bias"] = EventTermCfg(func=leg_side_bias, mode="startup", params={"ranges_deg": LEG_SIDE_BIAS_DEG})
    cfg.rewards["leg_even"] = RewardTermCfg(func=leg_even, weight=LEG_EVEN_WEIGHT)
    cfg.rewards["leg_jerk"] = RewardTermCfg(func=leg_action_jerk, weight=LEG_JERK_WEIGHT)


def make_microduck_hd1910_velstand_env_cfg(
    play: bool = False,
    robust: bool = True,
    steady: bool = True,
    obs_lag: bool = True,
    servo_json: str | None = None,
    early_getup: bool = True,
    gate_standing: bool = True,
    hard_pushes: bool = True,
    hand_pushes: bool = True,
    face_up: bool = False,
    neck_up_and_step: bool = False,
    narrow_hips: bool = False,
    neck_up: bool = False,
    head_servo_json: str | None = None,
    neck_servo_json: str | None = None,
    neck_high: bool = False,
    faceup_whip: bool = False,
    stand_still_cycle: bool = False,
    cradle: bool = False,
    down_lock: bool = False,
    servo_deadband: bool = False,
    walk4e: int = 0,
    stand_teacher: bool = False,
    walk4g: bool = False,
    pollen_like: bool = False,
    walk5q: bool = False,
    yanke_teacher: bool = False,
    fixed_speed: bool = False,
    yanke_full: bool = False,
    limb_floor: bool = False,
    even_legs: bool = False,
    run_speed: bool = False,
    run_fast: bool = False,
    run_calm: bool = False,
    head_anywhere: bool = False,
    turn_back_fast: bool = False,
    head_jerk_weight: float = HEAD_JERK_WEIGHT,
    back_fast: bool = False,
    half_turn: bool = False,
    gaze_weight: float = 0.0,
    neck_back: bool = False,
    follow_turns: bool = False,
    front_step: bool = False,
    delay_lags: tuple[int, int] | None = None,
    leg_rate_weight: float | None = None,
    walk_focus: bool = False,
    back_getup: bool = False,
    walk_v2: bool = False,
    walk_v3: bool = False,
    walk_v4: bool = False,
    shell_collision: bool = True,
    real_poses: bool = False,
    getup_teacher: bool = False,
) -> ManagerBasedRlEnvCfg:
    cfg = make_backlash_variant(make_microduck_velstand_env_cfg(play=play))
    if early_getup:
        _practise_getup_from_start(cfg)
    # 2026-12-24 01:55: Feetech's own HD-1910 fit instead of LuwuDynamics' (user's choice).
    if servo_json is None:
        servo_json = FTSERVO_HD1910_JSON
    apply_hd1910_duck(
        cfg, backlash=True, robust=robust, servo_json=servo_json, steady=steady, obs_lag=obs_lag,
        head_servo_json=head_servo_json, delay_lags=delay_lags, neck_servo_json=neck_servo_json,
    )
    if gate_standing:
        _gate_rewards_on_standing(cfg)
    if shell_collision:
        # 2026-12-25 15:10: on by default. With the shells colliding, sim walk4 4250 lies still from the real
        # duck's stuck face-up poses (9-16 % up in 8 s, was 100 %), as the real duck does; see add_shell_collisions.
        from mjlab_microduck.robot.cdc_duck_profile import with_shell_collisions
        robot = deepcopy(cfg.scene.entities["robot"])
        robot.spec_fn = with_shell_collisions(robot.spec_fn)
        # condim 3 (with friction) like the battery's unnamed geom; mjlab's pattern gives other *_collision condim 1.
        # 2026-12-25 18:20: the real duck lies still on its back-side (pitch 107-134, roll 110-120) where the sim one
        # rolls off to its side, so policies never meet the stuck pose. Shell rolling friction (condim 6) is tried:
        # MICRODUCK_SHELL_FRICTION="slide,torsion,roll" (unset: condim 3, friction from the model, as before).
        _sf = os.environ.get("MICRODUCK_SHELL_FRICTION", SHELL_FRICTION)
        _sd = 6 if _sf else 3
        _ff = {r"^(left|right)_shell_collision$": tuple(float(x) for x in _sf.split(","))} if _sf else {}
        robot.collisions = tuple(
            replace(c, condim={r"^(left|right)_shell_collision$": _sd, **c.condim},
                    friction={**_ff, **(c.friction or {})}) if isinstance(c.condim, dict) else c
            for c in robot.collisions)
        cfg.scene.entities = {**cfg.scene.entities, "robot": robot}
    if leg_rate_weight and not play:
        # 2026-12-25: real duck on midlag 6750 "reacts too hard"; robotd refuses a runtime filter the
        # network was not trained with, so the network is charged for leg target jumps while it stands.
        from .microduck_hd1910_standup_env_cfg import joint_action_rate_l2
        cfg.rewards["leg_action_rate"] = RewardTermCfg(
            func=upright_gated, weight=leg_rate_weight,
            params={"joint_indices": LEG_ACTIONS, "inner": joint_action_rate_l2},
        )
    if back_getup and not play:
        _back_getup(cfg)
    if real_poses and not play:
        _real_poses(cfg)
    if getup_teacher and not play:
        _getup_teacher(cfg)
    if servo_deadband and not play:
        _servo_deadband(cfg)
    if down_lock and not play:
        _down_lock(cfg)
    if walk4e and not play:
        _walk4e(cfg, walk4e)
    if stand_teacher and not play:
        _stand_teacher(cfg)
    if walk4g and not play:
        _walk4g(cfg)
    if pollen_like and not play:
        _pollen_like(cfg)
    if walk5q and not play:
        _walk5q(cfg)
    if yanke_teacher and not play:
        _yanke_teacher_cfg(cfg)
    if fixed_speed and not play:
        _fixed_speed(cfg)
    if run_speed:
        if fixed_speed and not play:
            _run_speed(cfg)
            cfg.events["run_neutral_flag"] = EventTermCfg(func=_set_run_neutral, mode="startup")
        else:
            cfg.commands["twist"].ranges.lin_vel_x = (-0.6, 0.6)
    if yanke_full and not play:
        _yanke_full(cfg)
    if limb_floor or os.environ.get("MICRODUCK_LIMB_FLOOR"):
        _limb_floor(cfg)
    if even_legs and not play:
        _even_legs(cfg)
    if run_fast and run_speed and fixed_speed and not play:
        _run_fast(cfg)
        if run_calm:
            _run_calm(cfg)
        if head_anywhere:
            _head_anywhere(cfg)
        if turn_back_fast:
            _turn_back_fast(cfg)
        if head_anywhere:
            _head_smooth(cfg, head_jerk_weight)
        if back_fast:
            _back_fast(cfg, half_turn)
        if gaze_weight:
            _gaze(cfg, gaze_weight)
    if cradle:
        _cradle(cfg)
    if stand_still_cycle and not play:
        _stand_still_cycle(cfg)
    if faceup_whip and not play:
        _faceup_whip(cfg)
    if neck_high and not play:
        cfg.rewards["neck_high"] = RewardTermCfg(func=neck_high_reward, weight=NECK_HIGH_WEIGHT)
    if walk_focus and not play:
        _walk_focus(cfg, leg_rate_weight or -1.0)
        if walk_v2:
            _walk_focus_v2(cfg)
        if walk_v3:
            _walk_focus_v2(cfg)
            _walk_focus_v3(cfg)
        if walk_v4:
            _walk_focus_v2(cfg)
            _walk_mix_v4(cfg)
    if neck_back and not play:
        _neck_back(cfg)
    if follow_turns and not play:
        _follow_turns(cfg)
    if hard_pushes and not play and "push_robot" in cfg.events:
        _push_harder(cfg)
    if hand_pushes and not play:
        _push_by_hand(cfg, axis_prob=STEP_PUSH_AXIS_PROB if (neck_up_and_step or front_step) else 0.0)
    if neck_up_and_step and not play:
        _neck_up_and_step(cfg)
    if neck_up and not neck_up_and_step and not play:
        _neck_up(cfg)
    if front_step and not play:
        _front_step(cfg)
    if narrow_hips:
        cfg.events["hip_roll_zero_shift"] = EventTermCfg(
            func=shift_hip_roll_zeros, mode="startup", params={"shift": HIP_ROLL_ZERO_SHIFT_RAD}
        )
    if face_up and not play:
        cfg.curriculum["prone_init_prob"].params["param_stages"] = FACE_UP_PRONE_STAGES
    return cfg


MicroduckHD1910VelStandRlCfg = replace(
    deepcopy(MicroduckVelStandRlCfg),
    experiment_name="microduck_hd1910_velstand",
    run_name="hd1910_velstand",
    logger="tensorboard",
    max_iterations=8000,
)
