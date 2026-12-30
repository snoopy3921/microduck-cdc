"""Roulade (forward roll over the head, back onto the feet) for our duck, taught by Yanke01's roulade.

2026-12-27 02:40 (user: "lộn nhào qua đầu ... nếu có thầy thì càng tốt, tìm thầy cho nó"). The teacher is
duckyduck369/microduck-hd1910-roulade-Yanke01 (HD-1910, same 61/14 layout and HOME as the Yanke01 velstand that
teaches our get-up; success 1.0 in its own sim with thigh collision, up in 1.18 s; trained at Kp 6 / Kd 5). In our sim
(P5/D0 servo fit, limb floor, 2-step lag) it goes over every time but rolls through and stands up only 18 %, so it
teaches the motion and our own network learns it on our duck: the roulade task's own rewards plus a pay for being
close to the teacher's targets in every state (all 14 joints). Same sim as the walk: our servo fit, 10-50 ms lag,
shells, and limbs that touch the floor (microduck_hd1910_velstand_env_cfg._limb_floor).
"""

import os
from copy import deepcopy
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.event_manager import EventTermCfg

from .microduck_hd1910_skills_env_cfg import make_hd1910_skill
from .microduck_hd1910_velstand_env_cfg import YANKE_HOME, _OnnxMlp, _limb_floor, _servo_ids
from .microduck_roulade_env_cfg import make_microduck_roulade_env_cfg

ROULADE_TEACHER_ONNX = Path(__file__).parent / "data" / "yanke01_roulade_policy.onnx"  # sha256 79f14d749a5c3d4c...
ROULADE_IMITATE_WEIGHT = 8.0
ROULADE_IMITATE_STD = 0.5
# 2026-12-27 14:15 roulade_y2: with std 0.5 rad the 5999 policy went over the head and stayed face-up (86 %), still
# earning ~88 % of the imitation pay; it never learned the rise. 0.15 rad pays only when close to the teacher.
ROULADE_IMITATE_STD_Y2 = 0.15


HEAD_YAW_ROLL = (7, 8)  # servo order: head_yaw, head_roll


def roulade_imitate(env: ManagerBasedRlEnv, std: float = ROULADE_IMITATE_STD, straight_head: bool = False) -> torch.Tensor:
    if not hasattr(env, "_roul_teacher"):
        env._roul_teacher = _OnnxMlp(ROULADE_TEACHER_ONNX).to(env.device).eval()
        robot = env.scene["robot"]
        home = robot.data.default_joint_pos[0, _servo_ids(env)]
        env._roul_home_y = torch.tensor(YANKE_HOME, device=env.device)
        env._roul_shift = home - env._roul_home_y
        env._roul_home = home
    obs = env.obs_buf.get("actor") if isinstance(env.obs_buf, dict) else None
    if obs is None:
        return torch.zeros(env.num_envs, device=env.device)
    o = obs.clone()
    o[:, 6:20] += env._roul_shift
    o[:, 34:48] += env._roul_shift
    o[:, 48:61] = 0.0  # twist unused, head/body held at 0 (its manifest)
    with torch.no_grad():
        tgt_t = env._roul_home_y + env._roul_teacher(o)
    if straight_head:
        tgt_t[:, list(HEAD_YAW_ROLL)] = env._roul_home[list(HEAD_YAW_ROLL)]
    mse = (env._roul_home + env.action_manager.action - tgt_t).square().mean(dim=1)
    return torch.exp(-mse / std ** 2)


# 2026-12-27 22:00 roulade_y5: the real neck (servo 30 under the head) follows a fast command half as well as the luwu
# fit says (step test _local/servo/neck_step_1.jsonl: gain 0.41 at 3 Hz real, 0.73 luwu, 0.40 on the neck-30 fit), so on
# the duck the head tucks 15-20 deg late and the roll twists; knees match luwu. The real duck also lands and then falls
# back while sim stays up (4/17 real rolls stay standing). y5 = y4b + the neck-30 fit on the neck + a tight
# completion-gated standing term and the trunk-wobble damper on from the start.
NECK30_JSON = Path(__file__).resolve().parents[1] / "robot" / "hd1910" / "ftservo_hd1910_m6_neck30.json"
ROULADE_STEADY_WEIGHT = 3.0
ROULADE_STEADY_STD = 0.15
ROULADE_STEADY_DAMPING = -0.05


# 2026-12-28 01:30 roulade_y6 (user: other ducks roll with the head straight, and first fold into the body, then open
# the neck and roll). Ours turns head_yaw to ~-68 deg at 0.2 s in sim and on the duck (the teacher does it too), which
# is the sideways lean the user sees. y6 = y5n + head yaw/roll held at HOME (teacher's head yaw/roll dropped from the
# imitation, plus a cost) + pay for a half tuck (legs and neck halfway to the mid-roll tuck) in the first 0.5 s, before
# any forward rotation.
HEAD_STRAIGHT_WEIGHT = -3.0
PRE_TUCK_WEIGHT = 2.0
PRE_TUCK_STD = 0.3
PRE_TUCK_TIME_S = 0.5
PRE_TUCK_MAX_ROT = 0.35  # rad of supported forward rotation
PRE_TUCK_BLEND = 0.5
# Mid-roll tuck (microduck_roulade_env_cfg set_roulade_state.tuck_overrides), servo order.
ROULADE_TUCK = {2: -1.15, 3: 1.25, 4: 1.05, 5: -1.0, 6: 1.0, 11: 1.15, 12: -1.25, 13: -1.05}


def head_straight(env: ManagerBasedRlEnv) -> torch.Tensor:
    robot = env.scene["robot"]
    ids = _servo_ids(env)
    q = robot.data.joint_pos[:, ids][:, list(HEAD_YAW_ROLL)]
    home = robot.data.default_joint_pos[:, ids][:, list(HEAD_YAW_ROLL)]
    return (q - home).square().sum(dim=1)


def roulade_pre_tuck(env: ManagerBasedRlEnv) -> torch.Tensor:
    from .mdp import _roulade_state
    robot = env.scene["robot"]
    ids = _servo_ids(env)
    if not hasattr(env, "_roul_pre_idx"):
        home = robot.data.default_joint_pos[0, ids]
        idx = sorted(ROULADE_TUCK)
        tuck = torch.tensor([ROULADE_TUCK[i] for i in idx], device=env.device)
        env._roul_pre_idx = idx
        env._roul_pre_pose = home[idx] + PRE_TUCK_BLEND * (tuck - home[idx])
    q = robot.data.joint_pos[:, ids][:, env._roul_pre_idx]
    score = torch.exp(-(q - env._roul_pre_pose).square().mean(dim=1) / PRE_TUCK_STD ** 2)
    _, max_accum, _ = _roulade_state(env)
    early = (env.episode_length_buf.float() * env.step_dt < PRE_TUCK_TIME_S) & (max_accum < PRE_TUCK_MAX_ROT)
    return score * early.float()


# 2026-12-28 03:20 roulade_y7: on the duck y5n 12000 over-rolls (376-501 deg, falls forward) in 5/16 rolls, sim never
# taxes forward spin once the roll is done. y7 = y6 + a brake after the roll: once 5 rad of supported rotation is in,
# forward pitch rate and rotation past one full turn cost. y7 weight -0.5, y7b -2.0 (A/B). Resume from roulade_y6 14000.
ROULADE_BRAKE_FROM = 5.0
ROULADE_TURN = 6.2832


def roulade_brake(env: ManagerBasedRlEnv) -> torch.Tensor:
    from .mdp import _roulade_state, _ROULADE_FWD_SIGN
    robot = env.scene["robot"]
    _, max_accum, _ = _roulade_state(env)
    w = _ROULADE_FWD_SIGN * robot.data.root_link_ang_vel_b[:, 1]
    over = (max_accum - ROULADE_TURN).clamp(min=0.0)
    gate = (max_accum > ROULADE_BRAKE_FROM).float()
    return gate * (torch.nan_to_num(w).clamp(min=0.0).square() + 10.0 * over.square())


# 2026-12-28 04:30 roulade_y9 (user: it hesitates because it wants the standard pose before rolling). On the duck the
# roulade starts from the walk policy, not from HOME: in 41 presses (y6 / y6s recordings) the joints sat a few degrees
# off HOME in a fixed pattern, the trunk leaned ~5 deg forward, and robotd keeps the walk policy last action in the
# observation (knees -8 / +8 deg; control.rs start_skill does not reset it). Sim standing starts were exact HOME with a
# zero last action (reset_roulade_state adds joint noise to mid-roll starts only), and the duck hesitated in 30/41
# presses. y9 = start like the duck (that pattern x U(0, 1.5) + 3 deg noise, 0-8 deg forward lean, a seeded last
# action, small body rate) + a cost for still standing unrolled after 0.4 s.
REAL_START_Q_DEG = (-2, -2, 5, -2, -5, 5, 8, 0, 0, 2, 1, -4, 2, 4)        # servo order, q - HOME at the press
REAL_START_ACT_DEG = (-1, -3, 5, -8, -2, 5, 8, 0, 0, 1, 3, -4, 8, 2)      # walk last action at the press
WALK_START_NOISE_DEG = 3.0
WALK_START_SCALE = (0.0, 1.5)
WALK_START_LEAN_DEG = (0.0, 8.0)
WALK_START_LEAN_SIGN = float(os.environ.get("WALK_START_LEAN_SIGN", "1.0"))
WALK_START_RATE_STD = 0.05
COMMIT_AFTER_S = 0.4
COMMIT_MIN_ROT = 0.5
COMMIT_WEIGHT = -2.0


def walk_like_start(env: ManagerBasedRlEnv, env_ids: torch.Tensor) -> None:
    if env_ids is None or len(env_ids) == 0:
        return
    if not hasattr(env, "_roul_seed_act"):
        env._roul_seed_act = torch.zeros(env.num_envs, 14, device=env.device)
    env_ids = env_ids.to(env.device, dtype=torch.long)
    env._roul_seed_act[env_ids] = 0.0
    q = env.sim.data.qpos[env_ids, 3:7]
    up = 1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2)
    ids = env_ids[up > 0.96]                       # standing starts only (mid-roll starts are pitched >= 50 deg)
    n = len(ids)
    if n == 0:
        return
    dev = env.device
    lo, hi = WALK_START_SCALE
    d2r = torch.pi / 180.0
    k = torch.rand(n, 1, device=dev) * (hi - lo) + lo
    off = k * torch.tensor(REAL_START_Q_DEG, device=dev) * d2r + torch.randn(n, 14, device=dev) * WALK_START_NOISE_DEG * d2r
    cols = torch.tensor([7 + j for j in _servo_ids(env)], device=dev, dtype=torch.long)
    env.sim.data.qpos[ids.unsqueeze(1), cols.unsqueeze(0)] += off
    k2 = torch.rand(n, 1, device=dev) * (hi - lo) + lo
    env._roul_seed_act[ids] = k2 * torch.tensor(REAL_START_ACT_DEG, device=dev) * d2r + torch.randn(n, 14, device=dev) * WALK_START_NOISE_DEG * d2r
    lean = (torch.rand(n, device=dev) * (WALK_START_LEAN_DEG[1] - WALK_START_LEAN_DEG[0]) + WALK_START_LEAN_DEG[0]) * d2r * WALK_START_LEAN_SIGN
    qp = torch.stack([torch.cos(lean / 2), torch.zeros_like(lean), torch.sin(lean / 2), torch.zeros_like(lean)], dim=1)
    q0 = env.sim.data.qpos[ids, 3:7]
    w1, x1, y1, z1 = q0.unbind(1)
    w2, x2, y2, z2 = qp.unbind(1)                  # body-frame pitch: q0 * qp
    env.sim.data.qpos[ids, 3:7] = torch.stack([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                                              w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2], dim=1)
    env.sim.data.qvel[ids, 3:6] = torch.randn(n, 3, device=dev) * WALK_START_RATE_STD


def last_action_seeded(env: ManagerBasedRlEnv) -> torch.Tensor:
    a = env.action_manager.action
    seed = getattr(env, "_roul_seed_act", None)
    if seed is None:
        return a
    return torch.where((env.episode_length_buf == 0).unsqueeze(1), seed, a)


def roulade_commit(env: ManagerBasedRlEnv) -> torch.Tensor:
    from .mdp import _roulade_state
    _, max_accum, _ = _roulade_state(env)
    late = env.episode_length_buf.float() * env.step_dt > COMMIT_AFTER_S
    return (late & (max_accum < COMMIT_MIN_ROT)).float()


def make_hd1910_roulade_y_env_cfg(play: bool = False, imitate_std: float = ROULADE_IMITATE_STD,
                                  neck30: bool = False, steady: bool = False, straight_head: bool = False,
                                  pre_tuck: bool = False, brake: float = 0.0, walk_start: bool = False,
                                  commit: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_hd1910_skill(make_microduck_roulade_env_cfg, play=play,
                            neck_servo_json=str(NECK30_JSON) if neck30 else None)
    _limb_floor(cfg)
    if not play:
        cfg.rewards["roulade_imitate"] = RewardTermCfg(func=roulade_imitate, weight=ROULADE_IMITATE_WEIGHT,
                                                       params={"std": imitate_std, "straight_head": straight_head})
    if straight_head and not play:
        cfg.rewards["head_straight"] = RewardTermCfg(func=head_straight, weight=HEAD_STRAIGHT_WEIGHT)
    if pre_tuck and not play:
        cfg.rewards["roulade_pre_tuck"] = RewardTermCfg(func=roulade_pre_tuck, weight=PRE_TUCK_WEIGHT)
    if walk_start:
        cfg.events["walk_like_start"] = EventTermCfg(func=walk_like_start, mode="reset")
        for group in ("actor", "critic"):
            if group in cfg.observations and "actions" in cfg.observations[group].terms:
                cfg.observations[group].terms["actions"].func = last_action_seeded
    if commit and not play:
        cfg.rewards["roulade_commit"] = RewardTermCfg(func=roulade_commit, weight=COMMIT_WEIGHT)
    if brake and not play:
        cfg.rewards["roulade_brake"] = RewardTermCfg(func=roulade_brake, weight=brake)
    if steady and not play:
        tight = deepcopy(cfg.rewards["roulade_landing_composite"])
        tight.weight = ROULADE_STEADY_WEIGHT
        tight.params = {**tight.params, "upright_std": ROULADE_STEADY_STD, "pose_std": ROULADE_STEADY_STD}
        cfg.rewards["roulade_steady"] = tight
        cfg.curriculum.pop("arrival_damping_weight", None)
        cfg.rewards["arrival_damping"].weight = ROULADE_STEADY_DAMPING
    return cfg
