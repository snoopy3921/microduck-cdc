"""Headstand ("trồng cây chuối") for our duck: roll forward from the walk stance onto the head and hold it.

2026-12-28 (user: "action lộn nhưng đứng ở tư thế trồng cây chuối"; pose chosen from renders: "tựa trên đầu ... chân
chổng trên trời, và di chuyển để cân bằng, giữ càng lâu càng tốt, kết thúc thì hai chân ko giữ nữa, rồi walk tự đứng";
then "thân thấp tí cho sát đầu", "chân co lại", "sửa cho đúng trọng tâm"). Target pose (sim, static): trunk pitched
196 deg forward (inverted + 16 deg), neck 42 / head 34 deg so the flattest part of the head shell lies on the floor
(21 cm2 patch), hips -20/+20, knees 40/-40, ankles 42/-42 deg; the CoM sits over the middle of the head patch, root z
0.139 m, body gravity (-0.276, 0, 0.961). Only the head touches.

Built on the roulade y9 env (our servo fit, neck-30 model, 10-50 ms lag, limb floor, walk-like starts with the walk
policy last action, commit cost) so a roulade checkpoint warm-starts it: same 61 obs / 14 actions. The roll's
landing / rise / stand rewards and the teacher imitation are removed; it is paid to get over (progress up to 196 deg),
then for every step held on the head alone near the pose, still. Any other body on the floor after it went over, or
rolling past 240 deg, ends the episode (fall). Half the starts are standing (walk-like), half already near the pose.
"""

import math

import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp import rewards as mj_rewards
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.sensor import ContactMatch, ContactSensorCfg

from .microduck_hd1910_roulade_y_env_cfg import make_hd1910_roulade_y_env_cfg
from .microduck_hd1910_velstand_env_cfg import _servo_ids

D2R = math.pi / 180.0
HS_PITCH = 196.0 * D2R
# servo order: Lyaw Lroll LhipP Lknee Lank neck head_pitch head_yaw head_roll Ryaw Rroll RhipP Rknee Rank
HS_POSE_DEG = (0.0, -5.0, -20.0, 40.0, 42.0, 42.0, 34.0, 0.0, 0.0, 0.0, 5.0, 20.0, -40.0, -42.0)
HS_GRAV = (math.sin(HS_PITCH), 0.0, -math.cos(HS_PITCH))
HS_ROOT_Z = 0.139
HS_OVER = 160.0 * D2R          # went over: from here on only the head may touch
HS_PAST = 240.0 * D2R          # rolled through onto the back
HS_HOLD_COS = math.cos(35.0 * D2R)
HS_EPISODE_S = 10.0

NONHEAD_BODIES = r"^(?!jaw_soft$).*$"


def _hs_state(env: ManagerBasedRlEnv):
    from .mdp import _roulade_state, _update_roulade_accum
    robot = env.scene["robot"]
    _update_roulade_accum(env, robot)
    _, max_accum, _ = _roulade_state(env)
    g = robot.data.projected_gravity_b
    gt = torch.tensor(HS_GRAV, device=env.device)
    cosang = (g * gt).sum(-1)
    head = env.scene.sensors["head_ground_contact"].data.found.reshape(env.num_envs, -1).any(-1)
    other = env.scene.sensors["nonhead_ground_contact"].data.found.reshape(env.num_envs, -1).any(-1)
    return robot, g, gt, cosang, head, other, max_accum


def hs_holding(env: ManagerBasedRlEnv) -> torch.Tensor:
    """1 while on the head alone, inverted within 35 deg of the pose."""
    _, _, _, cosang, head, other, _ = _hs_state(env)
    return (head & ~other & (cosang > HS_HOLD_COS)).float()


def hs_orient(env: ManagerBasedRlEnv, std: float = 0.35) -> torch.Tensor:
    _, g, gt, _, head, other, _ = _hs_state(env)
    return torch.exp(-((g - gt) ** 2).sum(-1) / std**2) * (head & ~other).float()


def hs_joint_pose(env: ManagerBasedRlEnv, std: float = 0.4) -> torch.Tensor:
    robot = env.scene["robot"]
    q = robot.data.joint_pos[:, _servo_ids(env)]
    qt = torch.tensor(HS_POSE_DEG, device=env.device) * D2R
    return torch.exp(-((q - qt) ** 2).mean(-1) / std**2) * hs_holding(env)


def hs_still(env: ManagerBasedRlEnv, std: float = 1.0) -> torch.Tensor:
    robot = env.scene["robot"]
    w = robot.data.root_link_ang_vel_b
    return torch.exp(-(w**2).sum(-1) / std**2) * hs_holding(env)


def hs_fallen(env: ManagerBasedRlEnv) -> torch.Tensor:
    _, _, _, _, _, other, max_accum = _hs_state(env)
    return ((max_accum > HS_OVER) & other) | (max_accum > HS_PAST)


# HS2 (relax_after_fall): no fall termination. The first step it falls pays -20 once; from then on (latched until
# reset) nothing pays for the headstand and the targets are paid to follow the measured joints (a servo that targets
# where it is pushes nothing = limp legs), so on the duck a fall ends with relaxed legs and the walk policy gets up when
# the skill window closes (user: "kết thúc thì hai chân ko giữ nữa, rồi walk tự đứng").
def _fell(env: ManagerBasedRlEnv) -> torch.Tensor:
    if not hasattr(env, "_hs_fell"):
        env._hs_fell = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        env._hs_fell_step = -1
    if env._hs_fell_step != env.common_step_counter:
        env._hs_fell_prev = env._hs_fell.clone()
        env._hs_fell |= hs_fallen(env)
        env._hs_fell_step = env.common_step_counter
    return env._hs_fell


def hs_reset_fell(env: ManagerBasedRlEnv, env_ids: torch.Tensor) -> None:
    _fell(env)
    env._hs_fell[env_ids] = False
    env._hs_fell_prev[env_ids] = False


def hs_fall_once(env: ManagerBasedRlEnv) -> torch.Tensor:
    f = _fell(env)
    return (f & ~env._hs_fell_prev).float()


def hs_relax(env: ManagerBasedRlEnv) -> torch.Tensor:
    """After a fall: squared gap between the commanded target and the measured joint (action vs joint_pos_rel)."""
    f = _fell(env)
    robot = env.scene["robot"]
    ids = _servo_ids(env)
    rel = robot.data.joint_pos[:, ids] - robot.data.default_joint_pos[:, ids]
    gap = ((env.action_manager.action - rel) ** 2).sum(-1)
    return gap * f.float()


def _not_fallen(func):
    def g(env, **kw):
        return func(env, **kw) * (~_fell(env)).float()
    g.__name__ = func.__name__
    return g


def _real_lags(cfg: ManagerBasedRlEnvCfg, action_lags: tuple[int, int], obs_lags: tuple[int, int],
               imu_lags: tuple[int, int]) -> None:
    """2026-12-28 evening: HSN 18749 held 99-100 % in sim but 2.2 s median on the duck (27 real tries), its commands
    swinging 5-10x more than in sim. The robotd pipeline was exact (real_obs_check corr 1.000); adding observation lag
    (joint velocity 1-3 steps, IMU 0-2) + action lag 6-14 + the Feetech fit on neck/head made sim fall the same way
    (45/48, median 2.0 s, hip-pitch command std 24 vs real 25 deg). Train with those lags, the Feetech fit on the
    neck and head joints (it reproduced the neck stalling under load)."""
    import dataclasses
    from copy import deepcopy
    from pathlib import Path
    ft = str(Path(__file__).resolve().parents[1] / "robot" / "hd1910" / "ftservo_hd1910_m6.json")
    robot = deepcopy(cfg.scene.entities["robot"])
    acts = []
    for a in robot.articulation.actuators:
        ch = {"delay_min_lag": action_lags[0], "delay_max_lag": action_lags[1]}
        if "head_pitch" in a.target_names_expr[0] or a.target_names_expr[0] == "^neck_pitch$":
            ch["json_path"] = ft
        acts.append(dataclasses.replace(a, **ch))
    robot.articulation.actuators = tuple(acts)
    cfg.scene.entities = {**cfg.scene.entities, "robot": robot}
    actor = cfg.observations["actor"].terms
    for name, (lo, hi) in (("joint_vel", obs_lags), ("base_ang_vel", imu_lags), ("projected_gravity", imu_lags)):
        actor[name] = deepcopy(actor[name])
        actor[name].delay_min_lag, actor[name].delay_max_lag = lo, hi
        actor[name].delay_update_period = 64


# 2026-12-29 23:00 HSB. HSLR 20750 on the duck: 10 of 14 reached the head, held 1.4 s median, legs swinging ~32 deg; its own sim
# 64/64 never fell. Measured on that recording (_local/getup/headstand_hslr_1229_1.jsonl): target -> angle 100 ms and an IMU
# that is not late, so more lag is not it. In sim the head lies on a flat 26 x 56 mm patch and is stable by itself; a small ball
# 5 mm proud under it, with action lag 4-8, a 30 g heavier beak and 3 deg zero errors gives the same delay, the same swings and
# 28/32 falls (scripts/sim_headstand.py --bump). So here each episode rocks on a ball 0-6 mm proud, somewhere under the patch.
BUMP_R = 0.015
PATCH_C = (0.0354, 0.0, -0.007)     # middle of the patch, head frame (x up, z backwards), m
PATCH_DOWN = (0.994, 0.0, 0.106)    # the floor's direction there
BUMP_PROUD = (-0.001, 0.006)
BUMP_OFF_Y = (-0.006, 0.006)
BUMP_OFF_Z = (-0.008, 0.008)


def _with_bump(base):
    def spec_fn():
        import mujoco
        s = base()
        head = next(b for b in s.bodies if b.name == "jaw_soft")
        g0 = next(g for g in head.geoms if g.contype or g.conaffinity)
        pos = [c + d * (0.0 - BUMP_R) for c, d in zip(PATCH_C, PATCH_DOWN)]
        head.add_geom(name="head_bump_collision", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[BUMP_R, 0, 0], pos=pos,
                      contype=g0.contype, conaffinity=g0.conaffinity, condim=3, mass=0.0)
        return s
    return spec_fn


@requires_model_fields("geom_pos")
def randomize_bump(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None) -> None:
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    robot = env.scene["robot"]
    if not hasattr(env, "_bump_gid"):
        env._bump_gid = int(robot.indexing.geom_ids[list(robot.geom_names).index("head_bump_collision")])
    n = len(env_ids)
    u = lambda r: torch.empty(n, device=env.device).uniform_(*r)
    down = torch.tensor(PATCH_DOWN, device=env.device)
    pos = torch.tensor(PATCH_C, device=env.device) + down * (u(BUMP_PROUD) - BUMP_R)[:, None]
    y, z = u(BUMP_OFF_Y), u(BUMP_OFF_Z)
    pos[:, 1] += y
    pos[:, 2] += z
    pos[:, 0] -= z * PATCH_DOWN[2] / PATCH_DOWN[0]  # along the patch, not into it
    env.sim.model.geom_pos[env_ids, env._bump_gid] = pos


def _rocking_head(cfg: ManagerBasedRlEnvCfg) -> None:
    import dataclasses
    from copy import deepcopy
    from mjlab.managers.event_manager import EventTermCfg
    from .microduck_hd1910_standup_env_cfg import randomize_head_load
    robot = deepcopy(cfg.scene.entities["robot"])
    robot.spec_fn = _with_bump(robot.spec_fn)
    robot.articulation.actuators = tuple(dataclasses.replace(a, delay_min_lag=2, delay_max_lag=10) for a in robot.articulation.actuators)
    cfg.scene.entities = {**cfg.scene.entities, "robot": robot}
    cfg.events["randomize_bump"] = EventTermCfg(func=randomize_bump, mode="reset")
    cfg.events["randomize_head_load"] = EventTermCfg(func=randomize_head_load, mode="reset", params={
        "body_name": "jaw_soft", "extra_g": (-10.0, 60.0), "forward_mm": (0.0, 65.0), "up_mm": (-10.0, 30.0)})
    b = 3.0 * D2R
    cfg.events["encoder_bias"].params = {**cfg.events["encoder_bias"].params, "bias_range": (-b, b)}


def make_hd1910_headstand_env_cfg(play: bool = False, neck_torque_weight: float = -5.0,
                                  relax_after_fall: bool = False, real_lags: bool = False,
                                  action_rate_weight: float | None = None, rocking_head: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_hd1910_roulade_y_env_cfg(play=play, neck30=True, walk_start=True, commit=not play)
    if real_lags:
        _real_lags(cfg, action_lags=(2, 14), obs_lags=(1, 3), imu_lags=(0, 2))
    if rocking_head:
        _rocking_head(cfg)
    cfg.episode_length_s = HS_EPISODE_S
    cfg.scene.sensors = tuple(cfg.scene.sensors) + (ContactSensorCfg(
        name="nonhead_ground_contact",
        primary=ContactMatch(mode="body", pattern=NONHEAD_BODIES, entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found",), reduce="none", num_slots=1),)
    for k in ("roulade_landing_composite", "roulade_upright_after_roll", "roulade_height_after_roll",
              "roulade_landing_sharp", "roulade_stand_tax", "roulade_rise_velocity", "roulade_imitate",
              "head_straight", "arrival_damping", "gentle_landing", "roulade_head_pivot", "joint_torque_rate_l2"):
        cfg.rewards.pop(k, None)
    for k in ("roulade_spawn_mix", "arrival_damping_weight", "gentle_landing_weight", "torque_rate_weight"):
        cfg.curriculum.pop(k, None)
    cfg.rewards["roulade_progress"].weight = 4.0
    cfg.rewards["roulade_progress"].params = {**cfg.rewards["roulade_progress"].params, "target_angle": HS_PITCH}
    cfg.rewards["hs_holding"] = RewardTermCfg(func=hs_holding, weight=4.0)
    cfg.rewards["hs_orient"] = RewardTermCfg(func=hs_orient, weight=3.0)
    cfg.rewards["hs_joint_pose"] = RewardTermCfg(func=hs_joint_pose, weight=1.5)
    cfg.rewards["hs_still"] = RewardTermCfg(func=hs_still, weight=1.0)
    cfg.rewards["hs_neck_torque"] = RewardTermCfg(func=mj_rewards.joint_torques_l2, weight=neck_torque_weight,
                                                  params={"asset_cfg": SceneEntityCfg("robot", actuator_names=("neck_pitch", "head_pitch"))})
    cfg.rewards["hs_fall"] = RewardTermCfg(func=mj_rewards.is_terminated, weight=-20.0)
    if action_rate_weight is not None:
        cfg.rewards["action_rate_l2"].weight = action_rate_weight
    if relax_after_fall:
        from mjlab.managers.event_manager import EventTermCfg
        cfg.events["hs_reset_fell"] = EventTermCfg(func=hs_reset_fell, mode="reset")
        for k in ("hs_holding", "hs_orient", "hs_joint_pose", "hs_still", "roulade_progress"):
            cfg.rewards[k].func = _not_fallen(cfg.rewards[k].func)
        cfg.rewards["hs_fall"] = RewardTermCfg(func=hs_fall_once, weight=-20.0)
        cfg.rewards["hs_relax"] = RewardTermCfg(func=hs_relax, weight=-2.0)
    else:
        cfg.terminations["hs_fallen"] = TerminationTermCfg(func=hs_fallen, time_out=False)
    tuck = {i: v * D2R for i, v in enumerate(HS_POSE_DEG) if i not in (0, 7, 8, 9)}
    cfg.events["set_roulade_state"].params.update(
        standing_prob=0.5, midroll_prob=0.5,
        midroll_pitch_min=172.0 * D2R, midroll_pitch_max=215.0 * D2R,
        midroll_z_min=HS_ROOT_Z + 0.002, midroll_z_max=HS_ROOT_Z + 0.02,
        midroll_omega_range=(0.0, 1.0), tuck_overrides=tuck, tuck_factor_range=(0.7, 1.0), joint_noise_std=0.05)
    return cfg
