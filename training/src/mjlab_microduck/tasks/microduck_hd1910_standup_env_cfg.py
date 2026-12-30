"""Stand-up from any pose for our HD-1910 duck, with and without backlash.

Starts from the stock XL330 stand-up task and changes the servos, the masses
(robot/cdc_duck_profile.py), and the share of face-up starts. Observations (61),
actions (14) and the 50 Hz rate are the same as in the stock task.
"""

from copy import deepcopy
from dataclasses import replace

import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.managers import EventTermCfg, RewardTermCfg
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields

from mjlab_microduck.actuator.feetech_backlash_bam import FeetechBacklashBamActuatorCfg
from mjlab_microduck.actuator.feetech_bam import FeetechBamActuatorCfg
from mjlab_microduck.robot.cdc_duck_profile import CDC_DUCK, DuckProfile, with_profile

from .backlash import make_backlash_variant
from .microduck_hd1910_env_cfg import HD1910_M6_JSON
from .mdp import set_random_ground_state
from .microduck_standup_env_cfg import MicroduckStandUpRlCfg, make_microduck_standup_env_cfg

STEPS_PER_ITERATION = MicroduckStandUpRlCfg.num_steps_per_env

# Share of episodes per starting pose: (from iteration, standing, sitting,
# face down, face up). The stock task ends at 35% face up; ours ends at 50%.
GROUND_STATE_STAGES = (
    (0, 0.40, 0.40, 0.20, 0.00),
    (600, 0.25, 0.30, 0.35, 0.10),
    (1500, 0.20, 0.20, 0.30, 0.30),
    (2500, 0.10, 0.15, 0.25, 0.50),
)
# From the last stage on, this share of all episodes starts tumbled instead:
# any orientation and random joint angles, as after a real fall.
TUMBLED_SHARE = 0.30


def _ground_state_stages() -> list[dict]:
    return [
        {
            "step": iteration * STEPS_PER_ITERATION,
            "params": {
                "standing_prob": standing,
                "sitting_prob": sitting,
                "face_down_prob": face_down,
                "face_up_prob": face_up,
                "tumbled_prob": TUMBLED_SHARE if iteration == GROUND_STATE_STAGES[-1][0] else 0.0,
            },
        }
        for iteration, standing, sitting, face_down, face_up in GROUND_STATE_STAGES
    ]


def set_start_pose(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    tumbled_prob: float = 0.0,
    tumbled_joint_range: float = 0.9,
    tumbled_z: tuple[float, float] = (0.12, 0.18),
    **ground_state_params,
) -> None:
    """Stock starting poses, with a share replaced by tumbled ones.

    A tumbled duck is dropped at any orientation with every servo at a random
    angle, up to ``tumbled_joint_range`` of its travel. The stock poses always
    start with the joints near home, which a real fall does not.
    """
    if env_ids is None or len(env_ids) == 0:
        return
    set_random_ground_state(env, env_ids, **ground_state_params)
    ids = env_ids.long()
    ids = ids[torch.rand(len(ids), device=env.device) < tumbled_prob]
    if len(ids) == 0:
        return
    robot = env.scene["robot"]
    servos = torch.tensor(robot.find_joints(r"^(?!passive_).*")[0], device=env.device)
    limits = robot.data.joint_pos_limits[ids][:, servos]
    middle = limits.mean(dim=-1)
    half = (limits[..., 1] - limits[..., 0]) / 2 * tumbled_joint_range
    noise = 2 * torch.rand(len(ids), len(servos), device=env.device) - 1
    quat = torch.nn.functional.normalize(torch.randn(len(ids), 4, device=env.device), dim=-1)
    qpos = env.sim.data.qpos
    qpos[ids, 2] = torch.empty(len(ids), device=env.device).uniform_(*tumbled_z)
    qpos[ids, 3:7] = quat
    qpos[ids[:, None], 7 + servos[None, :]] = middle + half * noise


@requires_model_fields("body_mass", "body_inertia", recompute=RecomputeLevel.set_const)
def randomize_total_mass(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    scale_range: tuple[float, float],
) -> None:
    """Scale mass and inertia of the whole robot by one random factor per world.

    The stock event randomises the trunk only, which moves the total by about 1%.
    """
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = env_ids.long()
    bodies = env.scene["robot"].indexing.body_ids.long()
    scale = torch.empty(len(env_ids), 1, device=env.device).uniform_(*scale_range)
    rows, cols = env_ids[:, None], bodies[None, :]
    model = env.sim.model
    mass = env.sim.get_default_field("body_mass")[bodies]
    inertia = env.sim.get_default_field("body_inertia")[bodies]
    model.body_mass[rows, cols] = mass * scale
    model.body_inertia[rows, cols] = inertia * scale[..., None]


@requires_model_fields("body_mass", "body_ipos", recompute=RecomputeLevel.set_const)
def randomize_head_load(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    body_name: str,
    extra_g: tuple[float, float],
    forward_mm: tuple[float, float],
    up_mm: tuple[float, float],
) -> None:
    """Add or remove a point mass on the head, at a random spot, on each reset.

    The profile's head load is already in the default mass. This adds extra_g
    (negative removes) at a point forward_mm/up_mm from the head's current
    centre of mass. Head frame: x up, z backwards. Must run after the head CoM
    event, which resets body_ipos from the defaults.
    """
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = env_ids.long()
    robot = env.scene["robot"]
    body = int(robot.indexing.body_ids[robot.body_names.index(body_name)])
    n = len(env_ids)
    model = env.sim.model
    mass = env.sim.get_default_field("body_mass")[body]
    extra = torch.empty(n, device=env.device).uniform_(*extra_g) / 1e3
    offset = torch.zeros(n, 3, device=env.device)
    offset[:, 0] = torch.empty(n, device=env.device).uniform_(*up_mm) / 1e3
    offset[:, 2] = -torch.empty(n, device=env.device).uniform_(*forward_mm) / 1e3
    com = model.body_ipos[env_ids, body]
    new_mass = (mass + extra).clamp(min=0.5 * mass)
    extra = new_mass - mass
    model.body_ipos[env_ids, body] = com + offset * (extra / new_mass)[:, None]
    model.body_mass[env_ids, body] = new_mass


HEAD_JOINTS = (5, 6, 7, 8)  # neck_pitch, head_pitch, head_yaw, head_roll in servo order


def joint_action_rate_l2(env: ManagerBasedRlEnv, joint_indices: tuple[int, ...]) -> torch.Tensor:
    """Squared change of the chosen joints' actions since the last step."""
    idx = list(joint_indices)
    change = env.action_manager.action[:, idx] - env.action_manager.prev_action[:, idx]
    return torch.sum(torch.square(change), dim=1)


def target_beyond_range(env: ManagerBasedRlEnv) -> torch.Tensor:
    """How far the servo targets (default + action) go past the joint ranges, in rad."""
    robot = env.scene["robot"]
    servos = robot.find_joints(r"^(?!passive_).*")[0]
    target = robot.data.default_joint_pos[:, servos] + env.action_manager.action
    limits = robot.data.soft_joint_pos_limits[:, servos]
    excess = torch.relu(limits[..., 0] - target) + torch.relu(target - limits[..., 1])
    return torch.sum(excess, dim=1)


# Real-duck tests of 2026-12-18: v1 and v2 chattered at about 7 Hz once upright.
# Sim reproduces this with 40-60 ms of extra command latency, so the steady
# variant trains with 15-80 ms (the actuator lag counts 5 ms physics steps).
STEADY_DELAY_LAGS = (3, 16)
STEADY_HEAD_POSE_WEIGHT = 2.0
STEADY_HEAD_ACTION_RATE_WEIGHT = -1.0
STEADY_TARGET_RANGE_WEIGHT = -2.0
STEADY_ACTION_RATE_WEIGHT = -0.2

# Observation lag measured on the real duck (2026-12-18): joint_vel comes from
# the servo's own speed register, about 38 ms behind; the IMU board's sample
# age is up to 30 ms. Lags count 20 ms policy steps.
OBS_LAG_JOINT_VEL = (1, 3)
OBS_LAG_IMU = (0, 2)

# Feetech's own HD-1910 fit (see robot/hd1910/README.md).
FTSERVO_HD1910_JSON = str(HD1910_M6_JSON.parent / "ftservo_hd1910_m6.json")

# Ranges for the robust variant, chosen from the real-duck logs of 2026-12-17:
# the real duck surged after standing; in sim each of these alone gave surges.
ROBUST_HEAD_EXTRA_G = (-22.0, 58.0)  # head load 0-80 g in all
ROBUST_HEAD_FORWARD_MM = (-15.0, 65.0)
ROBUST_HEAD_UP_MM = (-10.0, 30.0)
ROBUST_ENCODER_BIAS = (-0.05, 0.05)  # about 3 degrees
ROBUST_FOOT_FRICTION = (0.5, 2.5)
ROBUST_BATTERY_V = (6.4, 8.3)
ROBUST_BATTERY_MIN_V = 6.0


def apply_hd1910_duck(
    cfg: ManagerBasedRlEnvCfg,
    *,
    backlash: bool,
    profile: DuckProfile = CDC_DUCK,
    robust: bool = False,
    servo_json: str | None = None,
    steady: bool = False,
    obs_lag: bool = False,
    head_servo_json: str | None = None,
    delay_lags: tuple[int, int] | None = None,
    neck_servo_json: str | None = None,
) -> None:
    """Make a stock task's cfg our duck: HD-1910 servos, our masses, and the
    optional robust / steady / observation-lag changes. Shared by the
    stand-up and the velstand tasks; run it after make_backlash_variant."""
    if robust:
        profile = replace(profile, battery_v=ROBUST_BATTERY_V, battery_min_v=ROBUST_BATTERY_MIN_V)
    # The robot cfg is a module-level object shared with the XL330 tasks.
    robot = deepcopy(cfg.scene.entities["robot"])
    assert robot.articulation is not None
    actuator_cls = FeetechBacklashBamActuatorCfg if backlash else FeetechBamActuatorCfg
    def servo(json_path, expr):
        return actuator_cls(
            json_path=json_path,
            target_names_expr=(expr,),
            kp_fw=5.0,
            vin_range=profile.battery_v,
            vin_drop_gain_range=(0.0, 0.2),
            vin_min=profile.battery_min_v,
            delay_min_lag=lags[0],
            delay_max_lag=lags[1],
        )

    lags = delay_lags or (STEADY_DELAY_LAGS if steady else (3, 6))
    if head_servo_json is None:
        robot.articulation.actuators = (servo(servo_json or str(HD1910_M6_JSON), r"^(?!passive_).*"),)
    else:
        # 2026-12-24: legs on one servo fit, neck and head on another. The Feetech fit reproduced the real neck
        # stalling under the head (replay -56 vs real -54 deg; luwu -41) but policies trained on it everywhere
        # were worse on the real duck than push 3000 (luwu).
        robot.articulation.actuators = (
            servo(servo_json or str(HD1910_M6_JSON), r"^(?!passive_)(?!neck_pitch$)(?!head_).*"),
            servo(head_servo_json, r"^(neck_pitch|head_pitch|head_yaw|head_roll)$"),
        )
    if neck_servo_json is not None:
        # 2026-12-25 evening: the neck alone on its own fit (real step test of the new servo 30: a ~3.5 deg stick band
        # and gain 0.37 at 3 Hz under the head, which neither fit has); the head joints keep the head fit.
        robot.articulation.actuators = (
            servo(servo_json or str(HD1910_M6_JSON), r"^(?!passive_)(?!neck_pitch$)(?!head_).*"),
            servo(head_servo_json or servo_json or str(HD1910_M6_JSON), r"^(head_pitch|head_yaw|head_roll)$"),
            servo(neck_servo_json, r"^neck_pitch$"),
        )
    robot.spec_fn = with_profile(robot.spec_fn, profile)
    cfg.scene.entities = {**cfg.scene.entities, "robot": robot}

    cfg.events["randomize_mass_inertia"] = EventTermCfg(
        func=randomize_total_mass,
        mode="startup",
        params={"scale_range": profile.total_mass_scale},
    )

    if robust:
        cfg.events["randomize_head_load"] = EventTermCfg(
            func=randomize_head_load,
            mode="reset",
            params={
                "body_name": profile.head_body,
                "extra_g": ROBUST_HEAD_EXTRA_G,
                "forward_mm": ROBUST_HEAD_FORWARD_MM,
                "up_mm": ROBUST_HEAD_UP_MM,
            },
        )
        cfg.events["encoder_bias"].params["bias_range"] = ROBUST_ENCODER_BIAS
        cfg.events["foot_friction"].params["ranges"] = ROBUST_FOOT_FRICTION

    if steady:
        cfg.rewards["head_action_rate"] = RewardTermCfg(
            func=joint_action_rate_l2,
            weight=STEADY_HEAD_ACTION_RATE_WEIGHT,
            params={"joint_indices": HEAD_JOINTS},
        )
        cfg.rewards["target_beyond_range"] = RewardTermCfg(
            func=target_beyond_range, weight=STEADY_TARGET_RANGE_WEIGHT
        )

    if obs_lag:
        actor = cfg.observations["actor"].terms
        for name, (low, high) in (
            ("joint_vel", OBS_LAG_JOINT_VEL),
            ("base_ang_vel", OBS_LAG_IMU),
            ("projected_gravity", OBS_LAG_IMU),
        ):
            actor[name] = deepcopy(actor[name])
            actor[name].delay_min_lag, actor[name].delay_max_lag = low, high
            actor[name].delay_update_period = 64


def make_microduck_hd1910_standup_env_cfg(
    play: bool = False,
    backlash: bool = False,
    profile: DuckProfile = CDC_DUCK,
    robust: bool = False,
    servo_json: str | None = None,
    steady: bool = False,
    obs_lag: bool = False,
    neck_servo_json: str | None = None,
) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_standup_env_cfg(play=play)
    if backlash:
        # Replaces the whole robot cfg, so it has to run before the changes below.
        cfg = make_backlash_variant(cfg)
    apply_hd1910_duck(
        cfg, backlash=backlash, profile=profile, robust=robust, servo_json=servo_json,
        steady=steady, obs_lag=obs_lag, neck_servo_json=neck_servo_json,
    )
    if steady:
        cfg.rewards["head_pose_l1"] = deepcopy(cfg.rewards["pose_stand_l1"])
        cfg.rewards["head_pose_l1"].params["joint_indices"] = list(HEAD_JOINTS)
        cfg.rewards["head_pose_l1"].weight = STEADY_HEAD_POSE_WEIGHT
        cfg.rewards["action_rate_l2"].weight = STEADY_ACTION_RATE_WEIGHT

    cfg.events["set_ground_state"].func = set_start_pose

    stages = _ground_state_stages()
    if play:
        # The step counter starts at 0 in play, which would never show a
        # face-up start. Use the final mix right away.
        del cfg.curriculum["ground_state_mix"]
        cfg.events["set_ground_state"].params.update(stages[-1]["params"])
    else:
        cfg.curriculum["ground_state_mix"].params["param_stages"] = stages
        cfg.events["set_ground_state"].params.update(stages[0]["params"])
    return cfg


MicroduckHD1910StandUpRlCfg = replace(
    deepcopy(MicroduckStandUpRlCfg),
    experiment_name="microduck_hd1910_standup",
    run_name="hd1910_standup",
    logger="tensorboard",
)
MicroduckHD1910StandUpBacklashRlCfg = replace(
    deepcopy(MicroduckHD1910StandUpRlCfg),
    experiment_name="microduck_hd1910_standup_backlash",
    run_name="hd1910_standup_backlash",
)
