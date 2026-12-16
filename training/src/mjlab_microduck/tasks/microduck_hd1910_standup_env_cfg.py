"""Stand-up from any pose for our HD-1910 duck, with and without backlash.

Starts from the stock XL330 stand-up task and changes the servos, the masses
(robot/cdc_duck_profile.py), and the share of face-up starts. Observations (61),
actions (14) and the 50 Hz rate are the same as in the stock task.
"""

from copy import deepcopy
from dataclasses import replace

import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.managers import EventTermCfg
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields

from mjlab_microduck.actuator.feetech_backlash_bam import FeetechBacklashBamActuatorCfg
from mjlab_microduck.actuator.feetech_bam import FeetechBamActuatorCfg
from mjlab_microduck.robot.cdc_duck_profile import CDC_DUCK, DuckProfile, with_profile

from .backlash import make_backlash_variant
from .microduck_hd1910_env_cfg import HD1910_M6_JSON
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


def _ground_state_stages() -> list[dict]:
    return [
        {
            "step": iteration * STEPS_PER_ITERATION,
            "params": {
                "standing_prob": standing,
                "sitting_prob": sitting,
                "face_down_prob": face_down,
                "face_up_prob": face_up,
            },
        }
        for iteration, standing, sitting, face_down, face_up in GROUND_STATE_STAGES
    ]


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


def make_microduck_hd1910_standup_env_cfg(
    play: bool = False,
    backlash: bool = False,
    profile: DuckProfile = CDC_DUCK,
) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_standup_env_cfg(play=play)
    if backlash:
        # Replaces the whole robot cfg, so it has to run before the changes below.
        cfg = make_backlash_variant(cfg)

    # The robot cfg is a module-level object shared with the XL330 tasks.
    robot = deepcopy(cfg.scene.entities["robot"])
    assert robot.articulation is not None
    actuator_cls = FeetechBacklashBamActuatorCfg if backlash else FeetechBamActuatorCfg
    robot.articulation.actuators = (
        actuator_cls(
            json_path=str(HD1910_M6_JSON),
            target_names_expr=(r"^(?!passive_).*",),
            kp_fw=5.0,
            vin_range=profile.battery_v,
            vin_drop_gain_range=(0.0, 0.2),
            vin_min=profile.battery_min_v,
            delay_min_lag=3,
            delay_max_lag=6,
        ),
    )
    robot.spec_fn = with_profile(robot.spec_fn, profile)
    cfg.scene.entities = {**cfg.scene.entities, "robot": robot}

    cfg.events["randomize_mass_inertia"] = EventTermCfg(
        func=randomize_total_mass,
        mode="startup",
        params={"scale_range": profile.total_mass_scale},
    )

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
