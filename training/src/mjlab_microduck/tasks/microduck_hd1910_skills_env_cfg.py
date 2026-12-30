"""Our duck's own skills (2026-12-25, user: "train our own, no workaround").

The stock HD-1910 skills on the duck (kick_left/right from BallKick, ground_pick, roulade, sitstand) were trained on
the stock model. These are the same tasks on ours, as the velstand walk is: backlash, HD-1910 luwu servo fit, our
masses (CDC_DUCK), 10-50 ms command lag, and the trunk shells colliding. Obs (61) and actions (14) keep the unified
layout, HOME is the same as the walk's, so robotd hands over between them as before. Fine-tuned from the stock
HD-1910 networks (same 61-512-256-128-14 MLP), actor only.
"""
from copy import deepcopy
from dataclasses import replace

from mjlab.envs import ManagerBasedRlEnvCfg

from mjlab_microduck.robot.cdc_duck_profile import with_shell_collisions
from mjlab_microduck.robot.microduck_constants import MICRODUCK_BACKLASH_ROBOT_CFG

from .backlash import make_backlash_variant
from mjlab.managers.reward_manager import RewardTermCfg

from .microduck_hd1910_standup_env_cfg import HD1910_M6_JSON, apply_hd1910_duck, target_beyond_range

SKILL_LAGS = (2, 10)  # 10-50 ms, like the walk (MID_LAGS)
# 2026-12-25 15:30: our kicks (from the stock ones) put out actions of 6-18 rad by 1000-1500 it, growing as they
# trained (eval_handoff.py); the stock kick_right on the real duck ran away to -5500 deg targets. The servo targets
# past the joint ranges are charged, as in our stand-up and walk.
BEYOND_RANGE_WEIGHT = -1.0


def add_shells(cfg: ManagerBasedRlEnvCfg) -> None:
    robot = deepcopy(cfg.scene.entities["robot"])
    robot.spec_fn = with_shell_collisions(robot.spec_fn)
    robot.collisions = tuple(
        replace(c, condim={r"^(left|right)_shell_collision$": 3, **c.condim}) if isinstance(c.condim, dict) else c
        for c in robot.collisions)
    cfg.scene.entities = {**cfg.scene.entities, "robot": robot}


def make_hd1910_skill(make_base, play: bool = False, beyond_range: bool = True, neck_servo_json: str | None = None,
                     **kw) -> ManagerBasedRlEnvCfg:
    cfg = make_backlash_variant(make_base(play=play, **kw), MICRODUCK_BACKLASH_ROBOT_CFG)
    apply_hd1910_duck(cfg, backlash=True, servo_json=str(HD1910_M6_JSON), delay_lags=SKILL_LAGS,
                      neck_servo_json=neck_servo_json)
    add_shells(cfg)
    if beyond_range:
        cfg.rewards["target_beyond_range"] = RewardTermCfg(func=target_beyond_range, weight=BEYOND_RANGE_WEIGHT)
    return cfg
