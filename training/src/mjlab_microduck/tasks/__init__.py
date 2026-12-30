import os

import torch
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner


class MicroduckOnPolicyRunner(VelocityOnPolicyRunner):
    def load(self, path, load_cfg=None, strict=True, map_location=None):
        """A checkpoint whose critic does not fit this task (another task's
        network, e.g. a stand-up one for velstand) gives only its actor
        (weights, observation normalisation, action noise): training then starts
        at iteration 0 with a new critic and a fresh curriculum. Set
        MICRODUCK_INIT_ACTOR=1 to do this even when the critic fits. Decided
        from the file itself, so every GPU worker of a multi-GPU run agrees."""
        loaded = torch.load(path, map_location=map_location, weights_only=False)
        own = self.alg.critic.state_dict()
        theirs = loaded.get("critic_state_dict", {})
        fits = own.keys() == theirs.keys() and all(own[k].shape == theirs[k].shape for k in own)
        if fits and os.environ.get("MICRODUCK_INIT_ACTOR") != "1":
            return super().load(path, load_cfg, strict, map_location)
        self.alg.actor.load_state_dict(loaded["actor_state_dict"], strict=True)
        print(f"[INFO]: actor only from {path} (iteration {loaded.get('iter')}); new critic, iteration 0")
        self._freeze_actor_while_critic_learns()
        return {}

    # Velstand runs of 2026-12-23 from the stand-up actor lost the get-up within
    # ~50 iterations, before the new critic could judge it: its first, wrong
    # advantages steer the actor. So the actor stays fixed while the critic
    # learns its values. Steps of the KL-adapted learning rate are undone, as a
    # fixed actor has KL 0 and would leave it at its 1e-2 cap.
    CRITIC_WARMUP_ITERATIONS = int(os.environ.get("MICRODUCK_CRITIC_WARMUP", "150"))

    def _freeze_actor_while_critic_learns(self) -> None:
        left = self.CRITIC_WARMUP_ITERATIONS
        if left <= 0:
            return
        alg, update = self.alg, self.alg.update

        def warmup_update():
            nonlocal left
            if left <= 0:
                return update()
            left -= 1
            learning_rate = alg.learning_rate
            for p in alg.actor.parameters():
                p.requires_grad_(False)
            try:
                return update()
            finally:
                for p in alg.actor.parameters():
                    p.requires_grad_(True)
                alg.learning_rate = learning_rate
                for group in alg.optimizer.param_groups:
                    group["lr"] = learning_rate
                if left == 0:
                    print("[INFO]: critic warm-up done, actor trains from now on", flush=True)

        alg.update = warmup_update
        print(f"[INFO]: actor fixed for {left} iterations while the new critic learns", flush=True)

    def __init__(self, env, train_cfg: dict, log_dir=None, device="cpu", **kwargs):
        super().__init__(env, train_cfg, log_dir, device, **kwargs)
        # resolve_symmetry_config injects _env into train_cfg["algorithm"]["symmetry_cfg"]
        # in-place, sharing the same dict object with self.alg.symmetry.  Replace the
        # train_cfg reference with a copy that omits _env so dump_yaml can serialize the
        # config (MjSpec is not picklable), without touching the PPO's internal reference.
        alg = train_cfg.get("algorithm", {})
        sym = alg.get("symmetry_cfg") if isinstance(alg, dict) else None
        if isinstance(sym, dict) and "_env" in sym:
            alg["symmetry_cfg"] = {k: v for k, v in sym.items() if k != "_env"}


from .microduck_velocity_env_cfg import (
    make_microduck_velocity_env_cfg,
    MicroduckRlCfg,
)
from .microduck_standup_env_cfg import (
    make_microduck_standup_env_cfg,
    MicroduckStandUpRlCfg,
)
from .microduck_velstand_env_cfg import (
    make_microduck_velstand_env_cfg,
    MicroduckVelStandRlCfg,
)
from .microduck_ground_pick_env_cfg import (
    make_microduck_ground_pick_env_cfg,
    MicroduckGroundPickRlCfg,
)
from .microduck_ball_kick_env_cfg import (
    make_microduck_ball_kick_env_cfg,
    MicroduckBallKickRlCfg,
)
from .microduck_sitstand_env_cfg import (
    make_microduck_sitstand_env_cfg,
    MicroduckSitStandRlCfg,
)
from .microduck_velocity_rollers_env_cfg import (
    make_microduck_velocity_rollers_env_cfg,
    MicroduckRollersRlCfg,
)
from .microduck_velocity_swizzle_env_cfg import (
    make_microduck_velocity_swizzle_env_cfg,
    MicroduckSwizzleRlCfg,
)
from .microduck_roller_crouch_env_cfg import (
    make_microduck_roller_crouch_env_cfg,
    MicroduckRollerCrouchRlCfg,
)
from .microduck_roller_slope_env_cfg import (
    make_microduck_roller_slope_env_cfg,
    MicroduckRollerSlopeRlCfg,
)
from .microduck_roller_standup_env_cfg import (
    make_microduck_roller_standup_env_cfg,
    MicroduckRollerStandUpRlCfg,
)
from .microduck_spin_env_cfg import (
    make_microduck_spin_env_cfg,
    MicroduckSpinRlCfg,
)
from .microduck_roulade_env_cfg import (
    make_microduck_roulade_env_cfg,
    MicroduckRouladeRlCfg,
)
from .backlash import make_backlash_variant
from .microduck_hd1910_env_cfg import (
    MicroduckHD1910RlCfg,
    make_microduck_hd1910_velocity_env_cfg,
)
from .microduck_hd1910_standup_env_cfg import (
    FTSERVO_HD1910_JSON,
    MicroduckHD1910StandUpBacklashRlCfg,
    MicroduckHD1910StandUpRlCfg,
    make_microduck_hd1910_standup_env_cfg,
)
from .microduck_balance_env_cfg import (
    MicroduckBalanceRlCfg,
    make_microduck_balance_env_cfg,
)

register_mjlab_task(
    task_id="Mjlab-Balance-Flat-MicroDuck-HD1910",
    env_cfg=make_microduck_balance_env_cfg(),
    play_env_cfg=make_microduck_balance_env_cfg(play=True),
    rl_cfg=MicroduckBalanceRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Feetech replica baseline; separate IDs preserve the upstream XL330 tasks.
for _terrain, _rough in (("Flat", False), ("Rough", True)):
    register_mjlab_task(
        task_id=f"Mjlab-Velocity-{_terrain}-MicroDuck-HD1910",
        env_cfg=make_microduck_hd1910_velocity_env_cfg(rough=_rough),
        play_env_cfg=make_microduck_hd1910_velocity_env_cfg(play=True, rough=_rough),
        rl_cfg=MicroduckHD1910RlCfg,
        runner_cls=MicroduckOnPolicyRunner,
    )

# Stand-up for our HD-1910 duck: own masses, half of the starts face up.
for _task_id, _backlash, _rl_cfg in (
    ("Mjlab-StandUp-Flat-MicroDuck-HD1910", False, MicroduckHD1910StandUpRlCfg),
    ("Mjlab-StandUp-Flat-Backlash-MicroDuck-HD1910", True, MicroduckHD1910StandUpBacklashRlCfg),
):
    register_mjlab_task(
        task_id=_task_id,
        env_cfg=make_microduck_hd1910_standup_env_cfg(backlash=_backlash),
        play_env_cfg=make_microduck_hd1910_standup_env_cfg(play=True, backlash=_backlash),
        rl_cfg=_rl_cfg,
        runner_cls=MicroduckOnPolicyRunner,
    )

# Walk, stand and get up in one network for our HD-1910 duck (velstand recipe).
# Start it from a stand-up network with --agent.resume: only the actor is taken.
from .microduck_hd1910_velstand_env_cfg import (
    MicroduckHD1910VelStandRlCfg,
    make_microduck_hd1910_velstand_env_cfg,
)

register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
# Same, but most ground starts lie on the back (face-up get-up is hard on the real duck).
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-FaceUp",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(face_up=True),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
# Run velstand_ft_2gpu's recipe (Feetech servos, velocity pushes); -Hand adds the random
# hand pushes. No hip-roll offset: trained with one (+5 deg, narrow_hips) the policy
# threw itself down every few seconds on the real duck (p3k_narrow 4500, 2026-12-24).
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Ft",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(hand_pushes=False),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Ft-Hand",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
# 2026-12-24 17:00: push 3000 (luwu servo) is still the best on the real duck but does not get up from lying face up.
# Its recipe with most ground starts on the back: Lu = luwu everywhere as push 3000; Mix = luwu legs, Feetech neck
# and head (the Feetech fit matched the real neck stalling under the head, which face-up get-ups need).
from .microduck_hd1910_standup_env_cfg import FTSERVO_HD1910_JSON as _FT, HD1910_M6_JSON as _LU  # noqa: E402

register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-FaceUp",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(hand_pushes=False, face_up=True, servo_json=str(_LU)),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU)),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
# 17:10: user: luwu with random hand pushes, and still penalise standing with the head down.
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-Hand-NeckUp",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(neck_up=True, servo_json=str(_LU)),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU)),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
# 2026-12-24 22:00: the real command latency is 0-5 ms beyond the servo model (real servo test replayed: chirp lag
# real 78/84 ms, luwu at 0 ms 76/82, at 5 ms 80/88), but training used 15-80 ms; lu_faceup 5999 in sim sways at 5 ms
# (gyro 13.6 deg/s, 2.6 Hz) and is calm at 15-40. So 5-20 ms (lags in 5 ms physics steps).
LOW_LAGS = (1, 4)
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-FaceUp-LowLag",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(hand_pushes=False, face_up=True, servo_json=str(_LU), delay_lags=LOW_LAGS),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU), delay_lags=LOW_LAGS),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-Hand-NeckUp-LowLag",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(neck_up=True, servo_json=str(_LU), delay_lags=LOW_LAGS),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU), delay_lags=LOW_LAGS),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
# 17:40: from lu_hand_neck 4250 (user: catches back pushes, but splays and squats on front pushes, sways standing).
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-Hand-FrontStep",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(neck_up=True, front_step=True, servo_json=str(_LU)),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU)),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Mix-FaceUp",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(
        hand_pushes=False, face_up=True, servo_json=str(_LU), head_servo_json=str(_FT)
    ),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU), head_servo_json=str(_FT)),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
# Same with the neck kept up and most ground starts on the back (user, 2026-12-24
# afternoon: head higher, get up from lying face up).
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Ft-NeckUp-FaceUp",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(hand_pushes=False, neck_up=True, face_up=True),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
# Neck kept up, stepping to catch front and back pushes (user, 2026-12-24 13:00).
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Step",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(neck_up_and_step=True),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Step-FaceUp",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(neck_up_and_step=True, face_up=True),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Same, with wider randomisation (head load, encoder zeros, foot friction,
# battery) for the real duck. Shares the backlash experiment folder so it can
# resume from those runs.
register_mjlab_task(
    task_id="Mjlab-StandUp-Flat-Backlash-MicroDuck-HD1910-Robust",
    env_cfg=make_microduck_hd1910_standup_env_cfg(backlash=True, robust=True),
    play_env_cfg=make_microduck_hd1910_standup_env_cfg(play=True, backlash=True, robust=True),
    rl_cfg=MicroduckHD1910StandUpBacklashRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Robust variant on Feetech's own HD-1910 servo fit, which matched the real
# duck's neck and knee sag better than the LuwuDynamics fit (2026-12-18).
register_mjlab_task(
    task_id="Mjlab-StandUp-Flat-Backlash-MicroDuck-HD1910-Robust-Ftservo",
    env_cfg=make_microduck_hd1910_standup_env_cfg(
        backlash=True, robust=True, servo_json=FTSERVO_HD1910_JSON
    ),
    play_env_cfg=make_microduck_hd1910_standup_env_cfg(
        play=True, backlash=True, robust=True, servo_json=FTSERVO_HD1910_JSON
    ),
    rl_cfg=MicroduckHD1910StandUpBacklashRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Steady variant: Feetech servo, robust ranges, 15-80 ms command latency and a
# calm head/neck (real-duck chatter of 2026-12-18).
register_mjlab_task(
    task_id="Mjlab-StandUp-Flat-Backlash-MicroDuck-HD1910-Steady",
    env_cfg=make_microduck_hd1910_standup_env_cfg(
        backlash=True, robust=True, servo_json=FTSERVO_HD1910_JSON, steady=True
    ),
    play_env_cfg=make_microduck_hd1910_standup_env_cfg(
        play=True, backlash=True, robust=True, servo_json=FTSERVO_HD1910_JSON, steady=True
    ),
    rl_cfg=MicroduckHD1910StandUpBacklashRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Steady plus the observation lags measured on the real duck.
register_mjlab_task(
    task_id="Mjlab-StandUp-Flat-Backlash-MicroDuck-HD1910-Steady-ObsLag",
    env_cfg=make_microduck_hd1910_standup_env_cfg(
        backlash=True, robust=True, servo_json=FTSERVO_HD1910_JSON, steady=True, obs_lag=True
    ),
    play_env_cfg=make_microduck_hd1910_standup_env_cfg(
        play=True, backlash=True, robust=True, servo_json=FTSERVO_HD1910_JSON, steady=True,
        obs_lag=True,
    ),
    rl_cfg=MicroduckHD1910StandUpBacklashRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Standard velocity task
register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-MicroDuck",
    env_cfg=make_microduck_velocity_env_cfg(),
    play_env_cfg=make_microduck_velocity_env_cfg(play=True),
    rl_cfg=MicroduckRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Rough-MicroDuck",
    env_cfg=make_microduck_velocity_env_cfg(rough=True),
    play_env_cfg=make_microduck_velocity_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# VelStand — walking + fall recovery + body pose control in one policy.
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-MicroDuck",
    env_cfg=make_microduck_velstand_env_cfg(),
    play_env_cfg=make_microduck_velstand_env_cfg(play=True),
    rl_cfg=MicroduckVelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-VelStand-Rough-MicroDuck",
    env_cfg=make_microduck_velstand_env_cfg(rough=True),
    play_env_cfg=make_microduck_velstand_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckVelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Stand-up task — robot starts inverted (lying on back) and must stand up
register_mjlab_task(
    task_id="Mjlab-StandUp-Flat-MicroDuck",
    env_cfg=make_microduck_standup_env_cfg(),
    play_env_cfg=make_microduck_standup_env_cfg(play=True),
    rl_cfg=MicroduckStandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-StandUp-Rough-MicroDuck",
    env_cfg=make_microduck_standup_env_cfg(rough=True),
    play_env_cfg=make_microduck_standup_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckStandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# SitStand task — commanded sit ↔ stand in one policy, gently, head commandable
register_mjlab_task(
    task_id="Mjlab-SitStand-Flat-MicroDuck",
    env_cfg=make_microduck_sitstand_env_cfg(),
    play_env_cfg=make_microduck_sitstand_env_cfg(play=True),
    rl_cfg=MicroduckSitStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-SitStand-Rough-MicroDuck",
    env_cfg=make_microduck_sitstand_env_cfg(rough=True),
    play_env_cfg=make_microduck_sitstand_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckSitStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Ground-pick task — crouch, touch the ground with the mouth tip, return to stand
register_mjlab_task(
    task_id="Mjlab-GroundPick-Flat-MicroDuck",
    env_cfg=make_microduck_ground_pick_env_cfg(),
    play_env_cfg=make_microduck_ground_pick_env_cfg(play=True),
    rl_cfg=MicroduckGroundPickRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# BallKick task — kick a 70mm/15g ball forward hard with the right foot from a
# standing start (flat terrain only — a ball on rough terrain is another task).
register_mjlab_task(
    task_id="Mjlab-BallKick-Flat-MicroDuck",
    env_cfg=make_microduck_ball_kick_env_cfg(),
    play_env_cfg=make_microduck_ball_kick_env_cfg(play=True),
    rl_cfg=MicroduckBallKickRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-GroundPick-Rough-MicroDuck",
    env_cfg=make_microduck_ground_pick_env_cfg(rough=True),
    play_env_cfg=make_microduck_ground_pick_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckGroundPickRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Roller skate velocity task (passive-wheel model; historical task id kept)
register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-MicroDuck-Rollers",
    env_cfg=make_microduck_velocity_rollers_env_cfg(),
    play_env_cfg=make_microduck_velocity_rollers_env_cfg(play=True),
    rl_cfg=MicroduckRollersRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Roller SWIZZLE task — clean classic swizzle (symmetric, feet grounded).
register_mjlab_task(
    task_id="Mjlab-Velocity-Swizzle-MicroDuck",
    env_cfg=make_microduck_velocity_swizzle_env_cfg(),
    play_env_cfg=make_microduck_velocity_swizzle_env_cfg(play=True),
    rl_cfg=MicroduckSwizzleRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-RollerCrouch-Flat-MicroDuck",
    env_cfg=make_microduck_roller_crouch_env_cfg(),
    play_env_cfg=make_microduck_roller_crouch_env_cfg(play=True),
    rl_cfg=MicroduckRollerCrouchRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-RollerSlope-Flat-MicroDuck",
    env_cfg=make_microduck_roller_slope_env_cfg(),
    play_env_cfg=make_microduck_roller_slope_env_cfg(play=True),
    rl_cfg=MicroduckRollerSlopeRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Roller STANDUP — se relever sur rollers (policy dédiée, départ au sol).
register_mjlab_task(
    task_id="Mjlab-RollerStandUp-Flat-MicroDuck",
    env_cfg=make_microduck_roller_standup_env_cfg(),
    play_env_cfg=make_microduck_roller_standup_env_cfg(play=True),
    rl_cfg=MicroduckRollerStandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Spin task — rotation rapide sur place, sur rollers (slot ground-pick).
register_mjlab_task(
    task_id="Mjlab-Spin-Flat-MicroDuck",
    env_cfg=make_microduck_spin_env_cfg(),
    play_env_cfg=make_microduck_spin_env_cfg(play=True),
    rl_cfg=MicroduckSpinRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Roulade — forward roll over the flat head top, land back on the feet.
register_mjlab_task(
    task_id="Mjlab-Roulade-Flat-MicroDuck",
    env_cfg=make_microduck_roulade_env_cfg(),
    play_env_cfg=make_microduck_roulade_env_cfg(play=True),
    rl_cfg=MicroduckRouladeRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Backlash variants — ±1° serial gear play per servo + encoder-through-backlash
# actuator feedback and joint obs (see tasks/backlash.py). Each family keeps its
# base task's collision model: Velocity → robot_walk_backlash.xml,
# VelStand/StandUp → robot_allcollisions_backlash.xml. Obs/action dims are
# unchanged vs the base tasks.
from mjlab_microduck.robot.microduck_constants import (
    MICRODUCK_BACKLASH_ROBOT_CFG,
    MICRODUCK_ROLLERS_BACKLASH_ROBOT_CFG,
    MICRODUCK_WALK_BACKLASH_ROBOT_CFG,
)

# (task_id, make_fn, make_kwargs, rl_cfg, backlash robot cfg). Task ids mirror
# the base ids with "-Backlash" inserted. Walk-model tasks get the walk
# backlash robot, roller tasks the wheels+backlash robot, the rest the
# allcollisions backlash robot — same model as their base task in each case.
_BL_ALLCOL = MICRODUCK_BACKLASH_ROBOT_CFG
_BL_WALK = MICRODUCK_WALK_BACKLASH_ROBOT_CFG
_BL_ROLLERS = MICRODUCK_ROLLERS_BACKLASH_ROBOT_CFG
_BACKLASH_TASKS = (
    ("Mjlab-Velocity-Flat-Backlash-MicroDuck", make_microduck_velocity_env_cfg, {}, MicroduckRlCfg, _BL_WALK),
    ("Mjlab-Velocity-Rough-Backlash-MicroDuck", make_microduck_velocity_env_cfg, {"rough": True}, MicroduckRlCfg, _BL_WALK),
    ("Mjlab-VelStand-Flat-Backlash-MicroDuck", make_microduck_velstand_env_cfg, {}, MicroduckVelStandRlCfg, _BL_ALLCOL),
    ("Mjlab-VelStand-Rough-Backlash-MicroDuck", make_microduck_velstand_env_cfg, {"rough": True}, MicroduckVelStandRlCfg, _BL_ALLCOL),
    ("Mjlab-StandUp-Flat-Backlash-MicroDuck", make_microduck_standup_env_cfg, {}, MicroduckStandUpRlCfg, _BL_ALLCOL),
    ("Mjlab-StandUp-Rough-Backlash-MicroDuck", make_microduck_standup_env_cfg, {"rough": True}, MicroduckStandUpRlCfg, _BL_ALLCOL),
    ("Mjlab-SitStand-Flat-Backlash-MicroDuck", make_microduck_sitstand_env_cfg, {}, MicroduckSitStandRlCfg, _BL_ALLCOL),
    ("Mjlab-SitStand-Rough-Backlash-MicroDuck", make_microduck_sitstand_env_cfg, {"rough": True}, MicroduckSitStandRlCfg, _BL_ALLCOL),
    ("Mjlab-GroundPick-Flat-Backlash-MicroDuck", make_microduck_ground_pick_env_cfg, {}, MicroduckGroundPickRlCfg, _BL_ALLCOL),
    ("Mjlab-GroundPick-Rough-Backlash-MicroDuck", make_microduck_ground_pick_env_cfg, {"rough": True}, MicroduckGroundPickRlCfg, _BL_ALLCOL),
    ("Mjlab-BallKick-Flat-Backlash-MicroDuck", make_microduck_ball_kick_env_cfg, {}, MicroduckBallKickRlCfg, _BL_ALLCOL),
    ("Mjlab-Velocity-Flat-Backlash-MicroDuck-Rollers", make_microduck_velocity_rollers_env_cfg, {}, MicroduckRollersRlCfg, _BL_ROLLERS),
    ("Mjlab-Velocity-Swizzle-Backlash-MicroDuck", make_microduck_velocity_swizzle_env_cfg, {}, MicroduckSwizzleRlCfg, _BL_ROLLERS),
    ("Mjlab-RollerCrouch-Flat-Backlash-MicroDuck", make_microduck_roller_crouch_env_cfg, {}, MicroduckRollerCrouchRlCfg, _BL_ROLLERS),
    ("Mjlab-RollerSlope-Flat-Backlash-MicroDuck", make_microduck_roller_slope_env_cfg, {}, MicroduckRollerSlopeRlCfg, _BL_ROLLERS),
)
for _task_id, _make_cfg, _kw, _rl_cfg, _robot_cfg in _BACKLASH_TASKS:
    register_mjlab_task(
        task_id=_task_id,
        env_cfg=make_backlash_variant(_make_cfg(**_kw), _robot_cfg),
        play_env_cfg=make_backlash_variant(_make_cfg(play=True, **_kw), _robot_cfg),
        rl_cfg=_rl_cfg,
        runner_cls=MicroduckOnPolicyRunner,
    )

# Real duck's effective command lag is about 10 ms (standing gyro between sim at 5 ms and 15 ms);
# 5-20 ms training learned fast stepping that flipped the real duck, 15-80 ms excludes 10 ms and sways.
MID_LAGS = (2, 10)  # 10-50 ms
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-FaceUp-MidLag",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(hand_pushes=False, face_up=True, servo_json=str(_LU), delay_lags=MID_LAGS),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU), delay_lags=MID_LAGS),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# 2026-12-25: from midlag 6750, leg target jumps charged while standing (user: reacts too hard).
LEG_RATE_WEIGHT = -1.0  # head_action_rate's weight
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-FaceUp-MidLag-Calm",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(hand_pushes=False, face_up=True, servo_json=str(_LU), delay_lags=MID_LAGS, leg_rate_weight=LEG_RATE_WEIGHT),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU), delay_lags=MID_LAGS),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# 2026-12-25: from midlag_calm 8249 (stands well, does not walk): sharper velocity tracking, calm legs only on a stand-still command.
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-FaceUp-MidLag-Walk",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(hand_pushes=False, face_up=True, servo_json=str(_LU), delay_lags=MID_LAGS, leg_rate_weight=LEG_RATE_WEIGHT, walk_focus=True),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU), delay_lags=MID_LAGS),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# 2026-12-25: from midlag_calm 8249: face-up starts along the roll, random-joint lying starts, roll_progress.
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-FaceUp-MidLag-Back",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(hand_pushes=False, face_up=True, servo_json=str(_LU), delay_lags=MID_LAGS, leg_rate_weight=LEG_RATE_WEIGHT, back_getup=True),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU), delay_lags=MID_LAGS),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# 2026-12-25 04:50: walk v2 from calm_walk 10248: yaw-rate-only turning reward, linear std 0.2 (see
# _walk_focus_v2). WalkBack adds the Back run's face-up starts and roll_progress.
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-FaceUp-MidLag-Walk2",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(hand_pushes=False, face_up=True, servo_json=str(_LU), delay_lags=MID_LAGS, leg_rate_weight=LEG_RATE_WEIGHT, walk_focus=True, walk_v2=True),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU), delay_lags=MID_LAGS),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-FaceUp-MidLag-Walk2Back",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(hand_pushes=False, face_up=True, servo_json=str(_LU), delay_lags=MID_LAGS, leg_rate_weight=LEG_RATE_WEIGHT, walk_focus=True, walk_v2=True, back_getup=True),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU), delay_lags=MID_LAGS),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# 2026-12-25 07:00: walk v3 from yanke_ft 2999: commands re-drawn every 1.5-4 s with stands and single-axis
# moves, tighter tracking stds (see _walk_focus_v3), so the duck starts walking from a calm stand.
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-FaceUp-MidLag-Walk3Back",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(hand_pushes=False, face_up=True, servo_json=str(_LU), delay_lags=MID_LAGS, leg_rate_weight=LEG_RATE_WEIGHT, walk_focus=True, walk_v3=True, back_getup=True),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU), delay_lags=MID_LAGS),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
# 07:25: yanke_ft 2999 falls far more than 8249 under head/trunk pushes from the front and side (eval_push 3 N head
# front 88 % vs 5 %); this one adds push3000's hand pushes to walk v3.
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-FaceUp-MidLag-Walk3BackPush",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(hand_pushes=True, face_up=True, servo_json=str(_LU), delay_lags=MID_LAGS, leg_rate_weight=LEG_RATE_WEIGHT, walk_focus=True, walk_v3=True, back_getup=True),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU), delay_lags=MID_LAGS),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# 2026-12-25 08:35: walk v4 (see _walk_mix_v4), from yanke_ft 2999, with and without hand pushes.
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-FaceUp-MidLag-Walk4Back",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(hand_pushes=False, face_up=True, servo_json=str(_LU), delay_lags=MID_LAGS, leg_rate_weight=LEG_RATE_WEIGHT, walk_focus=True, walk_v4=True, back_getup=True),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU), delay_lags=MID_LAGS),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-FaceUp-MidLag-Walk4BackPush",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(hand_pushes=True, face_up=True, servo_json=str(_LU), delay_lags=MID_LAGS, leg_rate_weight=LEG_RATE_WEIGHT, walk_focus=True, walk_v4=True, back_getup=True),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU), delay_lags=MID_LAGS),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# 2026-12-25 15:10: walk v5 = walk v4 (from walk4 4250) with the trunk shells colliding (now the default for every
# velstand task): on the real duck it could not roll off its back; in sim with the shells it can't either.
# 25 % of resets also start from real fallen poses (real_pose_init).
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-FaceUp-MidLag-Walk5Back",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(hand_pushes=False, face_up=True, servo_json=str(_LU), delay_lags=MID_LAGS, leg_rate_weight=LEG_RATE_WEIGHT, walk_focus=True, walk_v4=True, back_getup=True, shell_collision=True, real_poses=True),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU), delay_lags=MID_LAGS),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# 2026-12-25 15:45: our own skills on our duck model (see microduck_hd1910_skills_env_cfg).
from dataclasses import replace as _replace  # noqa: E402
from .microduck_hd1910_skills_env_cfg import make_hd1910_skill  # noqa: E402
_OUR_SKILLS = (
    ("Mjlab-BallKick-Flat-Backlash-MicroDuck-HD1910-Ours-Left", make_microduck_ball_kick_env_cfg, {"kick_foot": "left"}, MicroduckBallKickRlCfg, "hd1910_kick_left"),
    ("Mjlab-BallKick-Flat-Backlash-MicroDuck-HD1910-Ours-Right", make_microduck_ball_kick_env_cfg, {"kick_foot": "right"}, MicroduckBallKickRlCfg, "hd1910_kick_right"),
    ("Mjlab-GroundPick-Flat-Backlash-MicroDuck-HD1910-Ours", make_microduck_ground_pick_env_cfg, {}, MicroduckGroundPickRlCfg, "hd1910_ground_pick"),
    ("Mjlab-Roulade-Flat-Backlash-MicroDuck-HD1910-Ours", make_microduck_roulade_env_cfg, {}, MicroduckRouladeRlCfg, "hd1910_roulade"),
    ("Mjlab-SitStand-Flat-Backlash-MicroDuck-HD1910-Ours", make_microduck_sitstand_env_cfg, {}, MicroduckSitStandRlCfg, "hd1910_sitstand"),
)
for _task_id, _make_cfg, _kw, _rl_cfg, _exp in _OUR_SKILLS:
    register_mjlab_task(
        task_id=_task_id,
        env_cfg=make_hd1910_skill(_make_cfg, **_kw),
        play_env_cfg=make_hd1910_skill(_make_cfg, play=True, **_kw),
        rl_cfg=_replace(_rl_cfg, experiment_name=_exp, run_name=_exp),
        runner_cls=MicroduckOnPolicyRunner,
    )

# 2026-12-25 14:30: hop on our duck (see microduck_hd1910_hop_env_cfg), from the walk's actor.
from .microduck_hd1910_hop_env_cfg import make_hd1910_hop_env_cfg  # noqa: E402
register_mjlab_task(
    task_id="Mjlab-Hop-Flat-Backlash-MicroDuck-HD1910-Ours",
    env_cfg=make_hd1910_hop_env_cfg(),
    play_env_cfg=make_hd1910_hop_env_cfg(play=True),
    rl_cfg=_replace(MicroduckHD1910VelStandRlCfg, experiment_name="hd1910_hop", run_name="hd1910_hop"),
    runner_cls=MicroduckOnPolicyRunner,
)

# 2026-12-25 16:30: walk v6 = walk v5 (from walk5 5500) with the neck and head on Feetech's servo fit (legs stay luwu).
# On the real duck walk5 lay still on its back-side (neck ~0 deg) where sim got up in 0.6 s; user: "the head lacks the
# force, the nape doesn't tilt back far enough to swing the trunk round". luwu's neck is ~35 % stiffer than the real
# one (error gain 1.32 vs 0.98; real neck sags to -54 deg under the head, luwu -41, Feetech fit -56). 8249, which got
# up from the same pose on the real duck, swung neck -63 / head +39.
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-FaceUp-MidLag-Walk6Back",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(hand_pushes=False, face_up=True, servo_json=str(_LU), head_servo_json=str(_FT), delay_lags=MID_LAGS, leg_rate_weight=LEG_RATE_WEIGHT, walk_focus=True, walk_v4=True, back_getup=True, shell_collision=True, real_poses=True),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU), head_servo_json=str(_FT), delay_lags=MID_LAGS),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# 2026-12-25 17:50: kick v3. Our kick v2 (2500 it from the stock kick, target-range penalty) fell 3/3 on the real duck
# while the stock kick works there; sim said 2 %. v3 stays close to the stock kick: no target-range penalty (the bus
# clamps targets, as for the stock kick), fixed lr 1e-4 (launch flags), a checkpoint every 50 it to try the early ones.
for _side in ("Left", "Right"):
    register_mjlab_task(
        task_id=f"Mjlab-BallKick-Flat-Backlash-MicroDuck-HD1910-Ours3-{_side}",
        env_cfg=make_hd1910_skill(make_microduck_ball_kick_env_cfg, beyond_range=False, kick_foot=_side.lower()),
        play_env_cfg=make_hd1910_skill(make_microduck_ball_kick_env_cfg, play=True, beyond_range=False, kick_foot=_side.lower()),
        rl_cfg=_replace(MicroduckBallKickRlCfg, experiment_name=f"hd1910_kick_{_side.lower()}", run_name=f"hd1910_kick3_{_side.lower()}"),
        runner_cls=MicroduckOnPolicyRunner,
    )

# 2026-12-25 18:30: happy hop on our duck from Pollen's policy (see microduck_hd1910_happyhop_env_cfg).
from .microduck_hd1910_happyhop_env_cfg import make_hd1910_happyhop_env_cfg  # noqa: E402
register_mjlab_task(
    task_id="Mjlab-HappyHop-Flat-Backlash-MicroDuck-HD1910-Ours",
    env_cfg=make_hd1910_happyhop_env_cfg(),
    play_env_cfg=make_hd1910_happyhop_env_cfg(play=True),
    rl_cfg=_replace(MicroduckHD1910VelStandRlCfg, experiment_name="hd1910_happyhop", run_name="hd1910_happyhop"),
    runner_cls=MicroduckOnPolicyRunner,
)

# 2026-12-25 21:00: happy hop v2 (see make_hd1910_happyhop2_env_cfg: v1 paid standing still).
from .microduck_hd1910_happyhop_env_cfg import make_hd1910_happyhop2_env_cfg  # noqa: E402
register_mjlab_task(
    task_id="Mjlab-HappyHop2-Flat-Backlash-MicroDuck-HD1910-Ours",
    env_cfg=make_hd1910_happyhop2_env_cfg(),
    play_env_cfg=make_hd1910_happyhop2_env_cfg(play=True),
    rl_cfg=_replace(MicroduckHD1910VelStandRlCfg, experiment_name="hd1910_happyhop", run_name="hd1910_happyhop2"),
    runner_cls=MicroduckOnPolicyRunner,
)

# 2026-12-25 19:35: walk v7 = walk6 + get-up teacher standup_hd1910_v1 while down (see _getup_teacher), from walk6 7499.
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-FaceUp-MidLag-Walk7Teach",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(hand_pushes=False, face_up=True, servo_json=str(_LU), head_servo_json=str(_FT), delay_lags=MID_LAGS, leg_rate_weight=LEG_RATE_WEIGHT, walk_focus=True, walk_v4=True, back_getup=True, shell_collision=True, real_poses=True, getup_teacher=True),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU), head_servo_json=str(_FT), delay_lags=MID_LAGS),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# 2026-12-25 18:35: kick v4 = the 0.6 s window robotd gives a kick, ending at HOME (microduck_hd1910_kick4_env_cfg).
from .microduck_hd1910_kick4_env_cfg import make_hd1910_kick4_env_cfg  # noqa: E402
for _side in ("Left", "Right"):
    register_mjlab_task(
        task_id=f"Mjlab-BallKick-Flat-Backlash-MicroDuck-HD1910-Ours4-{_side}",
        env_cfg=make_hd1910_kick4_env_cfg(_side.lower()),
        play_env_cfg=make_hd1910_kick4_env_cfg(_side.lower(), play=True),
        rl_cfg=_replace(MicroduckBallKickRlCfg, experiment_name=f"hd1910_kick_{_side.lower()}", run_name=f"hd1910_kick4_{_side.lower()}"),
        runner_cls=MicroduckOnPolicyRunner,
    )

# 2026-12-25 20:50: walk v8 = walk7 + neck on its own fit of the new servo 30 (armature x4) + neck_high while standing.
# 21:25: + faceup_whip (head joints free of joint_pos_limits on the back, forward neck swing pays) and command lag
# 10-80 ms (was 10-50): walk7 marched in place on the real duck (63 deg/s, knee targets +-24 deg) but stood still in sim
# (1.8 deg/s); sim walk7 wobbles like the real one from 60 ms of command lag, while +-2 cm of trunk COM changes nothing.
from pathlib import Path as _Path  # noqa: E402
_NECK30 = _Path(__file__).resolve().parents[1] / "robot" / "hd1910" / "ftservo_hd1910_m6_neck30.json"
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-FaceUp-MidLag-Walk8",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(hand_pushes=False, face_up=True, servo_json=str(_LU), head_servo_json=str(_FT), neck_servo_json=str(_NECK30), delay_lags=(2, 16), leg_rate_weight=LEG_RATE_WEIGHT, walk_focus=True, walk_v4=True, back_getup=True, shell_collision=True, real_poses=True, getup_teacher=True, neck_high=True, faceup_whip=True),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU), head_servo_json=str(_FT), neck_servo_json=str(_NECK30), delay_lags=MID_LAGS),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# 2026-12-25 20:45: walk v9 = walk8 + stand-still cycle fix (wider leg friction/play, leg motion costs at a stop).
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-FaceUp-MidLag-Walk9",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(hand_pushes=False, face_up=True, servo_json=str(_LU), head_servo_json=str(_FT), neck_servo_json=str(_NECK30), delay_lags=(2, 16), leg_rate_weight=LEG_RATE_WEIGHT, walk_focus=True, walk_v4=True, back_getup=True, shell_collision=True, real_poses=True, getup_teacher=True, neck_high=True, faceup_whip=True, stand_still_cycle=True),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU), head_servo_json=str(_FT), neck_servo_json=str(_NECK30), delay_lags=MID_LAGS),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# 2026-12-25 23:30: walk v10 = walk9 + cradle (the trunk held where it settles on its back half, as the real shell rests).
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-FaceUp-MidLag-Walk10",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(hand_pushes=False, face_up=True, servo_json=str(_LU), head_servo_json=str(_FT), neck_servo_json=str(_NECK30), delay_lags=(2, 16), leg_rate_weight=LEG_RATE_WEIGHT, walk_focus=True, walk_v4=True, back_getup=True, shell_collision=True, real_poses=True, getup_teacher=True, neck_high=True, faceup_whip=True, stand_still_cycle=True, cradle=True),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU), head_servo_json=str(_FT), neck_servo_json=str(_NECK30), delay_lags=MID_LAGS),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# 2026-12-26 00:40: walk v11 = walk10 + trunk lock while down on the back half + cost for lying still.
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-FaceUp-MidLag-Walk11",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(hand_pushes=False, face_up=True, servo_json=str(_LU), head_servo_json=str(_FT), neck_servo_json=str(_NECK30), delay_lags=(2, 16), leg_rate_weight=LEG_RATE_WEIGHT, walk_focus=True, walk_v4=True, back_getup=True, shell_collision=True, real_poses=True, getup_teacher=True, neck_high=True, faceup_whip=True, stand_still_cycle=True, cradle=True, down_lock=True),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU), head_servo_json=str(_FT), neck_servo_json=str(_NECK30), delay_lags=MID_LAGS),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# 2026-12-26 00:50: walk v11b = walk8 + cradle + trunk lock (no walk9 friction/play DR or still-leg cost: walk10
# wobbled more than walk8 standing on the real duck).
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-FaceUp-MidLag-Walk11b",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(hand_pushes=False, face_up=True, servo_json=str(_LU), head_servo_json=str(_FT), neck_servo_json=str(_NECK30), delay_lags=(2, 16), leg_rate_weight=LEG_RATE_WEIGHT, walk_focus=True, walk_v4=True, back_getup=True, shell_collision=True, real_poses=True, getup_teacher=True, neck_high=True, faceup_whip=True, cradle=True, down_lock=True),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU), head_servo_json=str(_FT), neck_servo_json=str(_NECK30), delay_lags=MID_LAGS),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# 2026-12-26 02:00: walk4d = walk4 (Walk4Back) + servo dead band 1-4 deg, action-rate costs only upright, trunk shells,
# real fallen poses, trunk lock + lying-still cost. From walk4 4250.
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-FaceUp-MidLag-Walk4D",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(hand_pushes=False, face_up=True, servo_json=str(_LU), delay_lags=MID_LAGS, leg_rate_weight=LEG_RATE_WEIGHT, walk_focus=True, walk_v4=True, back_getup=True, shell_collision=True, real_poses=True, down_lock=True, servo_deadband=True),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU), delay_lags=MID_LAGS),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# 2026-12-26 02:15: walk4d with the lag widened to 10-80 ms (real duck: joints follow a target change ~60-95 ms later).
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-FaceUp-MidLag-Walk4DLag",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(hand_pushes=False, face_up=True, servo_json=str(_LU), delay_lags=(2, 16), leg_rate_weight=LEG_RATE_WEIGHT, walk_focus=True, walk_v4=True, back_getup=True, shell_collision=True, real_poses=True, down_lock=True, servo_deadband=True),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU), delay_lags=MID_LAGS),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# 2026-12-26 03:40: walk4e = walk4dlag + trunk lock on any down pose (more, longer, re-armed), cost for keeping still
# while not upright, cost for targets < 35 deg from the joints then, dead band 2-8 deg. Walk4E2: 42 deg, -8, 3-10 deg.
for _lvl, _sfx in ((1, "Walk4E"), (2, "Walk4E2")):
    register_mjlab_task(
        task_id=f"Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-FaceUp-MidLag-{_sfx}",
        env_cfg=make_microduck_hd1910_velstand_env_cfg(hand_pushes=False, face_up=True, servo_json=str(_LU), delay_lags=(2, 16), leg_rate_weight=LEG_RATE_WEIGHT, walk_focus=True, walk_v4=True, back_getup=True, shell_collision=True, real_poses=True, down_lock=True, servo_deadband=True, walk4e=_lvl),
        play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU), delay_lags=MID_LAGS),
        rl_cfg=MicroduckHD1910VelStandRlCfg,
        runner_cls=MicroduckOnPolicyRunner,
    )

# 2026-12-26 12:45: walk4f = walk4e + the replica walk (Pollen velstand 9599) as teacher while upright and standing still.
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-FaceUp-MidLag-Walk4F",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(hand_pushes=False, face_up=True, servo_json=str(_LU), delay_lags=(2, 16), leg_rate_weight=LEG_RATE_WEIGHT, walk_focus=True, walk_v4=True, back_getup=True, shell_collision=True, real_poses=True, down_lock=True, servo_deadband=True, walk4e=1, stand_teacher=True),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU), delay_lags=MID_LAGS),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# 2026-12-26 13:40: walk4g = walk4f + a drag on the trunk rotation while on its back (0.3-0.8 N m cap, 80 %): only a hard, full leg swing gets over.
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-FaceUp-MidLag-Walk4G",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(hand_pushes=False, face_up=True, servo_json=str(_LU), delay_lags=(2, 16), leg_rate_weight=LEG_RATE_WEIGHT, walk_focus=True, walk_v4=True, back_getup=True, shell_collision=True, real_poses=True, down_lock=True, servo_deadband=True, walk4e=1, stand_teacher=True, walk4g=True),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU), delay_lags=MID_LAGS),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# 2026-12-26 14:30: walk5p = walk5 (Walk5Back) + Pollen's smoothness settings: action rate -1.0 upright, servo
# acceleration spike and stall costs, 25 % standing envs, push +-0.3 m/s, foot friction 0.7-1.3, encoder bias +-1.5 deg.
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-FaceUp-MidLag-Walk5P",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(hand_pushes=False, face_up=True, servo_json=str(_LU), delay_lags=MID_LAGS, leg_rate_weight=LEG_RATE_WEIGHT, walk_focus=True, walk_v4=True, back_getup=True, shell_collision=True, real_poses=True, pollen_like=True),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU), delay_lags=MID_LAGS),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# walk5pl: walk5p with Pollen's command delay too (3-6 physics steps = 15-30 ms).
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-FaceUp-MidLag-Walk5PL",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(hand_pushes=False, face_up=True, servo_json=str(_LU), delay_lags=(3, 6), leg_rate_weight=LEG_RATE_WEIGHT, walk_focus=True, walk_v4=True, back_getup=True, shell_collision=True, real_poses=True, pollen_like=True),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU), delay_lags=MID_LAGS),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# 2026-12-26 15:40: walk5q = walk5p + neck held 5 deg above HOME (upright) + head shaking charged while moving.
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-FaceUp-MidLag-Walk5Q",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(hand_pushes=False, face_up=True, servo_json=str(_LU), delay_lags=MID_LAGS, leg_rate_weight=LEG_RATE_WEIGHT, walk_focus=True, walk_v4=True, back_getup=True, shell_collision=True, real_poses=True, pollen_like=True, walk5q=True),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU), delay_lags=MID_LAGS),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# 2026-12-26 17:00: walk5q + Yanke01 as the get-up teacher while down (user: learn its get-up only); 18:00 one speed.
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-FaceUp-MidLag-Walk5Y",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(hand_pushes=False, face_up=True, servo_json=str(_LU), delay_lags=MID_LAGS, leg_rate_weight=LEG_RATE_WEIGHT, walk_focus=True, walk_v4=True, back_getup=True, shell_collision=True, real_poses=True, pollen_like=True, walk5q=True, yanke_teacher=True, fixed_speed=True),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU), delay_lags=MID_LAGS),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# 2026-12-26 23:10: walk6y = walk5q + Yanke01 teaching walk and get-up (legs always, head while down) + one speed, no drift cost.
# 23:45: + legs, hip blocks, ankle housings and neck touch the floor (limb_floor): walk5q now stuck on its back in sim as on the real duck.
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-FaceUp-MidLag-Walk6Y",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(hand_pushes=False, face_up=True, servo_json=str(_LU), delay_lags=MID_LAGS, leg_rate_weight=LEG_RATE_WEIGHT, walk_focus=True, walk_v4=True, back_getup=True, shell_collision=True, real_poses=True, pollen_like=True, walk5q=True, fixed_speed=True, yanke_full=True, limb_floor=True),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU), delay_lags=MID_LAGS, limb_floor=True),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# 2026-12-27 02:20: walk6z = walk6y + random hip roll/pitch offsets per leg + cost on uneven left/right steps + leg jerk (user: steps uneven on the real duck).
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-FaceUp-MidLag-Walk6Z",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(hand_pushes=False, face_up=True, servo_json=str(_LU), delay_lags=MID_LAGS, leg_rate_weight=LEG_RATE_WEIGHT, walk_focus=True, walk_v4=True, back_getup=True, shell_collision=True, real_poses=True, pollen_like=True, walk5q=True, fixed_speed=True, yanke_full=True, limb_floor=True, even_legs=True),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU), delay_lags=MID_LAGS, limb_floor=True),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# 2026-12-27 02:50: walk6r = walk6z + a run command (RUN_VX forward) in the fixed set; Yanke neutral while running upright.
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-FaceUp-MidLag-Walk6R",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(hand_pushes=False, face_up=True, servo_json=str(_LU), delay_lags=MID_LAGS, leg_rate_weight=LEG_RATE_WEIGHT, walk_focus=True, walk_v4=True, back_getup=True, shell_collision=True, real_poses=True, pollen_like=True, walk5q=True, fixed_speed=True, yanke_full=True, limb_floor=True, even_legs=True, run_speed=True),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU), delay_lags=MID_LAGS, limb_floor=True, run_speed=True),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# 2026-12-27 14:10: walk6r2 = walk6r + run command 0.6, linear run-speed reward, leg jerk x0.25 while running (user: run faster).
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-FaceUp-MidLag-Walk6R2",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(hand_pushes=False, face_up=True, servo_json=str(_LU), delay_lags=MID_LAGS, leg_rate_weight=LEG_RATE_WEIGHT, walk_focus=True, walk_v4=True, back_getup=True, shell_collision=True, real_poses=True, pollen_like=True, walk5q=True, fixed_speed=True, yanke_full=True, limb_floor=True, even_legs=True, run_speed=True, run_fast=True),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU), delay_lags=MID_LAGS, limb_floor=True, run_speed=True),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# 2026-12-27 18:00 walk6r3: walk6r2 + calmer running (jerk x0.6, 3.5 cm swing clearance, nose-down lean cost, speed pay
# halved); user: run pose and fewer stumbles matter more than speed.
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-FaceUp-MidLag-Walk6R3",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(hand_pushes=False, face_up=True, servo_json=str(_LU), delay_lags=MID_LAGS, leg_rate_weight=LEG_RATE_WEIGHT, walk_focus=True, walk_v4=True, back_getup=True, shell_collision=True, real_poses=True, pollen_like=True, walk5q=True, fixed_speed=True, yanke_full=True, limb_floor=True, even_legs=True, run_speed=True, run_fast=True, run_calm=True),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU), delay_lags=MID_LAGS, limb_floor=True, run_speed=True),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
# 2026-12-29 walk7h: walk6r3 + the whole head range from the start, more standing (the duck stands still with its head anywhere),
# turning 2.0 rad/s, backing 0.4 m/s, leg jerk cost x1.5
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-FaceUp-MidLag-Walk7H",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(hand_pushes=False, face_up=True, servo_json=str(_LU), delay_lags=MID_LAGS, leg_rate_weight=LEG_RATE_WEIGHT, walk_focus=True, walk_v4=True, back_getup=True, shell_collision=True, real_poses=True, pollen_like=True, walk5q=True, fixed_speed=True, yanke_full=True, limb_floor=True, even_legs=True, run_speed=True, run_fast=True, run_calm=True, head_anywhere=True, turn_back_fast=True),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU), delay_lags=MID_LAGS, limb_floor=True, run_speed=True),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
# walk7hc: walk7h with the head jerk cost doubled (calmer head, maybe looser tracking)
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-FaceUp-MidLag-Walk7HC",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(hand_pushes=False, face_up=True, servo_json=str(_LU), delay_lags=MID_LAGS, leg_rate_weight=LEG_RATE_WEIGHT, walk_focus=True, walk_v4=True, back_getup=True, shell_collision=True, real_poses=True, pollen_like=True, walk5q=True, fixed_speed=True, yanke_full=True, limb_floor=True, even_legs=True, run_speed=True, run_fast=True, run_calm=True, head_anywhere=True, turn_back_fast=True, head_jerk_weight=-1.0),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU), delay_lags=MID_LAGS, limb_floor=True, run_speed=True),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# 2026-12-29 04:40 walk7hb (from walk7hc 24995): + a linear pay on backing speed (backing stayed at ~0.24 m/s for 0.4)
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-FaceUp-MidLag-Walk7HB",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(hand_pushes=False, face_up=True, servo_json=str(_LU), delay_lags=MID_LAGS, leg_rate_weight=LEG_RATE_WEIGHT, walk_focus=True, walk_v4=True, back_getup=True, shell_collision=True, real_poses=True, pollen_like=True, walk5q=True, fixed_speed=True, yanke_full=True, limb_floor=True, even_legs=True, run_speed=True, run_fast=True, run_calm=True, head_anywhere=True, turn_back_fast=True, head_jerk_weight=-1.0, back_fast=True),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU), delay_lags=MID_LAGS, limb_floor=True, run_speed=True),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# walk7hbt: walk7hb + the half-speed turns (+-1.0) in the command set
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-FaceUp-MidLag-Walk7HBT",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(hand_pushes=False, face_up=True, servo_json=str(_LU), delay_lags=MID_LAGS, leg_rate_weight=LEG_RATE_WEIGHT, walk_focus=True, walk_v4=True, back_getup=True, shell_collision=True, real_poses=True, pollen_like=True, walk5q=True, fixed_speed=True, yanke_full=True, limb_floor=True, even_legs=True, run_speed=True, run_fast=True, run_calm=True, head_anywhere=True, turn_back_fast=True, head_jerk_weight=-1.0, back_fast=True, half_turn=True),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU), delay_lags=MID_LAGS, limb_floor=True, run_speed=True),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# 2026-12-29 08:30 walk7hg (from walk7hbt 27994): + a steady gaze while walking (camera angular velocity cost -0.05)
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-FaceUp-MidLag-Walk7HG",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(hand_pushes=False, face_up=True, servo_json=str(_LU), delay_lags=MID_LAGS, leg_rate_weight=LEG_RATE_WEIGHT, walk_focus=True, walk_v4=True, back_getup=True, shell_collision=True, real_poses=True, pollen_like=True, walk5q=True, fixed_speed=True, yanke_full=True, limb_floor=True, even_legs=True, run_speed=True, run_fast=True, run_calm=True, head_anywhere=True, turn_back_fast=True, head_jerk_weight=-1.0, back_fast=True, half_turn=True, gaze_weight=-0.05),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU), delay_lags=MID_LAGS, limb_floor=True, run_speed=True),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# 2026-12-29 08:30 walk7hg2 (from walk7hbt 27994): + a steady gaze while walking (camera angular velocity cost -0.15)
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-FaceUp-MidLag-Walk7HG2",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(hand_pushes=False, face_up=True, servo_json=str(_LU), delay_lags=MID_LAGS, leg_rate_weight=LEG_RATE_WEIGHT, walk_focus=True, walk_v4=True, back_getup=True, shell_collision=True, real_poses=True, pollen_like=True, walk5q=True, fixed_speed=True, yanke_full=True, limb_floor=True, even_legs=True, run_speed=True, run_fast=True, run_calm=True, head_anywhere=True, turn_back_fast=True, head_jerk_weight=-1.0, back_fast=True, half_turn=True, gaze_weight=-0.15),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU), delay_lags=MID_LAGS, limb_floor=True, run_speed=True),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# 2026-12-29 22:20 walk7i (from walk7hg2 30993): neck 12 deg back of HOME, a 30 g heavier beak, Follow's turns
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910-Lu-FaceUp-MidLag-Walk7I",
    env_cfg=make_microduck_hd1910_velstand_env_cfg(hand_pushes=False, face_up=True, servo_json=str(_LU), delay_lags=MID_LAGS, leg_rate_weight=LEG_RATE_WEIGHT, walk_focus=True, walk_v4=True, back_getup=True, shell_collision=True, real_poses=True, pollen_like=True, walk5q=True, fixed_speed=True, yanke_full=True, limb_floor=True, even_legs=True, run_speed=True, run_fast=True, run_calm=True, head_anywhere=True, turn_back_fast=True, head_jerk_weight=-1.0, back_fast=True, half_turn=True, gaze_weight=-0.15, neck_back=True, follow_turns=True),
    play_env_cfg=make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(_LU), delay_lags=MID_LAGS, limb_floor=True, run_speed=True),
    rl_cfg=MicroduckHD1910VelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# 2026-12-27 02:40: roulade on our duck, taught by Yanke01's roulade (microduck_hd1910_roulade_y_env_cfg); limb floor.
from .microduck_hd1910_roulade_y_env_cfg import make_hd1910_roulade_y_env_cfg  # noqa: E402
_ROUL_Y_RL = _replace(MicroduckRouladeRlCfg, experiment_name="hd1910_roulade", run_name="hd1910_roulade_y",
                      actor=_replace(MicroduckRouladeRlCfg.actor, distribution_cfg={**MicroduckRouladeRlCfg.actor.distribution_cfg, "init_std": 0.5}))
register_mjlab_task(
    task_id="Mjlab-Roulade-Flat-Backlash-MicroDuck-HD1910-Yanke",
    env_cfg=make_hd1910_roulade_y_env_cfg(),
    play_env_cfg=make_hd1910_roulade_y_env_cfg(play=True),
    rl_cfg=_ROUL_Y_RL,
    runner_cls=MicroduckOnPolicyRunner,
)

# 2026-12-27 22:00: roulade_y5 = y4b (Yanke, std 0.5) + neck on the servo-30 fit + tight standing pay after the roll
# (microduck_hd1910_roulade_y_env_cfg). Resume from roulade_y4b model_8500.
register_mjlab_task(
    task_id="Mjlab-Roulade-Flat-Backlash-MicroDuck-HD1910-Yanke5",
    env_cfg=make_hd1910_roulade_y_env_cfg(neck30=True, steady=True),
    play_env_cfg=make_hd1910_roulade_y_env_cfg(play=True, neck30=True),
    rl_cfg=_replace(_ROUL_Y_RL, run_name="hd1910_roulade_y5"),
    runner_cls=MicroduckOnPolicyRunner,
)

# 2026-12-27 22:10: roulade_y5n = y5 without the standing terms (neck fit alone), the A/B for y5.
register_mjlab_task(
    task_id="Mjlab-Roulade-Flat-Backlash-MicroDuck-HD1910-Yanke5N",
    env_cfg=make_hd1910_roulade_y_env_cfg(neck30=True),
    play_env_cfg=make_hd1910_roulade_y_env_cfg(play=True, neck30=True),
    rl_cfg=_replace(_ROUL_Y_RL, run_name="hd1910_roulade_y5n"),
    runner_cls=MicroduckOnPolicyRunner,
)

# 2026-12-28 01:30: roulade_y6 = y5n + straight head + half tuck before the roll (user); y6s = straight head only (A/B).
# Resume from roulade_y5n model_12000.
register_mjlab_task(
    task_id="Mjlab-Roulade-Flat-Backlash-MicroDuck-HD1910-Yanke6",
    env_cfg=make_hd1910_roulade_y_env_cfg(neck30=True, straight_head=True, pre_tuck=True),
    play_env_cfg=make_hd1910_roulade_y_env_cfg(play=True, neck30=True),
    rl_cfg=_replace(_ROUL_Y_RL, run_name="hd1910_roulade_y6"),
    runner_cls=MicroduckOnPolicyRunner,
)
register_mjlab_task(
    task_id="Mjlab-Roulade-Flat-Backlash-MicroDuck-HD1910-Yanke6S",
    env_cfg=make_hd1910_roulade_y_env_cfg(neck30=True, straight_head=True),
    play_env_cfg=make_hd1910_roulade_y_env_cfg(play=True, neck30=True),
    rl_cfg=_replace(_ROUL_Y_RL, run_name="hd1910_roulade_y6s"),
    runner_cls=MicroduckOnPolicyRunner,
)

# 2026-12-28 03:20: roulade_y7 / y7b = y6 + brake after the roll (weight -0.5 / -2.0). Resume from roulade_y6 model_14000.
for _tid, _w, _rn in (("Mjlab-Roulade-Flat-Backlash-MicroDuck-HD1910-Yanke7", -0.5, "hd1910_roulade_y7"),
                      ("Mjlab-Roulade-Flat-Backlash-MicroDuck-HD1910-Yanke7B", -2.0, "hd1910_roulade_y7b")):
    register_mjlab_task(
        task_id=_tid,
        env_cfg=make_hd1910_roulade_y_env_cfg(neck30=True, straight_head=True, pre_tuck=True, brake=_w),
        play_env_cfg=make_hd1910_roulade_y_env_cfg(play=True, neck30=True),
        rl_cfg=_replace(_ROUL_Y_RL, run_name=_rn),
        runner_cls=MicroduckOnPolicyRunner,
    )

# 2026-12-28 03:35: roulade_y8 / y8b = y6 without the pre-roll half tuck (on the duck y6 14000 hesitated and did not roll in
# 7/11 presses; user: drop the pose shaping) + brake after the roll (y6 started a second roll at ~1.5 s on the duck).
# Brake weight -0.5 / -2.0. Resume from roulade_y6 model_14000.
for _tid, _w, _rn in (("Mjlab-Roulade-Flat-Backlash-MicroDuck-HD1910-Yanke8", -0.5, "hd1910_roulade_y8"),
                      ("Mjlab-Roulade-Flat-Backlash-MicroDuck-HD1910-Yanke8B", -2.0, "hd1910_roulade_y8b")):
    register_mjlab_task(
        task_id=_tid,
        env_cfg=make_hd1910_roulade_y_env_cfg(neck30=True, straight_head=True, brake=_w),
        play_env_cfg=make_hd1910_roulade_y_env_cfg(play=True, neck30=True),
        rl_cfg=_replace(_ROUL_Y_RL, run_name=_rn),
        runner_cls=MicroduckOnPolicyRunner,
    )

# 2026-12-28 04:30: roulade_y9 = y6s (straight head, no pre-tuck) + walk-like starts + cost for not rolling by 0.4 s;
# y9b = y9 + brake after the roll (-0.5). Resume from roulade_y6s model_14999. Play cfg keeps walk-like starts (eval).
for _tid, _br, _rn in (("Mjlab-Roulade-Flat-Backlash-MicroDuck-HD1910-Yanke9", 0.0, "hd1910_roulade_y9"),
                       ("Mjlab-Roulade-Flat-Backlash-MicroDuck-HD1910-Yanke9B", -0.5, "hd1910_roulade_y9b")):
    register_mjlab_task(
        task_id=_tid,
        env_cfg=make_hd1910_roulade_y_env_cfg(neck30=True, straight_head=True, brake=_br, walk_start=True, commit=True),
        play_env_cfg=make_hd1910_roulade_y_env_cfg(play=True, neck30=True, walk_start=True),
        rl_cfg=_replace(_ROUL_Y_RL, run_name=_rn),
        runner_cls=MicroduckOnPolicyRunner,
    )

# 2026-12-27 14:15: roulade_y2 = tight imitation (std 0.15 rad); y1 stayed face-up after the roll.
from .microduck_hd1910_roulade_y_env_cfg import ROULADE_IMITATE_STD_Y2  # noqa: E402
register_mjlab_task(
    task_id="Mjlab-Roulade-Flat-Backlash-MicroDuck-HD1910-Yanke2",
    env_cfg=make_hd1910_roulade_y_env_cfg(imitate_std=ROULADE_IMITATE_STD_Y2),
    play_env_cfg=make_hd1910_roulade_y_env_cfg(play=True),
    rl_cfg=_ROUL_Y_RL,
    runner_cls=MicroduckOnPolicyRunner,
)


# 2026-12-28 05:00: headstand ("trồng cây chuối") = roll onto the head from the walk stance and hold (see
# microduck_hd1910_headstand_env_cfg). Resume from roulade_y9. HS = neck torque cost -5, HSN = -20.
from .microduck_hd1910_headstand_env_cfg import make_hd1910_headstand_env_cfg  # noqa: E402
for _tid, _nt, _rn in (("Mjlab-Headstand-Flat-Backlash-MicroDuck-HD1910-HS", -5.0, "hd1910_headstand"),
                       ("Mjlab-Headstand-Flat-Backlash-MicroDuck-HD1910-HSN", -20.0, "hd1910_headstand_n")):
    register_mjlab_task(
        task_id=_tid,
        env_cfg=make_hd1910_headstand_env_cfg(neck_torque_weight=_nt),
        play_env_cfg=make_hd1910_headstand_env_cfg(play=True),
        rl_cfg=_replace(_ROUL_Y_RL, run_name=_rn),
        runner_cls=MicroduckOnPolicyRunner,
    )

# 2026-12-28 evening: HSL = HSN with the real duck's lags (obs 1-3 / IMU 0-2 / action 2-14 steps, Feetech fit on
# neck and head), which reproduce the real 2 s falls in sim; HSLR = HSL with action rate -0.5 (was -0.1).
for _tid, _ar, _rn in (("Mjlab-Headstand-Flat-Backlash-MicroDuck-HD1910-HSL", None, "hd1910_headstand_l"),
                       ("Mjlab-Headstand-Flat-Backlash-MicroDuck-HD1910-HSLR", -0.5, "hd1910_headstand_lr")):
    register_mjlab_task(
        task_id=_tid,
        env_cfg=make_hd1910_headstand_env_cfg(neck_torque_weight=-20.0, real_lags=True, action_rate_weight=_ar),
        play_env_cfg=make_hd1910_headstand_env_cfg(play=True, real_lags=True),
        rl_cfg=_replace(_ROUL_Y_RL, run_name=_rn),
        runner_cls=MicroduckOnPolicyRunner,
    )

# HS2 = HS with no fall termination: a fall pays -20 once, then the legs are paid to go limp (relax_after_fall).
register_mjlab_task(  # 2026-12-29 HSB, from HSLR 20750: the head rocks on a point (see BUMP_R there)
    task_id="Mjlab-Headstand-Flat-Backlash-MicroDuck-HD1910-HSB",
    env_cfg=make_hd1910_headstand_env_cfg(neck_torque_weight=-20.0, real_lags=True, action_rate_weight=-0.5, rocking_head=True),
    play_env_cfg=make_hd1910_headstand_env_cfg(play=True, real_lags=True, rocking_head=True),
    rl_cfg=_replace(_ROUL_Y_RL, run_name="hd1910_headstand_b"),
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Headstand-Flat-Backlash-MicroDuck-HD1910-HS2",
    env_cfg=make_hd1910_headstand_env_cfg(relax_after_fall=True),
    play_env_cfg=make_hd1910_headstand_env_cfg(play=True),
    rl_cfg=_replace(_ROUL_Y_RL, run_name="hd1910_headstand_2"),
    runner_cls=MicroduckOnPolicyRunner,
)
