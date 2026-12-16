"""HD-1910 stand-up tasks: servos, masses, starting poses, and no side effects."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from mjlab_microduck.actuator.feetech_backlash_bam import FeetechBacklashBamActuator
from mjlab_microduck.actuator.feetech_bam import FeetechBamActuator
from mjlab_microduck.robot.cdc_duck_profile import CDC_DUCK, with_profile
from mjlab_microduck.tasks import microduck_hd1910_standup_env_cfg as standup

FLAT = "Mjlab-StandUp-Flat-MicroDuck-HD1910"
BACKLASH = "Mjlab-StandUp-Flat-Backlash-MicroDuck-HD1910"
TASKS = [FLAT, BACKLASH]
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="MuJoCo Warp needs CUDA")


def _robot(task, play=False):
    return load_env_cfg(task, play=play).scene.entities["robot"]


def _model(task):
    return _robot(task).spec_fn().compile()


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("play", [False, True])
def test_servo_settings(task, play):
    (act,) = _robot(task, play).articulation.actuators
    assert act.json_path == str(standup.HD1910_M6_JSON)
    assert act.kp_fw == 5.0
    assert act.vin_range == CDC_DUCK.battery_v == (7.0, 8.3)
    assert act.vin_min == CDC_DUCK.battery_min_v == 6.6
    assert (act.delay_min_lag, act.delay_max_lag) == (3, 6)


@pytest.mark.parametrize("task", TASKS)
def test_masses(task):
    model, stock = _model(task), _model(task.removesuffix("-HD1910"))
    assert stock.body_mass.sum() * 1e3 == pytest.approx(737.2, abs=0.1)
    assert model.body_mass.sum() * 1e3 == pytest.approx(822.0, abs=1e-3)
    assert model.body("trunk_base").mass[0] * 1e3 == pytest.approx(
        216.0 - CDC_DUCK.head_load_g, abs=0.1
    )
    head_g = 188.766 + 10 + 3 + CDC_DUCK.head_load_g
    assert model.body("jaw_soft").mass[0] * 1e3 == pytest.approx(head_g, abs=0.01)
    # Apart from the head, centres of mass stay and inertia scales with mass.
    rest = [i for i in range(1, model.nbody) if i != model.body("jaw_soft").id]
    np.testing.assert_allclose(model.body_ipos[rest], stock.body_ipos[rest], atol=1e-9)
    ratio = model.body_mass[rest] / stock.body_mass[rest]
    np.testing.assert_allclose(
        model.body_inertia[rest], stock.body_inertia[rest] * ratio[:, None], rtol=1e-5
    )


def test_head_load_matches_a_real_point_mass():
    """The edited inertial must equal MuJoCo's own sum of head plus a point mass."""
    base = _robot("Mjlab-StandUp-Flat-MicroDuck").spec_fn
    plain = with_profile(base, replace(CDC_DUCK, head_load_g=0.0))().compile()
    loaded = with_profile(base, CDC_DUCK)().compile()
    head = plain.body("jaw_soft").id
    shift = loaded.body_ipos[head] - plain.body_ipos[head]
    share = CDC_DUCK.head_load_g / 1e3 / loaded.body_mass[head]
    expected = np.array([CDC_DUCK.head_load_up_mm, 0, -CDC_DUCK.head_load_forward_mm]) / 1e3
    np.testing.assert_allclose(shift, expected * share, atol=1e-8)

    reduced = plain.body_mass[head] * CDC_DUCK.head_load_g / 1e3 / loaded.body_mass[head]
    # Trace of the inertia grows by 2 * reduced mass * distance squared.
    gain = loaded.body_inertia[head].sum() - plain.body_inertia[head].sum()
    assert gain == pytest.approx(2 * reduced * expected @ expected, rel=1e-3)

    # "Forward" must really move the duck's centre of mass forward.
    coms = []
    for model in (plain, loaded):
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        coms.append(data.subtree_com[0].copy())
    assert coms[1][0] > coms[0][0] and coms[1][2] > coms[0][2]


@needs_gpu
def test_tumbled_start():
    cfg = load_env_cfg(BACKLASH, play=True)
    cfg.scene.num_envs = 256
    cfg.events["set_ground_state"].params["tumbled_prob"] = 1.0
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    try:
        env.reset(seed=1)
        robot = env.scene["robot"]
        up = -robot.data.projected_gravity_b[:, 2]
        assert up.min() < -0.9 and up.max() > 0.9  # every orientation
        servos = robot.find_joints(r"^(?!passive_).*")[0]
        assert robot.data.joint_pos[:, servos].std(dim=0).min() > 0.1
        limits = robot.data.joint_pos_limits[:, servos]
        pos = robot.data.joint_pos[:, servos]
        assert ((pos >= limits[..., 0]) & (pos <= limits[..., 1])).all()
    finally:
        env.close()


def test_profile_has_15_servos():
    assert sum(CDC_DUCK.servos_per_body.values()) == 15


@pytest.mark.parametrize("task", TASKS)
def test_face_up_share(task):
    cfg = load_env_cfg(task)
    stages = cfg.curriculum["ground_state_mix"].params["param_stages"]
    face_up = [s["params"]["face_up_prob"] for s in stages]
    assert face_up[0] == 0.0 and face_up == sorted(face_up) and face_up[-1] == 0.5
    assert stages[-1]["step"] == 2500 * 24
    for stage in stages:
        mix = {k: v for k, v in stage["params"].items() if k != "tumbled_prob"}
        assert sum(mix.values()) == pytest.approx(1.0)
    tumbled = [s["params"]["tumbled_prob"] for s in stages]
    assert tumbled == [0.0] * (len(stages) - 1) + [standup.TUMBLED_SHARE]
    play = load_env_cfg(task, play=True)
    assert play.events["set_ground_state"].params["face_up_prob"] == 0.5


@pytest.mark.parametrize("task", TASKS)
def test_stock_task_is_unchanged(task):
    stock_id = task.removesuffix("-HD1910")
    cfg = load_env_cfg(stock_id)
    (act,) = cfg.scene.entities["robot"].articulation.actuators
    assert (act.motor_name, act.kp_fw, act.vin_range) == ("xl330", 200.0, (6.5, 8.2))
    stages = cfg.curriculum["ground_state_mix"].params["param_stages"]
    assert stages[-1]["params"]["face_up_prob"] == 0.35
    assert "asset_cfg" in cfg.events["randomize_mass_inertia"].params
    ours = load_env_cfg(task)
    assert list(ours.observations["actor"].terms) == list(cfg.observations["actor"].terms)
    assert ours.rewards.keys() == cfg.rewards.keys()
    assert load_rl_cfg(task).experiment_name != load_rl_cfg(stock_id).experiment_name
    assert load_rl_cfg(task).logger == "tensorboard"


@needs_gpu
@pytest.mark.parametrize("task", TASKS)
def test_rollout(task):
    cfg = load_env_cfg(task)
    cfg.scene.num_envs = 64
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    try:
        obs, _ = env.reset(seed=3)
        assert obs["actor"].shape == (64, 61)
        assert env.action_manager.total_action_dim == 14
        assert env.step_dt == pytest.approx(0.02)

        robot = env.scene["robot"]
        (act,) = robot.actuators
        assert isinstance(act, FeetechBamActuator)
        assert isinstance(act, FeetechBacklashBamActuator) == (task == BACKLASH)
        assert len(act.target_names) == 14
        assert not any(name.startswith("passive_") for name in act.target_names)

        total = env.sim.model.body_mass[:, robot.indexing.body_ids].sum(dim=1) * 1e3
        assert total.min() >= 822 * 0.95 - 0.1 and total.max() <= 822 * 1.05 + 0.1
        assert total.max() - total.min() > 40  # per world, not one shared value

        if task == BACKLASH:
            assert act._backlash_mask.sum() == 14
            # The limiter must start from the angle the encoder sees.
            command = act.get_command(robot.data)
            joints = robot.data.joint_pos
            raw = joints[:, robot.find_joints(r"^(?!passive_).*")[0]]
            play = joints[:, act._backlash_joint_ids]
            torch.testing.assert_close(command.pos, raw + play)

        for _ in range(30):
            obs, reward, *_ = env.step(0.3 * torch.randn(64, 14, device=env.device))
            assert torch.isfinite(obs["actor"]).all() and torch.isfinite(reward).all()
    finally:
        env.close()
