"""The duck's walk policy (velstand, the ONNX robotd runs) in sim, to compare its gait with a real recording.

Same servo model as the policy was trained with (1910_m6, P5, backlash), our duck's masses (CDC_DUCK),
no randomisation, a fixed command and a fixed command latency. Like robotd: action scale 0.955 and the
walk's low-pass on the targets (head 0.5, legs 0.7), with the raw policy output as the last-action
observation. One JSON line per policy step: q, target, gravity, gyro (same units as deploy/record.py).

    uv run python scripts/sim_walk.py --vx 0.2 --delay-steps 4 --seconds 20 --out ../_local/walk/sim_vx0.2.jsonl
"""
import argparse
import json
import math
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import onnxruntime
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab_microduck.actuator.feetech_backlash_bam import FeetechBacklashBamActuatorCfg
from mjlab_microduck.robot.cdc_duck_profile import CDC_DUCK, with_profile
from mjlab_microduck.tasks.backlash import make_backlash_variant
from mjlab_microduck.tasks.microduck_hd1910_env_cfg import HD1910_M6_JSON
from mjlab_microduck.tasks.microduck_velstand_env_cfg import make_microduck_velstand_env_cfg

ROBOTD_ACTION_SCALE = 0.955
HEAD = slice(5, 9)                 # neck_pitch, head_pitch, head_yaw, head_roll in the 14 actions
LAST_ACTION = slice(34, 48)        # gyro 3, gravity 3, q 14, v 14, last action 14, commands 13


def make_cfg(vx, vy, wz, delay_steps, servo_json, vel_lag=0, imu_lag=0, noise=False, volts=7.9):
    cfg = make_backlash_variant(make_microduck_velstand_env_cfg(play=True, rough=False))
    robot = deepcopy(cfg.scene.entities["robot"])
    robot.articulation.actuators = (FeetechBacklashBamActuatorCfg(
        json_path=servo_json, target_names_expr=(r"^(?!passive_).*",), kp_fw=5.0,
        vin_range=(volts, volts), vin_drop_gain_range=(0.1, 0.1), vin_min=7.0,
        delay_min_lag=delay_steps, delay_max_lag=delay_steps),)
    robot.spec_fn = with_profile(robot.spec_fn, CDC_DUCK)
    cfg.scene.entities = {**cfg.scene.entities, "robot": robot}
    cfg.scene.num_envs = 1
    for name in [n for n, e in cfg.events.items() if getattr(e, "mode", None) != "reset" or "random" in n]:
        cfg.events.pop(name)
    cfg.curriculum = {}
    cfg.terminations = {}
    cfg.episode_length_s = 1e6
    twist = cfg.commands["twist"]
    twist.ranges.lin_vel_x = (vx, vx)
    twist.ranges.lin_vel_y = (vy, vy)
    twist.ranges.ang_vel_z = (wz, wz)
    twist.heading_command = False
    twist.ranges.heading = None
    twist.rel_standing_envs = 0.0
    twist.resampling_time_range = (1e6, 1e6)
    for name in ("head_pose", "body_pose"):
        if name in cfg.commands and hasattr(cfg.commands[name], "ranges"):
            r = cfg.commands[name].ranges
            if isinstance(r, tuple):
                cfg.commands[name].ranges = tuple((0.0, 0.0) for _ in r)
    actor = cfg.observations["actor"]
    actor.enable_corruption = noise
    # Observation lag as measured on the real duck: joint_vel ~38 ms, IMU up to 30 ms (policy steps).
    for name, lag in (("joint_vel", vel_lag), ("base_ang_vel", imu_lag), ("projected_gravity", imu_lag)):
        if lag:
            actor.terms[name] = deepcopy(actor.terms[name])
            actor.terms[name].delay_min_lag = actor.terms[name].delay_max_lag = lag
    for name in ("base_ang_vel", "projected_gravity"):
        if "max_angle_deg" in actor.terms[name].params:
            actor.terms[name].params["max_angle_deg"] = 0.0
    cfg.actions["joint_pos"].scale = ROBOTD_ACTION_SCALE
    return cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", default="../_local/walk/model/policy.onnx")
    ap.add_argument("--vx", type=float, default=0.2)
    ap.add_argument("--vy", type=float, default=0.0)
    ap.add_argument("--wz", type=float, default=0.0)
    ap.add_argument("--delay-steps", type=int, default=4, help="command latency in 5 ms physics steps")
    ap.add_argument("--servo-json", default=str(HD1910_M6_JSON))
    ap.add_argument("--no-filter", action="store_true")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--vel-lag", type=int, default=0, help="joint_vel observation lag, 20 ms policy steps")
    ap.add_argument("--imu-lag", type=int, default=0, help="gyro and gravity observation lag, policy steps")
    ap.add_argument("--noise", action="store_true", help="training observation noise")
    ap.add_argument("--volts", type=float, default=7.9, help="battery voltage (use the recording's)")
    ap.add_argument("--kick", type=float, default=0.0, help="trunk pitch-rate kick at 2 s, deg/s (+ tips it back)")
    ap.add_argument("--neck", type=float, help="start with neck_pitch this many degrees from home (real duck after get-up: about -70)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = make_cfg(args.vx, args.vy, args.wz, args.delay_steps, args.servo_json,
                   args.vel_lag, args.imu_lag, args.noise, args.volts)
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    session = onnxruntime.InferenceSession(args.onnx)
    obs, _ = env.reset()
    obs = obs["actor"]
    assert obs.shape[-1] == 61, obs.shape
    obs[0, 48:51] = torch.tensor([args.vx, args.vy, args.wz], device=env.device)
    alpha = np.full(14, 1.0 if args.no_filter else 0.7, dtype=np.float32)
    if not args.no_filter:
        alpha[HEAD] = 0.5
    filtered = None
    term = env.action_manager.get_term("joint_pos")
    default = env.scene["robot"].data.default_joint_pos[0]
    names = env.scene["robot"].joint_names
    servo_ids = [i for i, n in enumerate(names) if not n.startswith("passive_")]
    if args.neck is not None:
        robot0 = env.scene["robot"]
        qpos = robot0.data.default_joint_pos.clone()
        qpos[:, names.index("neck_pitch")] += math.radians(args.neck)
        robot0.write_joint_state_to_sim(qpos, torch.zeros_like(qpos))
        env.sim.forward()
        obs = env.observation_manager.compute()["actor"]
    out = open(args.out, "w")
    out.write(json.dumps({"meta": vars(args)}) + "\n")
    dt = env.step_dt
    robot = env.scene["robot"]
    for k in range(int(args.seconds / dt)):
        if args.kick and k == round(2.0 / dt):
            vel = robot.data.root_link_vel_w.clone()
            vel[0, 4] += math.radians(args.kick)
            robot.write_root_link_velocity_to_sim(vel)
        o = obs[0].detach().cpu().numpy().astype(np.float32)
        raw = session.run(None, {"obs": o[None]})[0][0]
        filtered = raw if filtered is None else alpha * raw + (1 - alpha) * filtered
        obs, *_ = env.step(torch.tensor(filtered[None], device=env.device))
        obs = obs["actor"]
        obs[0, LAST_ACTION] = torch.tensor(raw, device=env.device)   # robotd feeds back the raw output
        obs[0, 48:51] = torch.tensor([args.vx, args.vy, args.wz], device=env.device)  # robotd feeds the joystick twist as is
        o2 = obs[0].detach().cpu().numpy()
        q = (o2[6:20] + default[servo_ids].detach().cpu().numpy()).tolist()
        tgt = term._processed_actions[0].detach().cpu().numpy().tolist()
        out.write(json.dumps({"t": round(k * dt, 4), "policy": "walk", "g": o2[3:6].tolist(),
                              "gyro": o2[0:3].tolist(), "q": q, "tgt": tgt,
                              "pos": robot.data.root_link_pos_w[0].tolist(),
                              "vb": robot.data.root_link_lin_vel_b[0].tolist(),
                              "wb": robot.data.root_link_ang_vel_b[0].tolist()}) + "\n")
    out.close()
    pos = env.scene["robot"].data.root_link_pos_w[0].cpu().numpy()
    print(f"done: {args.out}; trunk at {np.round(pos, 3)} after {args.seconds}s", file=sys.stderr)


if __name__ == "__main__":
    main()
