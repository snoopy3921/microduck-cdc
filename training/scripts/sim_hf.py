"""A walk-slot ONNX (ours or one from the Hub) on OUR duck model in sim: does it stand, does it walk?

Our masses (CDC_DUCK), the HD-1910 servo model, backlash, a fixed latency, no randomisation. HOME, P,
action scale and target filter as the policy needs them (a Hub card's values with --home/--kp).
Prints per run: fell or not, trunk pitch (mean, sd), height at the end, mean target step per tick.

    uv run python scripts/sim_hf.py --onnx X.onnx --home 0,-0.087,... --kp 6 --scale 1 --no-filter
"""
import argparse
import sys
from copy import deepcopy
from dataclasses import replace

import numpy as np
import onnxruntime
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab_microduck.tasks.microduck_hd1910_env_cfg import HD1910_M6_JSON

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from sim_walk import HEAD, LAST_ACTION, make_cfg  # noqa: E402

ORDER = ["left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle", "neck_pitch",
         "head_pitch", "head_yaw", "head_roll", "right_hip_yaw", "right_hip_roll", "right_hip_pitch",
         "right_knee", "right_ankle"]


def run(args, vx, servo_json):
    cfg = make_cfg(vx, 0.0, 0.0, args.delay_steps, servo_json)
    robot = deepcopy(cfg.scene.entities["robot"])
    act = robot.articulation.actuators[0]
    robot.articulation.actuators = (replace(act, kp_fw=args.kp, vin_range=(args.volts, args.volts)),)
    if args.home:
        home = dict(zip(ORDER, [float(x) for x in args.home.split(",")]))
        joint_pos = {r".*_backlash$": 0.0, **{rf"^{n}$": v for n, v in home.items()}}
        robot.init_state = replace(robot.init_state, joint_pos=joint_pos)
    cfg.scene.entities = {**cfg.scene.entities, "robot": robot}
    cfg.actions["joint_pos"].scale = args.scale
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    names = env.scene["robot"].joint_names
    default = env.scene["robot"].data.default_joint_pos[0].cpu().numpy()
    servo = [names.index(n) for n in ORDER]
    session = onnxruntime.InferenceSession(args.onnx)
    obs = env.reset()[0]["actor"]
    alpha = np.full(14, 1.0 if args.no_filter else 0.7, dtype=np.float32)
    if not args.no_filter:
        alpha[HEAD] = 0.5
    filtered, previous, steps, pitch = None, None, [], []
    robo = env.scene["robot"]
    fell_at = None
    for k in range(int(args.seconds / env.step_dt)):
        raw = session.run(None, {"obs": obs[0].cpu().numpy().astype(np.float32)[None]})[0][0]
        filtered = raw if filtered is None else alpha * raw + (1 - alpha) * filtered
        obs = env.step(torch.tensor(filtered[None], device=env.device))[0]["actor"]
        obs[0, LAST_ACTION] = torch.tensor(raw, device=env.device)
        tgt = default[servo] + args.scale * filtered
        if previous is not None:
            steps.append(np.abs(tgt - previous).mean())
        previous = tgt
        g = robo.data.projected_gravity_b[0].cpu().numpy()
        pitch.append(np.degrees(np.arctan2(-g[0], -g[2])))
        if fell_at is None and -g[2] < 0.5:
            fell_at = k * env.step_dt
    z = float(robo.data.root_link_pos_w[0, 2])
    p = np.array(pitch[len(pitch) // 2:])
    env.close()
    return (f"vx {vx:.1f} {servo_json.rsplit('/', 1)[-1]}: "
            f"{'FELL at %.1fs' % fell_at if fell_at is not None else 'up'}, pitch {p.mean():+.1f} sd {p.std():.1f}, "
            f"z {z:.3f}, step {np.degrees(np.mean(steps[len(steps) // 2:])):.2f} deg")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--home", help="14 HOME values in policy order; default: our HOME")
    ap.add_argument("--kp", type=float, default=5.0)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--no-filter", action="store_true")
    ap.add_argument("--volts", type=float, default=7.6)
    ap.add_argument("--delay-steps", type=int, default=4)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--vx", default="0,0.2")
    ap.add_argument("--servo", default=str(HD1910_M6_JSON))
    args = ap.parse_args()
    for servo in args.servo.split(","):
        for vx in args.vx.split(","):
            print("RESULT", args.onnx.rsplit("/", 2)[-2], run(args, float(vx), servo), flush=True)


if __name__ == "__main__":
    main()
