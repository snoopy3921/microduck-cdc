"""Feed the real duck's recorded observations back into the ONNX policy.

  python scripts/real_obs_check.py <policy.onnx> <recording.jsonl> [--policy stand_test]

Rebuilds the 61 observations from a robotd recording (robot.subscribe, see
_local/robot-recordings-20261218/README.md) and compares the network's targets
with the targets robotd really sent on the next tick. If robotd builds its
observations the way training did, the two agree up to robotd's action scale
and joint clamps. Only ticks that follow the previous one by 20 ms are used,
because the previous action is part of the observation.
"""

import argparse
import json

import numpy as np
import onnxruntime as ort

# Recording order has 15 joints with the mouth at index 9; the policy has 14.
POLICY_JOINTS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14]
NAMES = "Lyaw Lroll LhipP Lknee Lank neckP headP headY headR Ryaw Rroll RhipP Rknee Rank".split()
DEFAULT = np.array([0, -0.0873, -0.4579, -0.0049, 0.453, 0.3491, 0.3491, 0, 0,
                    0, 0.0873, 0.4579, 0.0049, -0.453])
LEGS = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13]


def segments(rows, policy):
    seg = []
    for r in rows:
        if r["policy"] == policy and not r["limp"]:
            seg.append(r)
        elif seg:
            yield seg
            seg = []
    if seg:
        yield seg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("onnx")
    ap.add_argument("recording")
    ap.add_argument("--policy", default="stand_test")
    ap.add_argument("--scale", type=float, default=0.955,
                    help="robotd's action scale, to turn the previous target back into the raw action")
    args = ap.parse_args()

    net = ort.InferenceSession(args.onnx)
    rows = [json.loads(line) for line in open(args.recording) if line.strip()]
    rows = [r for r in rows if "policy" in r]  # skip the battery lines
    pred, real, scales = [], [], []
    for seg in segments(rows, args.policy):
        for prev, cur, nxt in zip(seg, seg[1:], seg[2:]):
            if abs(cur["t"] - prev["t"] - 0.02) > 0.004 or abs(nxt["t"] - cur["t"] - 0.02) > 0.004:
                continue
            q = np.array(cur["q"])[POLICY_JOINTS]
            v = np.array(cur["v"])[POLICY_JOINTS]
            # Previous raw action, from the previous tick's target.
            prev_tgt = np.array(prev["tgt"])[POLICY_JOINTS]
            cur_tgt = np.array(cur["tgt"])[POLICY_JOINTS]
            last_action = (prev_tgt - DEFAULT) / args.scale
            obs = np.concatenate([cur["gyro"], cur["g"], q - DEFAULT, v, last_action, np.zeros(13)])
            act = net.run(None, {"obs": obs[None].astype(np.float32)})[0][0]
            pred.append(act)
            real.append(cur_tgt - DEFAULT)
    if not pred:
        raise SystemExit("no consecutive 20 ms ticks found")
    pred, real = np.array(pred), np.array(real)
    # Best single scale real = s * pred (robotd adapts it to the battery voltage).
    s = float((pred * real).sum() / (pred * pred).sum())
    err = real - s * pred
    print(f"{len(pred)} ticks, fitted action scale {s:.3f} (training 1.0, robotd ~0.95-0.96)")
    print("joint   corr   rmse(deg)  real std(deg)")
    for j, name in enumerate(NAMES):
        c = np.corrcoef(pred[:, j], real[:, j])[0, 1] if real[:, j].std() > 1e-6 else float("nan")
        print(f"{name:6} {c:6.3f} {np.degrees(np.sqrt((err[:, j] ** 2).mean())):9.2f} {np.degrees(real[:, j].std()):12.2f}")
    print(f"legs: corr {np.corrcoef(pred[:, LEGS].ravel(), real[:, LEGS].ravel())[0, 1]:.3f}")


if __name__ == "__main__":
    main()
