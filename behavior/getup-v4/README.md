# getup

`policy.onnx`: our stand-up network for the HD-1910 duck, `standup_hd1910_v4`. Not deployed: on 2026-12-22 it ran on the robot as `stand_test`, unfiltered and without the hand-over to the walk. It stood badly, and the duck lost power during its servo jerks (all 14 targets jumping at once), so v1 filtered went back in `behavior/getup` the same day.

- sha256 `5a225bebc0011dc86612ec439971a5f81355f0e4ccd819759f846f367ee177fa`
- Trained 2026-12-18 on the 5080 machine, run `2026-12-18_13-58-40_steady_obslag_v4`, `model_16400.pt` (the run stopped at iteration 16399 of 16547; this is its last checkpoint). Fine-tuned from v3 (`2026-12-18_12-12-06_steady_v3/model_15747.pt`), which came from v2. The ONNX is the run's own export; it gives the same targets as `model_16400.pt` (checked on 64 random observations, largest difference 3e-6).
- Task `Mjlab-StandUp-Flat-Backlash-MicroDuck-HD1910-Steady-ObsLag`: the same 61 observations, 14 actions, 50 Hz, P gain 5 and action scale 1.0 as v1 and v2, no low-pass on the targets.
- What changed for the chatter seen on 2026-12-18 (~7 Hz once upright, which sim reproduced with 40-60 ms of extra command latency):
  - command latency 15-80 ms (v1: 15-30 ms);
  - observation lags measured on the duck: joint velocity 20-60 ms behind (the servo's speed register), IMU 0-40 ms;
  - rewards for keeping the head at its pose and its targets slow, a penalty for targets past the joint ranges, action rate -0.2 (v1: -0.1).
- Servo model: Feetech's HD-1910 m6 fit, no servo D (the duck runs P5/D0). Randomized as v2: head load 0-80 g, encoder bias ±2.9°, foot friction 0.5-2.5, battery 6.4-8.3 V.

## Other versions

- v1 in [getup](../getup/README.md), on the robot, filtered (head 0.5, legs 0.7).
- v2 in [getup-v2](../getup-v2/README.md): chattered worse than v1.

To try v4 again: swap it into `behavior/getup`, set the path in `config/robotd.toml` to `.../models/5a225bebc0011dc86612ec439971a5f8/policy.onnx`, and run `deploy/install.sh`. Keep the filter (`head_lowpass = 0.5`, `legs_lowpass = 0.7`): unfiltered, its jerks dropped the supply.

## How it gets on the robot

`deploy/install.sh` copies this folder to `/opt/robot/microduck-cdc/models/<first 32 characters of the sha256>/`. `config/robotd.toml` uses it as the skill `stand_test`, the one `behavior/standup.py` starts.

It needs a robotd built from this repo: `firmware/duck-control/src/deployment.rs` knows these tasks under the adapter name `hd1910-cdc`. robotd then sends the targets unfiltered, as in training.

For a new network: replace `policy.onnx`, then the sha256 in `manifest.json`, the task and run in `deployment-contract.json` (add a new task name to `deployment.rs`) and the path in `config/robotd.toml`.
