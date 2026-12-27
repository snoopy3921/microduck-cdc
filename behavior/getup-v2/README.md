# getup

`policy.onnx`: our stand-up network for the HD-1910 duck, `standup_hd1910_v2`. Not deployed: tried on the robot 2026-12-18 at P5/D10 and P5/D0, unfiltered, it chattered at ~7 Hz as soon as it stood (targets jumping 0.5-0.8 rad a step), worse than v1 filtered. v1 is back in `behavior/getup`.

- sha256 `b2fb99f09f25dd662f9a25007e0feadd2babf6a9e36c1269628ce91baaa455a9`
- Trained 2026-12-18 on the 5080 machine, run `2026-12-18_09-55-57_standup_ft_2gpu`, `model_13748.pt`: 2000 iterations on from v1 (`model_11749.pt`).
- Task `Mjlab-StandUp-Flat-Backlash-MicroDuck-HD1910-Robust-Ftservo`: the same 61 observations, 14 actions, 50 Hz, P gain 5, action scale 1.0 as v1, no low-pass on the targets. Servo model: Feetech's HD-1910 m6 fit, no servo D. Randomized besides: head load 0-80 g, encoder bias ±2.9°, foot friction 0.5-2.5, battery 6.4-8.3 V.
- In simulation (Feetech servo, 6.5-6.9 V) it no longer spins or falls after standing where v1 did (ankle bias 5°: 0 % against 2.7 % falls), and holds 98-99 % with pushes at 5.5-6 V (v1 94-97 %). Its targets shake more when idle: 1.0° a step against 0.47°.
- On the robot the servos run D10 (`config/servo-test-parameters.json`), which it was not trained with.

## v1 (behavior/getup)

- sha256 `6b12ce1a4766d075fc46f75cd42c0d35b57a980315ebdd9caf8c57fa1850a39f`
- Trained 2026-12-16 on the 5080 machine, run `2026-12-16_17-59-10_finetune_v1`, `model_11749.pt`. Started from Pollen's `pollen_alpha_stand/model_9750.pt`.
- Task `Mjlab-StandUp-Flat-Backlash-MicroDuck-HD1910`: 61 observations, 14 actions, 50 Hz, P gain 5, action scale 1.0, no low-pass on the targets.

v1 in simulation only, share of ducks that got up:

| Start | Normal | Servos at 4-4.5 V |
|---|---|---|
| face up | 100 % | 100 % |
| face down | 100 % | 99.2 % |
| sitting | 100 % | 98.8 % |
| standing | 100 % | 99.2 % |
| tumbled | 100 % | 97.7 % |

## How it gets on the robot

`deploy/install.sh` copies this folder to `/opt/robot/microduck-cdc/models/<first 32 characters of the sha256>/`. `config/robotd.toml` uses it as the skill `stand_test`, the one `behavior/standup.py` starts.

It needs a robotd built from this repo: `firmware/duck-control/src/deployment.rs` knows this task under the adapter name `hd1910-cdc`. robotd then sends the targets unfiltered, as in training. Without `deployment-contract.json` it would smooth them.

For a new network: replace `policy.onnx`, then the sha256 in `manifest.json` and the path in `config/robotd.toml`.
