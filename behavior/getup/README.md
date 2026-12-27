# getup

`policy.onnx`: our stand-up network for the HD-1910 duck, `standup_hd1910_v1`. Tried on the robot 2026-12-18: gets up face-down, chatters after 1-2 s of standing unless filtered.

- sha256 `6b12ce1a4766d075fc46f75cd42c0d35b57a980315ebdd9caf8c57fa1850a39f`
- Trained 2026-12-16 on the 5080 machine, run `2026-12-16_17-59-10_finetune_v1`, `model_11749.pt`. Started from Pollen's `pollen_alpha_stand/model_9750.pt`.
- Task `Mjlab-StandUp-Flat-Backlash-MicroDuck-HD1910`: 61 observations, 14 actions, 50 Hz, P gain 5, action scale 1.0, no low-pass on the targets.

Simulation only, share of ducks that got up:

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
