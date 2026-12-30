# training

mjlab RL training for our HD-1910 duck.

## Source

Imported from `software/training` in [microduck-replica](https://github.com/fanhao375/microduck-replica)
at commit `fc071ddfeaf7aa965cede0254b35e8f3c8575b2c`. Code is Apache-2.0 ([LICENSE](LICENSE)).
The 3D models and meshes are CC BY-NC-SA: credit the authors, no commercial use, share alike.
See [UPSTREAM.md](UPSTREAM.md) for the authors and the licence of each part. Its links to
`NOTICE.md` point into the replica repository.

[README.upstream.md](README.upstream.md) is Pollen's original README, written for XL330 servos.

## What we added

| File | Purpose |
|---|---|
| `src/mjlab_microduck/robot/cdc_duck_profile.py` | Mass and battery settings of our duck. Edit the numbers here. |
| `src/mjlab_microduck/tasks/microduck_hd1910_standup_env_cfg.py` | Stand-up tasks. Share of starting poses: `GROUND_STATE_STAGES`. |
| `src/mjlab_microduck/actuator/feetech_backlash_bam.py` | HD-1910 servo model with gear play. |
| `tests/test_hd1910_standup.py` | Tests for the above. |

Tasks:

- `Mjlab-StandUp-Flat-MicroDuck-HD1910`
- `Mjlab-StandUp-Flat-Backlash-MicroDuck-HD1910` (with gear play; use this one for the real duck)

Policies have 61 observations, 14 actions and run at 50 Hz.

Two scripts:

- `scripts/eval_standup.py`: how often a policy gets up, per starting pose.
- `scripts/live_view.py`: watch a run in the browser while it trains.

## Use

Needs Linux, an NVIDIA GPU and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --frozen --python 3.12
uv run --frozen --with pytest python -m pytest -q tests/test_hd1910_standup.py

# Quick check
uv run --frozen train Mjlab-StandUp-Flat-Backlash-MicroDuck-HD1910 \
  --env.scene.num-envs 64 --agent.max-iterations 5

# Full training: 15000 iterations
uv run --frozen train Mjlab-StandUp-Flat-Backlash-MicroDuck-HD1910 --env.scene.num-envs 4096
```

To start from Pollen's stand-up policy instead of from zero, put `model_9750.pt` from
`bundles/microduck_stand/69u48n8l_9750` of the `pollen-robotics/microduck-training` Hugging Face
repository in `logs/rsl_rl/microduck_hd1910_standup_backlash/pollen_alpha_stand/` and add:

```bash
  --agent.resume True --agent.load-run pollen_alpha_stand --agent.load-checkpoint model_9750.pt
```

Logs and checkpoints go to `logs/rsl_rl/`, which git ignores.
Export with `scripts/export.py`: it puts the observation normalisation into the ONNX file.
