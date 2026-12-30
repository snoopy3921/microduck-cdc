---
name: sim2real-report
description: Run microduck-cdc-train/training/scripts/sim2real_report.py on every checkpoint before giving it to the user; the 7-step sim-vs-real checklist the user asked to keep (2026-12-24)
metadata:
  node_type: memory
  type: feedback
  originSessionId: acfccd93-9d5d-4182-b71f-7e9acf8a8699
  modified: 2026-12-23T19:23:36.661Z
---

User (2026-12-24, ~03:00): put the sim2real report "into memory or a tool" so every checkpoint gets checked; asked how I know the sim/real gap is closed before training on. Also: sim must use the measured battery voltage.

Tool: `cd microduck-cdc-train/training && env -u PYTHONPATH uv run --frozen python scripts/sim2real_report.py <model.pt> --label NAME [--rec ../_local/getup/<rec>.jsonl ...] [--quick]` → `_local/reports/NAME.md`, verdict line at the end. It exports the ONNX to `_local/export/NAME/`.

Steps (limits in LIMITS at the top of the script):
1. sim get-up rate per pose (eval_standup.py), ≥95%
2. falls under 0.2 s pushes on head/trunk, back/front/side (eval_push.py; push3000: head 2 N back 98% fall)
3. sim stand 20 s and walk 0.2 m/s with 40 ms lag + obs lag at the recording's battery voltage (sim_walk.py --volts)
4. pipeline: recorded obs → ONNX ≈ targets robotd sent (real_obs_check.py), legs corr ≥0.99 (push3000: 0.999–1.000, robotd scale 0.965–0.976)
5. servo open-loop replay, luwu vs Feetech (replay_targets.py, SIM_VOLTS env), joint RMS ≤5°
6. real get-up time per pose vs sim, ratio ≤1.3 (face-up real 2.6 s vs sim 0.54 s fails)
3b. neck started 70° down (sim_walk.py --neck -70) must come back ≥0° (home +20) — added after hand_faceup 6249 kept its head down on the real duck while all other checks passed
7. hands-off standing window (auto-picked) vs sim (stand_compare.py), pitch-rate rms ≤3°/s

**Why:** the user wants several models to try each day and to trust that sim matches real; I mis-read lifts and hand-held stretches as falls/shake before, so judge real behaviour only from hands-off windows and ask when unsure.
**How to apply:** a recording only counts against the policy that ran in it (check the walk/stand_test paths in robotd.toml at that time). Not covered yet: push magnitude in real (needs a repeatable push), walking, battery as a policy input (robotd would need to send it). See [[velstand-hd1910-run]].
