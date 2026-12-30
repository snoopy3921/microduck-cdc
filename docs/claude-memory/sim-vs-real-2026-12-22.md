---
name: sim-vs-real-2026-12-22
description: "Sim-vs-real findings of 2026-12-22 (servos match in the air; real duck falls back at HOME, sim stands; suspect joint zeros) and the tools in microduck-cdc-train"
metadata:
  node_type: memory
  type: project
  originSessionId: acfccd93-9d5d-4182-b71f-7e9acf8a8699
  modified: 2026-12-22T07:22:33.859Z
---

Findings on 2026-12-22 (getup v1/v4, HD-1910, P5/D0):
- robotd's observations reproduce the training pipeline exactly (real obs into ONNX = sent targets, corr 1.000).
- Servo test with the duck held by the neck (deploy/servo_step.sh, left leg): real step/chirp sits between the luwu and ftservo models (rise 180-240 ms, chirp lag ~80 ms, both in sim too). So the ~80 ms q-behind-target lag is servo physics, not missing latency. left_hip_roll fell 3.6 deg short of its +step (cause unknown).
- Closed-loop replay of real getups: sim falls after standing only with ~80 ms extra command delay; at training delays it stays up.
- Real duck at HOME on the floor with P5/D0 falls backward when let go; sim at HOME stands (leans ~6-7 deg forward), but only within a narrow window: trunk CoM -20 mm (whole-body ~5 mm) makes sim fall back too. The user said the feet looked tilted ("chân bị kênh") and suspects joint zeros (option 2) rather than mass. Not measured yet.
- Then the duck broke a leg (2026-12-22, during these tests). After the repair, zeros must be re-checked anyway.

Tools (worktree /home/giahuy/workspace/RL/microduck-cdc-train, branch training-standup from the 5080, uncommitted): training/scripts/real_obs_check.py, sim_vs_real.py, twin_view.py (live REAL vs SIM window), servo_step_sim.py. Main repo (uncommitted): deploy/record.py, servo_step.py/.sh (--stand mode), home_test.sh (robot.init + IMU, never run yet).

**Why:** the user wants sim proven to match real on the laptop before training on the 5080.
**How to apply:** next step after the repair: home_test.sh to measure trunk pitch at HOME with feet flat vs sim, then fix zeros or the model. See [[training-elsewhere]], [[getup-v4-on-duck]], [[duck-card-and-bus-2026-12-17]].
