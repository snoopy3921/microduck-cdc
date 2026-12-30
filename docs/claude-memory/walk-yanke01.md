---
name: walk-yanke01
description: 2026-12-23 duck's walk slot runs HF duckyduck369 velstand-Yanke01 (HD-1910, walks + gets up itself), P6/D5, limp_fall off
metadata:
  type: project
---

2026-12-23 the user asked for an online policy that both walks and gets up; picked "cái 1" = https://huggingface.co/duckyduck369/microduck-hd1910-velstand-Yanke01 (onnx sha256 9d133f3a…c8c9). Other HD-1910 candidates found: duckyduck369 velstand-djbob (newest, trained 5.6-6.8 V, Kp8/Kd20), youttiao standup-rough-hd1910 (only 999 iterations), Am1nadav hd1910 walk only.

Packaged in microduck-cdc `behavior/walk-yanke01/` with the replica velstand 9599 sidecars (same 61 obs) + card HOME (neck 0.569, hip pitch 0.428), unfiltered, scale 1, head/body commands 0. Installed at /opt/robot/microduck-cdc/models/9d133f3ab68b98e527b57e01697208e7 by hand (on-robot.sh ships only getup). config/robotd.toml: walk → that, `limp_fall = false` (user: don't use robotd's fall routine). Servo file P6/D5/1000 (card).

Gotchas: contract kp_fw must stay 5 — robotd refuses "BAM gains differ across loaded models"; a failed install's go_back restores the stock robotd in commissioning mode AND the factory calibration (reinstall puts ours back; stop robotd first or relaxed() refuses with policy_enabled=None).

**How to apply:** this supersedes P5/D0 in [[servo-p5-d10]] while Yanke01 runs; the replica walk 1cbf8730… is the way back. See [[hd1910-models-only]].

2026-12-23 evening (yanke01_3): with joint velocity "register" and the new zeros, Yanke01 started from HOME stood 10 s calmly (pitch −1.8 sd 0.4, gyro ~1–5 °/s, steps 0.06°). The fall came after a sit toggle: the replica's sitstand rise (trained at old HOME/P5) threw it backward. User then said remove our getup: stand_test skill taken out of config/robotd.toml (on-robot.sh now installs behavior/getup only if the config names it), microduck-cdc-behavior service disabled on the duck. Our getup had started falling backward after the P6/D5 + zero changes.
