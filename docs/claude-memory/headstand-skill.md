---
name: headstand-skill
description: 2026-12-28 "trồng cây chuối" skill: pose the user picked, HS/HSN/HS2 training on the 5080, HSN 18749 chosen, robotd skill "headstand"
metadata:
  type: project
---

User 12-28 night: an action that rolls and then stays in a headstand, wanted "ngày mai".
Pose, picked by the user from renders:
- trunk 196 deg, only the head on the floor
- joints: neck 42, head 34, hips -20/+20, knees 40/-40, ankles 42/-42
- CoM over the middle of the flattest 21 cm² of the head shell; root z 0.139; body gravity (-0.276, 0, 0.961)

User's spec: "giữ càng lâu càng tốt, kết thúc thì hai chân ko giữ nữa, rồi walk tự đứng". Skip voice for now ("ko cần quan tâm cái vosk").

What the user rejected while picking the pose (in order):
1. Neck out tall.
2. Resting on the back of the head.
3. Neck folded with the trunk beside the head.
4. "Đầu khép vào thân" lying poses.

They wanted the standing pose upside down, trunk low over the head, knees bent, then "sửa cho đúng trọng tâm".

Training:
- Env file: microduck_hd1910_headstand_env_cfg.py, on the 5080 and synced to the local train repo.
- Built on roulade y9: walk-like starts, neck-30.
- Paid for: progress up to 196 deg, holding on the head alone within 35 deg, orientation, joint pose, stillness. Neck torque cost.
- A fall ends the episode (any other body on the floor after 160 deg, or rolling past 240 deg).
- Starts: half standing, half near the pose. Episode 10 s.
- Variants:
  - HS: neck torque cost -5.
  - HSN: neck torque cost -20.
  - HS2: no termination, legs paid to relax after a fall. It learned to climb back instead, so it was dropped.

Sim results (scratchpad/hs_eval.py, lag 1-4):
- HS 18749: on the head at 0.5 s, 99-100 % held the whole window, 0 % fell, neck 0.074 Nm mean.
- **HSN 18749 (chosen): same holding, neck 0.021 Nm mean.**
- When the 10 s window closes, walk6r3 gets up in 1.2 s.

Deploy:
- models/fa7ff1298df6a4314c7a3d29d73f94e9, skill "headstand", duration 10 s, action_scale 1.0.
- Web: "Trồng cây chuối" button and stills/headstand.webp.
- Commit 47fadc5. Install queued (scratchpad/wait_inst_y9hs.sh) for when the duck comes back.

Not yet tried on the real duck.

2026-12-28 13:12: installed on the duck (release 20261228-131246) with y9 17998 in roulade; journal shows both loaded. First try failed: mkpack's task argument put Mjlab-Headstand-Flat-MicroDuck in deployment-contract.json while manifest.json kept Mjlab-Roulade-Flat-MicroDuck → robotd "model checksum or task differs from export manifest", the health check failed and install went back to the stock robotd (calibration mode, torque off, no policy_enabled field, so on-robot.sh refuses: `systemctl stop robotd` first). Build skill packs without the task argument. Servo 33 (head_roll) still drops ~1.5 % of reads.

2026-12-28 evening, why real holds ~2 s (user: "xem tại sao trồng cây chuối chưa match sim, thật có 3s"; suspects CoM):
- Data: 31 real tries in _local/getup/y9_17998_hsn_18749_{1,2,3}.jsonl (27 reached the head, median hold 2.2 s, max 5.2,
  24/27 fall to +y). Sim: same ONNX in the HSN play env from standing starts, 64/64 held 7 s.
  Scripts: scratchpad/hs/sim_hs.py, cmp.py, real_hs.py (scratchpad may be cleared).
- Pipeline is right: real_obs_check.py on the headstand segments gives corr 1.000 on every joint.
- **Main cause: the policy oscillates on the real duck.** Command std in the first second on the head is 5-10x sim
  (hip pitch 25 vs 2-3 deg, head roll 15 vs 5, hip yaw 16-18 vs 2), joint speeds 10-20x (hip pitch ~240 vs 15 deg/s).
  The head roll command swings +-30..54 deg while the joint only reaches +-16 deg.
- Joints carrying the body sag in real: neck sits at 62-63 deg whatever the command (52-61), head pitch -5, head roll
  +6 deg off target; sim within ~1 deg. Mean lean is 2.7 deg more pitch and 1.4 deg roll than sim. That is the CoM shift
  the user saw, but it is small next to the oscillation.
- Next: reproduce in sim (lag, head-joint load compliance, gyro noise), then retrain HSN with it. No P/D tuning
  (user rule). The 20:17 tries today were not recorded (recorder not running).
- Reproduced in sim (scratchpad/hs/run_exp.sh): observation lag alone (joint_vel 1-3, IMU 0-2 steps) -> 28/48 fall,
  2.6 s; + action lag 6-14 + Feetech fit on neck/head -> 45/48 fall, 2.0 s, command std like real. HSN trained with
  obs lag 0-1 only.
- User "ok" (12-28 ~20:40): tasks HSL (real_lags) and HSLR (+ action_rate -0.5) in headstand env cfg/__init__ (local +
  5080), resumed from HSN 18749, 3000 iterations, GPU 0/1, logs _local/headstand_hsl(r).log, ~2 s/iteration.
  scratchpad/hs/wait_eval.sh exports 19750/20750/21749 and runs the sim eval base + real lags -> results_hsl.txt.
- 12-28 22:35 deployed HSLR 20750 (pack models/3d98c6605270c073d893f2e156bc8ba9, built from the HSN pack with the sha
  and names swapped; validate-policy ok, robotd lists it). Lagged sim: HSLR 20750 19/192 fell, HSL 19750 26/192, final
  21748 checkpoints worse. Old config: /opt/robot/microduck-cdc/robotd.toml.before-hslr. Not yet tried on the duck.

**2026-12-29 ~23:00, HSLR 20750 on the duck and the cause (recording _local/getup/headstand_hslr_1229_1.jsonl)**
- 10 of 14 tries reached the head, held 1.4 s median, 6 s max; hip-pitch command std ~32 deg against 3-4 in sim (sim 64/64 never fell).
- Measured: target -> angle 100 ms, IMU not late (scratch scripts lagcmp/imulag). So "more lag" was the wrong lead, and HSL/HSLR's lags did not help.
- Not the cause alone in sim: beak +30/60 g, trunk CoM 5-10 mm sideways, low battery, slippery or soft head, 4 deg zero errors.
- Reproduced with the measured delays: head on a small ball 5 mm proud of its flat 26x56 mm patch + action lag 4-8 + beak 30 g + 3 deg zeros: 28/32 fall, same swings (training/scripts/sim_headstand.py --bump). Likely but not proven on the real shell: look at what the head really rests on.
- HSB task (rocking_head: random bump -1..6 mm, beak, zeros) from HSLR 20750, 3000 it, queued on the 5080 after walk7i (_local/queue_hsb.sh, results _local/eval_hsb.log).

**HSB finished 2026-12-30 01:54** (_local/eval_hsb.log on the server). Pick: model_23749. Hard sim (head on 5 mm bump, 80 ms-class delay, biases): fell 3/256 over two runs, hold 5.4 s, trunk rate rms ~[15,20,24] deg/s; the model on the duck (HSLR 20750): 201/256 fell, hold 2.6 s, ~[52,54,104]. Flat: 0/256. 22750 fell 0/128 but shakes slightly more. Pose moved: head yaw -22 deg on flat, right hip 51 vs left 1 (old -19/29). Not exported, not on the duck; end-of-stand landing not checked. Asked the user to load.
**HSB 23749 INSTALLED 2026-12-30 (user: "nạp cây chuối đi m")**, models/1d833f82e1d2315bc5b3748583cac5f2, untested on the duck. Checked first: robotd's end_on_fall rule would never cut it short in sim (0/64, 3 deg off), walk7i up after 10 s in 99 % and after 3 s in 100 % of 256. Copies: _local/models_hs/HSB_23749.{pt,onnx}. Roll back: path 3d98c6605270c073d893f2e156bc8ba9 in config/robotd.toml.
