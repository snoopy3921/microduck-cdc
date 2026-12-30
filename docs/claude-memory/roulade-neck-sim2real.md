---
name: roulade-neck-sim2real
description: "2026-12-27 night: what is on the duck, roulade real-vs-sim results, neck servo 30 is the one joint sim gets wrong (knees match), plan = neck fit in roulade training from y4b 8500"
metadata:
  node_type: memory
  type: project
  originSessionId: acfccd93-9d5d-4182-b71f-7e9acf8a8699
  modified: 2026-12-27T14:45:40.642Z
---

State on the duck at 2026-12-27 ~22:00 (+07):
- walk + stand_test = walk6r3 16996 (models/0ca3e7b00eae10f75e1b3cc1b6b0db3d); fallback walk6r2 14997 = b868939d9fcfb25ca26fe63530040434.
- roulade = y4b 8500 (a2611d98f0b42f78fc195efa4d9f13a4), duration 2.5 s (user asked to go back to 2.5), accel_vx 0.8, P5/D0/1000.
- y4b later checkpoints (9500-11999) were no better in sim (49-56% roll+up vs 59% for 8500).

Real roulade with a fresh battery (_local/getup/walk6r3_actions_4.jsonl, 17 rolls, 7.6-7.8 V):
- 16/17 go over the head and get feet down at ~1.2 s, but only 4/17 stay up; the rest fall back (g_x ~ -0.9) and walk gets up.
- Battery is not the cause on a full pack. Real body yaws ~-150 deg per roll (sim +20..37), pitch rotation lags sim ~30% by 0.6 s, hips drift back (-26 -> -39 deg) after landing while sim holds -24.
- User saw the head not tucking low enough; data agrees: real neck 16-23 deg vs sim 0-5 deg at 0.3-0.5 s.

Servo step tests (deploy/servo_step.sh, duck held, P5), compared with scripts/servo_step_sim.py:
- Knees 23/13 (_local/servo/knee_step_LR_1.jsonl): equal to each other and to sim luwu (gain at 3 Hz 0.58-0.60 real vs 0.59 sim). Knees are fine.
- Neck 30 (_local/servo/neck_step_1.jsonl): gain at 3 Hz 0.41 real vs 0.73 sim luwu, 5 Hz 0.15 vs 0.32, 19% overshoot real vs 0. Head pitch 31 matches sim.
- The user asked why the same servo would lag: the neck carries the whole head, so the joint load differs, not the servo. Same finding as [[neck-servo-30]].
- Skill tasks (make_hd1910_skill, roulade included) put luwu on the neck. The servo-30 fit ftservo_hd1910_m6_neck30.json (walk8+, gain ~0.37 at 3 Hz) was never used for roulade.
- servo_step_sim.py now has `--servo luneck` (luwu + neck30 fit). make_microduck_hd1910_standup_env_cfg gained a neck_servo_json argument for it.

Plan the user approved ("chỉnh đi r làm lun"):
1. Confirm or refit the neck model against neck_step_1.
2. Train roulade from y4b 8500 on the 5080 with that neck model, teacher imitation as usual, no DAgger, plus pay for standing steady after the roll.

Related: [[velstand-hd1910-run]], [[joint-zeros-2048]], [[sim2real-report]].

Result 2026-12-27 23:00-00:45 (+07):
- Runs y5 (task Yanke5: neck30 + roulade_steady + early arrival_damping) and y5n (task Yanke5N: neck30 only), both from y4b 8500, finished at 12499.
- Neck-30 sim test (roul_test.py with TASK=...Yanke5): every checkpoint sits at ~55% roll+up, the same as 8500 (one 66% reading for y5n 12000 was noise).
- Turning off DR (base_com, vin, foot friction, start-pose noise) does not lift the 55% ceiling.
- What y5n does better: a straighter roll (side tilt 0.13 vs 0.24) and a fuller one (352 vs 309 deg).
- Before checking the duck's limits in sim, hard-stopping the left knee at +-55 deg changed nothing.
- On the duck, y5n 12000 (models/30d1c6195ee2dfa7d83fd88e8d14d5fb, installed 00:36) stood 8/16 vs 8500 4/17, with less twist (yaw -78..-155).
- New main failure: over-rotation (376-501 deg, falls forward), 5/16; under-rotation is now 3/16.
- y5n 10000 = ab996bcaf73c2edb142898b50c11a965 (2/6). y5n 12000 stays deployed.
- Next idea: wider head-contact friction/restitution DR, or a braking term after the feet come down.
- The user was asked for a slow-motion video of an over-roll and an under-roll.

2026-12-28 ~01:30:
- Roulade duration 2.5 -> 2.0 s (user "giảm còn 2s"). At 2.5 s, y5n 12000 stood at ~1.2 s and then re-rolled forward at 2.04-2.56 s in 16/47 rolls. At 2.0 s it stays up in most rolls.
- User: "bản này ok r, chỉnh time sau".
- The sideways lean the user sees: the policy turns head_yaw to ~-68 deg at 0.2 s, in sim and on the duck. It comes from the teacher.
- y6s (task Yanke6S): straight head (teacher's head yaw/roll dropped from imitation, plus a -3 cost on head yaw/roll²). This is the main run.
- y6 (task Yanke6): y6s + a half tuck paid in the first 0.5 s. This is an experiment only: the user is unsure about the tuck before the roll ("ko hẳn").
- Both resume from y5n 12000, 3000 iterations, started ~01:35.

2026-12-28 ~03:00-04:00 (on the duck, real rolls):
- y6 14000 (pre-tuck + straight head), duration 2.0: head straight, but 7/11 presses did not roll at all (policy hesitates,
  leans ~15 deg, walk takes over and steps forward); full rolls were upright at 1.3-1.5 s then started a 2nd roll at ~1.5 s
  -> walk got it mid-fall at 2.0 s and ran forward. Duration -> 1.45 s (user). y6 14000 at 1.45 s: 0/8 rolled.
- **y6s 14999 (straight head, no pre-tuck) at 1.45 s, now deployed (models/3bd5add5572a9679bfdd719edb9292c4): 6/12 full
  rolls, all 6 stood; handoff upright; body yaw only -8..-34 deg. User: "nhìn vẫn ngon". The other 6/12 still don't roll
  (hesitation also in y6s, so not only the pre-tuck; y5n 12000 went over 16/17).
- Training y8 / y8b on the 5080 (task Yanke8/8B = y6 minus pre-tuck + brake after the roll -0.5/-2.0, from y6 14000),
  auto-eval script scratchpad/eval_y8.sh. Next: fix the hesitation (sim starts from HOME, the duck from the walk policy).
- **The "~55% sim ceiling" was my metric, not the policy.** roul_test counts body-frame pitch rotation >= 286 deg; ~30% of
  sim rolls go inverted and land upright but half-twisted (heading change ~165 deg, body pitch integral only ~170 deg).
  World-frame check (scratchpad/roul_diag2.py): y6s 14999 / y6 14000 go inverted and end upright in 87-88%, 0-1% end
  fallen, 12% never go over (= the hesitation). On the duck every started roll was straight (yaw -8..-34) and stood (6/6).
  So the gap to 95% is the no-start; user: it hesitates because it wants the standard pose before rolling.

2026-12-28 ~03:00-06:00 (y9, hesitation fixed in sim; duck was off, install queued):
- **The eval numbers above were wrong again:** the roulade_spawn_mix curriculum (step 0 = 50 % mid-roll starts) ran in every
  eval. Popped in roul_test.py / roul_diag2.py. From exact HOME all models roll+stand 99-100 %.
- Real presses (41, y6/y6s recordings): joints a few deg off HOME in a fixed pattern, trunk leaned ~5 deg forward (g_x +0.08),
  robotd keeps the walk policy's last action in the obs (knees -8/+8 deg). Starting sim like that (task Yanke9 play env,
  `walk_like_start` + `last_action_seeded` in microduck_hd1910_roulade_y_env_cfg.py) reproduces the hesitation: y6 14000 25 %
  no roll, y6s 14999 16 %.
- y9 (task Yanke9 = y6s + walk-like starts + roulade_commit -2 for not rolling by 0.4 s), from y6s 14999: 15500 99 %,
  16000-17998 100 % roll+up from walk-like starts; with walk6r3 taking over at 1.45 s: 6/6 rolled, upright at 1.06 s.
  y9b (+ brake -0.5) broke (falls after every roll), killed.
- y9 17998 = models/c587ce34c1f19a1522c6cb73d9e60601, in config/robotd.toml (commit 47fadc5); install waits for the duck
  (scratchpad/wait_inst_y9hs.sh, limp check). Not yet tried on the real duck. See [[headstand-skill]].
