---
name: walk7h-follow-run
description: "2026-12-29 walk7h/7hc/7hb(t) head-anywhere walk runs, sim results, and the real reason the head never turned (deployment-runtime.json zero head ranges + yanke twist clamps)"
metadata:
  node_type: memory
  type: project
  originSessionId: acfccd93-9d5d-4182-b71f-7e9acf8a8699
  modified: 2026-12-28T21:33:32.356Z
---

**Why the head never turned under Follow (found 12-29 04:50, code reading):** pack_walk.py copies walk-yanke01's
sidecars. robotd (duck-control/src/deployment.rs load_for_model) applies `deployment-runtime.json` AFTER the contract,
and yanke's sets head_pose = [0,0] on all 4 joints -> every head command clamped to exactly 0. The 00:30 contract edit on
the duck could not help. Same contract also clamps twist to x +-0.4 / y +-0.3 / yaw +-1.0 -> our run 0.6 ran at 0.4 and
turns 1.5/2.0 ran at a 1.0 command (sim: fixed-set policies turn only 0.2-0.7 rad/s at 1.0). pack_walk.py (train repo,
local) now writes head ranges +-1.1/1.1/1.4/0.31 into both files and twist x [-0.4,0.6], y [0,0], yaw [-2,2].
On the duck still to fix: walk6r3 dir 0ca3e7b0.../deployment-runtime.json (or just deploy the new pack).
Web move.js sends WALK 0.3 / RUN 0.6 / back 0.3 / TURN 1.5; pad [pad_drive] defaults x 0.4/-0.3, yaw 1.0 (robotd-params lib.rs).

**Runs (5080, user gave full authority overnight; leg broken, no deploy without the user):**
- walk7h / walk7hc: from walk6r3 16996, 8000 it, done 04:07. Head full range from step 0, resample 1-4 s, stand 35 %,
  turn 2.0, back 0.4, leg_jerk -0.75, head_jerk -0.5 / -1.0 (7hc), head_action_rate x1.5.
- Sim eval (training/scripts/eval_walk7h.py, logs 5080 _local/eval7h_a/b.log): walk7hc 24995 best: turn 2.0 -> 1.98
  (6r3 1.88, 7h 1.74), head yaw static err 5.5 deg (6r3 10.3), yaw sweep +-46 deg 0.25 Hz rms 13 deg lag 260 ms amp 43
  (6r3 18 deg, 340 ms, amp 33). Neck pitch tracks nothing in ANY model (err = |target|; neck_low/neck_high hold it) -> fine
  for Follow (head_pitch/yaw). Back 0.4 still only 0.24 m/s (all models), run 0.6 -> 0.38-0.43, turn 1.0 -> 0.2-0.7.
  Head shake metric same as 6r3 (0.25 standing, 0.5 walking). 0-2 % falls everywhere.
- 04:45 walk7hb / walk7hbt from walk7hc 24995, 3000 it, end ~06:35: + back_progress (linear pay min(-vx,cmd)/cmd, w 1.5,
  like run_progress); 7hbt also +-1.0 half turns in the command set (probs +0.04 each). Watcher scratchpad/watch_walk7hb.sh.
- Eval 06:30: walk7hbt 27994 picked: back 0.4 -> 0.30, turn 1.0 -> 0.97 (others 0.4), turn 2 -> 1.83/-1.75, yaw err 6.5,
  sweep 14.6 deg / 280 ms; walk7hb 27994 back 0.31, best sweep (10.7 / 200 ms) but turn 1.0 -> 0.45. sim2real report: all passed.
- DEPLOYED 12-29 07:54 (user: "đợi vịt lên deploy nhé"): pack _local/pack_walk7hbt -> duck models/e4048556b02336fbf984cff90b489c37
  in walk + stand_test (config backup robotd.toml.before-walk7hbt), web move.js back 0.4 / turn 2.0, commit 39c11b8.
  NOT yet tried on the duck; Follow head test next (record with /tmp/record.py).
- 08:05 Follow walk on (vx_max 0.3, vyaw_max 1.0), search_hz 8 (53-55 C). Works: walks to the person, stops 30 cm, no
  falls; head tracks worse while walking. User: camera picture shakes ("thiếu compensate imu đầu vs camera").
- 08:17 robotd bf0314c: follow.rs projects each look with the pose at arrival - took_ms - frame_delay_ms (new key, 50 ms,
  NOT measured: measure by swinging the head at a still person, pick the delay with least target jitter).
- 08:15 training walk7hg (gaze_steady -0.05) / walk7hg2 (-0.15) from walk7hbt 27994, 3000 it, end ~10:15 on the 5080:
  cost on camera body jaw_soft world angular velocity minus commanded yaw rate, walking + upright only. Eval with
  eval_walk7h.py (add a gaze metric) before deploying.
Old plan: eval hb/hbt vs 7hc, pick, pack with the fixed pack_walk.py, sim2real report, deploy WITH the user (limp first),
set web move.js speeds to the trained ones (back 0.4, turn 2.0), then Follow test (head only).
