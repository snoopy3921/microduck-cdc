---
name: servo-p5-d10
description: Servo P/D history; 2026-12-26 01:35 P7/D0/1000 test for face-up flip (P5/D0 copy in config/servo-test-parameters.p5d0.json)
metadata:
  node_type: memory
  type: project
  originSessionId: ef7998ca-405d-4552-91b3-e9cb9d7632bd
  modified: 2026-12-18T04:45:21.105Z
---

On 2026-12-18 the user settled on servo P5 / D10 / torque limit 1000 for all HD-1910 joints ("PD 5/10 cho kết quả khá tốt"). It lives in `config/servo-test-parameters.json`, shipped by `deploy/install.sh` to `/etc/robot/feetech-ft5/servo-test-parameters.json`; robotd reads it at start and writes RAM regs 48..51 at each torque-on (EEPROM untouched; factory is P32/D40).

Measured that day (50 Hz recordings): at P5/D0 (robotd default) both our getup and the replica velstand chattered at 6-8 Hz within ~1-2 s of standing and fell; at P5/D10 velstand stood ~9.6 s, with short leg bursts still. The getup runs filtered (head 0.5, legs 0.7) and hands to walk after 0.3 s upright (`upright_handover_s`, robotd change of the same day).

Still open: the replica sitstand model commands neck_pitch ~+4.6 rad on sitting (clamped at +1.1) and the body tips back ~-60 deg; leg bursts in velstand/getup. User's direction: finetune with a strong neck_pitch penalty; leg action-rate penalty and servo D/latency in the actuator model are also suggested.

Getup v2 (standup_hd1910_v2, trained P5/D0 Feetech fit, unfiltered) was tried the same day at P5/D10 and P5/D0: ~7 Hz leg chatter as soon as upright, worse than v1; rolled back to v1 filtered + P5/D10, v2 kept in behavior/getup-v2. The train session was asked to retrain with a stable neck/head.

Later on 2026-12-18 the user raised D to 15 (P5/D15/1000 now on the duck and in config/servo-test-parameters.json). Measured: joint velocity from the HD-1910 speed register lags d(q)/dt by ~38 ms; told the train session.

Then (same afternoon) the user asked to run exactly like the replica: no servo file on the duck, so robotd arms with P5 (walk contract), D0, limit 1000; repo keeps P5/D15 as config/servo-test-parameters.d15.json (install.sh ships servo-test-parameters.json only if it exists). Reason: replica measured D20 making the walk chatter (51% vs 4-8% at D0).

Checked 2026-12-23: the repo has config/servo-test-parameters.json = P5/D16/1000 (file dated 2026-12-18 13:53, after the "no file" decision), and install.sh shipped it, so the duck runs P5/D16/1000, not D0. The user said to keep the torque limit at 1000 (2026-12-23), so don't propose lowering it again. Then on 2026-12-23 the user chose getup v1 with D0: servo-test-parameters.json is now P5/D0/1000 on the duck (D16 kept as config/servo-test-parameters.d16.json). Later on 2026-12-23 the user found the getup too violent and asked for PD back: P5/D16/1000 again on the duck. Later still on 2026-12-23 the user said "bỏ D ra đi, cho khớp microduck replica": servo-test-parameters.json deleted from repo and duck, so robotd arms P5/D0/1000 like the replica (D16 kept as .d16.json). Minutes later the user asked "D10 đi m": servo-test-parameters.json = P5/D10/1000, installed on the duck. Then P7/D10 (kept as .p7d10.json), then the user chose Pollen-style P5/D0/1000 (no servo file; Pollen's sim servo has kv 0).

**Why:** the networks were trained with no servo D; D on the real servos damps the chatter.
**How to apply:** keep P5/D10 unless the user changes it; a change needs a robotd restart while the duck is limp. Training notes go to the training session, see [[training-elsewhere]] and [[hd1910-models-only]].

2026-12-26 01:35: user asked P up to 7 for the whole flip pose ("tăng thử P lên"): config/servo-test-parameters.json = P7/D0/1000, installed; previous P5/D0 kept as config/servo-test-parameters.p5d0.json. Test only; revert if standing gets worse.

2026-12-26 16:10 duck time: getup v1 back in stand_test with servo file P15/D0/1000 (user). v1 stood up from face-up in 0.3 s, but the duck browned out (battery protection cut power) ~1 s in, twice. v1's |tgt-q| is about 4x walk5p's, so P15 makes every servo draw max current at once. On 12-23 v1 at P5 never browned out. Proposed P10; the user has not answered yet. config/servo-test-parameters.json is kp 15 in the repo and on the duck right now.
16:20 user corrected: meant getup v1 at P5/D15. Installed (servo file kp5 kd15). getupv1_p5d15_1: no brownout; from flat on back 3 of 7 presses reached upright (0.9, 1.5, 2.9 s), 2 of them fell back again (neck overshoot), 1 handed to walk. v1 sum|tgt-q| while down median 204 deg, p90 362 (walk5p 77). User: "vẫn rất khó... nhưng cũng khả quan".
2026-12-27 01:05: servo file on the duck is P5/D0/torque 1000 (with walk6y3 9000). User rejected tuning P/D to make Yanke01 work (D18 shook, P6/D5 and P4/D10 not ok).
