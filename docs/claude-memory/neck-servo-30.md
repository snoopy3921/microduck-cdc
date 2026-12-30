---
name: neck-servo-30
description: 2026-12-25 neck step test: neck_pitch servo 30 has ~4-5 deg play/creep and is slower than head_pitch (31) and both sim fits; suspect worn servo
metadata:
  type: project
---
2026-12-25 ~17:10 (laptop time) deploy/servo_step.sh --joints neck_pitch,head_pitch --amp 0.3, the duck held by the trunk. Data: microduck-cdc-train/_local/servo/neck_step_1.jsonl. Compared against the sim with training/scripts/servo_step_sim.py.

- head_pitch (servo 31) matches both the luwu and Feetech fits closely.
- neck_pitch (servo 30) sits 2-5 deg past its goal and creeps that way during the chirp; it ends 4.5 deg off.
- Its gain at 3 Hz is 0.40, against 0.56 for the head and 0.55-0.73 in the models.
- It moves back slower than it moves forward: 223 ms against 146 ms.
- The user had said earlier that servo 30 felt weak, and on 2026-12-25 suspected the neck had degraded.

Not the cause of walk5's face-up freeze: in that freeze the neck reached its target, and the policy never asked it to swing.

**Why:** a worn neck hides behind sim results. Getting up from face-up depends on a fast swing of the neck and head.

**How to apply:** after a neck servo swap, rerun this 30 s test and set neck zero again. Compare against this file. walk6 trains the neck and head on the Feetech fit, which is softer and closer to the real neck. See [[duck-card-and-bus-2026-12-17]], [[velstand-hd1910-run]].

The user tightened the neck mechanically around 15:30 on 2026-12-25. A re-test (`_local/servo/neck_step_2_fixed.jsonl`) gave the same numbers: overshoot 29%, settled 4.3° past the goal, ending 5.3° off, gain 0.40 at 3 Hz. So the play is inside servo 30 (or between its horn and the shaft), not in the part the user fixed.

**2026-12-25 ~20:00, servo 30 replaced.** The new servo arrived as ID 2 with protection 19=4. I set ID 30, protection 19=13 (like 10/32-34) and EEPROM offset 2005, because its horn sat at the encoder wrap: the web refused zero ("lệch quá xa"). This servo encodes the offset as plain 12-bit, present = raw - offset; sign bits 11/15 did not work as expected. After a servo reboot (instr 8) it reads 2047. The user set zero_raw 2263.

Re-test (`_local/servo/neck_step_3_new30.jsonl`):

| Measure | Old servo | New servo |
|---|---|---|
| Overshoot | 25 % | 15 % |
| Settled error | -4 deg | -2 deg |
| Gain at 3 Hz | 0.40 | 0.37 |

The new servo still stops 3.5 deg high when coming down from above, and drifts up in the chirp. So the old servo was NOT worn: it is a friction/backlash band under the heavy head at P5, and the sim has none of it (ftservo gain at 3 Hz is 0.55).
