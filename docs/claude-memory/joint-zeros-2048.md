---
name: joint-zeros-2048
description: 2026-12-27 eve all 15 zeros moved into servo EEPROM offsets, zero_raw = 2048 everywhere; how to fix "lệch quá xa"
metadata:
  type: project
---
2026-12-27 ~20:45 (laptop) the user re-assembled joints; servos 32, 13, 22, 23 sat near the encoder wrap and the web refused zero ("lệch quá xa"). Then the web zero put several zero_raw outside the servos' EEPROM angle limits (reg 9/11, e.g. hip_roll 1741–2355 but zero 3277).

Fix used: with robotd stopped (duck limp), shift EEPROM offset reg 31 by (zero_raw − 2048), unlock 55=0 / write / lock 55=1, servo reboot (instr 8), check present = old − Δ. Encoding: bit 15 = negative, |offset| ≤ 2047, present = raw − offset. Then zero_raw = 2048 for all 15 in config/hd1910-calibration.toml (repo = duck). Angles read the same before and after. Script: scratchpad shift.sh (lost on reboot; logic is above). Duck backup: /etc/robot/feetech-ft5/hd1910-calibration.before-eeprom2048-*.toml.

**Why:** the web zero writes only zero_raw, never the EEPROM offset, so after a horn moves the EEPROM limits no longer bracket the joint range.

**How to apply:** after any re-assembly or web zero, re-centre in EEPROM like this. Old zeros/offsets in [[neck-servo-30]] and [[duck-card-and-bus-2026-12-17]] are history now.

**Same evening, zero tuning that fixed the shaking.** After the re-assembly, walk6r2 at zero command kept stepping and buzzed in yaw at 5 Hz (leg target swing 12-14 deg vs 2 deg before). Servo lag was unchanged (78-88 ms), so the cause was the zeros, not the tighter joints. Method: HOME held with a soft P (temporarily servo-test-parameters.json kp 2 or 4, restored to 5 after; it needs a robotd restart). The user aligned the legs to the sim HOME picture, feet flat, trunk level. Zero error = HOME - reading, cross-checked with an FK feet-flat solver (scratchpad fk_zero.py: sole tilt from IMU + joints; gives hip roll well, but only the pitch-chain sum). Changes: 11 +3.2 deg (2084), 22 -7.8 (1959), 12 +6.2 (2119), 23 -3.2 (2012), 13 +2.0 (2071), 24 -0.8 (2039), 14 +0.9 (2058). After that, walk6r2 stands dead still (target change p95 0.0-0.3 deg). Held rigid at HOME, the real duck still tips forward about 11 deg, while the sim HOME has its CoM 30 mm behind the toes. So the real CoM is further forward than in the model. The user agreed the zeros are right and HOME is not to be changed. Use the policy HOME (neck 0.3491) for pictures: howto_pose.py's HOME has neck 0.569 and hip 0.428, which misled the user once.
