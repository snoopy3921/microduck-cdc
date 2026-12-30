---
name: beak
description: 12-30 beak (servo 34) works; it opens with one-shot sounds + web Kêu / Há mỏ buttons; installed, not yet seen on the standing duck
metadata:
  type: project
---
User 2026-12-30: "hiện cái mỏ chưa được hoạt động". Cause: nothing ever commanded it (target always -5 deg in all recordings), not the servo.
- Servo alone (robotd stopped, torque limit 500, P5/D0): 0.3..30 deg free, 25 deg step 63 % in ~0.1 s, 97 % in 0.28 s, no missed reads.
- Closed command -5 deg, stop at about -1 deg: constant squeeze, load 68/1000. By design in robotd (grip for ground_pick); left as is.
- sound.rs `Beak`: loudness envelope held 140 ms (chirps are only 0.1-0.3 s). Emotions keep their own keyframed beak. The beak has torque only while the duck is up.
- Installed: robotd 20261230-035449-cc685c68 (before 20261230-025340-850d4ffc), web 20261230-035529 (before 20261230-024403).

**How to apply:** the user's standing-duck test is still to come; if the beak looks too small or late, tune BEAK_HOLD / BEAK_GATE. See [[duck-web-rust]].
