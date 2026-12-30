---
name: sim-limb-collision
description: 2026-12-26 found the sim's thighs/hip blocks/ankle housings/neck had no collision; fixed with limb_floor (floor-only contacts); this was the face-up sim-vs-real mismatch
metadata:
  type: project
---
Root cause of "our get-up works in sim, not on the real duck; Yanke01 the opposite": in the HD-1910 velstand sim only the 9 mm shin, hip bracket, soles, shells, battery and head shells collided. Thighs (upper_leg 29x53x65 mm, 2 servos), hip yaw/roll blocks, knee servo, ankle housings, neck were visual only, so on its back-side the sim duck rolled through its own thigh. The user guessed it ("tư thế lưng nghiêng mắc cái chân nên nó kẹt thật").

Fix: `limb_floor=True` (env var MICRODUCK_LIMB_FLOOR=1 for eval scripts) in microduck_hd1910_velstand_env_cfg.py: 19 mesh geoms with contype 0 / conaffinity 2, floor contype |= 2, nconmax 96, no mass change.
After the fix, from real flat-back poses: walk5q 8000 0-5 % up, frozen ~7 s (real: stuck); Yanke01 25-40 % @2 s, 75-83 % @8 s (real ~100 % @1 s, still a gap). Earlier ROLLDRAG / cradle hacks were attempts to fake this; do not use them with limb_floor.

**Why:** every get-up policy trained before 12-26 23:45 learnt a sideways roll that only works through the missing thigh collision.
**How to apply:** all new get-up training uses limb_floor (task ...-Walk6Y and later); evaluate get-up from real recorded poses with MICRODUCK_LIMB_FLOOR=1. See [[velstand-hd1910-run]], [[walk-style-feedback]].
