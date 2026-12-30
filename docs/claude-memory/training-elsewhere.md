---
name: training-elsewhere
description: Full RL training runs on the dual RTX 5080 machine (one GPU); since 2026-12-22 the laptop gets an mjlab setup for sim-vs-real checks first
metadata:
  node_type: memory
  type: project
  originSessionId: acfccd93-9d5d-4182-b71f-7e9acf8a8699
  modified: 2026-12-22T05:56:51.466Z
---

The user trains microduck policies on their dual RTX 5080 machine, in a separate Claude session called "microduck train" (said 2026-12-16). Since 2026-12-18: ONE GPU only there, leaving the other 5080 free for other people.

On 2026-12-22 the user replaced the earlier "no training setup on this laptop" rule: set up training here (training/mjlab, copied from the replica's software/training, uv env), show that sim matches real on the laptop, then move to the 5080 and finetune from the existing checkpoint to save time. First target: getup (standup_hd1910_v1), which falls / loses balance on the real duck.

The train session's own code (task Mjlab-StandUp-Flat-Backlash-MicroDuck-HD1910) is not under account giahuy on gpu-server-5080 (ssh alias, 172.27.54.58); other accounts are unreadable. That account only has ~/handoff with real-standup / real-slippery recordings from 2026-12-17 (~30 Hz robot.subscribe, not every tick).

**Why:** cheap sim/real agreement check before spending GPU time; laptop is a 4 GB T1200, fine for replay and short checks, not full runs.
**How to apply:** sim-vs-real checks and small runs here; full training on one 5080. See [[hd1910-models-only]].
