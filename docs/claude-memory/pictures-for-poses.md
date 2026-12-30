---
name: pictures-for-poses
description: User wants a rendered picture of the pose every time they must put the duck in a position for a measurement
metadata:
  node_type: memory
  type: feedback
  originSessionId: acfccd93-9d5d-4182-b71f-7e9acf8a8699
  modified: 2026-12-23T10:31:37.192Z
---

When asking the user to put the duck in a pose for a recording (lying on a side, pressed at HOME, etc.), send a rendered picture of that pose with short Vietnamese instructions, not just text (said 2026-12-23: "mỗi lần làm m đưa hình t làm theo").

**Why:** text descriptions of poses were misread (a "side" recording came back face down).
**How to apply:** render with microduck-cdc-train `training/scripts/howto_pose.py` (MUJOCO_GL=egl, DejaVu font for Vietnamese) or a variant, send with SendUserFile, then wait for "ghi". See [[duck-card-and-bus-2026-12-17]].
