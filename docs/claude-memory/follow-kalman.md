---
name: follow-kalman
description: "2026-12-29 evening Follow rework the user specified (Kalman, person centred by head+trunk, ToF distance + backing, vx 0.3), deployed d5f0d6e, not yet tried on the duck"
metadata:
  node_type: memory
  type: project
  originSessionId: acfccd93-9d5d-4182-b71f-7e9acf8a8699
  modified: 2026-12-29T07:26:52.323Z
---

User 12-29 ~15:00 said Follow "bị hụt" and asked whether it keeps up forward/back/left/right. Their decisions:
1. Kalman filter (not smoothing) -> constant-velocity KF on the floor place, `accel_mps2` 2.0, aim `lead_ms` 250 ahead
   (sim sweep `cargo test -p robotd tuning_sweep -- --ignored --nocapture`; smooth_s removed).
2. Keep the person in the middle of the picture, head and trunk too -> head looks through the centre ray
   (alpha intrinsics put the lens axis 6 deg off the middle: 25 deg one side, 13 the other); trunk keeps facing (FACE_BAND 0.12 rad).
3. ToF for distance -> head VL53L8CX 15 Hz via tofd, beams in the box's middle 60 %, height 0.05-2 m;
   backs off up to `vx_back_max` 0.15 when closer than stop and the distance is known.
4. vx_max stays 0.3 ("nếu ng chạy nó vẫn ko theo kịp đâu").
Known limits I told the user: horizontal FOV only ~39 deg (camera mounted sideways), no sidestep (policy vy=0),
the duck walks ~0.25 m/s so a walking person outpaces it.

Deployed 15:25 (release 20261229-152514), duck limp. NOT yet tried on the duck. Measure with
deploy/record.py (now has `follow`) + deploy/follow_report.py (off-centre deg, losses, ToF share).
Related: [[detectd-person-cut]], [[walk7h-follow-run]].

**12-29 ~18:00 first Follow test with full FOV** (user): head tracks OK, trunk turns too slowly; log shows re-"locked on"
every 2-4 s (Kalman restarts). User asked head to look 65 % down the box (AIM_FROM_TOP 0.65, 5bd462c) to see floor obstacles.
**ToF is mounted turned:** wire grid must be turned 180 deg (2 quarter turns CCW; user corrected me twice on the web;
my first single-frame check wrongly said identity because a fixed near cluster fooled me). Fixed in
kinematics::tof::MOUNT_QUARTER_TURNS_CCW/upright_cell (robotd beams) + duck-web page_frame. Before that, Follow's
tof_m came from the wrong beams = likely cause of the jumps/re-locks. Next: record a Follow run (record.py + follow_report.py).
