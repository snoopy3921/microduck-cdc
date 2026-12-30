---
name: walk-style-feedback
description: User's wish for the walk gait (12-26 night): keep walk5q 8000's gait, only a bit smoother; no hard straight-line forcing; no crouch/knock-knee
metadata:
  type: feedback
---
walk5q 8000 walks fine on the real duck; the user only wants it a little smoother ("êm hơn 1 tí"), not forced to walk dead straight at the cost of the gait ("ko muốn đi thẳng tắp 1 cách tiêu cực"). Wants a normal step with feet lifted, never crouched / knees together (walk5y3 9450 was knock-kneed, knees 30+ deg: "quá tệ").

**Why:** walk5y3 (Yanke teacher as cost + one speed + strong straight_drift) wrecked the gait and still did not get up.
**How to apply:** start next runs from walk5q 8000, keep gait terms; drift penalty weak or none; check sim knee/hip stance (sim_walk.py "mean deg knee") on every checkpoint before deploying. See [[velstand-hd1910-run]].
