---
name: getup-v4-on-duck
description: "2026-12-22 getup v4 (steady_obslag_v4/model_16400) installed on the duck as stand_test, unfiltered, no walk handover; user judged it stands badly"
metadata:
  node_type: memory
  type: project
  originSessionId: acfccd93-9d5d-4182-b71f-7e9acf8a8699
  modified: 2026-12-22T06:12:58.319Z
---

On 2026-12-22 standup_hd1910_v4 (run 2026-12-18_13-58-40_steady_obslag_v4, model_16400.pt, onnx sha 5a225beb...) went on the duck via deploy/install.sh as stand_test: unfiltered, no upright_handover_s, P5/D0. robotd's deployment.rs gained the -Steady / -Steady-ObsLag task names. Layout: behavior/getup = v4, getup-v1, getup-v2. The user tried it and said it stands very badly ("đứng tệ lắm"); no recording was made. They then asked to go back to the sim-vs-real verification.

**Why:** v4 was trained for the 7 Hz chatter (15-80 ms latency, obs lags) but that did not carry to the real duck, another sign that sim does not match real yet.
**How to apply:** v4 is still live on the duck unless rolled back (v1 settings in behavior/getup/README.md). Don't push more real tests of sim-only fixes until sim reproduces the real failure. See [[training-elsewhere]], [[servo-p5-d10]].
