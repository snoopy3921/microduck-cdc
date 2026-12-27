# walk-cdc

`walk` slot: our own HD-1910 velstand (microduck-cdc-train, task
Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910): our masses and fan, HD-1910 servos with backlash,
15-80 ms command latency and the real observation lag. Trained on the 5080 from get-up v1's actor.

Sidecars: walk-yanke01's (task id kept as the stock velstand one, which robotd keys on), with this model's sha256, ONNX metadata and training HOME
(the stock velstand HOME: hip pitch 0.4579, neck 0.3491), scale 1, no target filter (as trained).

2026-12-23: run velstand_v1init, iteration 2500. Walks and stands in sim (10 s at 0.2 m/s, 40 ms
latency, tilt under 5.3 degrees) but had lost the get-up (face up / down 0%), so the stand_test
get-up (v1) stays in robotd.toml and the fall stop stays on.
