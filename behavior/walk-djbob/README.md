# walk-djbob

`walk` slot: HD-1910 velstand (walks, gets up by itself) from
https://huggingface.co/duckyduck369/microduck-hd1910-velstand-djbob (Apache-2.0), policy.onnx sha256
d0370fd0…4810 as on the card. Trained at 5.6-6.8 V, Kp 8 / Kd 20, neck HOME 0.569.

Sidecars as behavior/walk-yanke01 (replica velstand 9599 export, same 61 observations): card HOME,
unfiltered, scale 1, head/body commands held at 0, kp_fw 5 (robotd refuses differing BAM gains).
Servos P8/D20 through config/servo-test-parameters.json.
