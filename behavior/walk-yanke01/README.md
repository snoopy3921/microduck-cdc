# walk-yanke01

`walk` slot: HD-1910 velstand (walks, and gets up by itself after a fall) from
https://huggingface.co/duckyduck369/microduck-hd1910-velstand-Yanke01 (Apache-2.0),
policy.onnx sha256 9d133f3a…c8c9 as on the card.

The sidecars are the replica's velstand 9599 export (same 61 observations, scale 1, unfiltered) with
the card's HOME (neck 0.569, hip pitch 0.428), filters off (as trained) and head/body
commands held at 0 (trained so). Run with servo P6/D5 (card), fall stop off.

The contract keeps kp_fw 5: robotd refuses models whose BAM gains differ. P6/D5 is written by config/servo-test-parameters.json.

2026-12-23: action scale 0.8 in deployment-execution.json (user: "giảm scale lực") after it shook on "Bắt đầu đi" at 1.0.
2026-12-23: also a light target filter, legs 0.8 / head 0.7 (user: "làm nhẹ lệnh lại").
