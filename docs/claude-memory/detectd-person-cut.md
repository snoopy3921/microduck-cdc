---
name: detectd-person-cut
description: 12-29 our detectd (ISP self path) runs Pollen's person YOLO11 cut before DFL (MMSE INT8), Follow at 30 Hz with smooth_s
metadata:
  type: project
---
2026-12-29: Follow uses our `detectd` (firmware/detectd, deploy/detectd.sh, unit detectd.service, socket /run/detectd/detect.sock)
instead of mediad's media.detect. Reads /dev/video1 (ISP self path) 320x180 NV12, own auto exposure only while mediad's capture sleeps.

Model: Pollen's person YOLO11 cut at the six head convs (tools/cut_head.py, rknn-toolkit2 2.3.2 venv at ~/.local/share/rknn-tk2,
needs onnx==1.16.1 and setuptools<70), MMSE INT8 on 120 duck-camera frames. On the duck at /opt/robot/microduck-cdc/detectd/models/person-cut-mmse.rknn
(md5 526aa0a1...), build kept in ~/workspace/RL/microduck-cdc-train/_local/person-cut-20261229/. Not in the repo (AGPL build product).
vs float: 186/193 matched (Pollen's rknn 178), rknn_run 30 -> 13.5 ms, look ~17 ms.

User wanted ~30 looks/s ("max 50" impossible: camera is 30 fps); [follow] search/track_hz 30, smooth_s 0.12 (time constant, rate-independent).
**Why:** NPU lacks softmax/reshape/transpose so half the whole-head model ran on CPU.
**How to apply:** a new person model goes through cut_head.py + replay compare (detectd --replay dir / --model / --threshold) before install.
Installer lesson: a config robotd refuses makes on-robot.sh fall back to the STOCK robotd; install now runs `robotd validate-config` first.
Related: [[duck-cpu-1100]], [[walk7h-follow-run]].
