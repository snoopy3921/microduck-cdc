---
name: duck-cpu-1100
description: Duck CPU clock — 1.1 GHz cap 12-28 (no fan), unlocked to 1.8 GHz performance 12-29 with the fan; NPU 900 MHz
metadata:
  type: project
---
2026-12-28 01:35: duck SoC hit 89 °C (trip 85) and was throttled to 408 MHz (Vosk 5x slower, robotd ran on it too).
User: "tắt bà nó governor đi, giới hạn xung trần ở 1.1ghz cho khỏi nóng" -> microduck-cpufreq.service
(repo deploy/systemd/, installed + enabled on the duck): performance governor, scaling_max_freq 1104000.
Kernel thermal trip still active (not disabled).

**Why:** heat; steady clock for robotd.
**How to apply:** if anything is slow on the duck, check /sys/class/thermal/thermal_zone0/temp and scaling_cur_freq first.
Vosk vn small at 1.1 GHz: 3 s silence 1.4 s, noise 4.6 s with max-active 1500 / beam 10 (default conf 33 s on noise). See [[voice-claude-brain]].

2026-12-28 15:30: stock [follow] (NPU person+duck detectors via mediad media.detect) took the board from 84 C (camera streaming only) to 99-100 C in about a minute, the kernel throttled the CPU to 408 MHz despite the 1.1 GHz cap; still ~100 C at 2 looks/s. Turned off, back to 84 C / 1.1 GHz within ~4 min. /sys/class/devfreq/fde40000.npu/load reads "100@900MHz" even when idle: use /sys/kernel/debug/rknpu/load (root) for the real NPU load. Any vision work on this duck needs cooling first.
2026-12-28 15:40 heat cause: idle (load ~1, no stream, NPU power-domain off) is still 82 C -> the head enclosure has no heat path (~1 W idle -> roughly 50 K/W); capping the NPU at 200 MHz changed nothing (NPU is off when idle), cpuidle works, CPU at 1.1 GHz. Vendor DT: passive trips 75/85 C, critical 115, hw tshut 120; only CPU and GPU are cooling devices, so throttling cannot slow the NPU. Others measured ZERO 3W open-air 60-75 C under camera/NPU load, ~44 C idle with a proper heatsink. No heatsink in the replica BOM. Fix is physical (heatsink/thin pad or copper shim + vent/fan); asked the user.
2026-12-28 16:00: NPU capped at 600 MHz by microduck-npufreq.service (repo deploy/systemd, installed+enabled on the duck; user asked). Person detect 40 ms @600 vs 39 ms @900 (preprocessing-bound); 8 Hz for 2 min: +6.6 C @600 (82.2->88.8) vs +6.2 C @900 (85.0->91.2): the cap barely changes heat. Bench: scratchpad npu_bench.py (media.detect on /run/mediad/media.sock).

2026-12-28 ~23:30: the user fitted a fan ("giờ có quạt r nhiệt ok lắm"): idle SoC 48 C at 1.1 GHz (was ~69 C idle,
86 C with the camera). User declined the remaining boot-speed items (u-boot mmc-first, no initrd): not needed.

2026-12-29: NPU cap raised 600 -> 900 MHz (user), unit /etc/systemd/system/microduck-npufreq.service, 600 MHz copy at
/opt/robot/microduck-cdc/microduck-npufreq.service.600. Gain tiny: person YOLO11 320 INT8 39 -> 37.7 ms per look (CPU
preprocessing dominates). Follow person now runs the person model only ([follow] duck_veto = 0, robotd 42f54ee): ~40 ms a look.

2026-12-29 (user: "mở khóa cpu đi, nay có quạt r"): CPU unlocked to 1.8 GHz, governor performance (unit
microduck-cpufreq.service; 1.1 GHz copy at /opt/robot/microduck-cdc/microduck-cpufreq.service.1100). 8 looks/s for 2 min: 52-54 C.
Person model look 35 -> 26 ms because half of rknn_run is CPU-fallback layers (DFL softmax, reshapes, attention).
Follow now uses our detectd (ISP self path, /run/detectd/detect.sock), see [[walk7h-follow-run]].
