---
name: duck-web-rust
description: 2026-12-28 user: our web is ours, in Rust, don't look at Studio; duck-web phase 1 built (firmware/duck-web + web/), port 8001 next to Studio
metadata:
  type: project
---
User 2026-12-28: "web chúng ta tự viết lại từ đầu mà, dùng rust đi" / "ko cần xem studio nữa, web là chúng ta tự làm bằng rust".
Do not read or reuse the stock Studio (studio/studio/*.py, stock web modules) for the web any more.

Built: firmware/duck-web (axum 0.8, workspace member, typed method names from duck-ipc-proto) + web/ (our Vietnamese page moved
out of studio/web, new link.js). Protocol: /ws server->page hello / state (10 Hz) / servo (5 Hz, only after {t:"watch",servo:true}) /
result; page->server cmd {id,name,args} with names relax, stand (robot.init), walk (robot.enable on), skill (robot.do), skills, move
(notify robot.move), stop. Commands run on their own tasks. robot.rawSubscribe is binary r17.raw.v1 (tags 0..8), decoded in raw.rs;
servo rows from bus.native.servo_observations. /api/config still shells to sudo microduck-cdc-config (Python tool, ours).
Install: deploy/web.sh (port 8001, User radxa Group robot, rollback if no answer). First install was blocked by the permission
classifier and waits for the user's OK.
Phase 2 left: camera (mediad WebRTC relay), ToF (tofd), sensors power, diary, vosk/voice; then move to port 8000 and retire Studio.
Test tools in the scratchpad: shot.mjs (Chrome DevTools screenshot with real-time wait), wstest.mjs. Related: [[boot-speed]].

2026-12-28 ~21:10: duck-web took over port 8000, Studio disabled (deploy/web.sh studio = back to Studio). Camera relay
/media-ws + web/camera.js, ToF over /ws, diary, vosk, follow heat guard all in Rust (commit df6dd0c). Camera/ToF on-off
are config keys sensors.camera / sensors.tof. User: camera worked fine in the afternoon (Studio).
Evening camera fault: kernel rkisp-vir0 "MIPI error: packet/overflow" on every stream start (17k in this boot, from the
first start at 20:56), stream_stop timeouts, PIC_SIZE errors; mediad camera.json frames 1 / fps 0 while a single
media.frame still works. Stock client fails the same way. Network checked fine (LAN, 1400 B pings, ICE direct IPv6).
(Cable suspicion was wrong: Wi-Fi interference, see [[camera-wifi-interference]].) Follow test waits on it.
12-28 22:40 camera still dead after the user re-seated the cable, at every fixed DRAM clock (324-1056), and with the
stock idbloader (written back to SD sector 64 from the boot backup, sha 223a45...): IMX219 answers on I2C, MIPI data
errors on every start -> hardware (ribbon/connector/module). 23:10 also tried the full afternoon state (first 16 MiB = 15:56 backup byte for byte, NPU cap off, stock aic3104 unit):
still dead. REAL CAUSE found later: 2.4 GHz Wi-Fi interference, see [[camera-wifi-interference]]. Then the silent idbloader went back on (23:15), NPU cap and fast aic3104 back too. Đứng dậy now goes through standup.py (d321671).

**2026-12-30 new Tổng quan INSTALLED** (web release 20261230-024403 duck clock; back: `deploy/web.sh rollback` -> 20261230-021657), from the mock the user approved (https://claude.ai/artifact/5HJ2bm85uyRuptHrVJpTwN): status behind one button, Follow switch (web/follow.js, state.follow in duck-web ws.rs), text-only actions (useActions/QuickActions in action.js), drive right. Every tab has a phone layout (<=900 px, sticky top bar with Thả lỏng). "handstand" only in tab Action (needs the duck held upside down). Committed 12-30 on branch follow-reid-web (e0c8b62).
