---
name: camera-wifi-interference
description: 2026-12-28 night: camera "broken" (rkisp MIPI packet/overflow errors, 1 frame) was 2.4 GHz Wi-Fi interference, not the cable; fixed by moving the duck to <wifi-5g> (5500 MHz)
metadata:
  type: project
---
On network <wifi-2.4g> (2.4 GHz ch 4, 2427 MHz) every camera start gave hundreds of `rkisp-vir0: MIPI error: packet/overflow`,
stream_stop timeouts and mediad got 1 frame; IMX219 still answered on I2C. The user said it worked in the afternoon on another
network (<wifi-office>) and suggested the network. Test: frames from /run/mediad/media.sock media.frame for 12 s each:
Wi-Fi on 3/16 fresh frames, `nmcli radio wifi off` 19/19, on again 3/16. After the switch to "<wifi-5g>" (5500 MHz, same key
as <wifi-2.4g>, NM profile with autoconnect-priority 10): 19/19 and the web page shows 1280x720 at 29 fps.

Ruled out first (wasted time): cable re-seat, DRAM clock 324-1056, stock idbloader, afternoon boot area byte for byte, NPU cap,
audio init. I blamed the cable from the headstand falls; wrong.

**Why:** the duck's Wi-Fi antenna sits next to the unshielded camera ribbon; 2.4 GHz TX corrupts the MIPI lanes.
**How to apply:** if MIPI errors come back, check the band first (`nmcli -f IN-USE,CHAN,FREQ dev wifi`), stay on 5 GHz; the
Microduck-cb6b hotspot is 2.4 GHz ch 6, so expect the camera to fail in hotspot mode. Related: [[duck-web-rust]].

**ISP wedge = no picture (12-29 23:13, again 12-30 01:22):** a burst of ~150-190 "MIPI error: overflow" in one second, then the rkisp_hw counters in /proc/interrupts stand still while all services stay active.
Fix: stop mediad, detectd, rkaiq_3A together (detectd keeps the ISP stream open), start rkaiq_3A, then detectd and mediad; robotd untouched. Check that the rkisp_hw counters move. No automatic recovery yet; a watchdog was offered 12-30.
12-30 confirmed twice (01:31:50, 01:36:53): the burst comes 2 s before a hand-over between the two "<wifi-5g>" APs (<ap-1>, <ap-2>, both ch 100): router's BSS-transition request -> scan of all channels -> MIPI errors. 01:22 had no Wi-Fi event in the log.
User 12-30: "quên mạng <wifi-2.4g> đi, chỉ <wifi-5g> thôi" -> 2.4 GHz profile "<wifi-2.4g>" deleted. <wifi-office> profile kept. Locking the BSSID + a watchdog: proposed, not yet approved.
**Watchdog installed 12-30 01:39** (user: "làm cái 2. luôn"; deploy/camera-watchdog.sh, uncommitted): restarts the chain after 3 s without ISP interrupts. Proven: ONE `iw dev wlan0 scan` gives 127 MIPI errors and wedges the ISP; back in ~8 s by itself. So never scan Wi-Fi on the duck while the camera matters. BSSID lock still only proposed.
