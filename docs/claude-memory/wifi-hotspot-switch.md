---
name: wifi-hotspot-switch
description: 2026-12-30 web Config "Mạng" switch Wi-Fi / 5 GHz hotspot (user wants the hotspot for demos); how it works and what it costs
metadata:
  type: project
---
User asked for hotspot vs client on the web Config tab, to demo on the hotspot. Installed 2026-12-30 02:17, tried both ways on the duck (hotspot up in 5 s, back on <wifi-5g> in 7 s); iPhone joined later.
Key `wifi.mode` in studio/deploy/microduck-cdc-config -> systemd-run unit microduck-cdc-wifi. NM profile **Microduck-CDC-Hotspot** = clone of the stock Microduck-Hotspot (same SSID/password) on 5 GHz ch 36, autoconnect prio 100 while chosen, so it survives a reboot.
**Why:** stock hotspot is 2.4 GHz ch 6 (see [[camera-wifi-interference]]) and microduck-netcheck closes it after 5 idle min; netcheck only knows the stock name, so ours is left alone.
**How to apply:** each switch wedges the camera once, camera-watchdog restarts it. On the hotspot no internet: no ssh over LAN/Tailscale from the laptop unless it joins; reach it at 10.42.0.1.
2026-12-30 02:38: user changed the hotspot password (the web page shows it); their iPhone and the laptop joined. Same evening all saved profiles set to band a (5 GHz only): <wifi-office>, <wifi-5g>, stock hotspot ch 36. An earlier scan saw <wifi-office> on both bands; joining it on 5 GHz at the office not yet seen.
Laptop on the hotspot: `ssh -o HostName=10.42.0.1 -o HostKeyAlias=duck-cb6b duck-cb6b`.
