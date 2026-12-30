---
name: camera-full-fov
description: 12-29 whole-FOV camera live: imx219_cdc binned 1640x1232@30 + our mediad (960x720 WebRTC) + detectd 320x240 + provisional [media.intrinsics]; checkerboard still to do
metadata:
  type: project
---

2026-12-29: the 1080p mode Pollen's mediad used is a centre crop, 44 % x 59 % of the full picture (measured). The user wants the whole FOV, chose 2x2 binning, said 29.95 fps is fine, and asked for our own mediad with two paths (stream + detect) at the same FOV.

- firmware/imx219_cdc + deploy/camera-driver.sh: the vendor driver plus a binned mode. Built-in driver stopped by initcall_blacklist in extlinux (backup extlinux.conf.before-imx219cdc). imx219-cdc-link.service rebinds the dphy and ISP at boot.
- Never rmmod imx219_cdc while the camera is linked: it oopses, and the reboot afterwards took ~6 min.
- firmware/mediad + deploy/mediad.sh install|stock: gst-launch child (v4l2src -> mpph264enc baseline -> webrtcsink on 8443) plus a 160x120 fd-3 branch for auto exposure; rotate in producer meta. Drop-in zzzzzzzzzz-mediad-cdc.conf. gst-launch uses ~33 % of one core.
- webrtcsink's own encoder discovery fails with mpph264enc (High profile), so mediad pre-encodes at baseline.
- [media.intrinsics] (960x720, fx 466) is in config/robotd.toml and in /etc/robot/robotd.toml between markers (for detectd). Provisional: alpha carried over. Needs a checkerboard calibration.
- vblank is not applied at stream on, so the rate is fixed at 30.
- See [[detectd-person-cut]], [[follow-kalman]].

**12-29 evening follow-ups**
- Green picture = rkaiq dead, then black at 1640x1232: IQ json had LSC tables only for 1080p/3280. Fixed with firmware/imx219_cdc/iq_add_binned.py (installed into /etc/iqfiles as real files), pin WANT=1640x1232, link script restarts rkaiq. rkaiq does colour only, NOT exposure: mediad must keep its meter.
- mediad now runs GStreamer in-process (src/gst.rs dlopen): encoder-setup (baseline/each-idr) + consumer-added turns libnice UPnP off (gupnp-igd was 45 % of a core). CPU (cgroup, one core): idle 6 %, one viewer 68 % (Pollen 0 / 61). dmabuf io-mode: no gain.
- User wants the picture portrait: rotate 90. camera.sh's drop-in (zzzzzzzzz-camera-cdc.conf) wins over ours (zzzzzzzz-mediad-cdc.conf).
