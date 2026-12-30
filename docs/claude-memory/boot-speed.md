---
name: boot-speed
description: 2026-12-28 boot timeline of duck-cb6b, silent-UART2 idbloader written, sound init + Studio bytecode fixes; U-Boot speed patch not applied yet
metadata:
  type: project
---
Measured 2026-12-28 (vendor kernel printk = seconds since power-on; the arch counter minus CLOCK_BOOTTIME gives pre-kernel time):
kernel starts at 12.2 s (Radxa U-Boot 2017.09-64 scans usb0 before mmc1, reads 47 MB uncompressed Image + 15.6 MB initrd via extlinux),
initramfs to root ~17.6 s, robotd ~26-27 s, Studio web ~40 s. The "1min31" in systemd-analyze was serial-getty@ttyFIQ0 (now masked).

Done (user asked): aic3104-init replaced (deploy/boot-speed.sh, 3.2 s -> 0.4 s; must stay Before=robotd because robotd writes
[audio] volume 0 = mute and the defaults after it would unmute); Studio compileall at install (imports 10.1 -> 3.5 s);
idbloader with DDR blob uart id=15 written to SD sector 64 (deploy/boot/README.md, booted OK, no U-Boot prompt any more).
Hot board (>=85 C) throttles to 408 MHz during boot, so compare boot times only from a cold start.

Ready, not applied: u-boot-fast.itb (boot_targets mmc1 first, FIT hash fixed) in the session scratchpad, patch tool patch_itb_env.py;
dropping the initrd (root=PARTUUID) ~3-4 s. Falcon/SPL kernel boot: not supported for rk356x in vendor or mainline yet.
SD first 16 MiB backup: microduck-cdc-train/_local/boot-backup/. Related: [[duck-cpu-1100]].
