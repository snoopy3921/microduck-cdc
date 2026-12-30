---
name: stock-replica-rollback
description: 2026-12-23 evening the duck was rolled back to fanhao375's stock replica (robotd, config, Studio 2026.12.9) to start over from the stock HD-1910 flow
metadata:
  type: project
---

2026-12-23 ~19:05: after Yanke01/djbob failed, the user asked to start over from the most-starred HD-1910 project (Pollen has no HD-1910 build): fanhao375/microduck-replica, which the duck's 1104 card already is. Chose "cách 2" (rollback on the current card, not a new card).

Done: deploy/rollback.sh → stock robotd in commissioning (calibration) mode, stock robotd.toml, calibration from before our first install, no servo P/D file. Our Studio override moved off: /etc/systemd/system/microduck-studio.service.d/zzzzzzzzz-studio-cdc.conf → /opt/robot/microduck-cdc/studio-cdc.conf.off (move back + restart microduck-studio to get ours). Stock Studio now 2026.12.20 (installed via the updater socket check→download→validate→install; has English) at :8000. Still on the card: our diary service, models, releases; behavior service disabled.

Next: user calibrates with the stock Studio's 上手清单 (舵机零位 一键校准, IMU 方向, 写进主程序), then tries the stock walk. Our zeros are in config/hd1910-calibration.toml if needed. See [[walk-yanke01]], [[duck-card-and-bus-2026-12-17]].

2026-12-23 19:49 (duck clock CST): user ran the stock 一键校准. It writes each servo's EEPROM offset so the zero pose reads raw 2048 (backups in /var/lib/microduck-studio/servo-calib/eeprom-*.json). 13 OK; #24 (left ankle) and #30 (neck pitch) failed on bus timeouts, plus "SerialTimeoutException: Write timeout" errors. **Our old config/hd1910-calibration.toml zeros are no longer valid after this** (raw readings shifted); going back to our stack means recalibrating or restoring the EEPROM backup.

20:34: user finished the stock checklist (IMU standing-calibrated, written; motion mode, stock walk 1cbf8730, robotd sets P5/D0/1000). Stand test pitched forward: the eye-set stock zero had the right leg 4–7° off our zeros. User chose to keep stock software with OUR zeros: zero_raw in /etc/robot/feetech-ft5/hd1910-calibration.toml = our old zeros translated through the new EEPROM offsets (zero_new = zero_ours − (offset_now − offset_orig); orig offsets from servo-calib/eeprom-20261223-194733550.json). Stock-zero file kept as hd1910-calibration.stock-20261223-203404.toml; copy of the new one in repo config/hd1910-calibration.stock-ours.toml. #30 offset was never changed by the stock calibration.

20:52: stock walk with our zeros stands still fine but walking at 0.3 m/s blows up within ~1 s (body yaw-twists 35° in 0.12 s, joints swing 40–50°, keeps growing after stick release) — also on a grippy floor. Stock walk manifest says trained at action_scale 1.0 with no filter, but its deployment-execution.json ran head 0.5 / legs 0.7 lowpass. User chose to run it as trained: lowpass set to 1.0/1.0 (original kept as deployment-execution.json.stock in /opt/robot/feetech-ft5-r5/models/1cbf8730…/). Robotd's top-level head_lowpass/legs_lowpass in busStatus stay 0.5/0.7 (globals); the walk's loaded profile shows 1.0/1.0.

20:57: user: "quay về tất cả bản của mình" (getup was OK at D~15). Restored our whole stack: deploy/install.sh (our robotd release 20261223-205711), config/robotd.toml back to replica walk 1cbf8730 + our stand_test get-up (v1, filtered, handover 0.3 s), limp_fall true, joint_velocity default; servo P5/D15/1000; our Studio drop-in back; microduck-cdc-behavior enabled again. Stock walk's deployment-execution.json back to its own 0.5/0.7. config/hd1910-calibration.toml = our old zeros translated through the new EEPROM offsets, our old IMU mount (old raw zeros listed in its header); the stock-calibrated file kept on the duck as hd1910-calibration.stock-ours.toml.
