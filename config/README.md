# config

Settings for this duck only.

- `robotd.toml`: main settings. Installed as `/etc/robot/feetech-ft5/robotd.toml` by `deploy/install.sh`. The speaker is off: `["audio"]` `"volume" = 0`; set 1-100 to turn it on.
- `hd1910-calibration.toml`: servo ID, zero, direction and joint limits, plus IMU mounting. Copied from the robot (`/etc/robot/feetech-ft5/`) on 2026-12-16.

Re-check the zeros if any servo or horn has been removed since 2026-12-11.
