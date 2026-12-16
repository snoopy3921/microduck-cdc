# Where this comes from

Microduck Studio as it runs on `duck-cb6b` (port 8000), pulled on 2026-12-16.

- Base: [microduck-replica](https://github.com/fanhao375/microduck-replica), tag `microduck-software-v2026.12.3` (`9b4accc`), folder `software/studio`. The copy on the robot matched it file for file. Code is Apache-2.0 (`LICENSE`).
- Our changes already on the robot, included here:
  - `web/i18n.js`, `web/i18n/*.json`: Vietnamese and English
  - `web/follow-panel.js`: "Theo người" button; `__TOKEN__` is filled in on the robot, never commit the real value
  - `web/m/voice.js`, `studio/phone_bridge.py`: voice commands from a phone
  - `web/index.html`, `web/m.html`: load the scripts above

Changes made in this repo:

- `web/index.html`, `web/overview.js`, `web/overview.css`: the page and its tabs. Overview is the camera picture with transparent info on top; the other tabs do not open the camera or ToF. Vietnamese only.
- `web/config.js`, `studio/cdc_config.py` (`/api/config`), `deploy/microduck-cdc-config`: the Config tab.
- `web/action.js`: the Action tab, from the original Actions page (`actions.js`). Import, parameters and gamepad keys stay in the original for now.
- `web/servos.js`: the Servo tab: live values and setting zeros. Sends no command to the motors. A zero is the joint's `zero_raw` in `hd1910-calibration.toml`, not the servo's EEPROM; the stock Servo page instead expects 2048 everywhere, so do not use it to write zeros any more.
- `web/old.html`: all the original pages, not linked from anywhere. Kept so parts can be brought back. Its Servo page now only looks; it takes the motors after a button and a confirmation.

`/?camera=<robot ip>` shows the real robot's camera while Studio runs on this computer. `TOF=unix:<socket>` does the same for the distance sensor.

Run it here with a simulated duck: `./dev.sh`, then open http://127.0.0.1:8000. `POSTURE=...` picks the starting pose (see `dev/fake_robotd.py`).

Tests: `python3 -I run_tests.py`.
