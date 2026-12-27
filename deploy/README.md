# deploy

Puts `firmware/` and `config/robotd.toml` on the robot (`duck-cb6b`), and takes them off again.

```bash
deploy/build.sh      # ARM64 programs into deploy/out/
deploy/install.sh    # lay the duck down with balance off first
deploy/rollback.sh   # back to the stock robotd and its original config
```

Both robot scripts ask for the sudo password (or read `DUCK_SUDO_PASS`).

`install.sh` copies to a new folder, `/opt/robot/microduck-cdc/releases/<time>-<hash>/`, installs the config, points the `robotd` service at the new program and restarts it. If `robotd` is not healthy within 40 s, it goes back to the stock robotd by itself. It refuses to run while balance is on, because restarting `robotd` releases the servos.

- The stock robotd (control.48 on the old card, control.69 on the card flashed 2026-12-17) is never overwritten. Its config is kept as `/opt/robot/microduck-cdc/robotd.toml.before`.
- The calibration file is only replaced (by `config/hd1910-calibration.toml`) on a fresh image, where it still says `motion_enabled = false`. The factory one is kept as `calibration.toml.before`.
- A fresh image runs robotd in calibration mode through `zzzz-zz-microduck-commissioning.conf`. `install.sh` moves that file to `/opt/robot/microduck-cdc/commissioning.conf.before`; `rollback.sh` puts it and the factory calibration back.
- It stops if `config/robotd.toml` names a model the robot does not have.
- It installs `config/servo-test-parameters.json`, if there is one, as `/etc/robot/feetech-ft5/servo-test-parameters.json`: servo P, D and torque limit, written to every servo's RAM at each torque-on. Without it the robot file is removed and robotd arms as the replica does (P5 from the walk contract, D0, limit 1000); that is the setting since 2026-12-18 afternoon. `config/servo-test-parameters.d15.json` keeps P5 / D15 / 1000, tried the same day (steadier standing after a get-up, but the replica measured D20 making the walk chatter): copy it to `servo-test-parameters.json` to use it again. `rollback.sh` removes the file; the stock image has none.
- `robotctl` and `configd` are copied but not switched to: the robot keeps using its own.
- While installed, Studio refuses to change the IMU type, because it does not know our service file (`zzzz-r17-cdc.conf`). Roll back first if you need that.
- No passwords in this repo.

## Fresh card, servos not connected yet

```bash
LOCKED=1 USE_REPO_CONFIG=1 deploy/install.sh   # robotd stays off, also after a reboot
deploy/studio.sh install
deploy/behavior.sh install                     # automatic stand-up is switched off
# power off, unplug USB-C, connect servos, then the battery; duck lying down
deploy/unlock.sh                               # starts robotd; locks again without 15 servos and the IMU
```

The lock is the file `/etc/robot/microduck-cdc-locked`. It stops robotd only: the stock servo page (`/old.html`) can still move servos. Automatic stand-up stays off until it is switched on in the Config tab.

## Studio (web page)

```bash
deploy/studio.sh install     # studio/ -> http://<robot>:8000
deploy/studio.sh rollback    # back to the stock Studio
```

It copies to a new folder, `/opt/robot/microduck-cdc/studio/<time>/`, and goes back by itself if the page does not answer. The stock Studio in `/opt/microduck/software` is not changed. Passwords, calibration and saved poses are shared by both. It does not restart `robotd` or touch the motors. A Studio update from the stock updater no longer shows until you roll back.

## Camera direction

```bash
deploy/camera.sh 0          # landscape, as the sensor sends it (set since 2026-12-16)
deploy/camera.sh default    # the stock setting: 90
```

Other values: 90, 180, 270. This only tells viewers how to turn the picture. The module is fitted a quarter turn off, so at 0 the picture is landscape but the floor is on the left when the duck stands. For landscape with the floor at the bottom, turn the module itself.

`~/follow` only accepts 90: run `camera.sh default` before switching that part on.

## Config

The Config tab on the page changes a few settings on the robot: camera and distance sensor on/off, picture angle and quality, speaker, go limp while falling, power off when the battery is empty. Everything else is edited in `config/robotd.toml` and sent with `install.sh`.

```bash
deploy/config.sh diff     # robot's robotd.toml and hd1910-calibration.toml against config/
deploy/config.sh pull     # copy the robot's into config/
```

`install.sh` stops if the two `robotd.toml` differ, so it does not undo what was changed on the page.

The tab writes through `/usr/local/sbin/microduck-cdc-config`, which Studio may run as root without a password (`/etc/sudoers.d/microduck-cdc-config`). It accepts only those settings and the servo zeros, refuses to restart `robotd` while the motors are on, and puts the old value back if the service does not start again. `studio.sh rollback` removes both files.

### Servo zeros

"Chỉnh zero" on the Servo tab changes `zero_raw` in `hd1910-calibration.toml` and restarts `robotd`; nothing is written to the servos. Next to that file on the robot, `hd1910-calibration.cdc-original.toml` is the file before the first change and `.cdc-undo.toml` the one before the last. Run `config.sh pull` afterwards to keep a copy here. Do not write zeros from the stock Studio (`/old.html`) any more: it expects 2048 everywhere.

## Parts

`parts.sh` switches the robot's software on and off, part by part. It deletes nothing.

```bash
deploy/parts.sh status        # what is on
deploy/parts.sh bare          # everything off except wifi, SSH and the fallback hotspot
deploy/parts.sh on robotd     # bring one part back (off PART to undo)
```

| Part | What it is |
|---|---|
| `robotd` | motors, IMU, balance |
| `pad` | gamepad |
| `studio` | web page on port 8000 |
| `config` | wifi, gamepad pairing and gamepad status on the page (`configd`, `btd`) |
| `camera`, `tof` | camera and video; distance sensor |
| `audio`, `voice` | sound chip setup (sets full volume at boot); voice commands |
| `follow` | `~/follow`: follow a person, port 8090 page, auto get-up, music |
| `autostand`, `thermal-log`, `updater` | stand at boot; temperature log; Studio updates |

The duck was made bare on 2026-12-16; `camera`, `tof`, `robotd`, `config` and `studio` came back the same day. The original crontab is in `~/crontab.before-bare` on the robot.

`behavior.sh install|remove|check` puts `behavior/standup.py` on the robot: the duck stands up by itself after power-on and after a fall. Keep `autostand` and `~/follow/getup-on` off, they send the same kind of commands.

`diary.sh install|remove|pull` puts `diary/diary.py` on the robot: a diary of each power-on (battery volts, policy, falls, limp, warnings and errors of robotd, Studio and the kernel), one row a second, written to `/var/lib/microduck-cdc-diary` on the SD card and synced every second. The system journal cannot do this: Armbian keeps `/var/log` in RAM, so a power loss erases it. Studio's Nhật ký tab shows the diary; a power-on whose file ends without a `stop` row is marked as a sudden power loss. `pull` copies the files to `deploy/out/diary/`. Studio needs `studio.sh install` for the tab.
