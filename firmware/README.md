# firmware

Programs that run on the Radxa.

| Folder | What it is |
|---|---|
| `robotd` | Control loop, 50 Hz; the only program that commands servos |
| `duck-control` | Library used by `robotd`: HD-1910 bus, IMU, ONNX policy, safety |
| `robotctl` | Command line: health, live state, stand, relax |
| `configd` | Wi-Fi, robot name, gamepad pairing |
| `netcheck` | Python; opens the duck's own hotspot when Wi-Fi is missing |

Needed by the above: `duck-ipc-proto`, `robotd-params`, `kinematics`, `odometry`, `pet-detect`, `sounds`, `uyvy`, `pad-imu`. Needed only by tests: `updater`, `test-support`, `policies`, `test-data`, `packaging`.

## Source

- Rust: [fanhao375/microduck](https://github.com/fanhao375/microduck), tag `replica-control.69` (`4d60c300`), Apache-2.0. Only the crate list in `Cargo.toml` was cut down.
- `netcheck`: [microduck-replica](https://github.com/fanhao375/microduck-replica) `software/image`, identical to the copy on the robot.
- Models in `policies/` and `packaging/` have their own licenses (see the `LICENSE` file in each).

**The robot runs the older `control.48`.** Do not install these builds on it until they have been tested with the duck supported.

## Build and test

Needs Rust 1.89 or newer.

```bash
cargo build
cargo test -p duck-control -p robotd
python3 netcheck/test_netcheck.py
```
