# microduck-cdc

Microduck biped robot, Feetech **HD-1910** version (15 servos).

Reference: [fanhao375/microduck-replica](https://github.com/fanhao375/microduck-replica/tree/master), a replica of [Pollen Robotics' Microduck](https://github.com/pollen-robotics/microduck).

## Folders

| Folder | What |
|---|---|
| `firmware/` | robotd, configd and the other programs on the duck |
| `studio/` | the web page |
| `behavior/` | stands up by itself after power-on and after a fall |
| `config/` | settings and servo calibration of our duck |
| `deploy/` | scripts that build and install everything on the duck |
| `training/` | RL training |

Most of the code comes from the reference project; see `studio/SOURCE.md` and `firmware/README.md`. The trained networks in `firmware/policies` are for personal, non-commercial use only (`firmware/policies/LICENSE`).

## Servo setup

Configure each servo **before assembly, one at a time on the bus**, since they all ship with ID 1. Set both the ID and the safety registers.

### 1. ID

| Joint | Left leg | Right leg |
|---|---|---|
| hip_yaw | 20 | 10 |
| hip_roll | 21 | 11 |
| hip_pitch | 22 | 12 |
| knee | 23 | 13 |
| ankle | 24 | 14 |

| neck_pitch | head_pitch | head_yaw | head_roll | mouth |
|---|---|---|---|---|
| 30 | 31 | 32 | 33 | 34 |

### 2. Safety

By default only over-temperature protection is on. Voltage and over-current protection must be enabled.

| Register | Address | Value | Meaning |
|---|---|---|---|
| Unload condition | 19 | **13** (default 4) | voltage (1) + over-temperature (4) + over-current (8) |
| Max temperature | 13 | TBD | 1 °C/unit |
| Max / min voltage | 14 / 15 | 100 / 40 | 0.1 V/unit, 10.0 V / 4.0 V |
| Protection current | 28 | TBD | 6.5 mA/unit |
| Over-current time | 38 | TBD | 10 ms/unit |

These are EPROM registers: unlock (register 55 = 0), write, lock again (55 = 1), then power-cycle and read back to verify.

## References

- [HD-1910 datasheet and servo tool](https://github.com/fanhao375/microduck-replica/tree/master/tools/FeeTech_HD1910M_Servo)
- [CAD and print files](https://github.com/fanhao375/microduck-replica-cad)
- [BOM](https://github.com/fanhao375/microduck-replica/blob/master/BOM/README.md)
- [RL training](https://github.com/fanhao375/microduck-replica/tree/master/software/training)
