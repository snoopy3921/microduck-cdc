# behavior

Decides what the duck does; talks to `robotd` over `/run/robotd.sock`. Never touches the servo bus.

```
LYING ──► GET_UP ──► BALANCE ◄──► WALK
  ▲         │ failed     │ fell     │ fell
  └─────────┴────────────┴──────────┘
        too many failures ──► GIVE_UP (torque off, alarm)
```

Goal: stand up from any pose, including when powered on while already lying down.

Test poses: face down, face up, left side, right side, sitting.

## standup.py

Runs as the service `microduck-cdc-behavior` (`deploy/behavior.sh install`). Standard library only.

- **After power-on:** waits for robotd, 15 servos and IMU, then 3 s more. On the floor: robotd's `stand_test` skill (the get-up network, torque on at the measured pose), home pose, balance. Already upright: home pose, balance.
- **After a fall:** turns balance off at once (robotd would otherwise hand the fallen duck back to the walk policy, which thrashes on the floor), then gets up again after 2.5 s. Not while carried or driven.
- **After a get-up:** robotd turns balance on and hands to the walk policy once upright and still for 0.3 s (`upright_handover_s`), starting it from the measured pose; the duck stands on the walk policy, not on the HOME hold.
- **Gives up** after 10 tries (or when a servo reaches 65 °C or counts past one turn) and lets the motors go.
- **Refuses** at power-on below 7.2 V, with a servo that counted past one turn, or without IMU.
- **A person wins:** "Thả lỏng" or balance off stops it until balance is switched on again. Press again if it was in the same 0.2 s as a command.
- **Only a power-on or "Đứng dậy" on the Action tab makes it stand.** Restarting robotd (Config tab, new zeros) does not.
- If the board loses power within 60 s of standing up, the next power-on skips it once, so a weak battery cannot make it reboot for ever.
- Switch: Config tab, "Tự đứng dậy": the power-on stand-up only. A duck standing (button or by hand) still gets up after a fall.

```bash
python3 -m unittest discover -s behavior     # simulated duck
deploy/behavior.sh check                     # what it would do on the robot right now; moves nothing
ssh duck-cb6b journalctl -u microduck-cdc-behavior -n 30
```

The network is ours, see [getup](getup/README.md). How well it works from each pose on the real duck is not measured yet.
