"""python3 -m unittest discover -s behavior"""
import os
import tempfile
import unittest

import standup
from standup import TRIES, Service, Standup, blocker


class Duck:
    """A crude robotd: accepts the commands the real one accepts, in the states it accepts them."""

    def __init__(self, fallen, getups=1, tilt_ok=True, deaf=0, handover=None):
        self.t = 0.0
        self.fallen, self.limp, self.enabled, self.homed, self.skill_end = fallen, True, False, False, None
        self.getups, self.tilt_ok, self.deaf = getups, tilt_ok, deaf      # get-ups needed; leaning; commands that get lost
        self.home_at, self.log, self.volts, self.raw, self.return_home = None, [], 7.8, 2048, False
        self.picked_up = self.driven = False
        self.hot = None
        self.events = []
        self.handover = handover    # robotd hands to the walk policy this long into a get-up that rises

    def step(self, dt):
        self.t += dt
        while self.events and self.events[0][0] <= self.t:
            self.events.pop(0)[1](self)
        if (self.skill_end and self.handover is not None and self.getups == 1
                and self.t >= self.skill_end - 5 + self.handover):
            self.skill_end, self.getups, self.fallen, self.tilt_ok = None, 0, False, True
            self.return_home = False
        if self.skill_end and self.t >= self.skill_end:
            self.skill_end = None
            self.getups -= 1
            self.fallen = self.getups > 0
            self.tilt_ok = self.tilt_ok or not self.fallen
            if self.return_home:
                self.enabled, self.home_at = False, self.t + 0.5
        if self.home_at and self.t >= self.home_at:
            self.homed, self.home_at = True, None

    def relax(self):
        self.limp, self.enabled, self.homed, self.skill_end, self.home_at = True, False, False, None, None

    def call(self, method, params=None):
        name = params.get("skill") or method
        self.log.append((round(self.t, 1), name))
        if self.deaf:
            self.deaf -= 1
            return {"accepted": True}
        if name == "stand_test":
            if self.limp and not self.fallen:
                return {"accepted": False, "reason": "not down"}
            self.return_home = not self.enabled or self.limp
            self.limp, self.enabled, self.homed, self.skill_end = False, True, False, self.t + 5
        elif name == "robot.init":
            self.limp, self.home_at = False, self.t + 1.5
        elif name == "robot.enable" and params.get("on") is False:
            self.enabled = False
        elif name == "robot.enable":
            if not self.homed or self.fallen or not self.tilt_ok:
                return {"accepted": False, "reason": "tilt"}
            self.enabled = True
        elif name == "robot.relax":
            self.relax()
        return {"accepted": True}

    def read(self):
        return {"enabled": self.enabled, "recovering": bool(self.skill_end and self.return_home), "homed": self.homed,
                "limp": self.limp, "fallen": self.fallen, "picked_up": self.picked_up, "driven": self.driven, "volts": self.volts,
                "gravity": [0, 0, -1], "imu": True, "raws": {i: self.raw for i in range(15)}, "unsafe": standup.turned({1: self.raw}) or self.hot}


class Done(Exception):
    pass


def power_on(duck, seconds=60, fresh=True):
    """Run the whole service for a while; fresh: the board was off before."""
    if fresh and os.path.exists(standup.BOOTED):
        os.unlink(standup.BOOTED)
    end = duck.t + seconds

    def sleep(dt):
        duck.step(dt)
        if duck.t >= end:
            raise Done
    service = Service(duck, clock=lambda: duck.t, sleep=sleep)
    try:
        service.run()
    except Done:
        pass
    return service.said


class Test(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        for name in ("BOOTED", "STATUS", "TRYING", "OFF", "NOW"):
            setattr(standup, name, os.path.join(self.dir.name, name))
        standup.STATE = self.dir.name
        self.addCleanup(self.dir.cleanup)

    def names(self, duck):
        return [n for _, n in duck.log]

    def test_lying_down(self):
        duck = Duck(fallen=True)
        power_on(duck)
        self.assertEqual(self.names(duck), ["stand_test", "robot.enable"])
        self.assertTrue(duck.enabled and not duck.fallen)
        self.assertGreaterEqual(duck.log[0][0], standup.SETTLE)

    def test_handed_to_walk_while_rising(self):
        duck = Duck(fallen=True, handover=1.5)
        said = power_on(duck)
        self.assertEqual(self.names(duck), ["stand_test"])
        self.assertTrue(duck.enabled and not duck.fallen)
        self.assertIn(standup.TEXT["balance"], said)

    def test_upright(self):
        duck = Duck(fallen=False)
        power_on(duck)
        self.assertEqual(self.names(duck), ["robot.init", "robot.enable"])
        self.assertTrue(duck.enabled)

    def test_leaning_or_sitting(self):
        duck = Duck(fallen=False, tilt_ok=False)
        power_on(duck)
        self.assertIn("stand_test", self.names(duck))
        self.assertTrue(duck.enabled)

    def test_second_try(self):
        duck = Duck(fallen=True, getups=2)
        power_on(duck)
        self.assertEqual(self.names(duck).count("stand_test"), 2)
        self.assertTrue(duck.enabled)

    def test_gives_up_and_lets_go(self):
        duck = Duck(fallen=True, getups=99)
        self.assertIn("Bỏ cuộc", power_on(duck, 200))
        self.assertEqual(self.names(duck), ["stand_test"] * TRIES + ["robot.relax"])
        self.assertTrue(duck.limp)

    def test_lost_command_is_repeated(self):
        duck = Duck(fallen=True, deaf=2)
        power_on(duck)
        self.assertTrue(duck.enabled)

    def test_robotd_never_obeys(self):
        duck = Duck(fallen=True, deaf=999)
        self.assertIn("Bỏ cuộc", power_on(duck))

    def test_relax_pressed_at_any_moment_wins(self):
        # the first 0.2 s after a command cannot be told from a command that got lost: pressing again works
        for at in [3.5 + 0.3 * i for i in range(30)]:
            duck = Duck(fallen=True)
            duck.events = [(at, Duck.relax)]
            power_on(duck, 40)
            self.assertTrue(duck.limp, at)
            self.assertFalse([e for e in duck.log if e[0] > at + 0.8], (at, duck.log))

    def test_falls_and_gets_up_again_every_time(self):
        duck = Duck(fallen=True)

        def fall(d):
            d.fallen, d.getups = True, 1
        duck.events = [(t, fall) for t in (30, 60, 90, 120, 150)]
        power_on(duck, 180)
        self.assertEqual(self.names(duck).count("stand_test"), 6)
        self.assertTrue(duck.enabled and not duck.fallen)

    def test_not_while_carried_or_driven(self):
        for flag in ("picked_up", "driven"):
            duck = Duck(fallen=False)

            def fall(d):
                d.fallen = True
                setattr(d, flag, True)
            duck.events = [(20, fall)]
            power_on(duck, 60)
            self.assertNotIn("stand_test", self.names(duck))

    def test_blocked(self):
        for change, text in (({"volts": 6.9}, "pin yếu"), ({"raw": 6468}, "lố một vòng")):
            duck = Duck(fallen=True)
            duck.__dict__.update(change)
            self.assertIn(text, power_on(duck))
            self.assertEqual(duck.log, [])

    def test_first_readings_after_power_on_are_wrong(self):
        """2026-12-16, first try on the robot: no battery reading yet was taken for an empty battery."""
        for volts in (None, 0.0, 5.5):
            duck = Duck(fallen=True)
            duck.volts = volts
            duck.events = [(3, lambda d: setattr(d, "volts", 7.7))]
            power_on(duck, 120)
            self.assertTrue(duck.enabled, volts)

    def test_only_after_power_on(self):
        duck = Duck(fallen=True)
        power_on(duck)
        duck.relax()
        duck.fallen, duck.log = True, []
        power_on(duck, fresh=False)         # service or robotd restarted
        self.assertEqual(duck.log, [])

    def test_switched_off(self):
        open(standup.OFF, "w").close()
        duck = Duck(fallen=True)
        self.assertIn("Config", power_on(duck))
        os.unlink(standup.OFF)              # switched on later: must not jump up
        power_on(duck, fresh=False)
        self.assertEqual(duck.log, [])

    def test_switch_off_still_gets_up_after_a_fall_once_standing(self):
        open(standup.OFF, "w").close()
        duck = Duck(fallen=True)

        def button(d):
            open(standup.NOW, "w").close()

        def fall(d):
            d.fallen, d.getups = True, 1
        duck.events = [(10, button), (40, fall)]
        power_on(duck, 70)
        self.assertEqual(self.names(duck).count("stand_test"), 2)   # the button's, then after the fall
        self.assertTrue(duck.enabled and not duck.fallen)

    def test_power_lost_while_standing_up_skips_one_boot(self):
        power_on(Duck(fallen=True), 8)      # dies in the middle of it
        duck = Duck(fallen=True)
        self.assertIn("mất nguồn", power_on(duck))
        self.assertEqual(duck.log, [])
        duck = Duck(fallen=True)
        power_on(duck, 120)
        self.assertTrue(duck.enabled)
        self.assertFalse(os.path.exists(standup.TRYING))

    def test_picked_up_again_by_hand(self):
        """After a person took over, switching balance on brings the fall recovery back."""
        duck = Duck(fallen=True)

        def on(d):
            d.limp, d.enabled, d.homed, d.fallen = False, True, True, False

        def fall(d):
            d.fallen, d.getups = True, 1
        duck.events = [(20, Duck.relax), (30, on), (40, fall)]
        power_on(duck, 70)
        self.assertEqual(self.names(duck).count("stand_test"), 2)


    def test_stops_trying_when_a_servo_is_hot_or_over_turned(self):
        for name, value in (("hot", "nóng"), ("raw", 4500)):
            duck = Duck(fallen=True, getups=99)
            duck.events = [(20, lambda d: setattr(d, name, value))]
            power_on(duck, 100)
            self.assertLess(self.names(duck).count("stand_test"), 5)
            self.assertTrue(duck.limp)

    def test_button(self):
        def press(d):
            open(standup.NOW, "w").close()
        for off in (False, True):           # the button works with the automatic part switched off too
            if off:
                open(standup.OFF, "w").close()
            duck = Duck(fallen=True)
            open(standup.BOOTED, "w").close()
            duck.events = [(10, press), (12, press)]
            power_on(duck, 60, fresh=False)
            self.assertEqual(self.names(duck), ["stand_test", "robot.enable"], off)
            self.assertTrue(duck.enabled)

    def test_button_when_blocked(self):
        duck = Duck(fallen=True)
        duck.volts = 6.5
        open(standup.BOOTED, "w").close()
        duck.events = [(10, lambda d: open(standup.NOW, "w").close())]
        self.assertIn("pin yếu", power_on(duck, 30, fresh=False))
        self.assertEqual(duck.log, [])


if __name__ == "__main__":
    unittest.main()
