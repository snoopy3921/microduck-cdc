#!/usr/bin/env python3
"""Stand up by itself: once after power-on from whatever pose the duck is in, and again after every fall.

    standup.py            run as the service microduck-cdc-behavior
    standup.py --check    say what it would do now; sends nothing to the robot

Talks only to robotd. From the floor it uses robotd's "stand_test" skill, the one way to start a move on a fallen,
limp robot: torque comes on at the measured pose, the get-up network runs 5 s, then robotd holds the home pose.

The Action tab can ask for it at any time through the file stand-now.
It never fights a person: when somebody lets the motors go or switches balance off, it stays out until balance is
switched on again. Restarting robotd or this service does not make the duck stand, only a power-on or that button does.
"""
import json
import math
import os
import signal
import socket
import sys
import time

SOCKET = "/run/robotd.sock"
OFF = "/etc/robot/microduck-cdc-standup-off"           # exists: switched off on the Config tab
RUN = "/run/microduck-cdc"                              # forgotten at power-off
STATE = "/var/lib/microduck-cdc"                        # kept
BOOTED, STATUS, TRYING = RUN + "/stood-since-boot", RUN + "/standup.json", STATE + "/standing-up"
NOW = RUN + "/stand-now"     # written by Studio: stand up now

TICK = 0.2
READY_WAIT = 180.0          # from service start until robotd, servos and IMU must be ready
REFUSE_S = 5.0              # a reason to refuse must last this long: the first readings after power-on can be wrong
SETTLE = 3.0                # ready this long before moving: time to take the hands away
START_VOLTS, RETRY_VOLTS = 7.2, 6.8      # limp / while standing, when the battery sags
GETUP_S = 5.0
TRIES = 10
TOO_HOT_C = 65              # servo temperature to stop trying at: ten tries in a row warm them up
FALLEN_S = 2.5              # robotd goes limp, lands and poses in this time
SURVIVE = 60.0              # the board is still alive this long after standing: the power supply held


class Standup:
    """Decides, nothing else. update() takes the time and what robotd reports, returns a command or None."""

    def __init__(self):
        self.phase, self.why = "boot", ""
        self.tries = 0
        self.enter("boot", 0.0)

    def enter(self, phase, now, why=""):
        self.phase, self.since, self.why = phase, now, why
        self.sent = now
        self.sends = 1
        self.started = False                # the robot has been seen doing what we asked
        self.limp_since = self.fallen_since = None

    def getup(self, now, s):
        if self.tries >= TRIES:
            return self.give_up(now, f"thử {TRIES} lần vẫn chưa đứng được")
        if s["unsafe"]:
            return self.give_up(now, s["unsafe"])
        if s["volts"] is not None and s["volts"] < RETRY_VOLTS:
            return self.give_up(now, f"pin yếu ({s['volts']:.1f} V)")
        self.tries += 1
        self.enter("getup", now)
        return "getup"

    def give_up(self, now, why):
        self.enter("idle", now, "Bỏ cuộc: " + why)
        return "relax"

    def ask(self, now, s):
        """Somebody pressed "Đứng dậy"."""
        if s["enabled"] or s["recovering"] or self.phase in ("getup", "home", "enable"):
            return None
        self.tries = 0
        if s["limp"]:
            self.enter("boot", now)
        else:                               # holding the home pose with balance off
            self.enter("home", now)
            self.started = True
        return self.update(now, s)

    def again(self, now, command, limit):
        """Accepted but nothing happened (one lost servo reply is enough): ask again."""
        if now - self.sent < 1.0:
            return None
        if self.sends >= limit:
            return self.give_up(now, "robotd không làm theo lệnh " + command)
        self.sent, self.sends = now, self.sends + 1
        return command

    def update(self, now, s):
        t = now - self.since
        if self.phase == "boot":
            if s["enabled"] or not s["limp"]:
                self.enter("balance" if s["enabled"] else "idle", now, "Motor đã được bật sẵn")
                return None
            if s["fallen"]:
                return self.getup(now, s)
            self.enter("home", now)
            return "init"

        if self.phase == "idle":
            if s["enabled"] and not s["recovering"]:
                self.tries = 0
                self.enter("balance", now)
            return None

        if self.phase == "balance":
            if not s["enabled"]:
                self.enter("idle", now, "Có người tắt thăng bằng")
                return None
            if not s["fallen"]:
                self.fallen_since = None
                if t > 10:
                    self.tries = 0
                return None
            # Fallen with balance on: turn balance off, or robotd poses the duck and hands it back to
            # the walk policy on the floor, which thrashes there (2026-12-23) and keeps the fall
            # verdict flickering, so the get-up below never came. The get-up turns balance on again.
            self.enter("down", now)
            return "disable"

        if self.phase == "down":
            if s["enabled"]:
                return self.again(now, "disable", 5)
            if not s["fallen"]:
                self.fallen_since = None
                if t > 10:                  # stood up by hand
                    self.enter("idle", now, "Đã được dựng dậy bằng tay")
                return None
            if self.fallen_since is None or s["picked_up"] or s["driven"]:
                self.fallen_since = now
            return self.getup(now, s) if now - self.fallen_since >= FALLEN_S else None

        # home / enable / getup: we are moving the robot. Limp in the middle of it: a person pressed "Thả lỏng"
        if not s["limp"]:
            self.started, self.limp_since = True, None
        elif self.started:
            self.limp_since = now if self.limp_since is None else self.limp_since
            if now - self.limp_since >= 0.5:
                self.enter("idle", now, "Có người thả lỏng motor")
            return None

        if self.phase == "getup":
            if not self.started:
                return self.again(now, "getup", 10)
            if s["enabled"] and not s["recovering"] and not s["fallen"]:
                # robotd handed a get-up that was already standing to the walk policy (upright_handover_s)
                self.enter("balance", now)
                return None
            if t < GETUP_S + 0.5 or s["recovering"]:
                return self.give_up(now, "động tác đứng dậy không kết thúc") if t > GETUP_S + 10 else None
            if s["fallen"]:
                # balance still on: robotd may be limp for a moment after falling again
                return self.getup(now, s) if t > GETUP_S + 2 else None
            if s["enabled"]:
                self.enter("balance", now)
                return None
            self.enter("home", now)
            self.started = True             # robotd goes to the home pose by itself after the skill
            return None

        if self.phase == "home":
            if not self.started:
                return self.again(now, "init", 5)
            if s["homed"] and t >= 1.0:
                if s["fallen"]:
                    return self.getup(now, s)
                self.enter("enable", now)
                self.started = True
                return "enable"
            return self.give_up(now, "không về được tư thế đứng") if t > 10 else None

        if self.phase == "enable":
            if s["enabled"]:
                self.enter("balance", now)
                return None
            if s["fallen"] or t > 6:        # robotd refuses above 10 degrees of tilt: leaning on something, or sitting
                return self.getup(now, s)
            if now - self.sent >= 0.5:
                self.sent = now
                return "enable"
        return None


TEXT = {"boot": "Đang chờ robot sẵn sàng", "idle": "Không tự đứng", "getup": "Đang đứng dậy", "home": "Đang vào tư thế đứng",
        "enable": "Đang bật thăng bằng", "balance": "Đang đứng, ngã sẽ tự dậy",
        "down": "Vừa ngã, sắp đứng dậy lại"}
COMMANDS = {"getup": ("robot.do", {"skill": "stand_test"}), "init": ("robot.init", {}),
            "enable": ("robot.enable", {"on": True, "toggle": False}),
            "disable": ("robot.enable", {"on": False, "toggle": False}), "relax": ("robot.relax", {})}


class Robot:
    def __init__(self, path=SOCKET):
        self.path = path

    def ask(self, method, params, want):
        with socket.socket(socket.AF_UNIX) as s:
            s.settimeout(3)
            s.connect(self.path)
            s.sendall((json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}) + "\n").encode())
            for line in s.makefile():
                reply = json.loads(line)
                if want(reply):
                    return reply
        raise OSError("robotd đóng kết nối")

    def call(self, method, params=None):
        reply = self.ask(method, params or {}, lambda r: r.get("id") == 1)
        if "error" in reply:
            raise OSError(reply["error"].get("message", "lỗi"))
        return reply["result"]

    def read(self):
        bus, health = self.call("robot.busStatus"), self.call("robot.health")
        state = self.ask("robot.subscribe", {"hz": 10}, lambda r: r.get("method") == "robot.state")["params"]
        native, safety = bus.get("native") or {}, state.get("safety") or {}
        on = native.get("torque_enabled") is True or native.get("torque_state_confirmed") is True
        raws = {j["id"]: j.get("position_raw") for j in native.get("joints") or []}
        hot = [j["id"] for j in native.get("joints") or [] if (j.get("temperature_c") or 0) >= TOO_HOT_C]
        return {"unsafe": turned(raws) or (f"servo {', '.join(map(str, hot))} quá nóng" if hot else None),
                "enabled": bus.get("policy_enabled") is True, "recovering": bus.get("home_recovery") is True,
                "homed": bus.get("homed") is True, "limp": not on, "fallen": safety.get("fallen") is True,
                "picked_up": safety.get("picked_up") is True,
                "driven": any(abs(v) > 0.01 for v in (state.get("move") or {}).get("requested") or []),
                "volts": (health.get("battery") or {}).get("volts"), "gravity": safety.get("gravity"),
                "imu": (health.get("imu") or {}).get("ready") is True and native.get("imu_mount_verified") is True,
                "raws": raws}


def turned(raws):
    """robotd commands counts 0-4095 only: a servo that counted past one turn would spin all the way back."""
    over = [i for i, raw in raws.items() if raw is not None and not 0 <= raw <= 4095]
    return f"servo {', '.join(map(str, over))} đếm lố một vòng, tắt nguồn rồi bật lại" if over else None


def blocker(s):
    """Why the duck must not stand up now -> (reason, whether waiting can help). (None, _) = go."""
    if len(s["raws"]) != 15 or None in s["raws"].values():
        return "chưa đọc đủ 15 servo", True
    if not s["imu"] or not s["gravity"]:
        return "IMU chưa sẵn sàng", True
    if s["unsafe"]:
        return s["unsafe"], False
    if not s["volts"]:                      # robotd has no reading yet in its first moments
        return "chưa đo được pin", True
    if s["volts"] < START_VOLTS:
        return f"pin yếu ({s['volts']:.1f} V, cần {START_VOLTS} V)", False
    return None, True


class Service:
    def __init__(self, robot, clock=time.monotonic, sleep=time.sleep):
        self.robot, self.clock, self.sleep = robot, clock, sleep
        self.said = None

    def say(self, text):
        if text == self.said:
            return
        self.said = text
        print(text, flush=True)
        with open(STATUS + ".new", "w", encoding="utf-8") as f:
            json.dump({"text": text, "at": time.time()}, f, ensure_ascii=False)
        os.replace(STATUS + ".new", STATUS)

    def ready(self):
        """Wait for a robot that may stand up. Returns the reason when it may not."""
        begin, good, bad = self.clock(), None, None
        while True:
            try:
                s = self.robot.read()
                why, wait = blocker(s)
                if s["enabled"] or not s["limp"]:
                    return None             # a person was faster
            except (OSError, ValueError, KeyError) as e:
                why, wait = f"chưa hỏi được robotd ({e})", True
            now = self.clock()
            good = None if why else now if good is None else good
            if good is not None and now - good >= SETTLE:
                return None
            bad = None if not why or wait else now if bad is None else bad
            if why and (bad is not None and now - bad >= REFUSE_S or now - begin > READY_WAIT):
                return why
            self.say("Đang chờ: " + why if why else "Sắp đứng dậy")
            self.sleep(0.5)

    def run(self):
        logic = Standup()
        why = None
        if os.path.exists(BOOTED):
            why = "chỉ tự đứng một lần sau khi bật nguồn"
        else:
            open(BOOTED, "w").close()
            if os.path.exists(OFF):
                why = "đang tắt trong Config"
            elif os.path.exists(TRYING):
                os.unlink(TRYING)           # only this once: otherwise a weak battery reboots the board for ever
                why = "lần trước máy mất nguồn ngay khi đang đứng, lần này nghỉ. Kiểm tra pin rồi bật lại"
            else:
                why = self.ready()
                if os.path.exists(OFF):     # switched off while we were waiting
                    why = "đang tắt trong Config"
        if why:
            logic.enter("idle", self.clock(), "Chưa đứng: " + why)
        errors, stood, asked = 0, None, False
        while True:
            now = self.clock()
            wanted = requested()
            # The switch is for the power-on stand-up only: a duck already standing (the button, or
            # a person) is still looked after when it falls.
            if os.path.exists(OFF) and not wanted and not asked and logic.phase in ("idle", "boot"):
                if logic.phase != "idle":
                    logic.enter("idle", now, "Đang tắt trong Config")
                clear_trying()
                self.say(logic.why)
                self.sleep(1)
                continue
            try:
                s = self.robot.read()
                errors = 0
            except (OSError, ValueError, KeyError) as e:
                errors += 1
                if errors * TICK > 2 and logic.phase != "idle":     # robotd restarted: the motors are off now
                    logic.enter("idle", now, f"Mất liên lạc với robotd ({e})")
                    clear_trying()
                self.say(logic.why or TEXT[logic.phase])
                self.sleep(TICK)
                continue
            if wanted:
                why = blocker(s)[0] if s["limp"] else None
                if why:
                    logic.enter("idle", now, "Chưa đứng: " + why)
                command, asked = None if why else logic.ask(now, s), True
            else:
                command = logic.update(now, s)
            asked = asked and logic.phase not in ("idle", "balance")        # then the switch decides again
            if command:
                if command != "relax" and not os.path.exists(TRYING):
                    mark_trying()
                method, params = COMMANDS[command]
                try:
                    answer = self.robot.call(method, params)
                except (OSError, ValueError, KeyError) as e:
                    answer = {"accepted": False, "reason": str(e)}
                print(f"{command}: {'ok' if answer.get('accepted') else answer.get('reason')}", flush=True)
            stood = (now if stood is None else stood) if logic.phase == "balance" else None
            if logic.phase == "idle" or stood is not None and now - stood > SURVIVE:
                clear_trying()
            self.say(logic.why if logic.phase == "idle" and logic.why else TEXT[logic.phase])
            self.sleep(TICK)


def requested():
    """The button was pressed in the last few seconds. Answers once."""
    try:
        age = time.time() - os.stat(NOW).st_mtime
        os.unlink(NOW)
    except FileNotFoundError:
        return False
    return age < 5


def mark_trying():
    with open(TRYING, "w") as f:
        f.flush()
        os.fsync(f.fileno())
    folder = os.open(STATE, os.O_RDONLY)
    os.fsync(folder)
    os.close(folder)


def clear_trying():
    try:
        os.unlink(TRYING)
    except FileNotFoundError:
        pass


def stopped(*_):
    clear_trying()                          # a normal shutdown, not a power loss
    sys.exit(0)


def main():
    if sys.argv[1:] == ["--check"]:
        s = Robot().read()
        why, _ = blocker(s)
        tilt = math.degrees(math.acos(max(-1, min(1, -s["gravity"][2] / math.hypot(*s["gravity"]))))) if s["gravity"] else None
        print({k: s[k] for k in ("limp", "fallen", "enabled", "homed", "volts", "imu")}, "tilt", tilt and round(tilt))
        print("would not stand: " + why if why else "would " + str(Standup().update(0.0, s)))
        return
    signal.signal(signal.SIGTERM, stopped)
    Service(Robot()).run()


if __name__ == "__main__":
    main()
