"""The duck's diary: what it was doing, second by second, kept on the SD card across power losses.

Runs on the robot as a service (microduck-cdc-diary), user radxa, standard library only.

Why not the system journal: Armbian keeps /var/log in RAM (armbian-ramlog on zram) and copies it
to the card only now and then and at a clean shutdown. When the duck loses power, everything since
the last copy is gone, which is exactly the part worth reading. This writes straight to
/var/lib/microduck-cdc-diary on the card and syncs it every second, so at most the last second is lost.

One file per boot, <start time>-<boot id>.jsonl, one JSON object per line ("k" is the kind):
  boot   service started in this boot: boot id, uptime, host
  s      every second: battery volts (v), policy (p), limp (l), fallen (f), trunk tilt in degrees,
         hottest servo in °C (tmax), CPU °C (cpu), control loop rate (hz)
  e      something changed, when it changed: policy, limp, fallen (with the tilt then), robotd up/down;
         "first": true on the state found when the diary started
  j      a warning or error from the journal of robotd, Studio, the stand-up behaviour or the kernel
  stop   the service was stopped (clean shutdown, reboot, or by hand)
Every line has "w" (wall clock, may be wrong right after boot until the clock syncs) and "up"
(seconds since boot, always right). A file that ends without "stop" ended in a power loss or a crash.
"""
import json
import math
import os
import signal
import socket
import subprocess
import threading
import time

DIR = os.environ.get("DIARY_DIR", "/var/lib/microduck-cdc-diary")
ROBOTD = "/run/robotd.sock"
KEEP_BYTES = 300 * 1024 * 1024  # oldest files go first beyond this
KEEP_FILES = 400
SYNC_S = 1.0
UNITS = ["robotd", "microduck-studio", "microduck-cdc-behavior", "microduck-cdc-diary", "configd"]
JOURNAL_MAX_PER_S = 20
SETTLE_S = 1.5  # robotd's first states after it starts carry no IMU yet (upright, tilt 0): not a change  # a flood of identical warnings must not fill the card


def uptime():
    with open("/proc/uptime") as f:
        return float(f.read().split()[0])


def boot_id():
    with open("/proc/sys/kernel/random/boot_id") as f:
        return f.read().strip()


class Diary:
    def __init__(self):
        os.makedirs(DIR, exist_ok=True)
        bid = boot_id()
        existing = [n for n in os.listdir(DIR) if n.endswith(f"-{bid[:8]}.jsonl")]
        name = existing[0] if existing else time.strftime("%Y%m%d-%H%M%S") + f"-{bid[:8]}.jsonl"
        self.path = os.path.join(DIR, name)
        self.f = open(self.path, "a", buffering=1)
        self.lock = threading.Lock()
        self.last_sync = 0.0
        self.write({"k": "boot", "boot_id": bid, "host": socket.gethostname()}, sync=True)
        prune(keep=self.path)

    def write(self, row, sync=False):
        row = {**row, "w": round(time.time(), 3), "up": round(uptime(), 3)}
        with self.lock:
            self.f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            now = time.monotonic()
            if sync or now - self.last_sync >= SYNC_S:
                self.f.flush()
                os.fsync(self.f.fileno())
                self.last_sync = now


def prune(keep):
    files = sorted((os.path.join(DIR, n) for n in os.listdir(DIR) if n.endswith(".jsonl")), key=os.path.getmtime)
    total = sum(os.path.getsize(p) for p in files)
    while files and (total > KEEP_BYTES or len(files) > KEEP_FILES):
        p = files.pop(0)
        if p == keep:
            continue
        total -= os.path.getsize(p)
        os.remove(p)


def rpc(method, params=None, timeout=2.0):
    s = socket.socket(socket.AF_UNIX)
    s.settimeout(timeout)
    s.connect(ROBOTD)
    try:
        s.sendall((json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}) + "\n").encode())
        return json.loads(s.makefile("rb").readline(1 << 22)).get("result") or {}
    finally:
        s.close()


def follow_journal(diary, args, label):
    """Warnings and errors from journalctl -f, as "j" lines, rate-limited."""
    while True:
        try:
            p = subprocess.Popen(["journalctl", "-f", "-o", "json", "-p", "warning", "-n", "0", *args],
                                 stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            window, count, dropped = int(time.monotonic()), 0, 0
            for line in p.stdout:
                second = int(time.monotonic())
                if second != window:
                    if dropped:
                        diary.write({"k": "j", "unit": label, "prio": 4, "msg": f"({dropped} more lines not kept)"})
                    window, count, dropped = second, 0, 0
                count += 1
                if count > JOURNAL_MAX_PER_S:
                    dropped += 1
                    continue
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                msg = e.get("MESSAGE")
                if isinstance(msg, list):  # journald sends non-UTF-8 messages as bytes
                    msg = bytes(msg).decode("utf-8", "replace")
                unit = (e.get("_SYSTEMD_UNIT") or e.get("SYSLOG_IDENTIFIER") or label).removesuffix(".service")
                diary.write({"k": "j", "unit": unit, "prio": int(e.get("PRIORITY", 4)), "msg": (msg or "")[:500]},
                            sync=True)
        except Exception as ex:  # noqa: BLE001  (keep the diary running whatever journalctl does)
            diary.write({"k": "j", "unit": "diary", "prio": 3, "msg": f"journal reader {label}: {ex}"})
        time.sleep(5)


def tilt_deg(g):
    try:
        return round(math.degrees(math.acos(max(-1.0, min(1.0, -g[2])))), 1)
    except (TypeError, IndexError):
        return None


class Robot:
    """robotd's state at 10 Hz on one subscription; policy, limp and fallen changes become "e" lines
    the moment they happen, not at the next second."""

    def __init__(self, diary):
        self.diary, self.latest, self.up = diary, {}, None
        self.seen = {"policy": None, "limp": None, "fallen": None}
        self.known = set()

    def connected(self, up):
        if up != self.up:
            if self.up is not None or not up:
                self.diary.write({"k": "e", "what": "robotd", "from": "up" if self.up else "down",
                                  "to": "up" if up else "down"}, sync=True)
            self.up = up

    def follow(self):
        while True:
            try:
                s = socket.socket(socket.AF_UNIX)
                s.settimeout(3.0)
                s.connect(ROBOTD)
                s.sendall((json.dumps({"jsonrpc": "2.0", "id": 1, "method": "robot.subscribe",
                                       "params": {"hz": 10}}) + "\n").encode())
                since = time.monotonic()
                for line in s.makefile("rb"):
                    m = json.loads(line)
                    if m.get("method") != "robot.state":
                        continue
                    self.connected(True)
                    if time.monotonic() - since < SETTLE_S:
                        continue
                    st = m["params"]
                    self.latest = st
                    safety = st.get("safety") or {}
                    for what, value in (("policy", st.get("policy")), ("limp", safety.get("limp")),
                                        ("fallen", safety.get("fallen"))):
                        if self.seen[what] != value:
                            row = {"k": "e", "what": what, "from": self.seen[what], "to": value,
                                   "tilt": tilt_deg(safety.get("gravity"))}
                            if what not in self.known:
                                row["first"] = True          # the state when the diary started, not a change
                                self.known.add(what)
                            self.diary.write(row, sync=True)
                            self.seen[what] = value
            except (OSError, ValueError):
                pass
            self.connected(False)
            self.latest = {}
            time.sleep(1)

    def every_second(self):
        while True:
            t0 = time.monotonic()
            row = {"k": "s"}
            try:
                health = rpc("robot.health")
                row.update(v=(health.get("battery") or {}).get("volts"), tmax=(health.get("motors") or {}).get("max_c"),
                           cpu=health.get("cpu_temp_c"), hz=(health.get("control_loop") or {}).get("achieved_hz"))
                row = {k: round(v, 2) if isinstance(v, float) else v for k, v in row.items()}
            except (OSError, ValueError):
                pass
            st = self.latest
            safety = st.get("safety") or {}
            row.update(p=st.get("policy"), l=safety.get("limp"), f=safety.get("fallen"),
                       tilt=tilt_deg(safety.get("gravity")))
            self.diary.write(row)
            time.sleep(max(0.0, 1.0 - (time.monotonic() - t0)))


def main():
    diary = Diary()

    def stop(*_):
        diary.write({"k": "stop"}, sync=True)
        os._exit(0)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    units = [a for u in UNITS for a in ("-u", u)]
    threading.Thread(target=follow_journal, args=(diary, units, "services"), daemon=True).start()
    threading.Thread(target=follow_journal, args=(diary, ["-k"], "kernel"), daemon=True).start()
    robot = Robot(diary)
    threading.Thread(target=robot.follow, daemon=True).start()
    robot.every_second()


if __name__ == "__main__":
    main()
