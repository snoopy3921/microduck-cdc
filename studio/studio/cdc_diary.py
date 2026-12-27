"""/api/diary for the Nhật ký tab: reads the files diary/diary.py writes on the robot. Read-only."""
import json
import os
import re

DIR = os.environ.get("CDC_DIARY_DIR", "/var/lib/microduck-cdc-diary")
NAME = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{8}\.jsonl$")
MAX_ROWS = 40000                     # about 11 hours of one row a second; older rows of a longer boot are left out


def _boot_id():
    try:
        with open("/proc/sys/kernel/random/boot_id") as f:
            return f.read().strip()[:8]
    except OSError:
        return ""


def _last_line(path):
    with open(path, "rb") as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - 4096))
        lines = f.read().splitlines()
    for raw in reversed(lines):
        try:
            return json.loads(raw)
        except ValueError:
            continue                  # a line cut by the power loss
    return {}


def listing():
    """The diary files, newest first: when each started and ended, and how it ended."""
    if not os.path.isdir(DIR):
        return {"ok": False, "error": "Vịt chưa cài nhật ký (deploy/diary.sh install)."}
    now = _boot_id()
    out = []
    for name in sorted((n for n in os.listdir(DIR) if NAME.match(n)), reverse=True):
        path = os.path.join(DIR, name)
        try:
            first = {}
            with open(path, "rb") as f:
                for raw in f:
                    try:
                        first = json.loads(raw)
                        break
                    except ValueError:
                        continue
            last = _last_line(path)
        except OSError:
            continue
        current = name.endswith(f"-{now}.jsonl")
        ended = "running" if current else "stop" if last.get("k") == "stop" else "cut"
        out.append({"name": name, "bytes": os.path.getsize(path), "start": first.get("w"), "end": last.get("w"),
                    "up_end": last.get("up"), "ended": ended})
    return {"ok": True, "files": out}


def read(name):
    """One file's rows (the last MAX_ROWS)."""
    if not NAME.match(name or ""):
        return {"ok": False, "error": "Tên file không hợp lệ."}
    path = os.path.join(DIR, name)
    rows, kept_from = [], 0
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for raw in f:
                try:
                    rows.append(json.loads(raw))
                except ValueError:
                    continue
    except OSError:
        return {"ok": False, "error": "Không có file này."}
    if len(rows) > MAX_ROWS:
        kept_from = len(rows) - MAX_ROWS
        rows = [r for r in rows[:kept_from] if r.get("k") == "boot"] + rows[kept_from:]
    return {"ok": True, "name": name, "rows": rows, "skipped": kept_from}
