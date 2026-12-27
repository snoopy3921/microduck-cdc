"""Vịt làm lệnh giọng nói, theo đúng đường của web mình (tab Action), không qua duck-echo cũ.

- Đứng dậy: như nút "Đứng dậy" trên tab Action. Đang ngồi thì robot.do sit_toggle; còn lại (nằm, nghiêng, thả lỏng)
  thì ghi /run/microduck-cdc/stand-now để behavior/standup.py lật dậy bằng model của mình rồi giữ thăng bằng.
- Ngồi xuống: robot.do sit_toggle. Động tác: robot.do {skill}. Kêu / chào: robot.sound. Gật / lắc / nghiêng đầu: robot.head.
Mọi lý do trả về đều bằng tiếng Việt; câu báo lỗi tiếng Trung của robotd được dịch, dịch không hết thì thay bằng câu chung.
"""
import json
import math
import os
import re
import socket
import threading
import time

SOCKET = '/run/robotd.sock'
STAND_NOW = '/run/microduck-cdc/stand-now'          # behavior/standup.py đọc file này (giống nút Đứng dậy)
STANDUP_SAYS = '/run/microduck-cdc/standup.json'
STAND_WAIT_S = 45.0          # lật dậy có thể phải thử vài lần
STAND_FAILED = ('Bỏ cuộc', 'Chưa đứng', 'Có người', 'Mất liên lạc')
SKILL_WAIT_S = {'roulade': 2.6, 'kick_left': 1.2, 'kick_right': 1.2, 'ground_pick': 4.3}

HEAD_TICK_S = 0.04
HEAD_ZERO = {'neck_pitch': 0.0, 'head_pitch': 0.0, 'head_yaw': 0.0, 'head_roll': 0.0}
NOD_AMP, NOD_PERIOD_S, NOD_TIMES = 0.5, 0.7, 2
SHAKE_AMP, SHAKE_PERIOD_S, SHAKE_TIMES = 0.6, 0.8, 2
TILT_AMP, TILT_S, TILT_RAMP_S = 0.4, 1.2, 0.25

REASON_VI = [
    ('机身未直立（倾斜超过 10° 或 IMU 无效）', 'thân vịt chưa thẳng (nghiêng quá 10° hoặc IMU chưa hợp lệ)'),
    ('机身未直立', 'thân vịt chưa thẳng'),
    ('不能进入保持', 'không vào được chế độ giữ thăng bằng'),
    ('请回 HOME、扶正后重新按键', 'nói "vịt ơi đứng dậy" để vịt tự lật dậy'),
    ('HOME / IMU 反馈已过期', 'phản hồi HOME / IMU đã cũ'),
    ('尚未确认实际 HOME 和直立姿态', 'chưa xác nhận tư thế đứng thẳng'),
    ('关节实际位置尚未到 HOME（允许误差 5°）', 'khớp chưa về tư thế đứng'),
    ('舵机反馈不完整或不新鲜', 'phản hồi servo thiếu hoặc cũ'),
    ('舵机总线没回话', 'bus servo không trả lời'),
    ('正在切换模式或加载模型', 'đang đổi chế độ hoặc nạp model'),
    ('正在回 HOME', 'đang về tư thế đứng'),
    ('；', '; '), ('，', ', '), ('（', ' ('), ('）', ')'), ('：', ': '),
]


def vi(reason, fallback='robotd không nhận lệnh này'):
    text = str(reason or '').strip()
    for zh, v in REASON_VI:
        text = text.replace(zh, v)
    if not text or re.search(r'[\u3000-\u9fff\uff00-\uffef]', text):
        return fallback
    return text[:200]


class Refused(Exception):
    pass


class Robot:
    def __init__(self, path=SOCKET):
        self.path = path
        self._notify = None
        self._lock = threading.Lock()

    def call(self, method, params=None):
        with socket.socket(socket.AF_UNIX) as s:
            s.settimeout(3)
            s.connect(self.path)
            s.sendall((json.dumps({'jsonrpc': '2.0', 'id': 1, 'method': method, 'params': params or {}}) + '\n').encode())
            with s.makefile('rb') as f:
                line = f.readline(1 << 20)
        answer = json.loads(line)
        if 'error' in answer:
            raise Refused(vi((answer['error'] or {}).get('message')))
        return answer.get('result') or {}

    def request(self, method, params=None):
        result = self.call(method, params)
        if result.get('accepted') is not True:
            raise Refused(vi(result.get('reason')))
        return result

    def notify(self, method, params):
        line = (json.dumps({'jsonrpc': '2.0', 'method': method, 'params': params}) + '\n').encode()
        with self._lock:
            for attempt in (1, 2):
                try:
                    if self._notify is None:
                        self._notify = socket.socket(socket.AF_UNIX)
                        self._notify.settimeout(1.5)
                        self._notify.connect(self.path)
                    self._notify.sendall(line)
                    return
                except OSError:
                    try:
                        self._notify.close()
                    except (OSError, AttributeError):
                        pass
                    self._notify = None
                    if attempt == 2:
                        raise

    def state(self):
        p, b = self.call('robot.policies'), self.call('robot.busStatus')
        return {'sitting': p.get('sitting') is True, 'homed': p.get('homed') is True or b.get('homed') is True,
                'balancing': b.get('policy_enabled') is True, 'ready': b.get('phase') == 'control',
                'torque': (b.get('native') or {}).get('torque_state_confirmed') is True,
                'skills': set(p.get('skills') or []) | {s['slot'] for s in p.get('slots') or []
                                                        if isinstance(s, dict) and s.get('path') and not s.get('error')}}


def standing(st):
    return st['balancing'] and not st['sitting']


def head_frame(command, t):
    if command == 'nod':
        return {**HEAD_ZERO, 'head_pitch': NOD_AMP * math.sin(2 * math.pi * t / NOD_PERIOD_S)}
    if command == 'shake':
        return {**HEAD_ZERO, 'head_yaw': SHAKE_AMP * math.sin(2 * math.pi * t / SHAKE_PERIOD_S)}
    ramp = min(TILT_RAMP_S, TILT_S / 3)
    k = min(1.0, t / ramp) if t < TILT_S - ramp else max(0.0, (TILT_S - t) / ramp)
    return {**HEAD_ZERO, 'head_roll': TILT_AMP * k}


HEAD_S = {'nod': NOD_PERIOD_S * NOD_TIMES, 'shake': SHAKE_PERIOD_S * SHAKE_TIMES, 'tilt': TILT_S}


class Actor:
    """execute(command) -> {'accepted': bool, 'reason': tiếng Việt | None, 'note': tiếng Việt | None}"""

    def __init__(self, robot=None):
        self.robot = robot or Robot()

    def execute(self, command):
        try:
            note = getattr(self, '_' + command)()
            return {'accepted': True, 'reason': None, 'note': note}
        except Refused as e:
            return {'accepted': False, 'reason': str(e), 'note': None}
        except (OSError, ValueError) as e:
            return {'accepted': False, 'reason': f'không nói chuyện được với robotd ({e.__class__.__name__})', 'note': None}

    def _need_standing(self):
        st = self.robot.state()
        if not st['ready']:
            raise Refused('robotd chưa sẵn sàng')
        if not standing(st):
            raise Refused('vịt đang ngồi, nói "đứng dậy" trước' if st['sitting'] else 'vịt chưa đứng, nói "đứng dậy" trước')
        return st

    def _wait(self, done, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            st = self.robot.state()
            if done(st):
                return True
            time.sleep(0.2)
        return False

    def _stand(self):
        st = self.robot.state()
        if standing(st):
            return 'vịt đang đứng rồi'
        if st['sitting'] and st['torque']:
            self.robot.request('robot.do', {'skill': 'sit_toggle'})
            if not self._wait(lambda s: standing(s), 8):
                raise Refused('đã gửi lệnh đứng lên từ tư thế ngồi nhưng chưa thấy vịt đứng')
            return 'đứng lên từ tư thế ngồi'
        # nằm / nghiêng / thả lỏng: như nút Đứng dậy trên tab Action -> behavior/standup.py lật dậy
        with open(STAND_NOW, 'w'):
            pass
        sent = time.time()
        end = time.monotonic() + STAND_WAIT_S
        while time.monotonic() < end:
            time.sleep(0.5)
            if standing(self.robot.state()):
                return 'đã tự lật dậy và giữ thăng bằng'
            try:
                with open(STANDUP_SAYS) as f:
                    says = json.load(f)
            except (OSError, ValueError):
                continue
            if says.get('at', 0) > sent and str(says.get('text', '')).startswith(STAND_FAILED):
                raise Refused(says['text'])
        raise Refused('đã nhờ standup.py lật dậy nhưng sau 45 s vịt vẫn chưa đứng')

    def _sit(self):
        st = self.robot.state()
        if st['sitting']:
            return 'vịt đang ngồi rồi'
        self._need_standing()
        if 'sitstand' not in st['skills']:
            raise Refused('chưa cài model ngồi / đứng (sitstand)')
        self.robot.request('robot.do', {'skill': 'sit_toggle'})
        self._wait(lambda s: s['sitting'], 6)
        return None

    def _stop(self):
        self.robot.request('robot.stop')
        return None

    def _skill(self, name):
        st = self._need_standing()
        if name not in st['skills']:
            raise Refused(f'trên vịt chưa cài động tác {name}')
        self.robot.request('robot.do', {'skill': name})
        time.sleep(SKILL_WAIT_S.get(name, 0))       # robot.do trả lời ngay khi nhận: chờ động tác chạy xong
        return None

    def _roulade(self):
        return self._skill('roulade')

    def _ground_pick(self):
        return self._skill('ground_pick')

    def _kick_left(self):
        return self._skill('kick_left')

    def _kick_right(self):
        return self._skill('kick_right')

    def _chirp(self):
        self.robot.request('robot.sound', {'tag': 'chirp'})

    def _greet(self):
        self.robot.request('robot.sound', {'tag': 'greet'})

    def _head(self, command):
        self._need_standing()
        start = time.monotonic()
        try:
            while (t := time.monotonic() - start) < HEAD_S[command]:
                self.robot.notify('robot.head', head_frame(command, t))
                time.sleep(HEAD_TICK_S)
        finally:
            try:
                self.robot.notify('robot.head', dict(HEAD_ZERO))     # đầu giữ lệnh cuối: luôn trả về giữa
            except OSError:
                pass

    def _nod(self):
        return self._head('nod')

    def _shake(self):
        return self._head('shake')

    def _tilt(self):
        return self._head('tilt')
