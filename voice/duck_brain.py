"""Bộ não của vịt: câu lệnh tiếng Việt -> Claude (effort thấp) -> bộ kỹ năng tiếng Việt -> robotd.

Kỹ năng chạy qua duck_act.py, đúng đường của web mình (tab Action): đứng dậy nhờ behavior/standup.py, động tác robot.do
khi vịt đang đứng. Mỗi lần chỉ gửi một câu lệnh, không giữ hội thoại.

Cấu hình (có API key) nằm ở /var/lib/duck-voice/brain.json, quyền 0600, không vào repo; trang web chỉ thấy "đã có key".
Câu lệnh được gửi lên API của Anthropic. Model cố định Claude Haiku 5.5, effort low (người dùng 12-28: tránh lỡ chọn cao tốn tiền).
"""
import json
import logging
import os
import sys
import threading
import re
import time
from pathlib import Path

LOG = logging.getLogger('duck-voice')
HERE = Path(__file__).resolve().parent
CLAUDE_DEPS = str(HERE / 'claude-deps')
STATE = Path(os.environ.get('STATE_DIRECTORY', '/var/lib/duck-voice'))
MODEL, EFFORT = 'claude-haiku-5-5', 'low'        # cố định, không chỉnh trên web
DEFAULT = {'enabled': True, 'api_key': ''}
MAX_ACTIONS = 4

# tên công cụ (tiếng Việt, không dấu vì API chỉ nhận a-z0-9_-) -> (lệnh của duck_act.Actor, mô tả cho Claude)
SKILLS = {
    'dung_day': ('stand', 'Đứng dậy từ bất kỳ tư thế nào: đang nằm, ngã, nghiêng, thả lỏng hay đang ngồi. Vịt tự lật dậy rồi giữ thăng bằng.'),
    'ngoi_xuong': ('sit', 'Ngồi xuống.'),
    'dung_lai': ('stop', 'Dừng đi, đứng yên tại chỗ.'),
    'lon_vong': ('roulade', 'Lộn một vòng ra phía trước (lộn nhào) rồi đứng dậy. Phải đang đứng.'),
    'cui_nhat_do': ('ground_pick', 'Cúi đầu xuống đất như nhặt đồ rồi đứng thẳng lại. Phải đang đứng.'),
    'da_chan_trai': ('kick_left', 'Đá bằng chân trái. Phải đang đứng.'),
    'da_chan_phai': ('kick_right', 'Đá bằng chân phải. Phải đang đứng.'),
    'keu': ('chirp', 'Kêu một tiếng "quác".'),
    'chao': ('greet', 'Chào bằng tiếng kêu chào hỏi.'),
    'gat_dau': ('nod', 'Gật đầu (đồng ý). Phải đang đứng.'),
    'lac_dau': ('shake', 'Lắc đầu (không đồng ý). Phải đang đứng.'),
    'nghieng_dau': ('tilt', 'Nghiêng đầu (thắc mắc, dễ thương). Phải đang đứng.'),
}
TOOLS = [{'name': name, 'description': desc, 'strict': True,
          'input_schema': {'type': 'object', 'properties': {}, 'required': [], 'additionalProperties': False}}
         for name, (_, desc) in SKILLS.items()]

SYSTEM = f"""Bạn là bộ não của một con vịt robot nhỏ hai chân tên là Vịt. Người dùng nói tiếng Việt với vịt;
câu bạn nhận được là chữ do máy nhận giọng chép lại từ micro nên có thể sai chính tả, thiếu dấu hoặc nghe nhầm từ gần âm
(ví dụ "lộn vồng" là "lộn vòng", "đứng giậy" là "đứng dậy"). Hãy đoán ý người nói.

Việc của bạn: chọn các kỹ năng (công cụ) để vịt làm đúng ý người dùng, theo đúng thứ tự họ nói, tối đa {MAX_ACTIONS} kỹ năng
cho một câu. Gọi tất cả các công cụ cần thiết ngay trong một lượt trả lời, theo thứ tự thực hiện.
Vịt chưa biết đi theo lệnh giọng nói: nếu người dùng bảo đi, chạy, rẽ, quay thì không gọi công cụ nào cho phần đó.
Nếu câu không phải lệnh cho vịt, không rõ ý, hoặc không kỹ năng nào hợp, đừng gọi công cụ; trả lời một câu tiếng Việt
thật ngắn (dưới 15 từ) giải thích vì sao. Khi đã gọi công cụ thì không cần viết thêm gì."""


class Brain:
    def __init__(self, on_event=None):
        self.on_event = on_event
        self.lock = threading.Lock()
        self.config = self._load()
        self.last_error = None
        self._client, self._client_key = None, None
        self._executor = None

    # ----- cấu hình -----
    def _load(self):
        try:
            saved = json.loads((STATE / 'brain.json').read_text())
            return {**DEFAULT, **{k: v for k, v in saved.items() if k in DEFAULT}}
        except (OSError, ValueError, AttributeError):
            return dict(DEFAULT)

    def _save(self):
        STATE.mkdir(parents=True, exist_ok=True)
        tmp = STATE / 'brain.json.tmp'
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, 'w') as f:
            json.dump(self.config, f)
        os.replace(tmp, STATE / 'brain.json')

    def view(self):
        c = self.config
        return {'enabled': c['enabled'], 'model': MODEL, 'effort': EFFORT, 'key_set': bool(c['api_key']),
                'skills': {k: v[1] for k, v in SKILLS.items()},
                'last_error': self.last_error}

    def configure(self, value):
        """{enabled?, api_key?: str (rỗng = giữ nguyên), clear_key?: bool}. Model / effort cố định."""
        if not isinstance(value, dict) or set(value) - {'enabled', 'api_key', 'clear_key'}:
            raise ValueError('cấu hình Claude không hợp lệ')
        new = dict(self.config)
        if 'enabled' in value:
            if type(value['enabled']) is not bool:
                raise ValueError('enabled không hợp lệ')
            new['enabled'] = value['enabled']
        key = value.get('api_key', '')
        if not isinstance(key, str) or len(key) > 400 or (key and (not key.isascii() or any(c.isspace() for c in key))):
            raise ValueError('API key không hợp lệ')
        if key:
            new['api_key'] = key
        if value.get('clear_key') is True:
            new['api_key'] = ''
        with self.lock:
            self.config = new
            self._save()
            self.last_error = None
        return self.view()

    # ----- robot -----
    def _robot(self):
        if self._executor is None:
            import duck_act
            self._executor = duck_act.Actor()
        return self._executor

    def ack(self):
        """Nghe thấy "vịt ơi": kêu một tiếng (robot.sound không cần đứng, không động servo)."""
        try:
            self._robot().robot.call('robot.sound', {'tag': 'chirp'})
        except Exception:
            LOG.warning('ack sound failed', exc_info=True)

    # ----- Claude -----
    def _anthropic(self):
        if CLAUDE_DEPS not in sys.path:
            sys.path.insert(0, CLAUDE_DEPS)
        import anthropic
        return anthropic

    def _claude(self, text):
        anthropic = self._anthropic()
        c = self.config
        if self._client is None or self._client_key != c['api_key']:
            self._client = anthropic.Anthropic(api_key=c['api_key'], timeout=20.0, max_retries=1)
            self._client_key = c['api_key']
        return self._client.messages.create(
            model=MODEL, max_tokens=2048,
            output_config={'effort': EFFORT},
            system=SYSTEM, tools=TOOLS,
            messages=[{'role': 'user', 'content': f'Người dùng vừa nói với vịt: «{text}»'}])

    def handle(self, text):
        """Có key và Claude bật: hỏi Claude. Không có key / tắt / mất mạng / Claude lỗi: hiểu offline (duck_nlu)."""
        c = self.config
        if not c['enabled']:
            return self._offline(text, 'Claude đang tắt')
        if not c['api_key']:
            return self._offline(text, 'chưa có API key')
        anthropic = self._anthropic()
        t = time.monotonic()
        try:
            resp = self._claude(text)
        except anthropic.AuthenticationError:
            self.last_error = 'API key sai hoặc đã bị thu hồi.'
            return self._offline(text, self.last_error)
        except anthropic.PermissionDeniedError:
            self.last_error = 'Key không có quyền dùng Haiku 5.5.'
            return self._offline(text, self.last_error)
        except anthropic.RateLimitError:
            return self._offline(text, 'Claude giới hạn tốc độ hoặc hết tiền trong tài khoản')
        except anthropic.BadRequestError as e:
            self.last_error = f'Yêu cầu bị từ chối: {e.message}'[:300]
            return self._offline(text, 'Claude từ chối yêu cầu')
        except anthropic.APIStatusError as e:
            return self._offline(text, f'Claude lỗi {e.status_code}')
        except anthropic.APIConnectionError:
            return self._offline(text, 'mất mạng')
        think_s = round(time.monotonic() - t, 2)
        self.last_error = None
        reply = ' '.join(b.text for b in resp.content if b.type == 'text').strip()[:300]
        usage = {'in': resp.usage.input_tokens, 'out': resp.usage.output_tokens}
        if resp.stop_reason == 'refusal':
            return {'state': 'refused', 'by': 'claude', 'think_s': think_s, 'usage': usage, 'reply': 'Claude từ chối câu này.'}
        if resp.stop_reason != 'tool_use':
            return {'state': 'done', 'by': 'claude', 'think_s': think_s, 'usage': usage, 'actions': [],
                    'reply': reply or 'Không có việc gì để làm.'}
        names = [b.name for b in resp.content if b.type == 'tool_use' and b.name in SKILLS][:MAX_ACTIONS]
        return {**self._act(text, names, 'claude', think_s), 'usage': usage, 'reply': reply}

    def _offline(self, text, why):
        import duck_nlu
        t = time.monotonic()
        r = duck_nlu.understand(text)
        think_s = round(time.monotonic() - t, 3)
        if not r['actions']:
            return {'state': 'done', 'by': 'offline', 'why': why, 'think_s': think_s, 'actions': [], 'reply': r['reply']}
        return {**self._act(text, r['actions'], 'offline', think_s), 'why': why, 'reply': ''}

    def _act(self, text, names, by, think_s):
        if self.on_event:
            self.on_event({'t': 'brain', 'state': 'acting', 'by': by, 'text': text, 'think_s': think_s, 'at': time.time(),
                           'plan': names})
        actions, robot = [], self._robot()
        for name in names:
            outcome = robot.execute(SKILLS[name][0])
            ok = outcome.get('accepted') is True
            actions.append({'skill': name, 'ok': ok, 'reason': outcome.get('reason'), 'note': outcome.get('note')})
            LOG.info('voice skill %s (%s) -> %s', name, by, 'ok' if ok else outcome.get('reason'))
            if not ok:
                break                               # một việc hỏng thì không làm tiếp các việc sau
        return {'state': 'done', 'by': by, 'think_s': think_s, 'actions': actions}
