#!/usr/bin/python3 -I
"""duck-voice: vịt nghe liên tục, nhận giọng tiếng Việt, "vịt ơi …" là lệnh cho Claude.

Luồng: arecord (mic vịt, 16 kHz) -> bỏ lệch DC -> Silero VAD cắt từng câu -> Zipformer-vi (sherpa-onnx) ra chữ
-> từ đánh thức "vịt ơi" (và biến thể: dịt ơi, việt ơi…) mở lệnh, im lặng wake_idle_s giây (mặc định 1 s) thì chốt;
   nói "ok" thì chốt ngay (người dùng 12-28: "im lặng tự hiểu, khỏi cần ok")
-> lệnh gửi cho brain (voice/duck_brain.py: Claude + bộ kỹ năng tiếng Việt).

Giao tiếp: /run/duck-voice/voice.sock, mỗi kết nối một dòng JSON hỏi.
    {"method": "status"}                             -> trạng thái + 30 sự kiện gần nhất
    {"method": "subscribe", "audio": true|false}     -> kết nối giữ mở, mỗi dòng một sự kiện:
         level (10 lần/s), speech (đang nói / hết), text (một câu), wake (mở / chốt / huỷ lệnh), command, brain, pcm (nếu audio)
    {"method": "config.set", "config": {...}}        -> xem DEFAULT
    {"method": "say", "text": "..."}                 -> như vừa nghe được câu đó (thử trên web không cần nói)
    {"method": "brain.config", "config": {...}}      -> xem duck_brain.Brain.configure
Âm thanh và chữ chỉ nằm trong RAM, không ghi xuống thẻ nhớ, không ghi chữ vào log.
"""
import base64
import json
import logging
import math
import os
import queue
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import unicodedata
from collections import deque
from pathlib import Path

LOG = logging.getLogger('duck-voice')
SOCKET = os.environ.get('VOICE_SOCKET', '/run/duck-voice/voice.sock')
STATE = Path(os.environ.get('STATE_DIRECTORY', '/var/lib/duck-voice'))
RUN = Path(os.environ.get('RUNTIME_DIRECTORY', '/run/duck-voice'))
HERE = Path(__file__).resolve().parent
ASR_DEPS = '/opt/microduck/resources/asr-deps'          # vosk của bộ phần mềm gốc
SHERPA_DEPS = str(HERE / 'sherpa-deps')                 # sherpa-onnx + numpy cho aarch64 / python 3.13
M = '/opt/microduck/resources/models/'
VAD_MODEL = M + 'silero_vad.onnx'
CAPTURE = os.environ.get('VOICE_CAPTURE', 'plughw:CARD=aic3104,DEV=0')
CHANNEL = int(os.environ.get('VOICE_CHANNEL', '1'))   # mic ở kênh phải, giống ECHO_CHANNEL của duck-echo
RATE = 16000
BLOCK = RATE // 10                                    # 100 ms
# 2026-12-28 đo ở 1,1 GHz, file mẫu 2,4 s: zf30 1 luồng 0,86 s, 2 luồng 0,63 s; zfbig 2 luồng 0,81 s; Vosk vn ~5 s cho 2,4 s tiếng ồn
ENGINES = {
    'zf30': ('zipformer', M + 'sherpa-onnx-zipformer-vi-30M-int8-2026-02-09',
             ('encoder.int8.onnx', 'decoder.onnx', 'joiner.int8.onnx')),
    'zfbig': ('zipformer', M + 'sherpa-onnx-zipformer-vi-int8-2025-04-20',
              ('encoder-epoch-12-avg-8.int8.onnx', 'decoder-epoch-12-avg-8.onnx', 'joiner-epoch-12-avg-8.int8.onnx')),
    'vosk': ('vosk', M + 'vosk-model-small-vn-0.4', None),
}
# từ đánh thức và từ chốt, so sau khi bỏ dấu (giọng Quảng Nam: "dịt ơi")
WAKE_FIRST = ['vit', 'dit', 'viet', 'diet', 'vich', 'dich', 'vet', 'det', 'vit']
WAKE_SECOND = ['oi', 'hoi']
END_WORDS = ['ok', 'oke', 'okay', 'o ke', 'o ce', 'au ke', 'o kay', 'okie', 'o kie']
DEFAULT = {'listen': True, 'engine': 'zf30', 'threads': 1, 'max_active': 1500, 'beam': 10.0,
           'wake_first': WAKE_FIRST, 'wake_second': WAKE_SECOND, 'end_words': END_WORDS,
           'wake_idle_s': 1.0, 'vad_threshold': 0.5}
THREADS = (1, 2)
MAX_ACTIVE = (500, 1000, 1500, 3000, 7000)
BEAMS = (8.0, 10.0, 13.0)
WAKE_ARMED_S = 6.0          # chỉ "vịt ơi" rồi ngừng: chờ câu tiếp theo bấy lâu
HISTORY = 30
GATE_DB = 6.0               # trên mức nền bấy nhiêu dB mới chạy VAD


def plain(text):
    """Chữ thường, bỏ dấu, đ -> d, bỏ dấu câu: 'Dịt ơi!' -> 'dit oi'."""
    text = unicodedata.normalize('NFD', text.lower().replace('đ', 'd'))
    text = ''.join(c for c in text if unicodedata.category(c) != 'Mn')
    return ' '.join(re.sub(r'[^a-z0-9 ]', ' ', text).split())


def words_list(value, field):
    if (not isinstance(value, list) or not 1 <= len(value) <= 40
            or not all(isinstance(w, str) and 0 < len(plain(w)) <= 20 for w in value)):
        raise ValueError(f'{field}: danh sách từ không hợp lệ')
    return list(dict.fromkeys(plain(w) for w in value))


def check_config(value):
    if not isinstance(value, dict) or set(value) != set(DEFAULT):
        raise ValueError('cấu hình không hợp lệ')
    if (type(value['listen']) is not bool or value['engine'] not in ENGINES
            or value['threads'] not in THREADS or type(value['threads']) is not int
            or value['max_active'] not in MAX_ACTIVE or type(value['max_active']) is not int
            or not isinstance(value['beam'], (int, float)) or float(value['beam']) not in BEAMS
            or not isinstance(value['wake_idle_s'], (int, float)) or not 0.5 <= value['wake_idle_s'] <= 15
            or not isinstance(value['vad_threshold'], (int, float)) or not 0.2 <= value['vad_threshold'] <= 0.9):
        raise ValueError('cấu hình không hợp lệ')
    return {**value, 'beam': float(value['beam']), 'wake_idle_s': float(value['wake_idle_s']),
            'vad_threshold': float(value['vad_threshold']),
            'wake_first': words_list(value['wake_first'], 'wake_first'),
            'wake_second': words_list(value['wake_second'], 'wake_second'),
            'end_words': words_list(value['end_words'], 'end_words')}


def load_config():
    try:
        saved = json.loads((STATE / 'config.json').read_text())
        return check_config({**DEFAULT, **{k: v for k, v in saved.items() if k in DEFAULT}})
    except (OSError, ValueError, TypeError, AttributeError):
        return check_config(dict(DEFAULT))


def save_config(config):
    STATE.mkdir(parents=True, exist_ok=True)
    tmp = STATE / 'config.json.tmp'
    tmp.write_text(json.dumps(config, ensure_ascii=False))
    os.replace(tmp, STATE / 'config.json')


def vosk_model_dir(config):
    """Bản sao model Vosk trong /run: thư mục trỏ về model gốc, riêng conf/model.conf mang max-active/beam đã chọn."""
    src = Path(ENGINES['vosk'][1])
    dst = RUN / 'model-vosk'
    shutil.rmtree(dst, ignore_errors=True)
    dst.mkdir(parents=True)
    for item in src.iterdir():
        if item.name != 'conf':
            (dst / item.name).symlink_to(item)
    (dst / 'conf').mkdir()
    for item in (src / 'conf').iterdir():
        text = item.read_text()
        if item.name == 'model.conf':
            lines = [l for l in text.splitlines() if not l.startswith(('--max-active=', '--beam='))]
            text = '\n'.join(lines + [f"--max-active={config['max_active']}", f"--beam={config['beam']:.1f}"]) + '\n'
        (dst / 'conf' / item.name).write_text(text)
    return dst


# ---------------- máy nhận giọng ----------------

class VoskEngine:
    def __init__(self, config):
        if ASR_DEPS not in sys.path:
            sys.path.insert(0, ASR_DEPS)
        from vosk import KaldiRecognizer, Model, SetLogLevel
        SetLogLevel(-1)
        self.model, self.kaldi = Model(str(vosk_model_dir(config))), KaldiRecognizer

    def recognize(self, samples):
        import numpy as np
        rec = self.kaldi(self.model, RATE)
        rec.AcceptWaveform(np.clip(samples * 32767, -32768, 32767).astype('<i2').tobytes())
        return ' '.join(json.loads(rec.FinalResult()).get('text', '').split())


class ZipformerEngine:
    def __init__(self, config):
        import sherpa_onnx
        _, path, (enc, dec, joi) = ENGINES[config['engine']]
        self.rec = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=f'{path}/{enc}', decoder=f'{path}/{dec}', joiner=f'{path}/{joi}', tokens=f'{path}/tokens.txt',
            num_threads=config['threads'], decoding_method='greedy_search')

    def recognize(self, samples):
        stream = self.rec.create_stream()
        stream.accept_waveform(RATE, samples)
        self.rec.decode_stream(stream)
        return stream.result.text.strip().lower()


# ---------------- từ đánh thức ----------------

class Wake:
    """'vịt ơi … ok'. feed() cho mỗi câu nghe được, tick() đều đặn; cả hai trả về list sự kiện."""

    def __init__(self):
        self.armed_at = None      # lúc mở lệnh; None = đang chờ "vịt ơi"
        self.last_at = 0.0
        self.parts = []

    @staticmethod
    def _find_wake(words, config):
        for i in range(len(words) - 1):
            if words[i] in config['wake_first'] and words[i + 1] in config['wake_second']:
                return i
        return None

    @staticmethod
    def _split_end(text, config):
        """('đứng dậy', True) nếu câu kết bằng một từ chốt."""
        p = plain(text)
        for end in sorted(config['end_words'], key=len, reverse=True):
            if p == end or p.endswith(' ' + end):
                n = len(end.split())
                return ' '.join(text.split()[:-n]), True
        return text, False

    def feed(self, text, config, now):
        events, words = [], text.split()
        if self.armed_at is None:
            i = self._find_wake([plain(w) for w in words], config)
            if i is None:
                return events
            words = words[i + 2:]
            self.armed_at, self.parts = now, []
            events.append({'t': 'wake', 'state': 'armed'})
        rest, done = self._split_end(' '.join(words), config)
        if rest:
            self.parts.append(rest)
        self.last_at = now
        if done:
            events += self._finish()
        elif not self.parts:
            events.append({'t': 'wake', 'state': 'waiting'})      # chỉ "vịt ơi": vịt kêu một tiếng báo đã nghe
        return events

    def tick(self, config, now, speaking):
        if self.armed_at is None or speaking:
            return []
        limit = config['wake_idle_s'] if self.parts else WAKE_ARMED_S
        return self._finish(timeout=True) if now - self.last_at >= limit else []

    def _finish(self, timeout=False):
        text, self.parts, self.armed_at = ' '.join(self.parts).strip(), [], None
        if not text:
            return [{'t': 'wake', 'state': 'cancelled'}]
        return [{'t': 'wake', 'state': 'done', 'by': 'timeout' if timeout else 'ok'}, {'t': 'command', 'text': text}]


# ---------------- máy chính ----------------

class Voice:
    def __init__(self):
        self.lock = threading.RLock()
        self.config = load_config()
        self.engine, self.engine_error, self.engine_loading, self.load_s = None, None, False, None
        self.subs = []                      # [(queue, audio)]
        self.history = deque(maxlen=HISTORY)
        self.next_id = 1
        self.capture = None
        self.capture_error = None
        self.dbfs = None
        self.speaking = False
        self.mute_until = 0.0               # vịt đang tự kêu: bỏ qua mic một lúc
        self.segments = queue.Queue(maxsize=4)
        self.wake = Wake()
        self.brain = None

    # ----- phát sự kiện -----
    def emit(self, event, audio=False):
        line = (json.dumps(event, ensure_ascii=False) + '\n').encode()
        with self.lock:
            subs = list(self.subs)
        for q, want_audio in subs:
            if audio and not want_audio:
                continue
            try:
                q.put_nowait(line)
            except queue.Full:
                pass                        # trang web đọc chậm: bỏ bớt, không chặn mic

    def remember(self, item):
        with self.lock:
            self.history.append(item)
        self.emit(item)

    # ----- model -----
    def load_engine(self):
        config = self.config
        with self.lock:
            self.engine, self.engine_error, self.engine_loading = None, None, True
        threading.Thread(target=self._load_engine, args=(config,), daemon=True).start()

    def _load_engine(self, config):
        try:
            t = time.monotonic()
            import numpy as np
            engine = VoskEngine(config) if ENGINES[config['engine']][0] == 'vosk' else ZipformerEngine(config)
            engine.recognize(np.zeros(RATE, dtype=np.float32))     # lần đầu chậm hơn hẳn: làm trước
            with self.lock:
                if config is self.config:
                    self.engine, self.engine_loading, self.load_s = engine, False, round(time.monotonic() - t, 1)
            LOG.info('engine %s ready in %.1fs', config['engine'], time.monotonic() - t)
        except Exception as error:
            LOG.exception('engine load failed')
            with self.lock:
                if config is self.config:
                    self.engine_error, self.engine_loading = f'{type(error).__name__}: {error}', False
        self.emit({'t': 'status', **self.status(brief=True)})

    def set_config(self, config):
        old = self.config
        config = check_config(config)
        save_config(config)
        with self.lock:
            self.config = config
        if any(old[k] != config[k] for k in ('engine', 'threads', 'max_active', 'beam')):
            self.load_engine()
        if old['listen'] != config['listen'] or old['vad_threshold'] != config['vad_threshold']:
            self.restart_capture()
        self.emit({'t': 'status', **self.status(brief=True)})

    # ----- mic + VAD -----
    def restart_capture(self):
        with self.lock:
            proc, self.capture = self.capture, None
        if proc is not None and proc.poll() is None:
            proc.terminate()
        # _capture_loop tự mở lại nếu listen đang bật

    def _capture_loop(self):
        import numpy as np
        import sherpa_onnx
        while True:
            if not self.config['listen']:
                self.dbfs, self.speaking = None, False
                time.sleep(0.3)
                continue
            vad_cfg = sherpa_onnx.VadModelConfig()
            vad_cfg.silero_vad.model = VAD_MODEL
            vad_cfg.silero_vad.threshold = self.config['vad_threshold']
            vad_cfg.silero_vad.min_silence_duration = 0.4
            vad_cfg.silero_vad.min_speech_duration = 0.25
            vad_cfg.silero_vad.max_speech_duration = 12
            vad_cfg.sample_rate = RATE
            vad_cfg.num_threads = 1
            vad = sherpa_onnx.VoiceActivityDetector(vad_cfg, buffer_size_in_seconds=30)
            try:
                proc = subprocess.Popen(['arecord', '-q', '-D', CAPTURE, '-t', 'raw', '-f', 'S16_LE', '-c', '2',
                                         '-r', str(RATE)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            except OSError as error:
                self.capture_error = str(error)
                time.sleep(3)
                continue
            with self.lock:
                self.capture = proc
            dc, skip, got = None, 2, False             # bỏ 200 ms đầu: tiếng "bụp" lúc mở mic
            pending = np.zeros(0, dtype=np.float32)
            floor, vad_hot, preroll = None, False, deque(maxlen=3)
            while self.capture is proc:
                raw = proc.stdout.read(BLOCK * 4)
                if len(raw) < BLOCK * 4:
                    break
                if not got:
                    got, self.capture_error = True, None
                    self.emit({'t': 'status', **self.status(brief=True)})
                if skip:
                    skip -= 1
                    continue
                x = np.frombuffer(raw, dtype='<i2')[CHANNEL::2].astype(np.float32)
                # mic lệch DC (~1400 khi đo): trừ trung bình trượt, không thì mức dBFS sai và VAD/nhận giọng kém
                dc = float(x.mean()) if dc is None else 0.95 * dc + 0.05 * float(x.mean())
                y = (x - dc) / 32768.0
                rms = float(np.sqrt(np.mean(y * y)))
                self.dbfs = round(20 * math.log10(rms), 1) if rms > 1e-6 else -96.0
                self.emit({'t': 'level', 'dbfs': self.dbfs, 'speech': self.speaking})
                pcm = np.clip(y * 32767, -32768, 32767).astype('<i2').tobytes()
                self.emit({'t': 'pcm', 'b64': base64.b64encode(pcm).decode()}, audio=True)
                if time.monotonic() < self.mute_until:
                    pending = np.zeros(0, dtype=np.float32)
                    continue
                # cổng theo mức âm: im lặng rõ ràng (dưới nền + GATE_DB) thì không chạy VAD, giữ 300 ms trước đó để
                # khi có tiếng thì đưa vào VAD luôn, không mất đầu câu. Không cổng thì VAD ăn ~20 % một nhân lúc im.
                floor = self.dbfs if floor is None else (min(floor + 0.02, self.dbfs) if not self.speaking else floor)
                preroll.append(y)
                if self.dbfs < floor + GATE_DB and not self.speaking and not vad_hot:
                    continue
                if not vad_hot:
                    y = np.concatenate(list(preroll))
                vad_hot = self.dbfs >= floor + GATE_DB or self.speaking
                preroll.clear()
                pending = np.concatenate([pending, y])
                while len(pending) >= 512:
                    vad.accept_waveform(pending[:512])
                    pending = pending[512:]
                speaking = bool(vad.is_speech_detected())
                if speaking != self.speaking:
                    self.speaking = speaking
                    self.emit({'t': 'speech', 'on': speaking})
                while not vad.empty():
                    seg = np.array(vad.front.samples, dtype=np.float32)
                    vad.pop()
                    try:
                        self.segments.put_nowait((time.time(), seg))
                    except queue.Full:
                        LOG.warning('decoder behind: dropped a segment')
            if proc.poll() is None:
                proc.terminate()
            proc.wait()
            if self.capture is proc:                    # tự chết, không phải do mình tắt
                err = proc.stderr.read(400).decode(errors='replace').strip()
                self.capture_error = ('mic đang bận (duck-echo còn chạy?)' if 'busy' in err.lower()
                                      else err[:200] or 'arecord dừng')
                with self.lock:
                    self.capture = None
                LOG.warning('capture stopped: %s', self.capture_error)
                self.emit({'t': 'status', **self.status(brief=True)})
                time.sleep(3)

    # ----- giải mã -----
    def _decode_loop(self):
        while True:
            at, seg = self.segments.get()
            with self.lock:
                engine = self.engine
            if engine is None:
                continue
            t = time.monotonic()
            try:
                text = engine.recognize(seg)
            except Exception:
                LOG.exception('decode failed')
                continue
            self.hear(text, at, audio_s=round(len(seg) / RATE, 2), decode_s=round(time.monotonic() - t, 2))

    def hear(self, text, at, audio_s=None, decode_s=None, typed=False):
        text = ' '.join(text.split())
        if not text:
            return
        with self.lock:
            ident, self.next_id = self.next_id, self.next_id + 1
        self.remember({'t': 'text', 'id': ident, 'at': at, 'text': text, 'audio_s': audio_s, 'decode_s': decode_s,
                       'typed': typed})
        LOG.info('heard: %s s audio, decode %s s', audio_s, decode_s)      # không ghi chữ vào log
        for event in self.wake.feed(text, self.config, time.monotonic()):
            self.on_wake(event)

    def _tick_loop(self):
        while True:
            time.sleep(0.2)
            for event in self.wake.tick(self.config, time.monotonic(), self.speaking):
                self.on_wake(event)

    def on_wake(self, event):
        event = {**event, 'at': time.time()}
        self.remember(event)
        if event['t'] == 'wake' and event['state'] == 'waiting' and self.brain is not None:
            self.mute_until = time.monotonic() + 0.8       # tiếng kêu của vịt không lọt vào mic thành câu mới
            self.brain.ack()
        if event['t'] == 'command' and self.brain is not None:
            threading.Thread(target=self._run_brain, args=(event['text'],), daemon=True).start()

    def _run_brain(self, text):
        self.remember({'t': 'brain', 'state': 'thinking', 'text': text, 'at': time.time()})
        try:
            result = self.brain.handle(text)
        except Exception as error:
            LOG.exception('brain failed')
            result = {'state': 'error', 'error': f'{type(error).__name__}: {error}'}
        self.remember({'t': 'brain', 'text': text, 'at': time.time(), **result})

    # ----- trạng thái -----
    def status(self, brief=False):
        with self.lock:
            out = {'config': self.config,
                   'engine': {'ready': self.engine is not None, 'loading': self.engine_loading,
                              'error': self.engine_error, 'load_s': self.load_s},
                   'listening': self.capture is not None and self.capture.poll() is None,
                   'capture_error': self.capture_error, 'dbfs': self.dbfs, 'speaking': self.speaking,
                   'armed': self.wake.armed_at is not None,
                   'brain': self.brain.view() if self.brain is not None else None}
            if not brief:
                out['history'] = list(self.history)
                out['choices'] = {'engine': list(ENGINES), 'threads': list(THREADS),
                                  'max_active': list(MAX_ACTIVE), 'beam': list(BEAMS)}
        return out


class Server:
    def __init__(self, voice):
        self.voice = voice

    def handle(self, req, conn):
        method = req.get('method') if isinstance(req, dict) else None
        v = self.voice
        if method == 'status':
            return {'ok': True, **v.status()}
        if method == 'config.set':
            v.set_config(req.get('config'))
            return {'ok': True, **v.status()}
        if method == 'say':
            text = req.get('text')
            if not isinstance(text, str) or not 0 < len(text) <= 300:
                raise ValueError('câu thử không hợp lệ')
            v.hear(text, time.time(), typed=True)
            return {'ok': True}
        if method == 'brain.config':
            if v.brain is None:
                raise RuntimeError('brain chưa chạy (xem journalctl -u duck-voice)')
            result = v.brain.configure(req.get('config'))
            v.emit({'t': 'status', **v.status(brief=True)})
            return {'ok': True, 'brain': result}
        if method == 'subscribe':
            self.subscribe(conn, req.get('audio') is True)
            return None
        raise ValueError('không có lệnh này')

    def subscribe(self, conn, audio):
        q = queue.Queue(maxsize=200)
        item = (q, audio)
        with self.voice.lock:
            self.voice.subs.append(item)
        try:
            conn.settimeout(10)
            conn.sendall((json.dumps({'t': 'hello', **self.voice.status()}, ensure_ascii=False) + '\n').encode())
            while True:
                try:
                    line = q.get(timeout=5)
                except queue.Empty:
                    line = b'{"t":"ping"}\n'
                conn.sendall(line)
        except OSError:
            pass
        finally:
            with self.voice.lock:
                self.voice.subs.remove(item)

    def serve(self):
        try:
            os.unlink(SOCKET)
        except FileNotFoundError:
            pass
        server = socket.socket(socket.AF_UNIX)
        server.bind(SOCKET)
        os.chmod(SOCKET, 0o660)
        server.listen(8)
        LOG.info('listening on %s', SOCKET)
        while True:
            conn, _ = server.accept()
            threading.Thread(target=self._client, args=(conn,), daemon=True).start()

    def _client(self, conn):
        with conn:
            conn.settimeout(5)
            data = b''
            try:
                while b'\n' not in data and len(data) < 16384:
                    part = conn.recv(4096)
                    if not part:
                        break
                    data += part
                conn.settimeout(60)
                try:
                    reply = self.handle(json.loads(data.split(b'\n')[0]), conn)
                except (ValueError, RuntimeError, OSError, TypeError) as error:
                    reply = {'ok': False, 'error': str(error)}
                if reply is not None:
                    conn.sendall(json.dumps(reply, ensure_ascii=False).encode() + b'\n')
            except OSError:
                pass


def main():
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    sys.path.insert(0, SHERPA_DEPS)
    voice = Voice()
    try:
        sys.path.insert(0, str(HERE))
        from duck_brain import Brain
        voice.brain = Brain(on_event=voice.remember)
    except Exception:
        LOG.exception('brain unavailable; listening only')
    voice.load_engine()
    for target in (voice._capture_loop, voice._decode_loop, voice._tick_loop):
        threading.Thread(target=target, daemon=True).start()
    Server(voice).serve()


if __name__ == '__main__':
    main()
