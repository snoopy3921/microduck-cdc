// Tab Di chuyển: lái vịt đi bằng 4 phím mũi tên (hoặc bấm giữ 4 nút trên màn hình).
// ↑ đi tới, ↓ lùi, ← quay trái, → quay phải. Đi cùng đường với tay cầm ảo của Studio gốc (pad.js):
// pad.op drive/open khi vào tab, sticks 10 lần/giây khi đang giữ phím, stop khi buông, drive/off khi rời tab.
// Backend (pad_drive.py) đổi sang robot.move theo giới hạn tốc độ của padd; robotd tự dừng nếu 0,5 giây không có lệnh.
import { html, useState, useEffect, useRef } from './vendor/preact-htm.module.js';
import { link } from './m/link.js';

// mã phím → [trục, giá trị]. ly âm = đi tới; rx âm = quay trái (pad_drive.sticks_to_intent: vyaw = −rx × w)
const KEYS = { ArrowUp: ['ly', -1], ArrowDown: ['ly', 1], ArrowLeft: ['rx', -1], ArrowRight: ['rx', 1], KeyR: ['ly', -1] };  // R = Chạy
const BUTTONS = [['KeyR', '»', 'Chạy'], ['ArrowUp', '↑', 'Đi tới'], ['ArrowLeft', '←', 'Quay trái'], ['ArrowDown', '↓', 'Lùi'], ['ArrowRight', '→', 'Quay phải']];
const SEND_MS = 100, KEY_STALE_MS = 1000, FRESH_MS = 3000;
const DRIVING = ['policy', 'walking'];

export function Move({ st, live }) {
  const [held, setHeld] = useState([]);
  const [note, setNote] = useState(null), [busy, setBusy] = useState(false), [pad, setPad] = useState(null);
  // Một tốc độ duy nhất, 100 %: walk5y được train đúng tốc độ này (đi 0,3 m/s, quay 1,5 rad/s), không còn thanh chỉnh.
  const S = useRef({ keys: new Map(), timer: null, moving: false, speed: 1, alive: true, usable: false }).current;
  const posture = live ? st?.posture : null;
  const driving = DRIVING.includes(posture);
  const fresh = !!pad && performance.now() - pad.at < FRESH_MS;
  const padOn = fresh && pad.mirror;                     // tay cầm thật đang nối: backend không nhận lệnh từ web
  const lim = (fresh && pad.limits) || { v: 0.3, w: 1.5 };
  S.usable = live && driving && !padOn;

  const say = (text, bad = false) => setNote(text ? { text, bad } : null);
  const cmd = (args, t = 2000) => link.cmd('pad.op', { ...args, seq: link.nextPadSeq() }, t);
  const frame = () => {
    const f = { lx: 0, ly: 0, rx: 0, ry: 0 };
    for (const code of S.keys.keys()) { const [axis, v] = KEYS[code]; f[axis] = v * S.speed; }
    return f;
  };
  const show = () => setHeld([...S.keys.keys()]);
  const send = async () => {
    const f = frame();
    const r = await cmd({ op: 'sticks', mode: 'drive', ...f, ...(S.keys.has('KeyR') ? { run: true } : {}) });
    if (!S.alive) return;
    if (!r.ok) say(r.reason || r.error || 'Vịt không nhận lệnh', true);
    else if (r.data?.dropped) say(r.data.dropped, true);
  };
  // có phím: gửi ngay rồi 10 lần/giây; hết phím: dừng gửi và gửi một lệnh dừng
  const kick = () => {
    show();
    if (S.keys.size && S.usable) {
      S.moving = true;
      if (!S.timer) { S.timer = setInterval(send, SEND_MS); send(); }
      return;
    }
    if (S.timer) { clearInterval(S.timer); S.timer = null; }
    if (S.moving) { S.moving = false; cmd({ op: 'stop' }); }
  };
  const press = (code) => {
    if (!S.usable) { say(padOn ? 'Tay cầm thật đang nối: tắt tay cầm để lái trên web' : 'Vịt chưa giữ thăng bằng: bấm "Bắt đầu đi" trước', true); return; }
    const had = S.keys.has(code);
    S.keys.set(code, performance.now());
    if (!had) { say(null); kick(); }
  };
  const release = (code) => { if (S.keys.delete(code)) kick(); };
  const releaseAll = () => { if (S.keys.size) { S.keys.clear(); kick(); } };

  useEffect(() => {
    S.alive = true;
    const open = () => link.whenOpen().then(() => { if (S.alive) cmd({ op: 'drive', open: true }, 3000); });
    open();
    const offLink = link.on((m) => {
      if (m.t === '_status' && m.status === 'open') open();          // kết nối mới: backend coi như chưa vào tab
      else if (m.t === 'pad' && m.virtual) setPad({ at: performance.now(), mirror: m.virtual.mirror === true, limits: m.virtual.limits });
    });
    link.setPadCapture(true);
    const typing = (el) => el && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.isContentEditable);
    const down = (e) => {
      if (!KEYS[e.code] || typing(e.target) || e.ctrlKey || e.altKey || e.metaKey) return;
      e.preventDefault();
      if (e.repeat && !S.keys.has(e.code)) return;      // phím đang giữ từ trước khi buông hết: phải bấm lại
      if (e.repeat) { S.keys.set(e.code, performance.now()); return; }
      press(e.code);
    };
    const up = (e) => { if (KEYS[e.code]) release(e.code); };
    const blur = () => releaseAll();
    const vis = () => { if (document.visibilityState !== 'visible') releaseAll(); };
    // kẹt phím (ví dụ buông lúc đang giữ Cmd): quá 1 giây không có lặp phím thì coi như đã buông
    const stale = setInterval(() => {
      const now = performance.now();
      let changed = false;
      for (const [c, at] of S.keys) if (now - at > KEY_STALE_MS && !S.pointer?.has(c)) { S.keys.delete(c); changed = true; }
      if (changed) kick();
    }, 200);
    window.addEventListener('keydown', down);
    window.addEventListener('keyup', up);
    window.addEventListener('blur', blur);
    document.addEventListener('visibilitychange', vis);
    return () => {
      S.alive = false;
      S.keys.clear(); clearInterval(S.timer); S.timer = null; clearInterval(stale);
      if (S.moving) { S.moving = false; link.cmd('pad.op', { op: 'stop', seq: link.nextPadSeq() }, 2000); }
      link.cmd('pad.op', { op: 'drive', on: false, seq: link.nextPadSeq(), why: 'rời tab Di chuyển' }, 3000);
      link.setPadCapture(false);
      offLink();
      window.removeEventListener('keydown', down);
      window.removeEventListener('keyup', up);
      window.removeEventListener('blur', blur);
      document.removeEventListener('visibilitychange', vis);
    };
  }, []);
  // vịt thôi giữ thăng bằng (ngã, thả lỏng, ngồi) hoặc tay cầm thật nối vào: buông hết
  useEffect(() => { if (!S.usable) releaseAll(); }, [S.usable]);

  const start = async () => {
    if (busy) return;
    setBusy(true); say('Đang bật đi bộ…');
    let r;
    for (let i = 0; i < 4; i++) {
      r = await link.cmd('pad.op', { op: 'walk' }, 20000);
      const why = String(r.reason || r.error || r.data?.dropped || '');
      if (r.ok !== false && !r.data?.dropped) break;
      if (/已经在走|准备好走/.test(why)) { r = { ok: true }; break; }
      if (!/还没回话|等一下|等一秒|还在回站姿|还在站起来|正在起来|站稳了再点|不能进入保持|确认实际 HOME|关节实际位置|舵机反馈|反馈已过期|直立姿态|扶正/.test(why)) break;
      await new Promise((ok) => setTimeout(ok, 900));
    }
    setBusy(false);
    say(r.ok !== false ? 'Sẵn sàng, giữ phím mũi tên để đi' : (r.reason || r.error || 'Chưa bật được đi bộ'), r.ok === false);
  };

  // nút trên màn hình: bấm giữ là đi, buông là dừng (chuột và cảm ứng)
  S.pointer = S.pointer || new Set();
  const btn = ([code, arrow, label]) => html`<button type="button" key=${code} class=${`mv-key mv-${code}`} aria-label=${label} aria-pressed=${held.includes(code)}
    onPointerDown=${(e) => { e.preventDefault(); try { e.currentTarget.setPointerCapture(e.pointerId); } catch { /* không có cũng được */ } S.pointer.add(code); press(code); }}
    onPointerUp=${() => { S.pointer.delete(code); release(code); }} onPointerCancel=${() => { S.pointer.delete(code); release(code); }}
    onContextMenu=${(e) => e.preventDefault()}><b>${arrow}</b><span>${label}</span></button>`;

  const state = !live ? 'Chưa có số liệu từ vịt' : padOn ? 'Tay cầm thật đang nối, web chỉ xem' : driving ? 'Đang giữ thăng bằng, lái được'
    : posture === 'sitting' ? 'Vịt đang ngồi' : posture === 'limp' ? 'Vịt đang thả lỏng' : 'Vịt chưa giữ thăng bằng';
  return html`<section class="panel mv" aria-label="Di chuyển">
    <h2>Di chuyển</h2>
    <p class=${`mv-state${S.usable ? ' ok' : ''}`}>${state}</p>
    <div class="mv-pad">${BUTTONS.map(btn)}</div>
    <div class="row"><div class="row-text"><b>Tốc độ</b><span>Cố định: đi ${String(lim.v).replace('.', ',')} m/s, chạy (giữ » hoặc phím R) 0,6 m/s, quay ${String(lim.w).replace('.', ',')} rad/s</span></div></div>
    <div class="row"><div class="row-text"><b>Bắt đầu đi</b><span>Vịt phải đang đứng. Bật chính sách đi bộ để phím mũi tên có tác dụng</span></div>
      <button type="button" class="mv-start" disabled=${busy || !live || driving} onClick=${start}>${driving ? 'Đang bật' : busy ? 'Đang bật…' : 'Bắt đầu đi'}</button></div>
    <p class=${`panel-note${note?.bad ? ' mv-bad' : ''}`} role="status">${note?.text || 'Giữ ↑ ↓ ← → trên bàn phím hoặc bấm giữ các nút. Buông ra là vịt dừng. Space hoặc nút Thả lỏng để dừng hẳn.'}</p>
  </section>`;
}
