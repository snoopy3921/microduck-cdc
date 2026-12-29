// Lái vịt bằng 4 phím mũi tên (hoặc bấm giữ các nút trên màn hình); nằm nổi trên Tổng quan (compact).
// ↑ đi tới, ↓ lùi, ← quay trái, → quay phải, giữ R (hoặc ») để chạy.
// Đang giữ phím: gửi lệnh move { vx, vy, vyaw } 10 lần/giây; buông hết: gửi stop. robotd tự dừng nếu
// lâu không có lệnh, và duck-web gửi stop khi trang đóng giữa chừng.
import { html, useState, useEffect, useRef } from './vendor/preact-htm.module.js';
import { link } from './link.js';

const WALK = 0.3, RUN = 0.6, BACK = 0.4, TURN = 2.0;  // m/s, m/s, m/s, rad/s: tốc độ walk7hbt được train
// mã phím → [hệ số tiến, hệ số quay]; quay dương là sang trái
const KEYS = { ArrowUp: [1, 0], ArrowDown: [-1, 0], ArrowLeft: [0, 1], ArrowRight: [0, -1], KeyR: [1, 0] };
const BUTTONS = [['KeyR', '»', 'Chạy'], ['ArrowUp', '↑', 'Đi tới'], ['ArrowLeft', '←', 'Quay trái'], ['ArrowDown', '↓', 'Lùi'], ['ArrowRight', '→', 'Quay phải']];
const SEND_MS = 100, KEY_STALE_MS = 1000;
const DRIVING = ['policy', 'walking'];

export function Move({ st, live, compact = false }) {
  const [held, setHeld] = useState([]);
  const [note, setNote] = useState(null), [busy, setBusy] = useState(false);
  const S = useRef({ keys: new Map(), pointer: new Set(), timer: null, moving: false, alive: true, usable: false }).current;
  const posture = live ? st?.posture : null;
  const driving = DRIVING.includes(posture);
  S.usable = live && driving;

  const say = (text, bad = false) => setNote(text ? { text, bad } : null);
  const twist = () => {
    let fwd = 0, turn = 0;
    for (const code of S.keys.keys()) { fwd += KEYS[code][0]; turn += KEYS[code][1]; }
    const run = S.keys.has('KeyR');
    return { vx: fwd > 0 ? (run ? RUN : WALK) : fwd < 0 ? -BACK : 0, vy: 0, vyaw: Math.sign(turn) * TURN };
  };
  const send = async () => {
    const r = await link.cmd('move', twist(), 2000);
    if (S.alive && !r.ok) say(r.error || 'Vịt không nhận lệnh', true);
  };
  // có phím: gửi ngay rồi 10 lần/giây; hết phím: dừng gửi và gửi một lệnh dừng
  const kick = () => {
    setHeld([...S.keys.keys()]);
    if (S.keys.size && S.usable) {
      S.moving = true;
      if (!S.timer) { S.timer = setInterval(send, SEND_MS); send(); }
      return;
    }
    if (S.timer) { clearInterval(S.timer); S.timer = null; }
    if (S.moving) { S.moving = false; link.cmd('stop'); }
  };
  const press = (code) => {
    if (!S.usable) { say('Vịt chưa giữ thăng bằng: bấm "Bắt đầu đi" trước', true); return; }
    const had = S.keys.has(code);
    S.keys.set(code, performance.now());
    if (!had) { say(null); kick(); }
  };
  const release = (code) => { if (S.keys.delete(code)) kick(); };
  const releaseAll = () => { if (S.keys.size) { S.keys.clear(); kick(); } };

  useEffect(() => {
    S.alive = true;
    const typing = (el) => el && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.isContentEditable);
    const down = (e) => {
      if (!KEYS[e.code] || typing(e.target) || e.ctrlKey || e.altKey || e.metaKey) return;
      e.preventDefault();
      if (e.repeat && !S.keys.has(e.code)) return;      // phím giữ từ trước khi buông hết: phải bấm lại
      if (e.repeat) { S.keys.set(e.code, performance.now()); return; }
      press(e.code);
    };
    const up = (e) => { if (KEYS[e.code]) release(e.code); };
    const blur = () => releaseAll();
    const vis = () => { if (document.visibilityState !== 'visible') releaseAll(); };
    // kẹt phím (buông lúc đang giữ Cmd chẳng hạn): quá 1 giây không có lặp phím thì coi như đã buông
    const stale = setInterval(() => {
      const now = performance.now();
      let changed = false;
      for (const [c, at] of S.keys) if (now - at > KEY_STALE_MS && !S.pointer.has(c)) { S.keys.delete(c); changed = true; }
      if (changed) kick();
    }, 200);
    window.addEventListener('keydown', down);
    window.addEventListener('keyup', up);
    window.addEventListener('blur', blur);
    document.addEventListener('visibilitychange', vis);
    return () => {
      S.alive = false;
      S.keys.clear(); clearInterval(S.timer); S.timer = null; clearInterval(stale);
      if (S.moving) { S.moving = false; link.cmd('stop'); }
      window.removeEventListener('keydown', down);
      window.removeEventListener('keyup', up);
      window.removeEventListener('blur', blur);
      document.removeEventListener('visibilitychange', vis);
    };
  }, []);
  // vịt thôi giữ thăng bằng (ngã, thả lỏng): buông hết
  useEffect(() => { if (!S.usable) releaseAll(); }, [S.usable]);

  const start = async () => {
    if (busy) return;
    setBusy(true); say('Đang bật đi bộ…');
    const r = await link.cmd('walk', {}, 20000);
    setBusy(false);
    say(r.ok ? 'Sẵn sàng, giữ phím mũi tên để đi' : (r.error || 'Chưa bật được đi bộ'), !r.ok);
  };

  // nút trên màn hình: bấm giữ là đi, buông là dừng (chuột và cảm ứng)
  const btn = ([code, arrow, label]) => html`<button type="button" key=${code} class=${`mv-key mv-${code}`} aria-label=${label} aria-pressed=${held.includes(code)}
    onPointerDown=${(e) => { e.preventDefault(); try { e.currentTarget.setPointerCapture(e.pointerId); } catch { /* không có cũng được */ } S.pointer.add(code); press(code); }}
    onPointerUp=${() => { S.pointer.delete(code); release(code); }} onPointerCancel=${() => { S.pointer.delete(code); release(code); }}
    onContextMenu=${(e) => e.preventDefault()}><b>${arrow}</b><span>${label}</span></button>`;

  const state = !live ? 'Chưa có số liệu từ vịt' : driving ? 'Đang giữ thăng bằng, lái được'
    : posture === 'limp' ? 'Vịt đang thả lỏng' : 'Vịt chưa giữ thăng bằng';
  const n = (v) => String(v).replace('.', ',');
  if (compact) return html`<section class="mv-float" aria-label="Di chuyển">
    <div class="mv-pad">${BUTTONS.map(btn)}</div>
    ${S.usable ? null : html`<button type="button" class="mv-start" disabled=${busy || !live} onClick=${start}>${busy ? 'Đang bật…' : 'Bắt đầu đi'}</button>`}
    <p class=${`mv-note${note?.bad ? ' mv-bad' : ''}`} role="status">${note?.text || (S.usable ? 'Giữ ↑ ↓ ← → hoặc nút, R để chạy' : state)}</p>
  </section>`;
  return html`<section class="panel mv" aria-label="Di chuyển">
    <h2>Di chuyển</h2>
    <p class=${`mv-state${S.usable ? ' ok' : ''}`}>${state}</p>
    <div class="mv-pad">${BUTTONS.map(btn)}</div>
    <div class="row"><div class="row-text"><b>Tốc độ</b><span>Cố định: đi ${n(WALK)} m/s, lùi ${n(BACK)} m/s, chạy (giữ » hoặc phím R) ${n(RUN)} m/s, quay ${n(TURN)} rad/s</span></div></div>
    <div class="row"><div class="row-text"><b>Bắt đầu đi</b><span>Bật chính sách đi bộ: vịt tự lật dậy rồi giữ thăng bằng, phím mũi tên mới có tác dụng</span></div>
      <button type="button" class="mv-start" disabled=${busy || !live || driving} onClick=${start}>${driving ? 'Đang bật' : busy ? 'Đang bật…' : 'Bắt đầu đi'}</button></div>
    <p class=${`panel-note${note?.bad ? ' mv-bad' : ''}`} role="status">${note?.text || 'Giữ ↑ ↓ ← → trên bàn phím hoặc bấm giữ các nút. Buông ra là vịt dừng. Space hoặc nút Thả lỏng để dừng hẳn.'}</p>
  </section>`;
}
