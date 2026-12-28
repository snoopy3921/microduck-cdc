// Trang chính. Tab Tổng quan: hình camera phủ kín màn hình, số liệu nổi trong suốt lên trên. Các tab khác không mở camera và ToF.
//
// Dùng lại của Studio gốc: kết nối và đăng nhập (m/link.js), video WebRTC (camera-link.js),
// bộ đọc ToF (sensors.js), vịt 3D (duck3d.js). Dữ liệu do backend đẩy qua /ws, 10 lần/giây.
// Các trang cũ vẫn mở được ở old.html.
import { html, render, useState, useEffect, useRef, useCallback } from './vendor/preact-htm.module.js';
import { link, api, session, login } from './m/link.js';
import { CameraLink } from './camera-link.js';
import { createTofReader } from './sensors.js';
import { Duck3D } from './duck3d.js';
import { Config } from './config.js';
import { Servos } from './servos.js';
import { Action } from './action.js';
import { Move } from './move.js';
import { Diary } from './diary.js';
import { Vosk } from './vosk.js';

const STALE_MS = 3000;          // quá 3 giây không có dữ liệu mới: coi như mất liên lạc
const CAMERA_RETRY_MS = 4000;
const query = new URLSearchParams(location.search);

const POSTURE = {
  absent: 'robotd chưa chạy', starting: 'Đang khởi động', commissioning: 'Chế độ hiệu chuẩn', limp: 'Đang thả lỏng',
  homing: 'Đang đứng lên', holding: 'Đang đứng', policy: 'Đang giữ thăng bằng', walking: 'Đang đi', sitting: 'Đang ngồi',
  servo_session: 'Đang chỉnh servo',
};
const IMU = { ok: ['Bình thường'], unverified: ['Chưa xác nhận hướng', 'warn'], frozen: ['Bị đứng số liệu', 'bad'], missing: ['Không đọc được', 'bad'] };
const CAMERA = {
  loading: 'Đang kết nối', connecting: 'Đang kết nối', signaling: 'Đang kết nối', negotiating: 'Đang kết nối', receiving: 'Chờ hình đầu tiên',
  stopped: 'Đang tạm dừng', hidden: 'Đang tạm dừng', error: 'Mất hình', off: 'Đã tắt', absent: 'Không thấy camera',
};
const TOF = { loading: 'Đang kết nối', waiting: 'Chờ số đo', unavailable: 'Không dùng được', error: 'Không đọc được', stale: 'Số đo cũ',
  hidden: 'Đang tạm dừng', off: 'Đã tắt', absent: 'Không thấy cảm biến' };

const isNum = (v) => typeof v === 'number' && isFinite(v);
const num = (v, digits = 0) => (isNum(v) ? v.toFixed(digits).replace('.', ',') : '—');
const distance = (mm) => (mm < 1000 ? [num(mm / 10), 'cm'] : [num(mm / 1000, 1), 'm']);

// ---------------- camera ----------------

// on = false (đang ở tab khác): ngắt hẳn luồng hình, không chỉ giấu đi
function useCamera(video, on) {
  const [cam, setCam] = useState({ state: 'loading' });
  useEffect(() => {
    if (!on) { setCam({ state: 'hidden' }); return undefined; }
    setCam({ state: 'loading' });
    let dead = false, retry = null, transport = null, last = null;
    const again = () => { clearTimeout(retry); if (!dead) retry = setTimeout(start, CAMERA_RETRY_MS); };
    const onState = (s) => {
      if (dead) return;
      let fps = null;
      if (s.state === 'playing' && isNum(s.frames)) {
        const now = performance.now();
        if (last && now - last.at > 500) last = { at: now, frames: s.frames, fps: ((s.frames - last.frames) * 1000) / (now - last.at) };
        else if (!last) last = { at: now, frames: s.frames, fps: null };
        fps = last.fps;
      } else last = null;
      setCam({ ...s, fps });
      if (s.state === 'error') again();
    };
    async function start() {
      if (dead || document.visibilityState === 'hidden') return;
      let info = {};
      try { info = (await api('/api/camera', undefined, 3500)).data || {}; } catch { /* vẫn thử cổng mặc định */ }
      if (dead) return;
      if (info.power === 'off' || info.power === 'absent') { setCam({ state: info.power }); again(); return; }
      // ?camera=<ip>: xem camera của vịt thật khi Studio chạy trên máy tính
      const host = query.get('camera');
      transport?.stop();
      transport = new CameraLink({ video: video.current, onState,
        ...(host ? { location: { hostname: host, host, protocol: 'http:' } } : {}) });
      transport.start(info.signaling_port ?? 8443, !host && location.protocol === 'https:' ? '/media-ws' : null);
    }
    const onVisible = () => { clearTimeout(retry); if (document.visibilityState === 'hidden') transport?.stop('hidden'); else start(); };
    document.addEventListener('visibilitychange', onVisible);
    start();
    return () => { dead = true; clearTimeout(retry); document.removeEventListener('visibilitychange', onVisible); transport?.stop(); };
  }, [on]);
  return cam;
}

function CameraView({ video, cam, fit }) {
  const rotate = cam.metadata?.rotate || 0;      // góc do mediad báo: đặt bằng deploy/camera.sh, không sửa ở đây
  const sideways = rotate === 90 || rotate === 270;
  return html`<div class="cam">
    <video ref=${video} muted playsInline autoPlay aria-label="Hình từ camera của vịt" class=${cam.state === 'playing' ? 'on' : ''}
      style=${{ objectFit: fit ? 'contain' : 'cover', width: sideways ? '100vh' : '100vw', height: sideways ? '100vw' : '100vh',
        transform: `translate(-50%, -50%) rotate(${rotate}deg)` }}></video>
    ${cam.state === 'playing' ? html`<${CameraBoxes} detections=${cam.detections} fit=${fit} />` : null}
    ${cam.state !== 'playing' ? html`<div class="cam-empty" role="status">
      <b>${CAMERA[cam.state] || 'Chưa có hình'}</b>${cam.error ? html`<span>${cam.error}</span>` : null}</div>` : null}
  </div>`;
}

// Khung nhận diện vẽ đè lên hình: toạ độ mediad gửi đã ở khung hình thẳng, nên SVG phủ cả vùng hình và
// co giãn giống video (contain = meet, cover = slice). Một bộ quá 2,5 s không có tin mới là đã tắt: bỏ.
const BOX_TIMEOUT_MS = 2500;
const BOX_LABEL = { person: 'người', duck: 'vịt' };
function CameraBoxes({ detections, fit }) {
  const now = performance.now();
  const sets = Object.entries(detections || {}).filter(([, d]) => now - d.at < BOX_TIMEOUT_MS);
  if (!sets.length) return null;
  const { width, height } = sets[0][1];
  return html`<svg class="cam-boxes" viewBox=${`0 0 ${width} ${height}`} preserveAspectRatio=${fit ? 'xMidYMid meet' : 'xMidYMid slice'}
    aria-label="Khung nhận diện">
    ${sets.flatMap(([source, d]) => d.boxes.map((b, i) => {
      const cls = `${b.label === 'person' ? 'person' : 'duck'}${source === 'follow' ? ' follow' : ''}`;
      const text = `${BOX_LABEL[b.label] || b.label}${b.score != null ? ` ${Math.round(b.score * 100)}%` : ''}${source === 'follow' ? ' · bám' : ''}`;
      return html`<g key=${`${source}-${i}`} class=${cls}>
        <rect x=${b.x0} y=${b.y0} width=${Math.max(0, b.x1 - b.x0)} height=${Math.max(0, b.y1 - b.y0)} />
        <text x=${b.x0 + 4} y=${b.y0 > 22 ? b.y0 - 6 : b.y1 + 20}>${text}</text></g>`;
    }))}
  </svg>`;
}

// ---------------- ToF ----------------

function useTof(on) {
  const [tof, setTof] = useState({ state: 'loading' });
  useEffect(() => {
    if (!on) { setTof({ state: 'hidden' }); return undefined; }
    const reader = createTofReader({ request: () => api('/api/tof', undefined, 3500), onValue: setTof });
    const sync = () => (document.visibilityState === 'hidden' ? reader.stop() : reader.start());
    document.addEventListener('visibilitychange', sync);
    sync();
    return () => { document.removeEventListener('visibilitychange', sync); reader.stop(); };
  }, [on]);
  return tof;
}

// 8 × 8 vùng đo: càng gần càng sáng; vùng không có số đo để trống. Thang logarit cố định 5 cm - 2 m: gần thì phân biệt rõ,
// và các lần nhìn so được với nhau
const nearness = (mm) => 1 - Math.min(1, Math.max(0, Math.log(mm / 50) / Math.log(40)));
function TofGrid({ tof }) {
  return html`<div class="tof" role="img" aria-label="Bản đồ khoảng cách 8 × 8">${tof.zones.map((z, i) => html`<i key=${i}
    style=${z?.kind === 'range' ? { background: `rgba(255, 196, 46, ${(0.12 + 0.83 * nearness(z.mm)).toFixed(2)})` } : null}></i>`)}</div>`;
}

// ---------------- vịt 3D ----------------

function Pose({ st, live }) {
  const canvas = useRef(null), duck = useRef(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    let d;
    try {
      d = duck.current = new Duck3D(canvas.current, { view: 'front34', centerX: 0.5, centerY: 0.5, fill: 0.9, pageScroll: true });
      d.load('model/').catch(() => setFailed(true));
    } catch { setFailed(true); }             // trình duyệt không có WebGL: bỏ hình 3D, phần còn lại vẫn chạy
    return () => d?.dispose();
  }, []);
  useEffect(() => {
    if (!duck.current || !st?.joints) return;
    duck.current.setJoints(st.joints);
    duck.current.setGravity(st.gravity);
  }, [st]);
  const shown = !failed && live && Array.isArray(st?.joints);
  return html`<canvas ref=${canvas} class="pose" style=${{ visibility: shown ? 'visible' : 'hidden' }} aria-label="Tư thế hiện tại của vịt"></canvas>`;
}

// ---------------- nút dừng ----------------

const typing = (el) => !!el && (el.isContentEditable || el.tagName === 'TEXTAREA' || el.tagName === 'INPUT');
const plainSpace = (e) => e.code === 'Space' && !e.ctrlKey && !e.altKey && !e.metaKey;

// Bấm được mỗi khi còn nối với Studio, kể cả khi số liệu đã cũ: lúc không rõ tình trạng vịt mới là lúc cần nút này nhất
function StopButton({ st, open }) {
  const [busy, setBusy] = useState(false), [err, setErr] = useState(null);
  const fire = useCallback(async () => {
    setBusy(true); setErr(null);
    const r = await link.cmd('relax', {}, 7000);
    setBusy(false);
    if (!r.ok) setErr(r.reason || r.error || 'Chưa gửi được lệnh');
  }, []);
  useEffect(() => {
    // chặn cả lúc nhả phím, nếu không trình duyệt sẽ "bấm" luôn nút đang được chọn
    const down = (e) => { if (!plainSpace(e) || typing(e.target)) return; e.preventDefault(); e.stopPropagation(); if (!e.repeat) fire(); };
    const up = (e) => { if (plainSpace(e) && !typing(e.target)) { e.preventDefault(); e.stopPropagation(); } };
    window.addEventListener('keydown', down, true); window.addEventListener('keyup', up, true);
    return () => { window.removeEventListener('keydown', down, true); window.removeEventListener('keyup', up, true); };
  }, [fire]);
  const done = st?.estop?.state === 'confirmed';
  const doubtful = st?.estop?.state === 'unavailable';      // robotd không nhận lệnh: vẫn cho bấm, nhưng nói thật
  useEffect(() => { if (done) setErr(null); }, [done]);
  return html`<div class="stop-wrap">
    ${err ? html`<span class="stop-err" role="alert">${err}</span>` : null}
    <button class=${`stop${done ? ' done' : doubtful ? ' doubtful' : ''}`} disabled=${!open} onClick=${(e) => { e.currentTarget.blur(); fire(); }}
      title="Thả lỏng cả 15 servo. Vịt sẽ mềm ra, nhớ đỡ nó.">${!open ? 'Mất kết nối' : busy ? 'Đang thả…' : done ? 'Đã thả lỏng' : doubtful ? 'Thả lỏng (có thể không được)' : 'Thả lỏng'}${
      open && !busy ? html`<kbd>Space</kbd>` : null}</button></div>`;
}

// ---------------- các ô thông tin ----------------

function Tile({ label, value, unit, note, kind, children }) {
  return html`<div class=${`tile${kind ? ` ${kind}` : ''}`}>
    <span class="label">${label}</span>
    <span class="value">${value}${unit ? html`<small>${unit}</small>` : null}</span>
    ${children}
    <span class="note">${note || ' '}</span></div>`;
}

function Tiles({ st, live, cam, tof }) {
  const off = { value: '—', note: !live ? 'Mất liên lạc' : st.posture === 'absent' ? 'Cần robotd chạy' : 'Chưa có số liệu' };
  // robotd tắt thì backend vẫn gửi số servo cũ: chỉ nhiệt độ bo mạch và tay cầm là không phụ thuộc robotd
  const all = live && st ? st : {}, s = all.posture === 'absent' ? {} : all;
  const b = s.battery || {}, sv = s.servos || {}, cpu = all.cpu || {}, pad = all.pad || {};
  const imu = IMU[s.imu?.status];
  const lost = isNum(sv.online) && sv.online < (sv.total ?? 15);
  const near = tof.state === 'ready' && isNum(tof.nearest_mm) ? distance(tof.nearest_mm) : null;
  return html`<section class="tiles" aria-label="Thông tin">
    <${Tile} label="Pin" ...${isNum(b.pct) ? { value: num(b.pct), unit: '%', note: `${num(b.volts, 2)} V`, kind: b.red ? 'bad' : b.warn ? 'warn' : null }
      : isNum(b.volts) ? { value: num(b.volts, 2), unit: 'V', note: 'Đang ước tính %' } : off}>
      ${isNum(b.pct) ? html`<span class="bar"><i style=${{ width: `${Math.max(0, Math.min(100, b.pct))}%` }}></i></span>` : null}<//>
    <${Tile} label="Servo" ...${isNum(sv.online) ? { value: sv.online, unit: `/ ${sv.total ?? 15}`, kind: lost ? 'bad' : null,
      note: lost ? `Mất: ${(sv.stale || []).join(', ')}` : sv.hottest ? html`Nóng nhất ${num(sv.hottest.c)} °C, <span>${sv.hottest.name}</span>` : '' } : off} />
    <${Tile} label="IMU" ...${imu ? { value: isNum(s.tilt_deg) ? `${num(s.tilt_deg)}°` : '—', unit: 'nghiêng', note: imu[0], kind: imu[1] } : off} />
    <${Tile} label="Camera" ...${cam.state === 'playing' ? { value: isNum(cam.fps) ? num(cam.fps) : '—', unit: 'fps', note: `${cam.width} × ${cam.height}` }
      : { value: '—', note: CAMERA[cam.state] || 'Chưa có hình', kind: cam.state === 'error' ? 'bad' : null }} />
    <${Tile} label="ToF" ...${tof.state === 'ready' ? near ? { value: near[0], unit: near[1], note: 'Vật gần nhất' } : { value: '—', note: 'Không có vật trong tầm đo' }
      : { value: '—', note: TOF[tof.state] || 'Không đọc được', kind: tof.state === 'error' ? 'bad' : null }} />
    <${Tile} label="Tay cầm" ...${pad.known ? { value: pad.connected ? 'Đã nối' : 'Chưa nối', note: pad.connected ? (pad.name || '') : 'Bật tay cầm để nối' } : off} />
    <${Tile} label="Nhiệt độ" ...${isNum(cpu.c) ? { value: num(cpu.c), unit: '°C', kind: cpu.throttled ? 'bad' : cpu.hot ? 'warn' : null,
      note: cpu.throttled ? 'Quá nóng, đã giảm xung' : cpu.hot ? 'Hơi nóng' : 'Bo mạch' } : off} />
  </section>`;
}

// ---------------- trang ----------------

const TABS = [['', 'Tổng quan'], ['move', 'Di chuyển'], ['action', 'Action'], ['servo', 'Servo'], ['diary', 'Nhật ký'], ['vosk', 'Vosk'], ['config', 'Config']];         // [phần sau dấu # trên thanh địa chỉ, tên]
const tabNow = () => { const t = location.hash.replace(/^#\/?/, ''); return TABS.some(([id]) => id === t) ? t : ''; };

function Login({ onDone }) {
  const [pw, setPw] = useState(''), [err, setErr] = useState(null), [busy, setBusy] = useState(false);
  const submit = async (e) => {
    e.preventDefault(); setBusy(true); setErr(null);
    let r; try { r = await login(pw); } catch { r = { error: 'Không nối được với vịt' }; }
    setBusy(false);
    if (r.ok) onDone(); else setErr(r.error);
  };
  return html`<form class="login" onSubmit=${submit}><h1>Đăng nhập</h1>
    <label>Mật khẩu Studio<input type="password" autocomplete="current-password" value=${pw} onInput=${(e) => setPw(e.target.value)} autoFocus /></label>
    ${err ? html`<p role="alert">${err}</p>` : null}<button disabled=${busy || !pw}>${busy ? 'Đang vào…' : 'Vào'}</button></form>`;
}

function Overview({ onAuth }) {
  const video = useRef(null);
  const [st, setSt] = useState(null), [at, setAt] = useState(0), [duck, setDuck] = useState(null);
  const [conn, setConn] = useState('connecting'), [now, setNow] = useState(performance.now());
  const [fitChoice, setFit] = useState(null), [tab, setTab] = useState(tabNow);
  const home = tab === '';
  const cam = useCamera(video, home), tof = useTof(home);
  // Hình dọc (xoay 90/270) mà phủ kín màn hình ngang thì mất khoảng 2/3 hình: mặc định hiện trọn
  const fit = fitChoice ?? [90, 270].includes(cam.metadata?.rotate);
  useEffect(() => {
    const off = link.on((m) => {
      if (m.t === '_status') { setConn(m.status); if (m.status === 'auth') onAuth(); }
      else if (m.t === 'hello') setDuck(m.duck);
      else if (m.t === 'state') { setSt(m); setAt(performance.now()); }
    });
    link.connect();
    const onHash = () => setTab(tabNow());
    window.addEventListener('hashchange', onHash);
    const tick = setInterval(() => setNow(performance.now()), 500);
    return () => { off(); clearInterval(tick); window.removeEventListener('hashchange', onHash); };
  }, []);
  const open = conn === 'open';
  const live = open && !!st && now - at < STALE_MS;
  const running = live && st.posture !== 'absent';
  const name = duck?.label || 'Microduck';
  useEffect(() => { document.title = name; }, [name]);
  return html`<main class="view">
    ${home ? html`<${CameraView} video=${video} cam=${cam} fit=${fit} />` : null}
    <header class="top">
      <div class="who"><i class=${running ? 'ok' : 'off'}></i><b>${name}</b>
        <span>${!open ? 'Đang nối lại…' : !live ? 'Chưa có số liệu' : POSTURE[st.posture] || 'Không rõ tư thế'}</span></div>
      <nav class="tabs" aria-label="Trang">${TABS.map(([id, text]) => html`<a key=${id} href=${`#/${id}`} aria-current=${id === tab ? 'page' : null}>${text}</a>`)}</nav>
      <div class="acts">
        ${home && cam.state === 'playing' ? html`<button class="glass" onClick=${() => setFit(!fit)}>${fit ? 'Phủ kín' : 'Hiện trọn hình'}</button>` : null}
        <${StopButton} st=${st} open=${open} /></div>
    </header>
    ${tab === 'config' ? html`<${Config} st=${st} live=${running} onAuth=${onAuth} />` : tab === 'diary' ? html`<${Diary} onAuth=${onAuth} />` : tab === 'vosk' ? html`<${Vosk} onAuth=${onAuth} />` : tab === 'action' ? html`<${Action} st=${st} live=${running} onAuth=${onAuth} />` : tab === 'move' ? html`<${Move} st=${st} live=${running} />` : tab === 'servo' ? html`<${Servos} st=${st} live=${running} onAuth=${onAuth} />` : html`
      <${Pose} st=${st} live=${running} />
      ${tof.state === 'ready' ? html`<${TofGrid} tof=${tof} />` : null}
      <${Tiles} st=${st} live=${live} cam=${cam} tof=${tof} />`}
  </main>`;
}

function App() {
  const [phase, setPhase] = useState('boot');
  useEffect(() => { session().then((r) => setPhase(r.status === 401 ? 'login' : 'ready')).catch(() => setPhase('ready')); }, []);
  if (phase === 'boot') return null;
  return phase === 'login' ? html`<${Login} onDone=${() => setPhase('ready')} />` : html`<${Overview} onAuth=${() => setPhase('login')} />`;
}

render(html`<${App} />`, document.getElementById('app'));
