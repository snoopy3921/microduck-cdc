// Trang chính. Tab Tổng quan: camera ở giữa, Follow và hành động bên trái, lái bên phải; số liệu thu trong nút trạng thái, bấm thì mở.
// ToF chỉ mở khi bảng trạng thái đang mở. Điện thoại (dưới 900 px): xếp một cột và cuộn, nút Thả lỏng dính trên cùng. Các tab khác không mở ToF;
// camera thì giữ thêm CAMERA_LINGER_MS sau khi rời Tổng quan, vì mediad tắt hẳn cảm biến khi không còn ai xem và bật lại mất 1-2 s.
//
// Backend là duck-web (Rust, firmware/duck-web): trạng thái và lệnh qua /ws (link.js), 10 lần/giây.
// Vịt 3D vẽ bằng duck3d.js.
// Các trang cũ vẫn mở được ở old.html.
import { html, render, useState, useEffect, useRef, useCallback } from './vendor/preact-htm.module.js';
import { link, api, session, login } from './link.js';
import { Duck3D } from './duck3d.js';
import { Config } from './config.js';
import { Servos } from './servos.js';
import { Action, QuickActions } from './action.js';
import { Follow } from './follow.js';
import { Move } from './move.js';
import { Diary } from './diary.js';
import { Vosk } from './vosk.js';
import { startCamera } from './camera.js';

const STALE_MS = 3000;          // quá 3 giây không có dữ liệu mới: coi như mất liên lạc
const CAMERA_RETRY_MS = 4000;
const CAMERA_LINGER_MS = 60000;

const POSTURE = {
  absent: 'robotd chưa chạy', starting: 'Đang khởi động', commissioning: 'Chế độ hiệu chuẩn', limp: 'Đang thả lỏng',
  homing: 'Đang đứng lên', holding: 'Đang đứng', policy: 'Đang giữ thăng bằng', walking: 'Đang đi', sitting: 'Đang ngồi',
  servo_session: 'Đang chỉnh servo', skill: 'Đang làm động tác',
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

// on = false (đang ở tab khác hoặc tab trình duyệt bị ẩn): ngắt hẳn luồng hình, không chỉ giấu đi.
// Mất hình thì 4 s sau thử lại; camera đang tắt thì 10 s sau xem lại.
// video: the <video> element itself (state, not a ref), so a re-mounted element gets the stream again
function useCamera(video, on) {
  const [cam, setCam] = useState({ state: 'loading' });
  const [visible, setVisible] = useState(!document.hidden);
  useEffect(() => {
    const v = () => setVisible(!document.hidden);
    document.addEventListener('visibilitychange', v);
    return () => document.removeEventListener('visibilitychange', v);
  }, []);
  useEffect(() => {
    if (!on || !visible || !video) { setCam({ state: on ? 'hidden' : 'stopped' }); return undefined; }
    let stop = null, retry = null, alive = true;
    const go = () => {
      stop = startCamera(video, (s) => {
        if (!alive) return;
        setCam(s);
        if (s.state === 'error' || s.state === 'off') { stop?.(); retry = setTimeout(go, s.state === 'off' ? 10000 : CAMERA_RETRY_MS); }
      });
    };
    go();
    return () => { alive = false; clearTimeout(retry); stop?.(); };
  }, [on, visible, video]);
  return cam;
}

function CameraView({ video, cam, fit, hidden, onFit }) {
  const rotate = cam.metadata?.rotate || 0;      // góc do mediad báo: đặt bằng deploy/camera.sh, không sửa ở đây
  const sideways = rotate === 90 || rotate === 270;
  return html`<div class="cam" hidden=${hidden}>
    <video ref=${video} muted playsInline autoPlay aria-label="Hình từ camera của vịt" class=${cam.state === 'playing' ? 'on' : ''}
      style=${{ objectFit: fit ? 'contain' : 'cover', width: sideways ? '100cqh' : '100cqw', height: sideways ? '100cqw' : '100cqh',
        transform: `translate(-50%, -50%) rotate(${rotate}deg)` }}></video>
    ${cam.state === 'playing' ? html`<${CameraBoxes} detections=${cam.detections} fit=${fit} />` : null}
    ${cam.state !== 'playing' ? html`<div class="cam-empty" role="status">
      <b>${CAMERA[cam.state] || 'Chưa có hình'}</b>${cam.error ? html`<span>${cam.error}</span>` : null}</div>`
      : html`<button type="button" class="glass cam-fit" onClick=${onFit}>${fit ? 'Phủ kín' : 'Hiện trọn hình'}</button>`}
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

// detectd's rate and time a look, while its boxes are fresh: " · nhận diện 30/s, 17 ms"
function looks(cam) {
  const d = cam.detections?.detect;
  if (!d || performance.now() - d.at > BOX_TIMEOUT_MS || !isNum(d.hz)) return '';
  return ` · nhận diện ${num(d.hz)}/s${isNum(d.took) ? `, ${num(d.took)} ms` : ''}`;
}

// ---------------- ToF ----------------

// ToF: duck-web đọc tofd chỉ khi có trang xin ({ tof: true }), gửi từng khung 8 × 8 qua /ws
function useTof(on) {
  const [tof, setTof] = useState({ state: 'loading' });
  useEffect(() => {
    if (!on) { setTof({ state: 'hidden' }); return undefined; }
    setTof({ state: 'loading' });
    let last = 0;
    const off = link.on((m) => {
      if (m.t !== 'tof') return;
      if (!Array.isArray(m.zones)) { setTof({ state: 'waiting' }); return; }
      last = performance.now();
      setTof({ state: 'ready', zones: m.zones, nearest_mm: m.nearest_mm });
    });
    const stale = setInterval(() => { if (last && performance.now() - last > 3000) setTof((t) => (t.state === 'ready' ? { state: 'stale' } : t)); }, 1000);
    link.watch({ tof: true });
    return () => { off(); clearInterval(stale); link.watch({ tof: false }); };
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
      open && !busy ? html`<kbd class="keys-only">Space</kbd>` : null}</button></div>`;
}

// ---------------- nút trạng thái ----------------

// Mỗi số liệu một ô; `alert` là câu ngắn hiện ngay trên nút khi số liệu đó có vấn đề
function stats({ st, live, cam, tof }) {
  const off = { value: '—', note: !live ? 'Mất liên lạc' : st.posture === 'absent' ? 'Cần robotd chạy' : 'Chưa có số liệu' };
  // robotd tắt thì backend vẫn gửi số servo cũ: chỉ nhiệt độ bo mạch là không phụ thuộc robotd
  const all = live && st ? st : {}, s = all.posture === 'absent' ? {} : all;
  const b = s.battery || {}, sv = s.servos || {}, cpu = all.cpu || {};
  const imu = IMU[s.imu?.status];
  const lost = isNum(sv.online) && sv.online < (sv.total ?? 15);
  const near = tof.state === 'ready' && isNum(tof.nearest_mm) ? distance(tof.nearest_mm) : null;
  return [
    { label: 'Pin', ...(isNum(b.pct) ? { value: num(b.pct), unit: '%', note: `${num(b.volts, 2)} V`, kind: b.red ? 'bad' : b.warn ? 'warn' : null, alert: `Pin yếu ${num(b.pct)}%` }
      : isNum(b.volts) ? { value: num(b.volts, 2), unit: 'V', note: 'Đang ước tính %' } : off) },
    { label: 'Nhiệt độ', ...(isNum(cpu.c) ? { value: num(cpu.c), unit: '°C', kind: cpu.throttled ? 'bad' : cpu.hot ? 'warn' : null, alert: `Nóng ${num(cpu.c)} °C`,
      note: cpu.throttled ? 'Quá nóng, đã giảm xung' : cpu.hot ? 'Hơi nóng' : 'Bo mạch' } : off) },
    { label: 'Servo', ...(isNum(sv.online) ? { value: sv.online, unit: `/ ${sv.total ?? 15}`, kind: lost ? 'bad' : null, alert: `Mất ${(sv.total ?? 15) - sv.online} servo`,
      note: lost ? `Mất: ${(sv.stale || []).join(', ')}` : sv.hottest ? `Nóng nhất ${num(sv.hottest.c)} °C, ${sv.hottest.name}` : '' } : off) },
    { label: 'IMU', ...(imu ? { value: isNum(s.tilt_deg) ? `${num(s.tilt_deg)}°` : '—', unit: 'nghiêng', note: imu[0], kind: imu[1], alert: `IMU: ${imu[0].toLowerCase()}` } : off) },
    { label: 'Camera', ...(cam.state === 'playing' ? { value: isNum(cam.fps) ? num(cam.fps) : '—', unit: 'fps', note: `${cam.width} × ${cam.height}${looks(cam)}` }
      : { value: '—', note: CAMERA[cam.state] || 'Chưa có hình', kind: cam.state === 'error' ? 'bad' : null, alert: 'Camera mất hình' }) },
    { label: 'ToF', ...(tof.state === 'ready' ? near ? { value: near[0], unit: near[1], note: 'Vật gần nhất' } : { value: '—', note: 'Không có vật trong tầm đo' }
      : { value: '—', note: TOF[tof.state] || 'Không đọc được', kind: tof.state === 'error' ? 'bad' : null, alert: 'ToF không đọc được' }) },
  ];
}

// Trên nút: bình thường là pin và nhiệt độ; có chuyện thì là chuyện nặng nhất
function summary(list) {
  const wrong = [...list.filter((x) => x.kind === 'bad'), ...list.filter((x) => x.kind === 'warn')];
  if (wrong.length) return { kind: wrong[0].kind, text: `${wrong[0].alert}${wrong.length > 1 ? ` +${wrong.length - 1}` : ''}` };
  const [pin, temp] = list;
  return { text: [pin.unit && `Pin ${pin.value}${pin.unit === '%' ? '%' : ` ${pin.unit}`}`, temp.unit && `${temp.value} ${temp.unit}`].filter(Boolean).join(' · ') };
}

function StatusButton({ name, posture, running, sum, open, onToggle }) {
  return html`<button type="button" class=${`who${sum.kind ? ` ${sum.kind}` : ''}`} aria-expanded=${open} aria-controls="status" title="Trạng thái của vịt" onClick=${onToggle}>
    <i class=${sum.kind || (running ? 'ok' : 'off')}></i><b>${name}</b><span class=${sum.text ? 'who-posture' : ''}>${posture}</span>
    ${sum.text ? html`<strong>${sum.text}</strong>` : null}
    <svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true"><path d=${open ? 'M3 10.5L8 5.5L13 10.5' : 'M3 5.5L8 10.5L13 5.5'} /></svg></button>`;
}

function StatusPanel({ list, st, running, tof }) {
  return html`<section class="status" id="status" aria-label="Trạng thái">
    <div class="status-list">${list.map((x) => html`<div key=${x.label} class=${`stat${x.kind ? ` ${x.kind}` : ''}`}>
      <span>${x.label}</span><b>${x.value}${x.unit ? html`<small>${x.unit}</small>` : null}</b><em>${x.note}</em></div>`)}</div>
    <div class="status-pics">
      ${running ? html`<figure><${Pose} st=${st} live=${running} /><figcaption>Tư thế</figcaption></figure>` : null}
      ${tof.state === 'ready' ? html`<figure><${TofGrid} tof=${tof} /><figcaption>Bản đồ ToF</figcaption></figure>` : null}
    </div>
  </section>`;
}

// ---------------- trang ----------------

const TABS = [['', 'Tổng quan'], ['action', 'Action'], ['servo', 'Servo'], ['diary', 'Nhật ký'], ['vosk', 'Vosk'], ['config', 'Config']];         // [phần sau dấu # trên thanh địa chỉ, tên]
const tabNow = () => { const t = location.hash.replace(/^#\/?/, ''); return TABS.some(([id]) => id === t) ? t : ''; };

// Điện thoại cầm dọc; cùng mốc 900 px với overview.css. Nằm ngang thì ô hình bè ra, phủ kín lại mất nhiều
const SMALL = window.matchMedia('(max-width: 900px) and (orientation: portrait)');
function useSmall() {
  const [small, setSmall] = useState(SMALL.matches);
  useEffect(() => { const f = () => setSmall(SMALL.matches); SMALL.addEventListener('change', f); return () => SMALL.removeEventListener('change', f); }, []);
  return small;
}
const UP = ['policy', 'walking', 'skill'];

function Login({ onDone }) {
  const [pw, setPw] = useState(''), [err, setErr] = useState(null), [busy, setBusy] = useState(false);
  const submit = async (e) => {
    e.preventDefault(); setBusy(true); setErr(null);
    let r; try { r = await login(pw); } catch { r = { error: 'Không nối được với vịt' }; }
    setBusy(false);
    if (r.ok) onDone(); else setErr(r.error);
  };
  return html`<form class="login" onSubmit=${submit}><h1>Đăng nhập</h1>
    <label>Mật khẩu<input type="password" autocomplete="current-password" value=${pw} onInput=${(e) => setPw(e.target.value)} autoFocus /></label>
    ${err ? html`<p role="alert">${err}</p>` : null}<button disabled=${busy || !pw}>${busy ? 'Đang vào…' : 'Vào'}</button></form>`;
}

function Overview({ onAuth }) {
  const [video, setVideo] = useState(null);
  const [st, setSt] = useState(null), [at, setAt] = useState(0), [duck, setDuck] = useState(null);
  const [conn, setConn] = useState('connecting'), [now, setNow] = useState(performance.now());
  const [fitChoice, setFit] = useState(null), [tab, setTab] = useState(tabNow);
  const [details, setDetails] = useState(false), [manual, setManual] = useState(false);
  const home = tab === '';
  // rời Tổng quan: camera còn chạy CAMERA_LINGER_MS (hình ẩn đi), quay lại trong lúc đó là có hình ngay
  const [camOn, setCamOn] = useState(home);
  useEffect(() => {
    if (home) { setCamOn(true); return undefined; }
    const t = setTimeout(() => setCamOn(false), CAMERA_LINGER_MS);
    return () => clearTimeout(t);
  }, [home]);
  const cam = useCamera(video, home || camOn), tof = useTof(home && details), small = useSmall();
  // Hình dọc (xoay 90/270) mà phủ kín màn hình ngang thì mất khoảng 2/3 hình: mặc định hiện trọn.
  // Ô hình trên điện thoại gần vuông, phủ kín chỉ mất một ít trên dưới mà hình to hơn hẳn
  const fit = fitChoice ?? (!small && [90, 270].includes(cam.metadata?.rotate));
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
  const list = stats({ st, live, cam: home || camOn ? cam : { state: 'stopped' }, tof });
  const up = running && UP.includes(st.posture), pad = live && st.pad?.known ? (st.pad.connected ? `Tay cầm: ${st.pad.name || 'đã nối'}` : 'Tay cầm: chưa nối') : '';
  const posture = !open ? 'Đang nối lại…' : !live ? 'Chưa có số liệu' : POSTURE[st.posture] || 'Không rõ tư thế';
  const toggleDetails = () => { if (home) setDetails(!details); else { setDetails(true); location.hash = '#/'; } };
  return html`<main class=${`view${home ? ' home' : ''}`}>
    ${home || camOn ? html`<${CameraView} video=${setVideo} cam=${cam} fit=${fit} hidden=${!home} onFit=${() => setFit(!fit)} />` : null}
    <header class="top">
      <${StatusButton} name=${name} posture=${posture} running=${running} sum=${live ? summary(list) : {}} open=${home && details} onToggle=${toggleDetails} />
      <nav class="tabs" aria-label="Trang">${TABS.map(([id, text]) => html`<a key=${id} href=${`#/${id}`} aria-current=${id === tab ? 'page' : null}>${text}</a>`)}</nav>
      <${StopButton} st=${st} open=${open} />
    </header>
    ${tab === 'config' ? html`<${Config} st=${st} live=${running} onAuth=${onAuth} />` : tab === 'diary' ? html`<${Diary} onAuth=${onAuth} />` : tab === 'vosk' ? html`<${Vosk} onAuth=${onAuth} />` : tab === 'action' ? html`<${Action} st=${st} live=${running} onAuth=${onAuth} />` : tab === 'servo' ? html`<${Servos} st=${st} live=${running} onAuth=${onAuth} />` : html`
      ${details ? html`<${StatusPanel} list=${list} st=${st} running=${running} tof=${tof} />` : null}
      <div class="drive"><${Move} st=${st} live=${running} pad=${pad} onDrive=${setManual} /></div>
      <div class="quick">
        <${Follow} st=${st} live=${running} up=${up} manual=${manual} camera=${cam.state} onAuth=${onAuth} />
        <${QuickActions} st=${st} live=${running} /></div>`}
  </main>`;
}

function App() {
  const [phase, setPhase] = useState('boot');
  useEffect(() => { session().then((r) => setPhase(r.status === 401 ? 'login' : 'ready')).catch(() => setPhase('ready')); }, []);
  if (phase === 'boot') return null;
  return phase === 'login' ? html`<${Login} onDone=${() => setPhase('ready')} />` : html`<${Overview} onAuth=${() => setPhase('login')} />`;
}

render(html`<${App} />`, document.getElementById('app'));
