// Tab Servo: xem 15 servo và chỉnh zero. Chỉ một lệnh tới motor: nút Giữ HOME (robot.init), để soi zero bằng mắt.
// Zero là một dòng zero_raw cho mỗi khớp trong file hiệu chỉnh của robotd (ghi qua /api/config, khóa servo.zero), không ghi vào servo.
// Góc lấy từ robot.state (đã tính zero và chiều, đúng số mà robotd dùng để điều khiển);
// nhiệt, điện áp, mất tín hiệu lấy từ bảng servo mà backend chỉ đẩy khi route là /servos.
import { html, useState, useEffect, useRef } from './vendor/preact-htm.module.js';
import { link, api } from './m/link.js';
import { Duck3D, JOINT_NAMES } from './duck3d.js';

// [khớp, ID, tên, min, max]. Giới hạn thật lấy từ file hiệu chỉnh trên vịt; số ở đây chỉ dùng khi chưa đọc được file.
// robotd không ra lệnh quá giới hạn này, nhưng khớp đang thả lỏng thì có thể bị đẩy quá.
const LEG = [['hip_yaw', 'Xoay hông'], ['hip_roll', 'Dang hông'], ['hip_pitch', 'Gập hông'], ['knee', 'Gối'], ['ankle', 'Cổ chân']];
const LIMIT = { left_hip_yaw: [-25, 30], right_hip_yaw: [-30, 25], left_hip_roll: [-22, 22], right_hip_roll: [-22, 22],
  neck_pitch: [-90, 60], head_yaw: [-170, 170], head_roll: [-25, 25], mouth: [-5, 30] };
const HEAD = [['neck_pitch', 'Cổ gập'], ['head_pitch', 'Đầu gập'], ['head_yaw', 'Đầu quay'], ['head_roll', 'Đầu nghiêng'], ['mouth', 'Mỏ']];
const ID = Object.fromEntries(JOINT_NAMES.map((n, i) => [n, [20, 21, 22, 23, 24, 30, 31, 32, 33, 34, 10, 11, 12, 13, 14][i]]));
const NAME = Object.fromEntries([...LEG.flatMap(([j, t]) => [[`left_${j}`, `${t} trái`], [`right_${j}`, `${t} phải`]]), ...HEAD]);
const toDeg = (rad) => (rad * 180) / Math.PI;
const limitOf = (joint, calib) => (isNum(calib?.min_rad) && isNum(calib?.max_rad) ? [toDeg(calib.min_rad), toDeg(calib.max_rad)] : LIMIT[joint] || [-90, 90]);

const SLACK_DEG = 1;                       // quá giới hạn ít hơn thế này thì coi là sai số đọc
const HOT_C = 50, TOO_HOT_C = 60;
const LOSS_WINDOW_MS = 60000, LOSS_WARN = 5; // mất từ 5 lần trong 60 giây; servo tốt gần như bằng 0 (robotd đọc 50 lần/giây)
const ROWS_STALE_MS = 3000;
const COUNTDOWN_S = 5, SAMPLE_MS = 2000, MIN_SAMPLES = 5, MAX_SPREAD = 8;      // chốt góc: trung bình 2 giây cuối, rung quá 0,7° thì bỏ
const BIG_SHIFT_DEG = 20;
const ZERO_POSE = JOINT_NAMES.map(() => 0);

const isNum = (v) => typeof v === 'number' && isFinite(v);
const num = (v, digits = 0) => (isNum(v) ? v.toFixed(digits).replace('.', ',').replace('-', '−') : '—');

// robotd chỉ đếm tổng số lần mất từ lúc nó chạy: giữ lại các mốc trong 60 giây để biết gần đây còn mất không
function recentLoss(marks, total, now) {
  if (!isNum(total)) return null;
  const last = marks[marks.length - 1];
  if (last && total < last[1]) marks.length = 0;            // robotd vừa chạy lại, đếm từ đầu
  if (!marks.length || total !== marks[marks.length - 1][1]) marks.push([now, total]);
  while (marks.length > 1 && marks[1][0] <= now - LOSS_WINDOW_MS) marks.shift();
  return total - marks[0][1];
}

// Servo đếm cả số vòng, còn robotd chỉ ra lệnh trong vòng đầu (0-4095). Đếm lố mà bật motor thì khớp sẽ quay ngược nguyên một vòng
const overTurn = (raw) => isNum(raw) && (raw < 0 || raw > 4095);

// Gộp hai nguồn thành một servo, kèm danh sách chỗ cần xem (nặng trước)
function servoOf(joint, rad, row, calib) {
  const deg = isNum(rad) ? toDeg(rad) : null, [min, max] = limitOf(joint, calib), issues = [];
  const lost = row ? row.fresh !== true : false, loss = row?.recent;
  if (lost) issues.push(['bad', 'không trả lời']);
  if (overTurn(row?.raw)) issues.push(['bad', 'đếm lố một vòng, đừng bật motor, tắt nguồn vịt rồi bật lại']);
  else if (isNum(deg) && (deg < min - SLACK_DEG || deg > max + SLACK_DEG)) issues.push(['bad', `${num(deg, 1)}°, quá giới hạn ${num(deg < min ? min : max)}°`]);
  if (isNum(row?.temp) && row.temp >= HOT_C) issues.push([row.temp >= TOO_HOT_C ? 'bad' : 'warn', `nóng ${num(row.temp)} °C`]);
  if (!lost && isNum(loss) && loss >= LOSS_WARN) issues.push(['warn', `mất tín hiệu ${loss} lần trong 1 phút qua`]);
  return { joint, id: ID[joint], name: NAME[joint], deg, min, max, row, lost, issues,
    kind: issues.some(([k]) => k === 'bad') ? 'bad' : issues.length ? 'warn' : '' };
}

// Thanh đi từ min tới max; vạch mờ là 0°. Quá giới hạn thì kim dừng ở mép và đổi màu đỏ
function Bar({ s }) {
  const at = (v) => `${(Math.min(1, Math.max(0, (v - s.min) / (s.max - s.min))) * 100).toFixed(1)}%`;
  return html`<span class="sv-bar"><u style=${{ left: at(0) }}></u>${isNum(s.deg) ? html`<i style=${{ left: at(s.deg) }}></i>` : null}</span>`;
}

function Cell({ s, pressed, onPick, label }) {
  const missed = s.row?.comm?.missed;
  return html`<button type="button" class=${`sv ${s.kind}`} aria-pressed=${pressed} onClick=${() => onPick(s.joint)}
    aria-label=${`${s.name}, ID ${s.id}, ${num(s.deg, 1)} độ`}>
    <span class="sv-top">${label ? html`<b>${label}</b>` : null}<em>${s.id}</em><strong>${num(s.deg, 1)}°</strong></span>
    <${Bar} s=${s} />
    <span class="sv-sub"><span>${num(s.min)}° … ${num(s.max)}°</span><span>${isNum(missed) && missed > 0 ? `mất ${missed} · ` : ''}${num(s.row?.temp)} °C</span></span></button>`;
}

function Duck({ joints, picked, onPick }) {
  const canvas = useRef(null), duck = useRef(null), pick = useRef(onPick), [ready, setReady] = useState(false), [failed, setFailed] = useState(false);
  pick.current = onPick;
  useEffect(() => {
    let d;
    try {
      d = duck.current = new Duck3D(canvas.current, { view: 'front34', centerX: 0.5, centerY: 0.5, fill: 0.8 });
      d.onPick = (j) => pick.current(j);
      d.load('model/').then(() => setReady(true)).catch(() => setFailed(true));
    } catch { setFailed(true); }
    return () => d?.dispose();
  }, []);
  useEffect(() => { if (ready && joints) duck.current.setJoints(joints); }, [ready, joints]);
  useEffect(() => { if (ready) duck.current.select(picked, '#38BDF8'); }, [ready, picked]);
  return html`<canvas ref=${canvas} class="sv-duck" aria-label="Vịt 3D, bấm vào khớp để chọn servo"></canvas>
    ${failed ? html`<p class="sv-hint">Trình duyệt không vẽ được hình 3D.</p>` : null}`;
}

function Detail({ s }) {
  if (!s) return html`<p class="sv-hint">Bấm vào một khớp trên vịt hoặc một ô bên phải để xem chi tiết. Kéo để xoay vịt.</p>`;
  const r = s.row || {};
  const facts = [['Góc', `${num(s.deg, 1)}°`], ['Giới hạn', `${num(s.min)}° … ${num(s.max)}°`], ['Nhiệt độ', `${num(r.temp)} °C`], ['Điện áp', `${num(r.volt, 1)} V`],
    ['Tải', num(r.load)], ['Số đọc thô', num(r.raw)], ['Mất tín hiệu', isNum(r.comm?.missed) ? `${r.comm.missed} lần từ lúc bật` : '—'],
    ['Gần đây', isNum(r.recent) ? `${r.recent} lần trong 1 phút qua` : '—']];
  return html`<section class="sv-detail" aria-live="off"><h2>${s.name} <em>${s.id}</em></h2>
    ${s.issues.map(([k, text]) => html`<p key=${text} class=${k}>${text[0].toUpperCase() + text.slice(1)}</p>`)}
    <dl>${facts.map(([k, v]) => html`<div key=${k}><dt>${k}</dt><dd>${v}</dd></div>`)}</dl></section>`;
}

// Chốt góc: trung bình các số đọc trong 2 giây cuối. Trả về [số đếm, lỗi]
function steady(samples = [], now) {
  const raws = samples.filter(([at]) => at > now - SAMPLE_MS).map(([, raw]) => raw);
  if (raws.length < MIN_SAMPLES) return [null, 'đọc chưa đủ số liệu'];
  if (raws.some(overTurn)) return [null, 'đếm lố một vòng, tắt bật nguồn vịt trước'];
  if (Math.max(...raws) - Math.min(...raws) > MAX_SPREAD) return [null, 'đang rung hoặc chưa giữ yên'];
  return [Math.round(raws.reduce((a, b) => a + b, 0) / raws.length), null];
}

function Zero({ chosen, setChosen, calib, undo, samples, limp, busy, error, onSave, onClose }) {
  const [left, setLeft] = useState(null), [shot, setShot] = useState(null);
  useEffect(() => {
    if (left === null) return undefined;
    if (left > 0) { const t = setTimeout(() => setLeft(left - 1), 1000); return () => clearTimeout(t); }
    const now = performance.now();
    setShot(chosen.map((joint) => {
      const [raw, fail] = steady(samples.current[ID[joint]], now), c = calib[joint];
      return { joint, raw, fail, shift: raw === null ? null : ((raw - c.zero_raw) * c.direction * 360) / 4096 };
    }));
    setLeft(null);
    return undefined;
  }, [left]);
  useEffect(() => setShot(null), [chosen]);            // đổi danh sách khớp thì phải chốt lại
  const good = (shot || []).filter((x) => x.raw !== null), undoNames = Object.keys(undo);
  const save = (value) => { setShot(null); onSave(value); };
  return html`<section class="sv-detail sv-zero" aria-label="Chỉnh zero"><h2>Chỉnh zero</h2>
    ${error ? html`<p class="bad" role="alert">${error}</p>` : null}
    ${!limp ? html`<p class="warn">Motor đang bật. Đặt vịt nằm xuống, bấm Thả lỏng rồi mới chỉnh được.</p>` : null}
    ${shot ? html`<ul>${shot.map((x) => html`<li key=${x.joint} class=${x.fail ? 'bad' : Math.abs(x.shift) > BIG_SHIFT_DEG ? 'warn' : ''}>
        <span>${NAME[x.joint]} <em>${ID[x.joint]}</em></span><b>${x.fail || `${num(x.shift, 1)}° thành 0°`}</b></li>`)}</ul>
      ${good.some((x) => Math.abs(x.shift) > BIG_SHIFT_DEG) ? html`<p class="warn">Có khớp lệch hơn ${BIG_SHIFT_DEG}°. Nhìn kỹ xem đã đặt đúng như hình chưa.</p>` : null}
      <div class="sv-acts"><button type="button" class="go" disabled=${!good.length || !limp || busy} onClick=${() => save(Object.fromEntries(good.map((x) => [x.joint, x.raw])))}>Ghi ${good.length} zero</button>
        <button type="button" onClick=${() => setShot(null)}>Làm lại</button></div>`
    : html`<ol><li>Đặt khớp giống hình trên: chân duỗi thẳng, bàn chân vuông góc, đầu nhìn thẳng, mỏ khép.</li>
        <li>Bấm vào ô của những khớp đã đặt đúng. Làm từng khớp một cũng được.</li>
        <li>Bấm chốt góc rồi giữ yên vịt trong ${COUNTDOWN_S} giây.</li></ol>
      <div class="sv-acts"><button type="button" class="go" disabled=${!chosen.length || !limp || busy || left !== null} onClick=${() => setLeft(COUNTDOWN_S)}>${
        left !== null ? `Giữ yên… ${left}` : chosen.length ? `Chốt góc ${chosen.length} khớp` : 'Chưa chọn khớp nào'}</button>
        <button type="button" disabled=${left !== null} onClick=${() => setChosen(chosen.length === JOINT_NAMES.length ? [] : [...JOINT_NAMES])}>${chosen.length === JOINT_NAMES.length ? 'Bỏ chọn' : 'Chọn cả 15'}</button>
        <button type="button" onClick=${onClose}>Đóng</button></div>
      ${undoNames.length ? html`<button type="button" class="sv-undo" disabled=${!limp || busy || left !== null} title=${undoNames.map((n) => NAME[n]).join(', ')}
        onClick=${() => save('undo')}>Hoàn tác lần ghi trước (${undoNames.length} khớp)</button>` : null}`}
  </section>`;
}

const WRITING = 'Đang ghi zero và khởi động lại robotd, khoảng vài giây…';

export function Servos({ st, live, onAuth }) {
  const [table, setTable] = useState(null), [picked, setPicked] = useState(null), samples = useRef({});
  const [zero, setZero] = useState({ joints: {}, undo: {} }), [chosen, setChosen] = useState(null);       // chosen khác null: đang chỉnh zero
  const [busy, setBusy] = useState(false), [error, setError] = useState(null);
  const answer = (r) => { if (r.status === 401) onAuth(); else if (r.ok) setZero(r.values['servo.zero']); else setError(r.error || 'Chưa ghi được.'); return r.ok; };
  useEffect(() => {
    const marks = {};
    const off = link.on((m) => {
      if (m.t !== 'servo') return;
      const at = performance.now(), rows = m.rows || [];
      setTable({ at, rows: Object.fromEntries(rows.map((r) => [r.id, { ...r, recent: recentLoss(marks[r.id] ||= [], r.comm?.missed, at) }])) });
      for (const r of rows) if (r.fresh && Number.isInteger(r.raw)) samples.current[r.id] = [...(samples.current[r.id] || []).filter(([t]) => t > at - SAMPLE_MS), [at, r.raw]];
    });
    link.setRoute('/servos');              // chỉ là địa chỉ để backend biết cần đẩy bảng servo, không giành đường servo của robotd
    api('/api/config', undefined, 15000).then(answer).catch(() => {});
    return () => { off(); link.setRoute('/'); };
  }, []);
  const save = async (value) => {
    setBusy(true); setError(null);
    let r;
    try { r = await api('/api/config', { key: 'servo.zero', value }, 130000); } catch { r = { error: 'Mất kết nối khi đang ghi, hãy tải lại trang để xem đã ghi chưa.' }; }
    samples.current = {};
    if (answer(r)) setChosen([]);
    setBusy(false);
  };
  // Giữ HOME để soi zero bằng mắt: robot.init qua Studio (pad.op stand), giống nút Start của tay cầm. Thả lỏng bằng nút đỏ hoặc Space.
  const holdHome = async () => {
    if (!window.confirm('Vịt sẽ bật lực và giữ các khớp ở tư thế HOME (không giữ thăng bằng).\nCầm vịt lơ lửng trên tay rồi bấm OK.')) return;
    setBusy(true); setError(null);
    const r = await link.cmd('pad.op', { op: 'stand' }, 25000);
    setBusy(false);
    if (r.ok === false) setError(r.reason || r.error || 'Vịt không nhận lệnh');
  };
  if (!live || !Array.isArray(st?.joints)) return html`<section class="servos"><p class="panel-wait" role="status">${
    busy ? WRITING : !live ? 'Chưa có số liệu. Servo chỉ xem được khi robotd chạy.' : 'Đang chờ góc của các khớp…'}</p></section>`;

  const zeroing = chosen !== null, calibrated = JOINT_NAMES.every((j) => isNum(zero.joints[j]?.zero_raw));
  const rows = table && performance.now() - table.at < ROWS_STALE_MS ? table.rows : {};
  const all = Object.fromEntries(JOINT_NAMES.map((joint, i) => [joint, servoOf(joint, st.joints[i], rows[ID[joint]], zero.joints[joint])]));
  const bad = Object.values(all).filter((s) => s.issues.length).sort((a, b) => (a.kind === 'bad' ? 0 : 1) - (b.kind === 'bad' ? 0 : 1));
  const pick = (joint) => {
    setPicked(picked === joint && !zeroing ? null : joint);
    if (zeroing) setChosen(chosen.includes(joint) ? chosen.filter((j) => j !== joint) : [...chosen, joint]);
  };
  const cell = (joint, label) => html`<${Cell} s=${all[joint]} label=${label} pressed=${zeroing ? chosen.includes(joint) : picked === joint} onPick=${pick} />`;
  return html`<section class="servos" aria-label="Servo">
    <div class="sv-left"><${Duck} joints=${zeroing ? ZERO_POSE : st.joints} picked=${picked} onPick=${pick} />
      ${busy ? html`<p class="sv-hint" role="status">${WRITING}</p>` : zeroing ? html`<${Zero} chosen=${chosen} setChosen=${setChosen} calib=${zero.joints} undo=${zero.undo} samples=${samples}
        limp=${st.posture === 'limp'} busy=${busy} error=${error} onSave=${save} onClose=${() => { setChosen(null); setError(null); }} />` : html`<${Detail} s=${picked && all[picked]} />`}</div>
    <div class="sv-right">
      <div class="sv-issues"><div role="status">${bad.length > 8 ? html`<b class="bad">${bad.length} servo có vấn đề, xem các ô đỏ và vàng</b>` : bad.length ? html`<b>${bad.length} servo cần xem</b>${bad.map((s) => html`<button type="button" key=${s.joint} class=${s.kind}
        onClick=${() => !zeroing && setPicked(s.joint)}>${s.name} <em>${s.id}</em> ${s.issues.map(([, t]) => t).join(', ')}</button>`)}` : html`<b class="ok">Cả 15 servo bình thường</b>`}</div>
        ${zeroing ? null : html`<span class="sv-tools">${st.posture === 'limp' ? html`<button type="button" class="glass" disabled=${busy}
          title="Bật lực và giữ mọi khớp ở góc HOME, không chạy thăng bằng. Cầm vịt lơ lửng trên tay trước khi bấm."
          onClick=${holdHome}>Giữ HOME</button>` : st.posture === 'holding' ? html`<span class="sv-hold">Đang giữ HOME · nhìn xem chân có đối xứng không</span>` : null}
          ${error && !busy ? html`<span class="sv-hold bad" role="alert">${error}</span>` : null}
          <button type="button" class="glass" disabled=${!calibrated} onClick=${() => { setPicked(null); setChosen([]); }}>Chỉnh zero</button></span>`}</div>
      <div class="sv-legs"><h2></h2><h2>Chân trái</h2><h2>Chân phải</h2><h2 title="Hai chân đặt đối xứng thì số này gần 0">Lệch</h2>
        ${LEG.map(([j, text]) => {
          const l = all[`left_${j}`], r = all[`right_${j}`];       // hai chân đối xứng thì góc trái dấu nhau
          return html`<b key=${j}>${text}</b>${cell(`left_${j}`)}${cell(`right_${j}`)}<span class="sv-diff">${isNum(l.deg) && isNum(r.deg) ? `${num(Math.abs(l.deg + r.deg), 1)}°` : '—'}</span>`;
        })}</div>
      <p class="panel-note">Cột Lệch chỉ có ý nghĩa khi hai chân đang đặt đối xứng.</p>
      <h2>Đầu và mỏ</h2>
      <div class="sv-head">${HEAD.map(([j, text]) => cell(j, text))}</div>
    </div>
  </section>`;
}
