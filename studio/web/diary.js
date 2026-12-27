// Tab Nhật ký: những gì vịt đã làm, mỗi lần bật máy một file (diary/diary.py ghi xuống thẻ nhớ, /api/diary đọc).
// Bên trái: các lần bật máy, lần nào mất điện đột ngột thì đỏ. Bên phải: đồ thị áp pin và độ nghiêng theo thời gian,
// rồi danh sách sự kiện (policy, ngã, thả lỏng, robotd) và cảnh báo/lỗi trong journal.
import { html, useState, useEffect, useRef } from './vendor/preact-htm.module.js';
import { api } from './m/link.js';

const pad2 = (n) => String(n).padStart(2, '0');
const clock = (w) => { if (!w) return '—'; const d = new Date(w * 1000); return `${pad2(d.getHours())}:${pad2(d.getMinutes())}:${pad2(d.getSeconds())}`; };
const day = (w) => { if (!w) return '—'; const d = new Date(w * 1000); return `${pad2(d.getDate())}/${pad2(d.getMonth() + 1)} ${pad2(d.getHours())}:${pad2(d.getMinutes())}`; };
const span = (s) => s == null ? '' : s < 90 ? `${Math.round(s)} giây` : s < 5400 ? `${Math.round(s / 60)} phút` : `${(s / 3600).toFixed(1)} giờ`;
const ENDED = { running: ['Đang chạy', 'ok'], stop: ['Tắt bình thường', ''], cut: ['Mất điện đột ngột', 'bad'] };
const FILTERS = [['e', 'Sự kiện'], ['warn', 'Cảnh báo'], ['err', 'Lỗi']];

function says(r) {
  if (r.k === 'boot') return ['Bật máy, bắt đầu ghi', 'e'];
  if (r.k === 'stop') return ['Dừng ghi: tắt máy bình thường hoặc dừng tay', 'e'];
  if (r.k === 'cut') return [`Mất điện đột ngột. Dòng cuối ghi được: áp pin ${r.v ?? '—'} V, policy ${r.p || 'không có'}`, 'err'];
  if (r.first) {
    const now = r.what === 'policy' ? `policy ${r.to || 'không có'}` : r.what === 'limp' ? (r.to ? 'servo thả lỏng' : 'servo có lực') : r.to ? `đang ngã (nghiêng ${r.tilt ?? '—'}°)` : 'đang đứng';
    return [`Lúc bắt đầu ghi: ${now}`, 'e'];
  }
  if (r.k === 'j') return [`${r.unit}: ${r.msg}`, r.prio <= 3 ? 'err' : 'warn'];
  if (r.what === 'policy') return [`Policy: ${r.from || 'không có'} → ${r.to || 'không có'}`, 'e'];
  if (r.what === 'limp') return [r.to ? 'Servo thả lỏng' : 'Servo bật lực', 'e'];
  if (r.what === 'fallen') return [r.to ? `Ngã (nghiêng ${r.tilt ?? '—'}°)` : `Hết ngã (nghiêng ${r.tilt ?? '—'}°)`, r.to ? 'warn' : 'e'];
  if (r.what === 'robotd') return [r.to === 'down' ? 'Mất kết nối robotd' : 'robotd chạy lại', r.to === 'down' ? 'err' : 'e'];
  return [JSON.stringify(r), 'e'];
}

// Gom về ~W điểm: áp lấy giá trị thấp nhất mỗi khúc (thấy được lúc sụt áp), nghiêng lấy cao nhất. Ngắt nét khi mất số liệu.
function series(rows, key, pick, t0, t1, W) {
  const out = []; let bucket = -1, val = null, last = null;
  const flush = () => { if (val != null) out.push([bucket, val]); };
  for (const r of rows) {
    if (r.k !== 's') continue;
    const b = Math.floor(((r.up - t0) / Math.max(1, t1 - t0)) * W);
    if (b !== bucket) { flush(); if (last != null && r.up - last > 5) out.push(null); bucket = b; val = null; }
    if (r[key] == null) { if (val == null) out.push(null); continue; }
    val = val == null ? r[key] : pick(val, r[key]); last = r.up;
  }
  flush();
  return out;
}
const path = (pts, y) => { let d = '', pen = false; for (const p of pts) { if (!p) { pen = false; continue; } d += `${pen ? 'L' : 'M'}${p[0]},${y(p[1]).toFixed(1)}`; pen = true; } return d; };

function Chart({ rows, marks }) {
  const W = 1000, H = 220, box = useRef(null), [at, setAt] = useState(null);
  const s = rows.filter((r) => r.k === 's');
  if (s.length < 2) return html`<p class="panel-note">Chưa đủ số liệu để vẽ.</p>`;
  const t0 = s[0].up, t1 = s[s.length - 1].up;
  const volts = s.map((r) => r.v).filter((v) => v != null);
  const vlo = Math.min(6.5, ...volts), vhi = Math.max(8.4, ...volts);
  const yv = (v) => H - 8 - ((v - vlo) / (vhi - vlo)) * (H - 16), yt = (t) => H - 8 - (t / 180) * (H - 16);
  const x = (up) => ((up - t0) / Math.max(1, t1 - t0)) * W;
  const move = (e) => {
    const b = box.current.getBoundingClientRect(), up = t0 + ((e.clientX - b.left) / b.width) * (t1 - t0);
    let lo = 0, hi = s.length - 1; while (lo < hi) { const m = (lo + hi) >> 1; if (s[m].up < up) lo = m + 1; else hi = m; }
    setAt({ r: s[lo], left: ((s[lo].up - t0) / Math.max(1, t1 - t0)) * 100 });
  };
  return html`<div class="dy-chart" ref=${box} onMouseMove=${move} onMouseLeave=${() => setAt(null)}>
    <svg viewBox=${`0 0 ${W} ${H}`} preserveAspectRatio="none" aria-label="Áp pin và độ nghiêng theo thời gian">
      ${[7, 7.5, 8].filter((v) => v > vlo && v < vhi).map((v) => html`<line key=${v} x1="0" x2=${W} y1=${yv(v)} y2=${yv(v)} class="dy-grid" />`)}
      ${marks.map((m, i) => html`<line key=${i} x1=${x(m.up)} x2=${x(m.up)} y1="0" y2=${H} class=${`dy-mark ${m.cls}`} />`)}
      <path d=${path(series(s, 'tilt', Math.max, t0, t1, W), yt)} class="dy-tilt" />
      <path d=${path(series(s, 'v', Math.min, t0, t1, W), yv)} class="dy-volt" />
    </svg>
    <span class="dy-axis dy-axis-top">${vhi.toFixed(1)} V</span><span class="dy-axis dy-axis-bottom">${vlo.toFixed(1)} V</span>
    <span class="dy-axis dy-axis-top dy-axis-r">180°</span><span class="dy-axis dy-axis-bottom dy-axis-r">0°</span>
    ${at && html`<div class="dy-cursor" style=${`left:${at.left}%`}></div>
      <div class="dy-read" style=${at.left > 60 ? 'right:8px' : 'left:8px'}>${clock(at.r.w)} · <b class="dy-v">${at.r.v ?? '—'} V</b> ·
        <b class="dy-t">nghiêng ${at.r.tilt ?? '—'}°</b> · ${at.r.p || 'không policy'}${at.r.l ? ' · thả lỏng' : ''}${at.r.tmax != null ? ` · servo ${at.r.tmax}°C` : ''}</div>`}
  </div>
  <p class="dy-legend"><i class="dy-v"></i>Áp pin (thấp nhất mỗi khúc) <i class="dy-t"></i>Độ nghiêng thân, 0° là thẳng đứng <i class="dy-f"></i>Ngã <i class="dy-c"></i>Mất điện</p>`;
}

export function Diary({ onAuth }) {
  const [files, setFiles] = useState(null), [pick, setPick] = useState(null), [data, setData] = useState(null);
  const [error, setError] = useState(null), [show, setShow] = useState({ e: true, warn: true, err: true });
  const loadList = async () => {
    const r = await api('/api/diary', undefined, 15000).catch(() => ({}));
    if (r.status === 401) { onAuth(); return; }
    if (!r.ok) { setError(r.error || 'Không đọc được nhật ký.'); return; }
    setError(null); setFiles(r.files); setPick((p) => p ?? r.files[0]?.name ?? null);
  };
  const loadFile = async (name) => {
    const r = await api(`/api/diary?file=${encodeURIComponent(name)}`, undefined, 30000).catch(() => ({}));
    if (r.ok) setData(r); else setError(r.error || 'Không đọc được file.');
  };
  useEffect(() => { loadList(); }, []);
  useEffect(() => { if (pick) { setData(null); loadFile(pick); } }, [pick]);
  const live = files?.find((f) => f.name === pick)?.ended === 'running';
  useEffect(() => {
    if (!live) return undefined;
    const t = setInterval(() => { loadFile(pick); loadList(); }, 5000);
    return () => clearInterval(t);
  }, [live, pick]);

  const file = files?.find((f) => f.name === pick);
  let rows = data?.name === pick ? data.rows : null, events = [];
  if (rows && file?.ended === 'cut') {
    const lastS = [...rows].reverse().find((r) => r.k === 's') || {}, last = rows[rows.length - 1];
    rows = [...rows, { k: 'cut', w: Math.max(last.w, lastS.w || 0), up: Math.max(last.up, lastS.up || 0), v: lastS.v, p: lastS.p }];
  }
  if (rows) events = rows.filter((r) => r.k !== 's').map((r) => { const [text, cls] = says(r); return { r, text, cls }; });
  const marks = events.filter((e) => (e.r.what === 'fallen' && e.r.to) || e.r.k === 'cut').map((e) => ({ up: e.r.up, cls: e.r.k === 'cut' ? 'cut' : 'fall' }));
  const counts = { e: 0, warn: 0, err: 0 }; events.forEach((e) => { counts[e.cls]++; });
  const shown = events.filter((e) => show[e.cls]).reverse();
  const sRows = rows?.filter((r) => r.k === 's' && r.v != null) || [];
  const vmin = sRows.length ? Math.min(...sRows.map((r) => r.v)) : null;

  return html`<div class="diary">
    <div class="dy-left">
      <div class="dy-head"><h2>Các lần bật máy</h2><button type="button" class="glass" onClick=${loadList}>Tải lại</button></div>
      ${error && html`<p class="panel-note row-error" role="alert">${error}</p>`}
      ${!files && !error && html`<p class="panel-wait">Đang đọc…</p>`}
      ${files && !files.length && html`<p class="panel-note">Chưa có nhật ký nào.</p>`}
      <ul>${(files || []).map((f) => { const [label, cls] = ENDED[f.ended]; return html`<li key=${f.name}>
        <button type="button" aria-pressed=${f.name === pick} onClick=${() => setPick(f.name)}>
          <b>${day(f.start)}</b><span>${span(f.up_end)}</span><em class=${cls}>${label}</em></button></li>`; })}</ul>
    </div>
    <div class="dy-right">
      ${!file ? null : !rows ? html`<p class="panel-wait">Đang đọc…</p>` : html`
        <h2>${day(file.start)} → ${clock(file.end)}<em> · ${span(file.up_end)} · ${ENDED[file.ended][0]}${vmin != null ? ` · áp thấp nhất ${vmin} V` : ''}</em></h2>
        ${data.skipped ? html`<p class="panel-note">Lần này dài quá, chỉ hiện phần cuối (bỏ ${data.skipped} dòng đầu).</p>` : null}
        <${Chart} rows=${rows} marks=${marks} />
        <div class="dy-filter">${FILTERS.map(([k, label]) => html`<button type="button" key=${k} class=${k} aria-pressed=${show[k]}
          onClick=${() => setShow({ ...show, [k]: !show[k] })}>${label} ${counts[k]}</button>`)}</div>
        <ol class="dy-events">${shown.map((e, i) => html`<li key=${i} class=${e.cls}><time>${clock(e.r.w)}</time><span>${e.text}</span></li>`)}</ol>`}
    </div>
  </div>`;
}
