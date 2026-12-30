// Ô Follow ở Tổng quan: lối tắt của công tắc trong tab Config (cùng khoá follow.enabled), kèm vịt đang bám ai, cách bao xa.
// robotd tự đọc lại [follow] trong một giây, không khởi động lại. st.follow là null khi Follow tắt.
import { html, useState, useEffect } from './vendor/preact-htm.module.js';
import { api } from './link.js';
import { Switch } from './config.js';

const SETTLE_MS = 5000;           // chờ robotd đọc lại cấu hình; quá mức này thì tin số liệu từ vịt
const LOST_MS = 1000;
const WHO = { person: 'người', duck: 'vịt' };
const metres = (m) => (typeof m === 'number' ? `, cách ${m.toFixed(1).replace('.', ',')} m` : '');

function says(f, { up, manual }) {
  if (!up) return 'Đang bật, chờ vịt đứng dậy';
  if (manual) return 'Tạm nhường tay lái';
  if (f.id === 'looking') return 'Đang nhìn người, 3 giây rồi bám';
  if (f.id === 'waiting') return 'Mất dấu, đang chờ người quay lại';
  if (!f.target) return 'Đang tìm';
  if (f.age_ms > LOST_MS) return 'Mất dấu, đang tìm lại';
  if (f.blocked) return `Bị chắn đường, đang đứng chờ${metres(f.distance_m)}`;
  return `Đang bám ${WHO[f.target] || f.target}${metres(f.distance_m)}`;
}

export function Follow({ st, live, up, manual, camera, onAuth }) {
  const [want, setWant] = useState(null), [busy, setBusy] = useState(false), [error, setError] = useState(null);
  const real = !!st?.follow;
  useEffect(() => { if (want === real) setWant(null); }, [want, real]);
  useEffect(() => {
    if (want === null || busy) return undefined;
    const t = setTimeout(() => setWant(null), SETTLE_MS);
    return () => clearTimeout(t);
  }, [want, busy]);
  const on = want ?? real, noCamera = camera === 'off' || camera === 'absent';
  const flip = async (value) => {
    setWant(value); setBusy(true); setError(null);
    let r;
    try { r = await api('/api/config', { key: 'follow.enabled', value }, 30000); } catch { r = { error: 'Mất kết nối khi đang đổi' }; }
    setBusy(false);
    if (r.status === 401) { onAuth(); return; }
    if (!r.ok) { setWant(null); setError(r.error || 'Chưa đổi được'); }
  };
  const text = error || (!live ? 'Chưa có số liệu từ vịt' : want !== null && want !== real ? (want ? 'Đang bật…' : 'Đang tắt…')
    : !on ? (noCamera ? 'Bật camera trong Config trước' : 'Đang tắt') : says(st.follow, { up, manual }));
  const bound = live && up && real && st.follow.target && st.follow.id !== 'looking' && !(st.follow.age_ms > LOST_MS);
  return html`<section class=${`card fl${bound ? ' on' : ''}`} aria-label="Follow">
    <div><h2>Follow</h2><p class=${error ? 'bad' : ''} role="status">${text}</p></div>
    <${Switch} label="Follow" on=${on} disabled=${busy || !live || (!on && noCamera)} onChange=${flip} />
  </section>`;
}
