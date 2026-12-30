// Tab Config: vài cấu hình hay chỉnh. Tab này không mở camera; đổi góc xoay xong thì xem ở Tổng quan.
// Đọc/ghi qua /api/config của duck-web (studio/deploy/microduck-cdc-config), kể cả bật tắt camera (mediad) và ToF (tofd).
import { html, useState, useEffect } from './vendor/preact-htm.module.js';
import { api } from './link.js';

const QUALITY = [['1080p30', '1080p'], ['720p30', '720p'], ['720p15', '720p 15 fps'], ['360p30', '360p']];
const ROTATE = [[0, '0°'], [90, '90°'], [180, '180°'], [270, '270°']];
const isOn = (v) => typeof v === 'boolean';
const RESTART = 'Đang khởi động lại robotd, vài giây…';
const VIDEO = 'Đang khởi động lại camera, vài giây…';
const TARGET = [['person', 'Người'], ['duck', 'Vịt'], ['any', 'Cả hai']];
const RATE = [[1, '1/s'], [2, '2/s'], [4, '4/s'], [8, '8/s'], [15, '15/s'], [30, '30/s']];
const WIFI = [['client', 'Vào Wi-Fi'], ['hotspot', 'Phát hotspot']];
const HOT_C = 95;                // Studio tự tắt Follow từ mức này (studio/cdc_config.py FOLLOW_HOT_C)

function Row({ label, note, busy, error, children }) {
  return html`<div class="row"><div class="row-text"><b>${label}</b>
    <span class=${error ? 'row-error' : ''} role=${error ? 'alert' : null}>${error || busy || note}</span></div>${children}</div>`;
}

export const Switch = ({ label, on, disabled, onChange }) => html`<button type="button" class="switch" role="switch" aria-checked=${on === true}
  aria-label=${label} disabled=${disabled || typeof on !== 'boolean'} onClick=${() => onChange(!on)}><i></i></button>`;

const Choice = ({ label, value, options, disabled, onChange }) => html`<div class="choice" role="group" aria-label=${label}>${options.map(([v, text]) =>
  html`<button type="button" key=${v} aria-pressed=${v === value} disabled=${disabled} onClick=${() => v !== value && onChange(v)}>${text}</button>`)}</div>`;

// Kéo thì chỉ đổi số trên màn hình, thả tay mới gửi
function Volume({ value, disabled, onChange }) {
  const [draft, setDraft] = useState(value);
  useEffect(() => setDraft(value), [value]);
  return html`<div class="volume"><input type="range" min="0" max="100" step="5" aria-label="Âm lượng loa" value=${draft ?? 0} disabled=${disabled}
    onInput=${(e) => setDraft(Number(e.target.value))} onChange=${(e) => onChange(Number(e.target.value))} />
    <output>${draft === 0 ? 'Tắt' : `${draft ?? '—'}%`}</output></div>`;
}

function followNote(values, camera) {
  const t = values['board.temp_c'];
  const temp = t == null ? '' : `Chip đang ${Math.round(t)} °C. `;
  if (camera === false) return `${temp}Bật camera trước đã.`;
  return `${temp}Khung nhận diện hiện trên hình ở Tổng quan. Chip tới ${HOT_C} °C thì tự tắt.`;
}

// Đổi mạng là mất trang này: phải nói trước cách vào lại
const hotspotHow = (w) => `Vào Wi-Fi ${w.hotspot.ssid}, mật khẩu ${w.hotspot.psk}, rồi mở http://${w.hotspot.ip}:${location.port || 80}`;
function wifiNote(w, going) {
  if (going === 'hotspot') return `Vịt đang đổi, khoảng 10 giây. ${hotspotHow(w)}`;
  if (going === 'client') return 'Vịt đang đổi, tối đa một phút. Cho máy này về lại Wi-Fi rồi mở trang như thường. Không vào được thì vịt tự mở lại hotspot.';
  const says = w.says ? `${w.says} ` : '';
  if (w.mode === 'hotspot') return `${says}Đang phát hotspot 5 GHz, không có internet. ${hotspotHow(w)}`;
  if (w.mode === 'fallback') return `${says}Không thấy Wi-Fi quen nên vịt tự mở hotspot tạm. Đi demo thì bấm Phát hotspot để nó không tự tắt.`;
  if (w.mode === 'client') return `${says}Đang ở ${w.name}, địa chỉ ${w.ip || 'chưa có'}. Bấm Phát hotspot thì: ${hotspotHow(w)}`;
  return `${says}Chưa có mạng.`;
}

export function Config({ st, live, onAuth }) {
  const [values, setValues] = useState(null), [power, setPower] = useState({});
  const [going, setGoing] = useState(null);          // đang đổi mạng sang đâu
  const [busy, setBusy] = useState(null), [error, setError] = useState(null);       // {key, text}: đang đổi / lỗi của dòng nào
  const load = async () => {
    const config = await api('/api/config', undefined, 15000).catch(() => ({}));
    if (config.status === 401) { onAuth(); return; }
    if (config.ok) setValues(config.values); else setError({ key: 'all', text: config.error || 'Không đọc được cấu hình.' });
    if (config.ok) setPower({ camera: config.values['sensors.camera'], tof: config.values['sensors.tof'] });
  };
  useEffect(() => { load(); }, []);
  useEffect(() => {            // nhiệt độ chip và Follow (có thể vừa bị tự tắt vì nóng): đọc lại mỗi 10 giây
    const id = setInterval(async () => {
      const r = await api('/api/config', undefined, 15000).catch(() => ({}));
      if (r.ok) setGoing((g) => (g && r.values.wifi?.mode !== g && !r.values.wifi?.says ? g : null));
      if (r.ok) setValues((v) => v && { ...v, wifi: r.values.wifi, 'board.temp_c': r.values['board.temp_c'], 'follow.enabled': r.values['follow.enabled'] });
    }, 10000);
    return () => clearInterval(id);
  }, []);

  const send = async (key, text, path, body, done) => {
    setBusy({ key, text }); setError(null);
    let r;
    try { r = await api(path, body, 130000); } catch { r = { error: 'Mất kết nối khi đang đổi, hãy tải lại trang để xem giá trị hiện tại.' }; }
    if (r.status === 401) { onAuth(); return; }
    if (r.ok) done(r); else setError({ key, text: r.error || 'Chưa đổi được.' });
    setBusy(null);
  };
  const set = (key, text) => (value) => send(key, text, '/api/config', { key, value }, (r) => setValues(r.values));
  const flip = (kind) => (on) => send(kind, on ? 'Đang bật…' : 'Đang tắt…', '/api/config', { key: `sensors.${kind}`, value: on }, (r) => {
    setValues(r.values); setPower({ camera: r.values['sensors.camera'], tof: r.values['sensors.tof'] });
  });

  if (!values) return html`<section class="panel"><p class="panel-wait" role="status">${error?.text || 'Đang đọc cấu hình…'}</p>
    ${error ? html`<button type="button" class="glass" onClick=${() => { setError(null); load(); }}>Đọc lại</button>` : null}</section>`;

  const row = (key) => ({ busy: busy?.key === key ? busy.text : null, error: error?.key === key ? error.text : null });
  // robotd khởi động lại là nhả motor: chỉ cho đổi khi vịt đang thả lỏng (backend cũng tự kiểm tra lại)
  const standing = live && st && st.posture !== 'limp' && st.posture !== 'absent';
  const locked = !!busy || standing || !live;
  return html`<section class="panel" aria-label="Config">
    <h2>Camera và ToF</h2>
    <${Row} label="Camera" note="Tắt đi thì bo mạch mát hơn" ...${row('camera')}>
      <${Switch} label="Camera" on=${power.camera} disabled=${!!busy} onChange=${flip('camera')} /><//>
    <${Row} label="Góc xoay hình" note="Đổi xong qua Tổng quan xem hình" ...${row('camera.rotate')}>
      <${Choice} label="Góc xoay hình" value=${values['camera.rotate']} options=${ROTATE} disabled=${!!busy} onChange=${set('camera.rotate', VIDEO)} /><//>
    <${Row} label="Chất lượng hình" note="Hình giật thì chọn mức thấp hơn" ...${row('media.quality')}>
      <${Choice} label="Chất lượng hình" value=${values['media.quality']} options=${QUALITY} disabled=${!!busy} onChange=${set('media.quality', VIDEO)} /><//>
    <${Row} label="Cảm biến ToF" note="Đo khoảng cách phía trước đầu" ...${row('tof')}>
      <${Switch} label="Cảm biến ToF" on=${power.tof} disabled=${!!busy} onChange=${flip('tof')} /><//>

    <h2>Follow</h2>
    <${Row} label="Follow" note=${followNote(values, power.camera)} ...${row('follow.enabled')}>
      <${Switch} label="Follow" on=${values['follow.enabled']} disabled=${!!busy || (!values['follow.enabled'] && power.camera === false)} onChange=${set('follow.enabled', 'Đang đổi…')} /><//>
    <${Row} label="Bám theo" note="Đầu quay theo; vịt đang đứng thì đi theo luôn" ...${row('follow.target')}>
      <${Choice} label="Bám theo" value=${values['follow.target']} options=${TARGET} disabled=${!!busy} onChange=${set('follow.target', 'Đang đổi…')} /><//>
    <${Row} label="Nhận diện mỗi giây" note="Càng nhiều đầu quay càng mượt nhưng càng nóng" ...${row('follow.track_hz')}>
      <${Choice} label="Nhận diện mỗi giây" value=${values['follow.track_hz']} options=${RATE} disabled=${!!busy} onChange=${set('follow.track_hz', 'Đang đổi…')} /><//>

    ${values.wifi?.hotspot?.ssid ? html`<h2>Mạng</h2>
    <${Row} label="Wi-Fi" note=${wifiNote(values.wifi, going)} ...${row('wifi.mode')}>
      <${Choice} label="Wi-Fi" value=${going || values.wifi.mode} options=${WIFI} disabled=${!!busy || !!going}
        onChange=${(mode) => send('wifi.mode', 'Đang đổi…', '/api/config', { key: 'wifi.mode', value: mode }, () => setGoing(mode))} /><//>` : null}

    <h2>Loa</h2>
    <${Row} label="Âm lượng" note="Đổi ngay, vịt nhớ cho lần sau" ...${row('audio.volume')}>
      <${Volume} value=${values['audio.volume']} disabled=${!!busy || !live} onChange=${set('audio.volume', 'Đang đổi…')} /><//>
    <${Row} label="Kêu khi khởi động" note="Chỉ nghe được khi loa không tắt" ...${row('audio.greet')}>
      <${Switch} label="Kêu khi khởi động" on=${values['audio.greet']} disabled=${locked} onChange=${set('audio.greet', RESTART)} /><//>

    ${isOn(values.standup?.on) ? html`<h2>Đứng dậy</h2>
    <${Row} label="Tự đứng dậy" note=${`Khi bật nguồn. Đã đứng rồi thì ngã vẫn tự dậy. ${values.standup.on ? values.standup.says || '' : 'Đang tắt'}`} ...${row('standup')}>
      <${Switch} label="Tự đứng dậy" on=${values.standup.on} disabled=${!!busy} onChange=${set('standup', 'Đang đổi…')} /><//>` : null}

    <h2>An toàn</h2>
    <${Row} label="Mềm người khi ngã" note="Đang ngã thì nhả lực để đỡ hỏng servo" ...${row('safety.limp_fall')}>
      <${Switch} label="Mềm người khi ngã" on=${values['safety.limp_fall']} disabled=${locked} onChange=${set('safety.limp_fall', RESTART)} /><//>
    <${Row} label="Tự tắt máy khi hết pin" note="Vịt ngồi xuống rồi tắt nguồn" ...${row('safety.battery_empty_shutdown')}>
      <${Switch} label="Tự tắt máy khi hết pin" on=${values['safety.battery_empty_shutdown']} disabled=${locked} onChange=${set('safety.battery_empty_shutdown', RESTART)} /><//>
    <p class="panel-note">${standing ? 'Motor đang bật. Đặt vịt nằm xuống và bấm Thả lỏng thì mới đổi được ba mục cần khởi động lại robotd.'
      : 'Đổi "Kêu khi khởi động" và hai mục An toàn sẽ khởi động lại robotd.'}</p>
  </section>`;
}
