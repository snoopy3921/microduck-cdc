// Tab Vosk: tai và bộ não của vịt.
// - Nghe liên tục: chữ của từng câu vịt nghe được hiện ngay ở đây (dòng chảy, mới nhất ở trên).
// - "vịt ơi …": lệnh gửi cho Claude (Haiku 5.5), Claude chọn kỹ năng tiếng Việt, vịt làm. Im lặng ~1 s là chốt lệnh, nói "ok" thì chốt ngay.
//   Không có key / mất mạng: vịt tự hiểu offline bằng từ khoá (voice/duck_nlu.py), chỉ hiểu từ, không hiểu câu.
// - Echo (bật/tắt): trình duyệt phát trực tiếp tiếng mic vịt đang thu, để biết vịt đang nghe gì.
// Backend: /api/vosk và /ws-voice -> duck-voice (voice/duck_voice.py, voice/duck_brain.py).
// Âm thanh và chữ chỉ nằm trong RAM của vịt và trang này. Câu lệnh sau "vịt ơi" được gửi lên Claude (Anthropic).
import { html, useState, useEffect, useRef } from './vendor/preact-htm.module.js';
import { api } from './m/link.js';

const ENGINE = { zf30: 'Zipformer 30M', zfbig: 'Zipformer lớn', vosk: 'Vosk' };
const ENGINE_NOTE = { zf30: 'Nhanh, nghe tốt', zfbig: 'Chậm hơn một chút', vosk: 'Cũ, chậm, nghe kém' };
const fmt = (v, d = 1) => (typeof v === 'number' ? v.toFixed(d).replace('.', ',') : '—');
const clock = (at) => { const d = new Date((at || 0) * 1000); return d.toLocaleTimeString('vi-VN', { hour12: false }); };
const FEED_MAX = 60;

const Choice = ({ label, value, options, disabled, onChange }) => html`<div class="choice" role="group" aria-label=${label}>${options.map(([v, text]) =>
  html`<button type="button" key=${v} aria-pressed=${v === value} disabled=${disabled} onClick=${() => v !== value && onChange(v)}>${text}</button>`)}</div>`;
const Switch = ({ label, on, disabled, onChange }) => html`<button type="button" class="switch" role="switch" aria-checked=${on === true}
  aria-label=${label} disabled=${disabled || typeof on !== 'boolean'} onClick=${() => onChange(!on)}><i></i></button>`;
const Row = ({ label, note, children }) => html`<div class="row"><div class="row-text"><b>${label}</b><span>${note}</span></div>${children}</div>`;

// phát PCM 16 kHz từ vịt, đệm ~150 ms cho đỡ giật
function usePlayer() {
  const ref = useRef(null);
  return {
    start() { const ctx = new AudioContext(); ref.current = { ctx, next: 0 }; },
    stop() { ref.current?.ctx.close(); ref.current = null; },
    push(b64) {
      const p = ref.current; if (!p) return;
      const bin = atob(b64), n = bin.length >> 1, buf = p.ctx.createBuffer(1, n, 16000), ch = buf.getChannelData(0);
      for (let i = 0; i < n; i++) { let v = bin.charCodeAt(2 * i) | (bin.charCodeAt(2 * i + 1) << 8); if (v >= 32768) v -= 65536; ch[i] = v / 32768; }
      const src = p.ctx.createBufferSource(); src.buffer = buf; src.connect(p.ctx.destination);
      const now = p.ctx.currentTime;
      if (p.next < now + 0.05 || p.next > now + 0.6) p.next = now + 0.15;
      src.start(p.next); p.next += buf.duration;
    },
  };
}

function Item({ e }) {
  if (e.t === 'text') return html`<li class="vk-heard"><time>${clock(e.at)}</time><span>${e.text}</span>
    <small>${e.typed ? 'gõ thử' : `${fmt(e.audio_s)} s · nhận ${fmt(e.decode_s, 2)} s`}</small></li>`;
  if (e.t === 'wake') return html`<li class=${`vk-wake ${e.state}`}><time>${clock(e.at)}</time><span>${{
    armed: 'Vịt ơi! Đang nghe lệnh…', waiting: 'Vịt ơi! (kêu một tiếng) Nói lệnh đi',
    done: e.by === 'ok' ? 'Chốt lệnh bằng "ok"' : 'Im lặng, chốt lệnh', cancelled: 'Không có lệnh, bỏ qua' }[e.state] || e.state}</span></li>`;
  if (e.t === 'command') return html`<li class="vk-cmd"><time>${clock(e.at)}</time><span>Lệnh: <b>${e.text}</b></span></li>`;
  if (e.t === 'brain') {
    if (e.state === 'thinking') return html`<li class="vk-brain"><time>${clock(e.at)}</time><span>Đang hiểu lệnh…</span></li>`;
    if (e.state === 'acting') return html`<li class="vk-brain"><time>${clock(e.at)}</time><span>${e.by === 'offline' ? 'Hiểu offline' : 'Claude chọn'}: ${e.plan.join(' → ') || 'không làm gì'}</span>
      <small>${e.by === 'offline' ? 'offline' : `nghĩ ${fmt(e.think_s, 1)} s`}</small></li>`;
    if (e.state === 'done') return html`<li class="vk-brain done"><time>${clock(e.at)}</time><span>
      ${(e.actions || []).map((a) => html`<b class=${a.ok ? 'ok' : 'bad'} title=${a.reason || ''}>${a.ok ? '✓' : '✗'} ${a.skill}${a.ok ? '' : `: ${a.reason}`}</b> `)}
      ${e.reply ? html`<i>“${e.reply}”</i>` : null}${(e.actions || []).filter((a) => a.ok && a.note).map((a) => html` <small>${a.note}</small>`)}${null}</span><small>${e.by === 'offline' ? `offline${e.why ? ` (${e.why})` : ''}` : e.think_s != null ? `Claude ${fmt(e.think_s, 1)} s${e.usage ? ` · ${e.usage.in + e.usage.out} token` : ''}` : ''}</small></li>`;
    return html`<li class="vk-brain bad"><time>${clock(e.at)}</time><span>${e.error || e.reply || e.state}</span></li>`;
  }
  return null;
}

function Words({ label, note, value, disabled, onSave }) {
  const [draft, setDraft] = useState(value.join(', '));
  useEffect(() => setDraft(value.join(', ')), [value.join(',')]);
  const list = draft.split(',').map((w) => w.trim()).filter(Boolean);
  return html`<div class="row vk-words-row"><div class="row-text"><b>${label}</b><span>${note}</span>
    <input type="text" value=${draft} disabled=${disabled} onInput=${(e) => setDraft(e.target.value)} /></div>
    <button type="button" class="glass" disabled=${disabled || !list.length || list.join(',') === value.join(',')} onClick=${() => onSave(list)}>Lưu</button></div>`;
}

export function Vosk({ onAuth }) {
  const [st, setSt] = useState(null), [feed, setFeed] = useState([]), [level, setLevel] = useState(null);
  const [err, setErr] = useState(null), [echo, setEcho] = useState(false), [conn, setConn] = useState('connecting');
  const [say, setSay] = useState(''), [key, setKey] = useState(''), [busy, setBusy] = useState(false);
  const player = usePlayer();

  // một kết nối /ws-voice khi tab mở; bật Echo thì nối lại có kèm âm thanh
  useEffect(() => {
    let ws, alive = true, retry;
    const open = () => {
      const proto = location.protocol === 'https:' ? 'wss' : 'ws';
      ws = new WebSocket(`${proto}://${location.host}/ws-voice${echo ? '?audio=1' : ''}`);
      ws.onopen = () => setConn('open');
      ws.onclose = (ev) => {
        setConn('closed'); if (ev.code === 4401) { onAuth(); return; }
        if (alive) retry = setTimeout(open, 2000);
      };
      ws.onmessage = (m) => {
        const e = JSON.parse(m.data);
        if (e.t === 'pcm') player.push(e.b64);
        else if (e.t === 'level') setLevel(e);
        else if (e.t === 'hello') { const { t, history, ...rest } = e; setSt(rest); setFeed((history || []).slice().reverse()); }
        else if (e.t === 'status') setSt((s) => ({ ...s, ...e }));
        else if (e.t === 'speech') setLevel((l) => ({ ...l, speech: e.on }));
        else if (e.t === 'error') setErr(e.error);
        else if (e.t !== 'ping') {
          setFeed((f) => [e, ...f].slice(0, FEED_MAX));
          if (e.t === 'wake') setSt((s) => s && ({ ...s, armed: e.state === 'armed' || e.state === 'waiting' }));
        }
      };
    };
    open();
    return () => { alive = false; clearTimeout(retry); ws?.close(); };
  }, [echo]);
  useEffect(() => () => player.stop(), []);

  const post = async (body) => {
    setBusy(true); setErr(null);
    let r; try { r = await api('/api/vosk', body, 15000); } catch { r = { error: 'Mất kết nối với vịt.' }; }
    setBusy(false);
    if (r.status === 401) onAuth(); else if (!r.ok) setErr(r.error || 'Chưa làm được.');
    return r;
  };
  const setConfig = async (change) => {
    const config = { ...st.config, ...change };
    const r = await post({ action: 'config', config });
    if (r.ok) { const { ok, history, ...rest } = r; setSt((s) => ({ ...s, ...rest })); }
  };
  const setBrain = async (change) => {
    const r = await post({ action: 'brain', config: change });
    if (r.ok) setSt((s) => ({ ...s, brain: r.brain }));
    return r;
  };
  const toggleEcho = () => { if (echo) { player.stop(); setEcho(false); } else { player.start(); setEcho(true); } };

  if (!st) return html`<section class="panel"><p class="panel-wait" role="status">${err || (conn === 'closed' ? 'Không nối được với duck-voice, đang thử lại…' : 'Đang nối với tai của vịt…')}</p></section>`;
  const c = st.config, b = st.brain, e = st.engine;
  const db = level?.dbfs, bar = typeof db === 'number' ? Math.max(0, Math.min(100, (db + 70) * 1.6)) : 0;
  return html`<section class="panel vk" aria-label="Vosk">
    <div class="vk-top">
      <div class="vk-state">
        <i class=${!c.listen ? 'off' : st.capture_error ? 'bad' : st.armed ? 'armed' : level?.speech ? 'talk' : 'ok'}></i>
        <div><b>${!c.listen ? 'Đang tắt nghe' : st.capture_error ? 'Mic lỗi' : st.armed ? 'Đang nghe lệnh…' : level?.speech ? 'Có người nói' : 'Đang nghe'}</b>
          <span>${st.capture_error || (e.loading ? `Đang nạp ${ENGINE[c.engine]}…` : e.error ? `Model lỗi: ${e.error}` : `Gọi "vịt ơi" rồi nói lệnh, ngừng một chút là vịt làm`)}</span></div>
      </div>
      <button type="button" class=${`vk-echo-btn ${echo ? 'on' : ''}`} disabled=${!c.listen} onClick=${toggleEcho}>${echo ? 'Echo: đang phát' : 'Echo'}</button>
      <${Switch} label="Nghe liên tục" on=${c.listen} disabled=${busy} onChange=${(listen) => setConfig({ listen })} />
    </div>
    <div class="vk-meter" title=${`${fmt(db)} dBFS`}><div style=${`width:${bar}%`} class=${level?.speech ? 'talk' : ''}></div><span>${fmt(db)} dBFS</span></div>
    ${err ? html`<p class="row-error" role="alert">${err}</p>` : null}

    <form class="vk-say" onSubmit=${async (ev) => { ev.preventDefault(); if (say.trim() && (await post({ action: 'say', text: say.trim() })).ok) setSay(''); }}>
      <input type="text" placeholder='Gõ thử như vừa nói, ví dụ: vịt ơi lộn một vòng' value=${say} onInput=${(ev) => setSay(ev.target.value)} maxlength="300" />
      <button type="submit" class="glass" disabled=${busy || !say.trim()}>Gửi</button>
    </form>
    <ul class="vk-feed">${feed.length ? feed.map((x, i) => html`<${Item} key=${`${x.at}-${i}`} e=${x} />`)
      : html`<li class="vk-none">Chưa nghe thấy gì. Nói gì đó gần vịt.</li>`}</ul>

    ${b ? html`<h2>Claude</h2>
    <${Row} label="Gửi lệnh cho Claude" note=${!b.key_set ? 'Chưa có API key: vịt tự hiểu offline bằng từ khoá' : b.enabled ? 'Câu sau "vịt ơi" được gửi lên Anthropic; mất mạng thì tự hiểu offline' : 'Đang tắt: vịt tự hiểu offline bằng từ khoá'}>
      <${Switch} label="Gửi lệnh cho Claude" on=${b.enabled} disabled=${busy} onChange=${(enabled) => setBrain({ enabled })} /><//>
    <div class="row vk-words-row"><div class="row-text"><b>API key</b><span>${b.key_set ? 'Đã có key (lưu trên vịt, không hiện lại). Dán key mới để thay.' : 'Dán key từ Claude Console (sk-ant-…). Key chỉ lưu trên vịt.'}</span>
      <input type="password" autocomplete="off" placeholder=${b.key_set ? '••••••••' : 'sk-ant-…'} value=${key} onInput=${(ev) => setKey(ev.target.value.trim())} /></div>
      <div class="vk-keybtns"><button type="button" class="glass" disabled=${busy || !key} onClick=${async () => { if ((await setBrain({ api_key: key })).ok) setKey(''); }}>Lưu</button>
      ${b.key_set ? html`<button type="button" class="glass" disabled=${busy} onClick=${() => setBrain({ clear_key: true })}>Xoá</button>` : null}</div></div>
    <p class="panel-note">Cố định Claude Haiku 5.5, mức suy nghĩ thấp (rẻ nhất, khoảng 5–8 đồng một lệnh), không đổi được để tránh tốn tiền.</p>
    ${b.last_error ? html`<p class="row-error">${b.last_error}</p>` : null}
    <details class="vk-skills"><summary>Bộ kỹ năng Claude được dùng (${Object.keys(b.skills).length})</summary>
      <ul>${Object.entries(b.skills).map(([k, v]) => html`<li key=${k}><code>${k}</code> ${v}</li>`)}</ul></details>` : html`<p class="row-error">Bộ não Claude chưa chạy trên vịt.</p>`}

    <h2>Từ đánh thức</h2>
    <${Words} label="Chữ đầu" note='So không dấu: "vịt", "dịt", "việt"… đều thành vit / dit / viet' value=${c.wake_first} disabled=${busy} onSave=${(wake_first) => setConfig({ wake_first })} />
    <${Words} label="Chữ sau" note='Ví dụ "ơi" thành oi' value=${c.wake_second} disabled=${busy} onSave=${(wake_second) => setConfig({ wake_second })} />
    <${Words} label="Từ chốt lệnh" note='Nói ở cuối lệnh thì vịt làm ngay, khỏi chờ im lặng, ví dụ "ok", "ô kê"' value=${c.end_words} disabled=${busy} onSave=${(end_words) => setConfig({ end_words })} />
    <${Row} label="Quên nói từ chốt lệnh" note="Im lặng bấy nhiêu giây thì tự chốt lệnh. Hay ngừng giữa câu để nghĩ thì chọn dài hơn">
      <${Choice} label="Quên nói từ chốt lệnh" value=${c.wake_idle_s} options=${[[1, '1 s'], [1.5, '1,5 s'], [2, '2 s'], [4, '4 s']]} disabled=${busy} onChange=${(wake_idle_s) => setConfig({ wake_idle_s })} /><//>

    <h2>Máy nhận giọng</h2>
    <${Row} label="Model" note=${`${ENGINE_NOTE[c.engine] || ''}${e.load_s ? ` · nạp ${fmt(e.load_s)} s` : ''}`}>
      <${Choice} label="Model" value=${c.engine} options=${st.choices.engine.map((x) => [x, ENGINE[x] || x])} disabled=${busy || e.loading} onChange=${(engine) => setConfig({ engine })} /><//>
    ${c.engine === 'vosk' ? html`
    <${Row} label="max-active" note="Nhỏ thì nhanh hơn khi ồn, có thể nghe sai hơn">
      <${Choice} label="max-active" value=${c.max_active} options=${st.choices.max_active.map((v) => [v, String(v)])} disabled=${busy || e.loading} onChange=${(max_active) => setConfig({ max_active })} /><//>
    <${Row} label="beam" note="Gốc là 13">
      <${Choice} label="beam" value=${c.beam} options=${st.choices.beam.map((v) => [v, String(v)])} disabled=${busy || e.loading} onChange=${(beam) => setConfig({ beam })} /><//>`
    : html`<${Row} label="Số luồng CPU" note="2 luồng nhanh hơn khoảng 1/3, chiếm thêm một nhân lúc đang nhận">
      <${Choice} label="Số luồng" value=${c.threads} options=${st.choices.threads.map((v) => [v, String(v)])} disabled=${busy || e.loading} onChange=${(threads) => setConfig({ threads })} /><//>`}
    <${Row} label="Độ nhạy phát hiện tiếng nói" note="Ồn quá mà cứ tưởng có người nói thì chọn Thấp">
      <${Choice} label="Độ nhạy" value=${c.vad_threshold} options=${[[0.7, 'Thấp'], [0.5, 'Vừa'], [0.3, 'Cao']]} disabled=${busy} onChange=${(vad_threshold) => setConfig({ vad_threshold })} /><//>
    <p class="panel-note">Nhận giọng chạy trên CPU của vịt (1,1 GHz), tiến trình ưu tiên thấp. Âm thanh và chữ không được lưu lại.</p>
  </section>`;
}
