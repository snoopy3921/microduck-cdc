// Tab Action: bấm vào động tác là vịt làm luôn. Hình và đường gửi lệnh lấy từ trang 「动作」 cũ (actions.js).
// Động tác đi qua pad.op của Studio: backend tự xét tư thế, vừa thả lỏng, ai đang lái... rồi mới gửi robot.do.
// Riêng "Đứng dậy" khi vịt đang nằm là việc của behavior/standup.py (khóa standup.now).
import { html, useState, useEffect } from './vendor/preact-htm.module.js';
import { link, api } from './m/link.js';

// [tên trong robotd, tên hiện ra, hình, ghi chú]
const POSES = [['stand', 'Đứng dậy', 'walk', 'Nằm kiểu nào cũng tự lật dậy rồi giữ thăng bằng'],
  ['sit', 'Ngồi xuống', 'sitstand', 'Ngồi xong thì bấm Đứng dậy để đứng lên']];
const SKILLS = [['crouch', 'Nhún người', 'crouch', 'Khoảng 3 giây'], ['idle_chest', 'Ưỡn ngực', 'idle_chest', 'Khoảng 3 giây'],
  ['ground_pick', 'Cúi nhặt đồ', 'ground_pick', 'Cúi xuống, gắp bằng mỏ rồi đứng lên'],
  ['kick_left', 'Đá chân trái', 'kick_left', 'Chừa chỗ phía trước, vịt dễ mất thăng bằng'],
  ['kick_right', 'Đá chân phải', 'kick_right', 'Chừa chỗ phía trước, vịt dễ mất thăng bằng'],
  ['roulade', 'Lộn nhào', 'roulade', 'Đặt trên sàn mềm, trống nửa mét phía trước'],
  ['headstand', 'Trồng cây chuối', 'headstand', 'Sàn mềm, trống nửa mét phía trước. Nhào lên đầu rồi giữ; hết giờ hoặc đổ thì walk tự đứng dậy']];
const HIDDEN = ['getup', 'stand_test', 'roller_stand', 'sit_toggle'];        // đã nằm trong "Đứng dậy" / "Ngồi xuống", hoặc cần gắn bánh xe
const FRESH_MS = 3000, WATCH_MS = 90000;

// Vì sao lúc này chưa làm được; null là làm được. Backend xét lại lần nữa khi bấm
function refusal(item, m, posture) {
  if (!m?.skills) return 'Đang chờ dữ liệu từ vịt…';
  const standing = m.driving && m.sitting === false;
  if (item.id === 'stand') return standing ? 'Vịt đang đứng rồi' : m.sitting && !m.buttons.stand.ok ? m.buttons.stand.why : null;
  if (!standing) return m.sitting ? 'Vịt đang ngồi, bấm Đứng dậy trước' : posture === 'homing' ? 'Vịt đang đứng lên, chờ một chút' : 'Vịt chưa đứng, bấm Đứng dậy trước';
  if (item.id === 'sit') return m.buttons.sit.ok ? null : m.buttons.sit.why;
  return item.ok ? null : item.why;
}

export function Action({ st, live, onAuth }) {
  const [pad, setPad] = useState(null), [picked, setPicked] = useState('stand');
  const [busy, setBusy] = useState(false), [note, setNote] = useState(null), [watch, setWatch] = useState(0);     // watch: theo dõi việc đứng dậy tới lúc này
  useEffect(() => {
    const off = link.on((m) => { if (m.t === 'pad' && m.motion) setPad((old) => ({ at: performance.now(), motion: { ...old?.motion, ...m.motion } })); });    // gói không đổi thì Studio bỏ bớt danh sách
    link.setPadCapture(true);              // xin dữ liệu 10 lần/giây, không giành quyền lái
    return () => { off(); link.setPadCapture(false); };
  }, []);
  const motion = live && pad && performance.now() - pad.at < FRESH_MS ? pad.motion : null;
  const standing = !!motion?.driving && motion.sitting === false;

  // Đứng dậy có thể phải thử nhiều lần: hỏi lại xem nó đang làm gì cho tới khi đứng được hoặc bỏ cuộc
  useEffect(() => {
    if (!watch) return undefined;
    let dead = false;
    const t = setInterval(async () => {
      let says; try { says = (await api('/api/config', undefined, 5000)).values?.standup?.says; } catch { return; }
      if (dead || !says) return;
      const failed = /^(Bỏ cuộc|Chưa đứng|Có người|Mất liên lạc)/.test(says), done = /^Đang đứng, /.test(says);
      setNote({ bad: failed, text: says });
      if (failed || done || performance.now() > watch) setWatch(0);
    }, 1500);
    return () => { dead = true; clearInterval(t); };
  }, [watch]);

  const extra = (motion?.skills || []).filter((s) => !HIDDEN.includes(s.name) && !SKILLS.some(([id]) => id === s.name)).map((s) => [s.name, s.name, null, 'Động tác thêm vào vịt, chưa có hình']);
  const known = (id) => motion?.skills?.find((s) => s.name === id);
  const items = [...POSES, ...SKILLS.filter(([id]) => !motion?.skills || known(id)), ...extra]
    .map(([id, name, image, about]) => ({ id, name, image, about, ok: known(id)?.ok, why: known(id)?.why }));
  const item = items.find((x) => x.id === picked) || items[0];

  const run = async (item) => {
    if (busy) return;
    setPicked(item.id); setWatch(0);
    const why = refusal(item, motion, st?.posture);
    if (why) { setNote({ bad: true, text: why }); return; }
    setBusy(true); setNote({ text: 'Đang gửi…' });
    let r;
    if (item.id === 'stand' && !motion.sitting) {
      try { r = await api('/api/config', { key: 'standup.now', value: true }, 8000); } catch { r = { error: 'Mất kết nối với vịt' }; }
      if (r.status === 401) { setBusy(false); onAuth(); return; }
      if (r.ok) setWatch(performance.now() + WATCH_MS);
    } else r = await link.cmd('pad.op', POSES.some(([id]) => id === item.id) ? { op: item.id } : { op: 'skill', name: item.id }, 6000);
    setBusy(false);
    setNote(r.ok ? { text: item.id === 'stand' ? 'Đã gửi, vịt sắp động đậy' : `Vịt đang làm: ${item.name}` } : { bad: true, text: r.reason || r.error || 'Vịt không nhận lệnh này' });
  };

  const img = (x) => (x.image ? html`<img src=${`model/stills/${x.image}.webp`} alt="" />` : html`<span class="ac-noimg"></span>`);
  return html`<section class="servos ac" aria-label="Action">
    <div class="ac-stage">
      <div class="ac-pic">${img(item)}</div>
      <h2>${item.name}</h2><p>${item.about}</p>
      <p class=${`ac-note${note?.bad ? ' bad' : ''}`} role="status">${note?.text || ''}</p>
    </div>
    <div class="sv-right">
      <h2>Tư thế</h2><div class="ac-grid">${items.filter((x) => POSES.some(([id]) => id === x.id)).map(card)}</div>
      <h2>Động tác</h2><div class="ac-grid">${items.filter((x) => !POSES.some(([id]) => id === x.id)).map(card)}</div>
      <p class="panel-note">${standing ? 'Vịt đang đứng, sẵn sàng làm động tác.' : 'Động tác chỉ làm được khi vịt đang đứng.'} Bấm vào là vịt làm luôn. Muốn dừng ngay thì bấm Thả lỏng hoặc phím Space.</p>
    </div>
  </section>`;

  function card(x) {
    return html`<button type="button" key=${x.id} class="ac-card" aria-pressed=${x.id === item.id} aria-disabled=${busy || !!refusal(x, motion, st?.posture)} onClick=${() => run(x)}>${img(x)}<b>${x.name}</b></button>`;
  }
}
