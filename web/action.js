// Tab Action: bấm vào động tác là vịt làm luôn.
// "Đứng dậy" nhờ behavior/standup.py (về HOME hoặc tự lật dậy, rồi bật chính sách đi bộ để giữ thăng bằng); "Ngồi xuống" là sit_toggle;
// các động tác khác là robot.do. Danh sách lấy từ robotd (lệnh skills), robotd tự từ chối nếu không làm được.
import { html, useState, useEffect } from './vendor/preact-htm.module.js';
import { link } from './link.js';

// [tên trong robotd, tên hiện ra, hình, ghi chú]
const POSES = [['stand', 'Đứng dậy', 'walk', 'Nằm kiểu nào cũng tự lật dậy rồi giữ thăng bằng'],
  ['sit_toggle', 'Ngồi xuống', 'sitstand', 'Bấm lần nữa để đứng lên']];
const SKILLS = [['crouch', 'Nhún người', 'crouch', 'Khoảng 3 giây'], ['idle_chest', 'Ưỡn ngực', 'idle_chest', 'Khoảng 3 giây'],
  ['ground_pick', 'Cúi nhặt đồ', 'ground_pick', 'Cúi xuống, gắp bằng mỏ rồi đứng lên'],
  ['kick_left', 'Đá chân trái', 'kick_left', 'Chừa chỗ phía trước, vịt dễ mất thăng bằng'],
  ['kick_right', 'Đá chân phải', 'kick_right', 'Chừa chỗ phía trước, vịt dễ mất thăng bằng'],
  ['roulade', 'Lộn nhào', 'roulade', 'Đặt trên sàn mềm, trống nửa mét phía trước'],
  ['headstand', 'Trồng cây chuối', 'headstand', 'Sàn mềm, trống nửa mét phía trước. Nhào lên đầu rồi giữ; hết giờ hoặc đổ thì walk tự đứng dậy']];
const HIDDEN = ['getup', 'stand_test', 'roller_stand', 'sit_toggle'];      // nằm trong "Đứng dậy" / "Ngồi xuống", hoặc để thử
const STANDING = ['policy', 'walking'];

export function Action({ st, live }) {
  const [names, setNames] = useState(null), [picked, setPicked] = useState('stand');
  const [busy, setBusy] = useState(false), [note, setNote] = useState(null);
  useEffect(() => {
    let dead = false;
    const load = () => link.whenOpen().then(() => link.cmd('skills')).then((r) => {
      if (dead) return;
      if (r.ok) setNames([...(r.data?.skills || []).map((s) => s.name), ...(r.data?.built_in || [])]);
      else setTimeout(load, 3000);
    });
    load();
    return () => { dead = true; };
  }, []);
  const standing = live && STANDING.includes(st?.posture);

  const known = (id) => !names || names.includes(id);
  const extra = (names || []).filter((n) => !HIDDEN.includes(n) && !SKILLS.some(([id]) => id === n)).map((n) => [n, n, null, 'Động tác thêm vào vịt, chưa có hình']);
  const items = [...POSES, ...SKILLS.filter(([id]) => known(id)), ...extra].map(([id, name, image, about]) => ({ id, name, image, about }));
  const item = items.find((x) => x.id === picked) || items[0];
  const isPose = (id) => POSES.some(([p]) => p === id);

  // vì sao chưa làm được; null là làm được (robotd vẫn tự xét lại)
  const refusal = (x) => {
    if (!live) return 'Chưa có số liệu từ vịt';
    if (x.id === 'stand') return standing ? 'Vịt đang đứng rồi' : null;
    if (!standing && st?.posture !== 'skill') return 'Vịt chưa đứng, bấm Đứng dậy trước';
    return null;
  };

  const run = async (x) => {
    if (busy) return;
    setPicked(x.id);
    const why = refusal(x);
    if (why) { setNote({ bad: true, text: why }); return; }
    setBusy(true); setNote({ text: 'Đang gửi…' });
    const r = x.id === 'stand' ? await link.cmd('walk', {}, 20000) : await link.cmd('skill', { name: x.id }, 6000);
    setBusy(false);
    // "Đứng dậy" goes to standup.py, which answers with what it is doing ("Chưa đứng: pin yếu", "Đang về HOME"…)
    const says = r.data?.says;
    setNote(r.ok ? { bad: /^(Chưa đứng|Bỏ cuộc)/.test(says || ''), text: x.id === 'stand' ? (says || 'Đã gửi, vịt sắp động đậy') : `Vịt đang làm: ${x.name}` } : { bad: true, text: r.error || 'Vịt không nhận lệnh này' });
  };

  const img = (x) => (x.image ? html`<img src=${`model/stills/${x.image}.webp`} alt="" />` : html`<span class="ac-noimg"></span>`);
  const card = (x) => html`<button type="button" key=${x.id} class="ac-card" aria-pressed=${x.id === item.id}
    aria-disabled=${busy || !!refusal(x)} onClick=${() => run(x)}>${img(x)}<b>${x.name}</b></button>`;
  return html`<section class="servos ac" aria-label="Action">
    <div class="ac-stage">
      <div class="ac-pic">${img(item)}</div>
      <h2>${item.name}</h2><p>${item.about}</p>
      <p class=${`ac-note${note?.bad ? ' bad' : ''}`} role="status">${note?.text || ''}</p>
    </div>
    <div class="sv-right">
      <h2>Tư thế</h2><div class="ac-grid">${items.filter((x) => isPose(x.id)).map(card)}</div>
      <h2>Động tác</h2><div class="ac-grid">${items.filter((x) => !isPose(x.id)).map(card)}</div>
      <p class="panel-note">${standing ? 'Vịt đang đứng, sẵn sàng làm động tác.' : 'Động tác chỉ làm được khi vịt đang đứng.'} Bấm vào là vịt làm luôn. Muốn dừng ngay thì bấm Thả lỏng hoặc phím Space.</p>
    </div>
  </section>`;
}
