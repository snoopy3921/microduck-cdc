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
  ['headstand', 'Trồng cây chuối', 'headstand', 'Sàn mềm, trống nửa mét phía trước. Nhào lên đầu rồi giữ; hết giờ hoặc đổ thì walk tự đứng dậy'],
  ['hop_stable', 'Nhảy', null, 'Khoảng 1,5 giây'],
  ['handstand', 'Giữ thăng bằng ngược', null, 'Cầm vịt lộn ngược trước rồi mới bấm, vịt tự giữ tối đa 30 giây']];
const HIDDEN = ['getup', 'stand_test', 'roller_stand', 'sit_toggle'];      // nằm trong "Đứng dậy" / "Ngồi xuống", hoặc để thử
const STANDING = ['policy', 'walking'];

// Danh sách động tác và cách chạy, dùng chung cho tab Action và ô hành động ở Tổng quan
export function useActions(st, live) {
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
  const standing = live && STANDING.includes(st?.posture), limp = st?.posture === 'limp';
  useEffect(() => { if (limp || standing) setNote(null); }, [limp, standing]);       // làm xong hoặc đã thả lỏng: lời báo cũ hết đúng

  const known = (id) => !names || names.includes(id);
  const extra = (names || []).filter((n) => !HIDDEN.includes(n) && !SKILLS.some(([id]) => id === n)).map((n) => [n, n, null, 'Động tác thêm vào vịt']);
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
  return { items, item, isPose, refusal, run, busy, note, standing };
}

export function Action({ st, live }) {
  const { items, item, isPose, refusal, run, busy, note, standing } = useActions(st, live);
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

// Tổng quan: cùng các động tác, chỉ có chữ. "Giữ thăng bằng ngược" phải cầm vịt trên tay nên chỉ để ở tab Action.
const QUICK_HIDDEN = ['handstand'];
export function QuickActions({ st, live }) {
  const { items, isPose, refusal, run, busy, note, standing } = useActions(st, live);
  const doing = st?.posture === 'skill';
  const button = (x) => html`<button type="button" key=${x.id} title=${x.about} aria-disabled=${busy || !!refusal(x)}
    class=${x.id === 'stand' && live && !standing && !doing ? 'go' : ''} onClick=${() => run(x)}>${x.name}</button>`;
  // mỏ: robotd giữ độ mở cuối cùng; mỏ chỉ có lực khi vịt đang đứng. Kêu thì mỏ tự há theo tiếng
  const [beak, setBeak] = useState(false), [said, setSaid] = useState(null);
  useEffect(() => setSaid(null), [standing]);
  useEffect(() => { if (!standing && beak) { setBeak(false); link.cmd('mouth', { open: 0 }); } }, [standing, beak]);
  const toggleBeak = async () => {
    if (!standing) { setSaid('Vịt chưa đứng nên mỏ chưa có lực'); return; }
    const r = await link.cmd('mouth', { open: beak ? 0 : 1 });
    if (r.ok) setBeak(!beak);
    setSaid(r.ok ? null : r.error || 'Vịt không nhận lệnh');
  };
  const quack = async () => {
    const r = await link.cmd('quack');
    setSaid(r.ok && r.data?.accepted !== false ? null : r.error || 'Vịt không kêu được: loa đang tắt');
  };
  return html`<section class="card qa" aria-label="Hành động">
    <div class="qa-grid qa-pose">${items.filter((x) => isPose(x.id)).map(button)}</div>
    <div class="qa-grid">${items.filter((x) => !isPose(x.id) && !QUICK_HIDDEN.includes(x.id)).map(button)}</div>
    <div class="qa-grid qa-beak"><button type="button" aria-disabled=${!live} onClick=${quack}>Kêu</button>
      <button type="button" aria-pressed=${beak} aria-disabled=${!standing} onClick=${toggleBeak}>${beak ? 'Khép mỏ' : 'Há mỏ'}</button></div>
    <p class=${said || note?.bad ? 'bad' : ''} role="status">${said || note?.text || (standing ? 'Bấm là vịt làm luôn.' : doing ? 'Vịt đang làm động tác.' : live ? 'Vịt chưa đứng, bấm Đứng dậy trước.' : 'Chưa có số liệu từ vịt.')}</p>
  </section>`;
}
