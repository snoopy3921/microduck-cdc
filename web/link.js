// Kết nối với duck-web: một WebSocket /ws cho trạng thái và lệnh, fetch cho /api/*.
// Server gửi: hello (một lần), state (10 lần/giây), result (trả lời cho từng cmd).
// Trang gửi: cmd {id, name, args}. Mất kết nối thì tự nối lại, chờ lâu dần tới 8 giây.

let csrf = '';

export const link = {
  ws: null, seq: 0, pending: new Map(), listeners: new Set(), status: 'idle', backoff: 1000,
  watching: {},              // luồng phụ trang đang xin, ví dụ { servo: true } (bảng servo 5 lần/giây)

  on(fn) { this.listeners.add(fn); return () => this.listeners.delete(fn); },
  emit(m) { for (const fn of this.listeners) fn(m); },
  setStatus(s) { this.status = s; this.emit({ t: '_status', status: s }); },

  connect() {
    clearTimeout(this.retry);
    try { this.ws?.close(); } catch { /* đã đóng */ }
    const ws = this.ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws`);
    let opened = false;
    this.setStatus('connecting');
    ws.onopen = () => { opened = true; this.backoff = 1000; this.sendWatch(); this.setStatus('open'); };
    ws.onmessage = (ev) => {
      if (this.ws !== ws) return;
      let m; try { m = JSON.parse(ev.data); } catch { return; }
      if (m.t === 'result' && this.pending.has(m.id)) { this.pending.get(m.id)(m); this.pending.delete(m.id); }
      this.emit(m);
    };
    ws.onclose = async () => {
      if (this.ws !== ws) return;
      for (const done of this.pending.values()) done({ ok: false, error: 'Mất kết nối với vịt' });
      this.pending.clear();
      if (!opened) {                    // bị từ chối ngay từ đầu: có thể là hết phiên đăng nhập
        try { if ((await api('/api/session', undefined, 2000)).status === 401) { this.setStatus('auth'); return; } } catch { /* vịt tắt */ }
        if (this.ws !== ws) return;
      }
      this.setStatus('closed');
      this.retry = setTimeout(() => this.connect(), this.backoff);
      this.backoff = Math.min(this.backoff * 2, 8000);
    };
  },

  // Xin hoặc thôi một luồng phụ; nối lại thì tự xin lại
  watch(what) { this.watching = { ...this.watching, ...what }; this.sendWatch(); },
  sendWatch() { if (this.ws?.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify({ t: 'watch', ...this.watching })); },

  whenOpen() {
    if (this.status === 'open') return Promise.resolve();
    return new Promise((resolve) => {
      const off = this.on((m) => { if (m.t === '_status' && m.status === 'open') { off(); resolve(); } });
      setTimeout(() => { off(); resolve(); }, 6000);
    });
  },

  // Gửi một lệnh, chờ trả lời: { ok, data } hoặc { ok: false, error }
  cmd(name, args = {}, timeoutMs = 8000) {
    const id = `c${++this.seq}`;
    return new Promise((resolve) => {
      if (this.ws?.readyState !== WebSocket.OPEN) { resolve({ ok: false, error: 'Mất kết nối với vịt' }); return; }
      this.ws.send(JSON.stringify({ t: 'cmd', id, name, args }));
      this.pending.set(id, resolve);
      setTimeout(() => { if (this.pending.delete(id)) resolve({ ok: false, error: 'Vịt không trả lời kịp' }); }, timeoutMs);
    });
  },
};

export async function api(path, body, timeoutMs = 10000) {
  const opt = body === undefined ? { credentials: 'same-origin' }
    : { method: 'POST', credentials: 'same-origin', headers: { 'Content-Type': 'application/json', 'X-CSRF': csrf }, body: JSON.stringify(body) };
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), timeoutMs);
  let r, data = {};
  try {
    r = await fetch(path, { ...opt, signal: ctl.signal });
    try { data = await r.json(); } catch { /* không phải JSON */ }
  } finally { clearTimeout(timer); }
  return { status: r.status, ...data };
}

export async function session() {
  const r = await api('/api/session', undefined, 4000);
  if (r.status === 200) csrf = r.csrf || '';
  return r;
}

export async function login(password) {
  const r = await api('/api/login', { password }, 8000);
  if (!r.ok) return { ok: false, error: r.error || 'Sai mật khẩu' };
  const s = await session();
  return s.status === 200 ? { ok: true } : { ok: false, error: 'Đăng nhập chưa được' };
}
