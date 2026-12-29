// Camera của vịt qua WebRTC. Báo hiệu đi qua /media-ws của duck-web (chuyển tiếp tới máy chủ báo hiệu của mediad
// trên vịt), còn hình thì đi thẳng từ vịt tới trình duyệt, do bộ mã hoá phần cứng của mediad nén.
// Giao thức báo hiệu của mediad (webrtcsink): welcome → list → startSession → peer (offer/answer, ice) → endSession.
// Kích thước và góc xoay: trong meta của producer (mediad của mình), hoặc hỏi media.video qua kênh dữ liệu (mediad gốc).
// Khung người của detectd thì duck-web gửi theo chính socket báo hiệu: { type: 'microduck.detections', ... }.
//
// startCamera(video, onUpdate) → hàm dừng. onUpdate nhận { state, error?, fps?, width?, height?, metadata?, detections? }.
// state: connecting → signaling → negotiating → receiving → playing; hoặc off (camera đang tắt), error.

export function startCamera(video, onUpdate) {
  let st = { state: 'connecting' }, ws = null, pc = null, channel = null, sessionId = null, stopped = false;
  let pendingIce = [], tracks = [];       // ICE that arrives before the offer is applied waits here
  let timer = null, lastFrames = 0, lastAt = 0, lastNew = Date.now();
  const update = (change) => { if (stopped) return; st = { ...st, ...change }; onUpdate(st); };
  const send = (m) => { if (ws?.readyState === WebSocket.OPEN) ws.send(JSON.stringify(m)); };
  const fail = (error, state = 'error') => { if (stopped) return; cleanup(); update({ state, error }); };

  function cleanup() {
    clearInterval(timer); timer = null;
    if (sessionId) send({ type: 'endSession', sessionId });
    try { channel?.close(); } catch { /* đã đóng */ }
    try { pc?.close(); } catch { /* đã đóng */ }
    try { ws?.close(); } catch { /* đã đóng */ }
    tracks.forEach((t) => t.stop());              // only this session's tracks: the element may already show the next one
    if (tracks.length && video.srcObject?.getTracks?.().some((t) => tracks.includes(t))) video.srcObject = null;
    ws = pc = channel = sessionId = null; tracks = []; pendingIce = [];
  }

  // fps from the frames the browser decoded (getStats), not the ones it painted: a tab that is not drawing
  // still decodes. 10 s without a newly decoded frame is a lost picture.
  async function sample() {
    if (!pc) return;
    let decoded = null;
    try { (await pc.getStats()).forEach((r) => { if (r.type === 'inbound-rtp' && r.kind === 'video') decoded = r.framesDecoded ?? 0; }); } catch { return; }
    const now = Date.now();
    if (decoded != null && decoded > lastFrames) {
      if (lastAt) update({ state: 'playing', fps: Math.round((decoded - lastFrames) / ((now - lastAt) / 1000)), width: video.videoWidth || st.width, height: video.videoHeight || st.height });
      lastNew = now; lastFrames = decoded; lastAt = now;
    } else if (now - lastNew > 10000) fail('Không nhận được hình mới.');
  }

  function onDetections(d) {
    if (!(d && d.width > 0 && d.height > 0 && Array.isArray(d.boxes))) return;
    const source = typeof d.source === 'string' ? d.source.slice(0, 32) : 'duck';
    const boxes = d.boxes.slice(0, 64).filter((b) => b && [b.x0, b.y0, b.x1, b.y1].every(Number.isFinite))
      .map((b) => ({ x0: b.x0, y0: b.y0, x1: b.x1, y1: b.y1, score: Number.isFinite(b.score) ? b.score : null,
        label: typeof b.label === 'string' ? b.label.slice(0, 32) : source }));
    update({ detections: { ...(st.detections || {}), [source]: { width: d.width, height: d.height, boxes, at: performance.now(),
      hz: Number.isFinite(d.hz) ? d.hz : null, took: Number.isFinite(d.took_ms) ? d.took_ms : null } } });
  }

  function onData(ev) {
    if (typeof ev.data !== 'string' || ev.data.length > 65536) return;
    let m; try { m = JSON.parse(ev.data); } catch { return; }
    if (m?.method === 'media.detections') { onDetections(m.params); return; }
    const info = m?.id === 'video-info' ? m.result : m?.method === 'media.video' ? m.params : null;
    if (info && info.width > 0 && info.height > 0 && [0, 90, 180, 270].includes(info.rotate ?? 0)) {
      update({ metadata: { width: info.width, height: info.height, rotate: info.rotate ?? 0 } });
    }
  }

  async function onPeer(m) {
    if (m.sdp?.type === 'offer') {
      update({ state: 'negotiating' });
      const p = pc;
      await p.setRemoteDescription({ type: 'offer', sdp: m.sdp.sdp });
      p.getTransceivers().forEach((t) => { if (t.receiver.track.kind === 'audio') t.direction = 'inactive'; });
      const answer = await p.createAnswer();
      await p.setLocalDescription(answer);
      if (p !== pc) return;
      send({ type: 'peer', sessionId, sdp: { type: 'answer', sdp: answer.sdp } });
      for (const c of pendingIce.splice(0)) await p.addIceCandidate(c).catch(() => {});
    } else if (m.ice) {
      const c = { candidate: m.ice.candidate, sdpMLineIndex: m.ice.sdpMLineIndex };
      if (pc.remoteDescription) await pc.addIceCandidate(c).catch(() => {}); else pendingIce.push(c);
    }
  }

  function startPeer() {
    pc = new RTCPeerConnection({ iceServers: [] });           // cùng mạng LAN / Tailscale: không cần STUN
    pc.onicecandidate = (e) => { if (e.candidate) send({ type: 'peer', sessionId, ice: { candidate: e.candidate.candidate, sdpMLineIndex: e.candidate.sdpMLineIndex } }); };
    pc.onconnectionstatechange = () => { if (['failed', 'closed'].includes(pc?.connectionState)) fail('Mất kết nối hình.'); };
    pc.ontrack = (e) => {
      if (e.track.kind !== 'video') return;
      tracks.push(e.track);
      video.srcObject = e.streams?.[0] || new MediaStream([e.track]);
      update({ state: 'receiving' });
      video.play()?.catch(() => fail('Trình duyệt chưa chịu phát hình, bấm vào trang rồi thử lại.'));
      lastNew = Date.now();
      timer = setInterval(sample, 1000);
    };
    pc.ondatachannel = (e) => {
      channel = e.channel;
      channel.onopen = () => channel.send(JSON.stringify({ jsonrpc: '2.0', id: 'video-info', method: 'media.video', params: {} }));
      channel.onmessage = onData;
    };
  }

  if (!window.RTCPeerConnection) { update({ state: 'error', error: 'Trình duyệt này không xem được WebRTC.' }); return () => {}; }
  ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/media-ws`);
  ws.onopen = () => update({ state: 'signaling' });
  ws.onclose = (e) => {
    if (stopped) return;
    if (e.code === 4404) fail(null, 'off');
    else if (e.code === 4401) fail('Hãy đăng nhập lại.');
    else if (st.state !== 'playing') fail('Mất kết nối báo hiệu với camera.');
  };
  // one message at a time: an ICE candidate must not overtake the offer it belongs to
  let chain = Promise.resolve();
  ws.onmessage = (ev) => { chain = chain.then(() => handle(ev.data)); };
  async function handle(data) {
    if (stopped) return;
    if (data.length > 65536) return;
    let m; try { m = JSON.parse(data); } catch { return; }
    try {
      if (m.type === 'microduck.detections') onDetections(m);
      else if (m.type === 'welcome') send({ type: 'list' });
      else if (m.type === 'list') {
        // mediad's own camera; a remote or bridged producer can be listed too
        const producer = (m.producers || []).find((p) => p?.meta && (!p.meta.kind || p.meta.kind === 'microduck')) || (m.producers || [])[0];
        if (!producer) { fail('Camera chưa sẵn sàng.'); return; }
        // our mediad says how the picture is turned in its meta; Pollen's answered media.video on the data channel
        const pm = producer.meta || {};
        if (pm.width > 0 && pm.height > 0 && [0, 90, 180, 270].includes(pm.rotate ?? 0)) update({ metadata: { width: pm.width, height: pm.height, rotate: pm.rotate ?? 0 } });
        send({ type: 'startSession', peerId: producer.id });
      } else if (m.type === 'sessionStarted') { sessionId = m.sessionId; startPeer(); }
      else if (m.type === 'peer' && m.sessionId === sessionId && pc) await onPeer(m);
      else if (m.type === 'endSession' && m.sessionId === sessionId) fail('Camera kết thúc phiên xem.');
      else if (m.type === 'sessionRejected' || m.type === 'error') fail('Camera từ chối phiên xem.');
    } catch (err) { fail(`Lỗi WebRTC: ${err?.message || err}`); }
  }
  return () => { stopped = true; cleanup(); };
}
