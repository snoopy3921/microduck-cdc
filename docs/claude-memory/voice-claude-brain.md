---
name: voice-claude-brain
description: "Voice control (12-28): duck-voice always listening, \"vịt ơi\" wake + silence ends, Zipformer-vi CPU, Claude Haiku 5.5 locked + offline keyword fallback, our stand path; NPU slower, dropped"
metadata:
  node_type: memory
  type: project
  originSessionId: acfccd93-9d5d-4182-b71f-7e9acf8a8699
  modified: 2026-12-27T18:34:58.945Z
---

User wants voice -> local STT -> Claude -> Vietnamese-named robot skills, everything configured on the web (not by me in shell).
State 12-28 ~02:40, all deployed and working end to end ("vịt ơi kêu một tiếng" -> Haiku 1.2 s -> keu -> duck chirped):
- voice/duck_voice.py = duck-voice.service (deploy/voice.sh; disables stock duck-echo), socket /run/duck-voice/voice.sock.
  Always listening, Silero VAD with a level gate (idle CPU ~0.1% of a core; without the gate VAD ate ~20%).
  Wake "vịt ơi" + variants (dịt/việt… compared without diacritics, Quảng Nam accent). User: "im lặng tự hiểu, khỏi cần ok"
  -> command ends after wake_idle_s silence (default 1 s); "ok" still ends it at once.
- voice/duck_brain.py: Anthropic SDK, user bought API credits; model **locked** to Haiku 5.5 effort low (user: no model
  choice on web, avoid expensive accidents); key pasted on the web,
  stored /var/lib/duck-voice/brain.json 0600 (never in repo, never via chat). 12 Vietnamese skill tools
  (dung_day, ngoi_xuong, dung_lai, lon_vong, cui_nhat_do, da_chan_trai/phai, keu, chao, gat_dau, lac_dau, nghieng_dau)
  run through voice/duck_act.py = our stack's path (stand = stand-now file -> behavior/standup.py getup, skills robot.do),
  NOT duck-echo (user: stock studio is old, "bỏ hẳn tiếng trung"; every reason shown in Vietnamese).
  No key / Claude off / offline / API error -> voice/duck_nlu.py keyword matcher (user ok'd; words only, not sentences). No walking by voice. Only text after "vịt ơi" leaves the duck.
- Studio tab "Vosk" (web/vosk.js, /api/vosk, WebSocket /ws-voice relay): live text feed, **Echo = realtime toggle**
  playing the duck mic in the browser (user rejected a one-shot Echo button), Claude key + on/off (model fixed), wake/end word lists.
- Tried and rejected: local sentence-embedding intent (e5-small / MiniLM, 73-77% on 52 test sentences, confuses
  left/right and stand/stop); Xiaozhi (audio to China, Vietnamese unclear); user found it too complicated.
- STT: Vosk vn small too slow/poor; Zipformer-vi 30M int8 (sherpa-onnx 2.0.4) 1 thread 0.36x RT on CPU = default zf30.
  NPU tried 12-28: encoder-only RKNN int8 gives same text but 1.45 s vs CPU 0.86 s (RKNN does transposes on CPU),
  rknn_init renices to -19 (above robotd), 5 s max -> not offered as engine. Files were in scratchpad/npu (temporary).
- Deps on duck: /opt/microduck-cdc/voice/{claude-deps (anthropic 2.25), sherpa-deps}; built with
  `uv pip install --target X --python-platform aarch64-unknown-linux-gnu --python-version 3.13` (duck has no pip).
- User: no CPU config on web (CPU affects policy inference). See [[duck-cpu-1100]].
