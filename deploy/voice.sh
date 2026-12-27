#!/usr/bin/env bash
# Cài voice/ (duck-voice: Vosk cho tab Vosk) lên vịt. DUCK=duck-cb6b; mật khẩu sudo lấy từ DUCK_SUDO_PASS.
set -euo pipefail
DUCK="${DUCK:-duck-cb6b}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
ssh "$DUCK" 'rm -rf /tmp/voice-new && mkdir -p /tmp/voice-new'
scp -q "$HERE/voice/duck_voice.py" "$HERE/voice/duck_brain.py" "$HERE/voice/duck_act.py" "$HERE/voice/duck_nlu.py" "$HERE/voice/duck-voice.service" "$DUCK:/tmp/voice-new/"
printf '%s\n' "${DUCK_SUDO_PASS:?set DUCK_SUDO_PASS}" | ssh "$DUCK" "sudo -S -p '' sh -c '
  set -e; D=/opt/microduck-cdc/voice; mkdir -p \$D
  install -m 755 /tmp/voice-new/duck_voice.py \$D/; install -m 644 /tmp/voice-new/duck_brain.py /tmp/voice-new/duck_act.py /tmp/voice-new/duck_nlu.py \$D/
  install -m 644 /tmp/voice-new/duck-voice.service /etc/systemd/system/
  # duck-voice giữ mic suốt (nghe liên tục): tắt duck-echo (giọng nói gốc tiếng Trung qua R3, nhạc). Bật lại: systemctl enable --now duck-echo
  systemctl disable --now duck-echo >/dev/null 2>&1 || true
  systemctl daemon-reload; systemctl enable duck-voice >/dev/null 2>&1; systemctl restart duck-voice'"
sleep 2; ssh "$DUCK" 'systemctl is-active duck-voice; journalctl -u duck-voice -n 5 -o cat --no-pager'
