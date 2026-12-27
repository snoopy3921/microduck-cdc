"""/api/vosk for the Vosk tab: talks to duck-voice (voice/duck_voice.py) on /run/duck-voice/voice.sock."""
import json
import socket

SOCKET = "/run/duck-voice/voice.sock"


def call(request, timeout=40):
    try:
        with socket.socket(socket.AF_UNIX) as s:
            s.settimeout(timeout)
            s.connect(SOCKET)
            s.sendall(json.dumps(request).encode() + b"\n")
            data = bytearray()
            while not data.endswith(b"\n"):
                part = s.recv(65536)
                if not part:
                    break
                data += part
                if len(data) > 4_000_000:
                    return {"ok": False, "error": "duck-voice trả về quá lớn."}
        return json.loads(data)
    except FileNotFoundError:
        return {"ok": False, "error": "Vịt chưa cài duck-voice (deploy/voice.sh)."}
    except (OSError, ValueError) as e:
        return {"ok": False, "error": f"Không nói chuyện được với duck-voice: {type(e).__name__}"}
