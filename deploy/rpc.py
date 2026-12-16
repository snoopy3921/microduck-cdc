"""One robotd call, printed as JSON: rpc.py METHOD [PARAMS_JSON] [SOCKET]"""
import json, socket, sys
method = sys.argv[1]
params = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
s = socket.socket(socket.AF_UNIX); s.settimeout(5)
s.connect(sys.argv[3] if len(sys.argv) > 3 else "/run/robotd.sock")
f = s.makefile("rw")
f.write(json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}) + "\n"); f.flush()
reply = json.loads(f.readline())
if "error" in reply: sys.exit("%s: %s" % (method, reply["error"]))
print(json.dumps(reply["result"]))
