#!/usr/bin/env bash
# HOME on the floor with robotd: how the trunk leans with both feet pressed flat, and how it falls
# once let go. Records robotd's state (deploy/record.py: IMU gravity, joints, targets) the whole time.
# Usage: home_test.sh <out.jsonl> [host]. No sudo; robotd must be running.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:?usage: home_test.sh <out.jsonl> [host]}"; HOST="${2:-duck-cb6b}"
rpc() { ssh "$HOST" python3 -I - "$@" < "$HERE/rpc.py"; }
mark() { printf '{"mark": "%s", "at": %s}\n' "$1" "$(date +%s.%N)" >> "$OUT.marks"; }
: > "$OUT.marks"
ssh "$HOST" python3 -I - --seconds 120 < "$HERE/record.py" > "$OUT" &
REC=$!
trap 'rpc robot.relax >/dev/null 2>&1 || true; kill $REC 2>/dev/null || true' EXIT
sleep 2
read -r -p "1) Giữ vịt đứng thẳng trên sàn, rồi Enter: servo về HOME trong 2 s. " _
mark init; rpc robot.init
sleep 3
read -r -p "2) Ép hai bàn chân phẳng xuống sàn, giữ thân, đếm 3 s rồi Enter. " _
mark flat_end
read -r -p "3) Buông tay (để tay hờ), chờ nó ngã hẳn rồi Enter: servo thả lỏng. " _
mark released_end
rpc robot.relax
sleep 1
kill $REC 2>/dev/null || true
trap - EXIT
echo "$(grep -c '"q"' "$OUT") samples in $OUT (marks in $OUT.marks)"
