#!/bin/bash
# Install detectd (firmware/detectd: the person model on the ISP self path) on the duck. Usage: [MODEL=x.rknn] detectd.sh install|rollback|off [host]
# MODEL: a cut person model (detectd/tools/cut_head.py) to put at models/person-cut-mmse.rknn, which the unit runs.
# REID: the person re-ID model (128x256, OSNet) to put at models/reid-osnet-x025.rknn.
# Needs DUCK_SUDO_PASS. A new release whose socket does not appear within 10 s is replaced by the previous one.
# robotd uses it when [follow] socket = "/run/detectd/detect.sock"; "off" stops it (set the socket back to mediad's first).
set -euo pipefail
DO=${1:?install|rollback|off}; HOST=${2:-duck-cb6b}; ROOT=$(cd "$(dirname "$0")/.." && pwd)
: "${DUCK_SUDO_PASS:?set DUCK_SUDO_PASS}"
BASE=/opt/robot/microduck-cdc/detectd
sudo_duck() { printf '%s\n' "$DUCK_SUDO_PASS" | ssh "$HOST" "sudo -S -p '' bash -ec '$1'"; }
if [ "$DO" = install ]; then
  (cd "$ROOT/firmware" && cargo zigbuild --locked --release --target aarch64-unknown-linux-gnu.2.31 -p detectd --bin detectd)
  STAGE=$(ssh "$HOST" 'mktemp -d /tmp/detectd.XXXXXX')
  scp -q "$ROOT/firmware/target/aarch64-unknown-linux-gnu/release/detectd" "$ROOT/deploy/systemd/detectd.service" "$HOST:$STAGE/"
  [ -z "${MODEL:-}" ] || scp -q "$MODEL" "$HOST:$STAGE/model.rknn"
  [ -z "${REID:-}" ] || scp -q "$REID" "$HOST:$STAGE/reid.rknn"
  sudo_duck "
    REL=$BASE/\$(date +%Y%m%d-%H%M%S); mkdir -p \$REL
    install -o root -g root -m 755 $STAGE/detectd \$REL/detectd
    mkdir -p $BASE/models
    [ ! -f $STAGE/model.rknn ] || install -o root -g root -m 644 $STAGE/model.rknn $BASE/models/person-cut-mmse.rknn
    [ ! -f $STAGE/reid.rknn ] || install -o root -g root -m 644 $STAGE/reid.rknn $BASE/models/reid-osnet-x025.rknn
    [ -f $BASE/models/person-cut-mmse.rknn ] || { echo \"no $BASE/models/person-cut-mmse.rknn: give MODEL=\" >&2; exit 1; }
    OLD=\$(readlink -f $BASE/current || true)
    ln -sfn \$REL $BASE/current
    install -m 644 $STAGE/detectd.service /etc/systemd/system/detectd.service
    systemctl daemon-reload; systemctl enable detectd >/dev/null 2>&1; systemctl restart detectd
    for i in \$(seq 1 20); do [ -S /run/detectd/detect.sock ] && break; sleep 0.5; done
    if [ -S /run/detectd/detect.sock ] && systemctl is-active -q detectd; then echo installed: \$REL
    else
      echo new detectd does not answer, going back >&2; journalctl -u detectd -n 20 --no-pager >&2
      if [ -n \"\$OLD\" ] && [ -d \"\$OLD\" ]; then ln -sfn \$OLD $BASE/current; systemctl restart detectd; fi; exit 1
    fi
    rm -rf $STAGE"
elif [ "$DO" = rollback ]; then
  sudo_duck "
    PREV=\$(ls -d $BASE/2* | sort | grep -v \"^\$(readlink -f $BASE/current)\$\" | tail -1)
    [ -n \"\$PREV\" ] || { echo no older release >&2; exit 1; }
    ln -sfn \$PREV $BASE/current; systemctl restart detectd; echo back to \$PREV"
elif [ "$DO" = off ]; then
  sudo_duck "systemctl disable --now detectd; echo detectd stopped"
else echo "usage: detectd.sh install|rollback|off [host]" >&2; exit 1; fi
