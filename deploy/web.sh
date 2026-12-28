#!/bin/bash
# Install our web page (duck-web + web/) on the duck. Usage: web.sh install|rollback [host]   (default duck-cb6b)
# Needs DUCK_SUDO_PASS. Builds duck-web for aarch64 first (cargo zigbuild, as deploy/build.sh does).
# A new release that does not answer /api/session within 15 s is replaced by the previous one.
set -euo pipefail
DO=${1:?install|rollback}; HOST=${2:-duck-cb6b}; ROOT=$(cd "$(dirname "$0")/.." && pwd)
: "${DUCK_SUDO_PASS:?set DUCK_SUDO_PASS}"
BASE=/opt/robot/microduck-cdc/web
sudo_duck() { printf '%s\n' "$DUCK_SUDO_PASS" | ssh "$HOST" "sudo -S -p '' bash -ec '$1'"; }
if [ "$DO" = install ]; then
  (cd "$ROOT/firmware" && cargo zigbuild --locked --release --target aarch64-unknown-linux-gnu.2.31 -p duck-web --bin duck-web)
  STAGE=$(ssh "$HOST" 'mktemp -d /tmp/duck-web.XXXXXX')
  tar -C "$ROOT" -cz web | ssh "$HOST" "cat > $STAGE/web.tgz"
  scp -q "$ROOT/firmware/target/aarch64-unknown-linux-gnu/release/duck-web" "$ROOT/deploy/systemd/duck-web.service" "$HOST:$STAGE/"
  sudo_duck "
    REL=$BASE/\$(date +%Y%m%d-%H%M%S); mkdir -p \$REL
    tar -xzf $STAGE/web.tgz -C \$REL --no-same-owner
    install -m 755 $STAGE/duck-web \$REL/duck-web
    chown -R root:root \$REL; chmod -R u=rwX,go=rX \$REL
    OLD=\$(readlink -f $BASE/current || true)
    ln -sfn \$REL $BASE/current
    install -m 644 $STAGE/duck-web.service /etc/systemd/system/duck-web.service
    systemctl daemon-reload; systemctl enable duck-web >/dev/null 2>&1; systemctl restart duck-web
    for i in \$(seq 1 30); do curl -sf -o /dev/null http://127.0.0.1:8001/api/session && break; sleep 0.5; done
    if curl -sf -o /dev/null http://127.0.0.1:8001/api/session; then echo installed: \$REL
    else
      echo 'new duck-web does not answer: going back' >&2; journalctl -u duck-web -n 20 --no-pager >&2
      if [ -n \"\$OLD\" ] && [ -d \"\$OLD\" ]; then ln -sfn \$OLD $BASE/current; systemctl restart duck-web; fi; exit 1
    fi
    rm -rf $STAGE"
elif [ "$DO" = rollback ]; then
  sudo_duck "
    PREV=\$(ls -d $BASE/2* | sort | grep -v \"^\$(readlink -f $BASE/current)\$\" | tail -1)
    [ -n \"\$PREV\" ] || { echo no older release >&2; exit 1; }
    ln -sfn \$PREV $BASE/current; systemctl restart duck-web; echo back to \$PREV"
else echo "usage: web.sh install|rollback [host]" >&2; exit 1; fi
