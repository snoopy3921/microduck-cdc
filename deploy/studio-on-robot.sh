#!/usr/bin/env bash
# Runs on the robot as root, started by studio.sh. Goes back by itself if the new Studio does not answer.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
BASE=/opt/robot/microduck-cdc/studio
CONF=/etc/systemd/system/microduck-studio.service.d/zzzzzzzzz-studio-cdc.conf
TOOL=/usr/local/sbin/microduck-cdc-config          # changes the settings of the Config tab, and only those
SUDOERS=/etc/sudoers.d/microduck-cdc-config        # lets Studio (user radxa) run that one program as root

# healthy WHERE: Studio answers and runs from the folder WHERE
healthy() {
  for _ in $(seq 60); do      # it takes 12-17 s to start
    case "$(curl -s -m 3 http://127.0.0.1:8000/healthz || true)" in *"\"runtime_root\":\"$1"*) return 0 ;; esac
    sleep 1
  done
  return 1
}
restart() { systemctl daemon-reload; systemctl reset-failed microduck-studio 2>/dev/null || true; systemctl restart microduck-studio; }

case "$1" in
  install)
    REL="$BASE/$(date +%Y%m%d-%H%M%S)"; OLD="$(mktemp)"; WAS="$(systemctl is-enabled microduck-studio || true)"
    [ -f "$CONF" ] && cp "$CONF" "$OLD"
    mkdir -p "$REL/studio"
    tar -xzf "$HERE/studio.tgz" -C "$REL/studio" --no-same-owner
    # Bytecode now, as root: Studio runs as radxa and cannot write __pycache__ in this root-owned tree, so without
    # it every start compiled all 260 files again (imports 10.1 s -> 3.5 s on the duck, 2026-12-28).
    python3 -m compileall -q -j 4 -x '/web/' "$REL/studio" >/dev/null || echo "compileall failed: Studio still runs, only slower to start" >&2
    chown -R root:root "$REL"; chmod -R u=rwX,go=rX "$REL"
    cp /opt/microduck/software/current/suite-version.json "$REL/"     # Studio reads its suite version next to itself
    sed "s|@RELEASE@|$REL|" "$HERE/zzzzzzzzz-studio-cdc.conf" >"$CONF"; chmod 644 "$CONF"
    install -o root -g root -m 755 "$REL/studio/deploy/microduck-cdc-config" "$TOOL"
    echo "radxa ALL=(root) NOPASSWD: $TOOL set" >"$SUDOERS.new"; chmod 440 "$SUDOERS.new"
    visudo -cqf "$SUDOERS.new" && mv "$SUDOERS.new" "$SUDOERS" || { rm -f "$SUDOERS.new"; echo "Config tab will be read-only: sudo rule not accepted" >&2; }
    if restart && healthy "$REL"; then
      systemctl enable microduck-studio 2>/dev/null; rm -f "$OLD"; echo "installed: $REL"; exit 0
    fi
    journalctl -u microduck-studio -n 25 -o cat --no-pager >&2 || true
    if [ -s "$OLD" ]; then cp "$OLD" "$CONF"; else rm -f "$CONF"; fi
    rm -f "$OLD"; restart || true
    [ "$WAS" = enabled ] || systemctl stop microduck-studio
    echo "new Studio did not answer: put the previous one back" >&2; exit 1 ;;
  rollback)
    rm -f "$CONF" "$TOOL" "$SUDOERS"; restart
    healthy /opt/microduck/software/ && echo "stock Studio is back" || { echo "stock Studio does not answer" >&2; exit 1; } ;;
  *) exit 1 ;;
esac
