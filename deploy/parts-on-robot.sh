#!/usr/bin/env bash
# Runs on the robot as root, started by parts.sh. Only switches things off and on; deletes nothing.
set -euo pipefail
USER_=radxa
# part -> systemd units | pattern of its crontab lines
declare -A UNITS=(
  [robotd]="robotd" [pad]="padd" [studio]="microduck-studio" [config]="configd btd"
  [camera]="rkaiq_3A mediad duck-mediad-lan duck-camera-canh" [tof]="tofd"
  [audio]="aic3104-init" [voice]="microduck-voice-prepare duck-echo"
  [updater]="microduck-updater-engine microduck-update-control"
)
declare -A CRON=( [follow]="/home/radxa/follow" [thermal-log]="/home/radxa/duck-thermal/" [autostand]="/home/radxa/duck-autostand/" )
# Off in this order: whatever commands the robot goes before robotd.
ORDER="follow autostand thermal-log voice studio pad updater camera tof config audio robotd"
# Never touched: ssh, NetworkManager, microduck-netcheck (hotspot when wifi is lost), microduck-firstboot.

known() { [[ " $ORDER " == *" $1 "* ]] || { echo "unknown part: $1 (one of: $ORDER)" >&2; exit 1; }; }
cron_lines() { crontab -u $USER_ -l 2>/dev/null || true; }
pids() {   # processes started by a crontab part: working in its folder, or running its script
  local p="${CRON[$1]%/}" d pid
  for d in /proc/[0-9]*; do pid=${d#/proc/}; [ "$pid" = $$ ] && continue
    if [ "$(readlink "$d/cwd" 2>/dev/null)" = "$p" ] || tr '\0' ' ' <"$d/cmdline" 2>/dev/null | grep -q "^python3 -I $p/"; then echo "$pid"; fi
  done
}
off() {
  if [ -n "${CRON[$1]:-}" ]; then
    cron_lines | sed "\\|^[^#].*${CRON[$1]}|s|^|#OFF |" | crontab -u $USER_ -
    local p; for _ in 1 2 3; do p="$(pids "$1")"; [ -z "$p" ] && break; kill $p 2>/dev/null || true; sleep 1; done
    p="$(pids "$1")"; [ -z "$p" ] || echo "still running in $1: $p" >&2
  else systemctl disable --now ${UNITS[$1]} 2>&1 | grep -v Removed || true; fi
}
on() {
  if [ -n "${CRON[$1]:-}" ]; then
    cron_lines | sed "\\|^#OFF .*${CRON[$1]}|s|^#OFF ||" | crontab -u $USER_ -
    echo "$1 starts at the next reboot"
  else systemctl enable --now ${UNITS[$1]} 2>&1 | grep -v Created || true; fi
}
status() {
  local part u s
  for part in $ORDER; do
    if [ -n "${CRON[$part]:-}" ]; then
      s="cron $(cron_lines | grep -v '^#' | grep -c "${CRON[$part]}" || true) line(s), $(pids "$part" | wc -l) process(es)"
    else s=""; for u in ${UNITS[$part]}; do s+="$u=$(systemctl is-enabled $u 2>/dev/null || true)/$(systemctl is-active $u 2>/dev/null || true) "; done; fi
    printf '%-12s %s\n' "$part" "$s"
  done
}
case "$1" in
  status) status ;;
  on|off) known "$2"; $1 "$2"; status ;;
  bare) [ -f /home/$USER_/crontab.before-bare ] || cron_lines >/home/$USER_/crontab.before-bare
        for part in $ORDER; do off "$part"; done; status ;;
  *) echo "status | bare | on PART | off PART" >&2; exit 1 ;;
esac
