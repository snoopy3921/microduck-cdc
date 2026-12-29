#!/bin/bash
# Our mediad (firmware/mediad): the camera's whole field of view over WebRTC. Usage: mediad.sh install|stock [host]
# Needs DUCK_SUDO_PASS and the imx219_cdc driver (deploy/camera-driver.sh). The duck's half is mediad-on-robot.sh.
#   install: builds and runs it in place of Pollen's mediad; detectd gets the whole picture's intrinsics.
#            robotd (Follow) reads the same intrinsics from config/robotd.toml's [media.intrinsics].
#   stock:   back to Pollen's mediad and its 1080p crop. Take [media.intrinsics] out of config/robotd.toml too.
set -euo pipefail
DO=${1:?install|stock}; HOST=${2:-duck-cb6b}; ROOT=$(cd "$(dirname "$0")/.." && pwd)
: "${DUCK_SUDO_PASS:?set DUCK_SUDO_PASS}"
STAGE=$(ssh "$HOST" 'mktemp -d /tmp/mediad.XXXXXX')
scp -q "$ROOT/deploy/mediad-on-robot.sh" "$HOST:$STAGE/"
if [ "$DO" = install ]; then
  (cd "$ROOT/firmware" && cargo zigbuild --locked --release --target aarch64-unknown-linux-gnu.2.31 -p mediad --bin mediad)
  scp -q "$ROOT/firmware/target/aarch64-unknown-linux-gnu/release/mediad" "$HOST:$STAGE/"
  # The [media.intrinsics] block of config/robotd.toml, for detectd's config file.
  {
    echo '# >>> microduck-cdc mediad intrinsics'
    sed -n '/^\[media.intrinsics\]$/,/^distortion = /p' "$ROOT/config/robotd.toml"
    echo '# <<< microduck-cdc mediad intrinsics'
  } > "$ROOT/deploy/out/intrinsics.toml"
  grep -q '^fx = ' "$ROOT/deploy/out/intrinsics.toml" || { echo "no [media.intrinsics] in config/robotd.toml" >&2; exit 1; }
  scp -q "$ROOT/deploy/out/intrinsics.toml" "$HOST:$STAGE/"
fi
printf '%s\n' "$DUCK_SUDO_PASS" | ssh "$HOST" "sudo -S -p '' bash $STAGE/mediad-on-robot.sh $DO $STAGE"
