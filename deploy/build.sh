#!/usr/bin/env bash
# Cross-compile firmware/ for the Radxa ZERO 3W (ARM64) into deploy/out/.
# Needs: rustup with the aarch64-unknown-linux-gnu target, and `pip install ziglang cargo-zigbuild`.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TARGET=aarch64-unknown-linux-gnu
command -v cargo-zigbuild >/dev/null || { echo "cargo-zigbuild missing: pip install ziglang cargo-zigbuild" >&2; exit 1; }
cd "$ROOT/firmware"
export DUCK_REVISION="${DUCK_REVISION:-$(git -C "$ROOT" rev-parse HEAD)}"
# glibc 2.31: older than the board's 2.41, so the result always loads there.
cargo zigbuild --locked --release --target "$TARGET.2.31" \
  -p robotd --bin robotd -p robotctl --bin robotctl -p configd --bin configd
OUT="$ROOT/deploy/out"; mkdir -p "$OUT"
for b in robotd robotctl configd; do
  install -m 755 "${CARGO_TARGET_DIR:-target}/$TARGET/release/$b" "$OUT/$b"
done
(cd "$OUT" && sha256sum robotd robotctl configd | tee SHA256SUMS)
