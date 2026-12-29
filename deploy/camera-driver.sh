#!/bin/bash
# The camera driver with the whole field of view (firmware/imx219_cdc): the vendor imx219 driver plus a
# 2x2 binned 1640x1232 mode at 30 fps that reads the whole sensor (the built-in modes are a 1080p centre
# crop at 30 fps and the full array at 21). Usage: camera-driver.sh install|rollback [host]. Needs DUCK_SUDO_PASS.
# install: builds the module on the duck against its kernel headers, installs it to updates/, loads it at
#   boot, stops the built-in driver (initcall_blacklist on the extlinux append line, the old file kept as
#   extlinux.conf.before-imx219cdc) and enables imx219-cdc-link.service, which rebinds the CSI D-PHY and
#   the ISP once the module has the camera (the ISP stops waiting for it before modules load). Reboot after.
# rollback: back to the built-in driver. Reboot after.
# Never rmmod imx219_cdc while the camera is linked: the kernel oopses in v4l2_async_register_subdev.
set -euo pipefail
DO=${1:?install|rollback}; HOST=${2:-duck-cb6b}; ROOT=$(cd "$(dirname "$0")/.." && pwd)
: "${DUCK_SUDO_PASS:?set DUCK_SUDO_PASS}"
sudo_duck() { printf '%s\n' "$DUCK_SUDO_PASS" | ssh "$HOST" "sudo -S -p '' bash -ec '$1'"; }
EXT=/boot/extlinux/extlinux.conf
if [ "$DO" = install ]; then
  STAGE=$(ssh "$HOST" 'mktemp -d /tmp/imx219_cdc.XXXXXX')
  scp -q "$ROOT"/firmware/imx219_cdc/* "$HOST:$STAGE/"
  ssh "$HOST" "make -s -C /lib/modules/\$(uname -r)/build M=$STAGE modules"
  sudo_duck "
    K=\$(uname -r)
    install -D -m 644 $STAGE/imx219_cdc.ko /lib/modules/\$K/updates/imx219_cdc.ko; depmod -a \$K
    echo imx219_cdc > /etc/modules-load.d/imx219_cdc.conf
    install -m 755 $STAGE/imx219-cdc-link.sh /usr/local/sbin/imx219-cdc-link.sh
    install -m 644 $STAGE/imx219-cdc-link.service /etc/systemd/system/imx219-cdc-link.service
    systemctl daemon-reload; systemctl enable imx219-cdc-link.service
    cp -n $EXT $EXT.before-imx219cdc
    grep -q initcall_blacklist=imx219_i2c_driver_init $EXT || sed -i \"s|^\\(  append .*\\)\\\$|\\1 initcall_blacklist=imx219_i2c_driver_init|\" $EXT
    grep append $EXT; rm -rf $STAGE"
  echo "installed; reboot the duck (limp) to use it"
elif [ "$DO" = rollback ]; then
  sudo_duck "
    sed -i \"s| initcall_blacklist=imx219_i2c_driver_init||\" $EXT; grep append $EXT
    rm -f /etc/modules-load.d/imx219_cdc.conf
    systemctl disable imx219-cdc-link.service 2>/dev/null || true"
  echo "rolled back; reboot the duck (limp) to use the built-in driver"
fi
