#!/bin/bash
# microduck-cdc: the imx219_cdc module binds the camera after the ISP stopped waiting for it
# (rkisp clears unready subdevs at boot); rebinding the CSI D-PHY and the ISP makes them find it.
for i in $(seq 1 100); do [ -e /sys/bus/i2c/drivers/imx219_cdc/2-0010 ] && break; sleep 0.1; done
[ -e /sys/bus/i2c/drivers/imx219_cdc/2-0010 ] || { echo "imx219_cdc has not bound the camera"; exit 1; }
if media-ctl -d /dev/media0 -p 2>/dev/null | grep -q "entity.*m00_b_imx219"; then echo "camera already linked"; exit 0; fi
echo rkisp-vir0 > /sys/bus/platform/drivers/rkisp/unbind
echo csi2-dphy0 > /sys/bus/platform/drivers/rockchip-csi2-dphy/unbind
echo csi2-dphy0 > /sys/bus/platform/drivers/rockchip-csi2-dphy/bind
echo rkisp-vir0 > /sys/bus/platform/drivers/rkisp/bind
# rkaiq_3A (colour: white balance, colour matrix, gamma, lens shading) attached to the ISP before this, at sysinit,
# with no camera on it: started again, it reads the camera's mode (its ExecStartPre pins it) and restarts mediad.
for i in $(seq 1 30); do media-ctl -d /dev/media0 -p 2>/dev/null | grep -q "entity.*m00_b_imx219" && { echo "camera linked"; systemctl --no-block restart rkaiq_3A.service; exit 0; }; sleep 0.1; done
echo "camera not linked"; exit 1
