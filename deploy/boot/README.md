# Bootloader with UART2 silent (2026-12-28)

UART2 (M0, 1.5 Mbaud) is the RK3566 debug UART and, on the duck, the servo bus (/dev/ttyS2). The stock
bootloader (Radxa u-boot-rk2410 2017.09-64-39cd993, idbloader at SD sector 64, u-boot.itb at 16384) printed
the DDR blob, SPL, BL31 and U-Boot logs onto the servo wires at every boot.

`idbloader-silent.img` is the same package's idbloader with one DDR-blob setting changed through rkbin's
ddrbin_tool (`ddrbin-param-silent.txt`): `uart id=15` (rkbin guide: "0xf will disable uart") and
`dis_train_print=1`. The blob hands that to the later stages as ATAG_SERIAL enable=0: the vendor SPL and
U-Boot set GD_FLG_DISABLE_CONSOLE (spl.c board_init_f_boot_flags, param.c param_parse_pre_serial) and BL31
registers no console. No OP-TEE in this FIT. u-boot.itb is unchanged.

Rebuilt: ddr = idbloader sectors 4..119, spl = 120..627; `ddrbin_tool.py rk3566 ddrbin-param-silent.txt ddr.bin`;
`mkimage -n rk3568 -T rksd -d ddr.bin:spl.bin idbloader-silent.img` (repacking the untouched parts gives the
stock file byte for byte). Written on duck-cb6b 2026-12-28 17:00 and it booted normally.

- silent:   sha256 6a72fea0697e6fca814bee16abfea2b1644b2ba9237f875471b319a7766d4ec0
- stock:    sha256 223a45037a525be696ef5ed370abb78401a8bb9b98a6fb18fc4b735b5cb26e35  (from the -64 .deb, usr/lib/u-boot/radxa-zero3/)

Side effect: no U-Boot prompt any more (console off). To go back, from a PC with the card in a reader:
`dd if=idbloader.img of=/dev/sdX bs=512 seek=64 conv=notrunc,fsync` with the stock file (also in the
laptop backup microduck-cdc-train/_local/boot-backup/duck-cb6b-sd-first16MiB.bin, sectors 64..).
