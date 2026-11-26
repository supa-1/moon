# 2026-11-15 固定 A6 初始化测试固件

本目录为本次测试固件源码。以项目根目录 README.md 为准；不包含旧抓取固件的上电自动回位。

主流程 Core/Src/main.c 初始化外设后调用 diag_transport.c；上电不发送 CAN。diag_core.c 只在显式 INIT 后发送用户确认的四条固定 A6 指令，顺序 J2、J3、J4、J1。

构建采用根目录 build_firmware.py 和本机 ARM Compiler 6，已生成 build/bpx_a6_init.hex。Keil 手动编译前先运行根目录 generate_config.py。GCC/ 为历史构建支持，此次没有通过该脚本构建，不用其中的旧版本说明或输出文件代替本次固件。
