# GNU ARM 构建与 HEX 导出

1.5.0 使用本目录免费 GNU Arm 工具链生成配套 HEX，避免依赖 Keil 试用版的 32 KiB 链接限制。新源码的 Keil 工程仍保留；实际 Keil 构建结果以当前验证说明为准。

```bash
python firmware/GCC/build.py --export-hex
```

成功后生成 `build/gcc/bpx_jetson_arm.hex`。导出前核对链接后的98项向量、初始栈指针和复位入口。脚本仅编译和导出，不烧录。交付版本的文件名另标为 `bpx_jetson_arm_v1.5.0.hex`。

标准 Keil 工程仍在 `../MDK-ARM/STM32F407IGHx.uvprojx`。本目录为独立的 GNU Arm Embedded 工具链构建检查，不改变 Keil 工程。

从工程根目录运行：

```bash
python firmware/GCC/build.py
```

需要 PATH 中已有 `arm-none-eabi-gcc`（包含 newlib/newlib-nano）和 Python 3.10+。可用 `--cc` 和 `--output` 指定路径。脚本读取 MDK 目标中的 C 源文件，并加入 GNU 启动代码及 newlib 堆支持，生成 `build/gcc/bpx_linkcheck.elf`、MAP 和源文件哈希记录；不加 `--export-hex` 时不导出 HEX，任何模式均不调用下载器。

GNU 启动文件的 98 项向量顺序来自随项目交付的 ST MDK 启动文件，保留原许可说明，每次构建自动比较；实现 data/bss 初始化、SystemInit、C 库初始化和 main。链接布局为 STM32F407IG 的 1 MiB Flash、128 KiB 主 SRAM，64 KiB CCM 未使用。最小堆预算 4 KiB，中断栈预算 8 KiB；newlib 堆不进入预留栈区。

该检查可以发现符号缺失、链接冲突、Flash/SRAM 静态溢出及向量表差异。链接成功不验证实际晶振、时钟、引脚、电机协议或运行时栈峰值，也不等同于 Keil 构建通过。实际烧写前仍须按 MCU/控制板实物和项目接入文档完成核对、使用对应工程构建。
