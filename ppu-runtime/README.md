# PPU 参考顺序的 MoE 实现

这里收录 FFN 三列对比图中 PPU 路径的实现与验证：

- `patches/ppu_moe_act_fq_810e.py`：activation FP8 伪量化，以及参照官方顺序的 Triton 内核。
- `patches/ppu_moe_runner_810e.py`：参考顺序的 MoE runner，配合 `CHI_MOE_REFERENCE_ORDER=on`。
- `tests/test_reference_order_cpu.py`：用 Triton CPU 解释器核对量化、SwiGLU、路由和专家归约。
- `probes/bench_moe_reference_order.py`：源工作区的设备探针，运行需要对应的厂商环境。

流程和开关约定见 [参考顺序说明](../docs/architecture/routed-ffn-ppu-reference-order.md)，
历史探针记录见 [moe-reference-order-probe.json](../reports/hardware/moe-reference-order-probe.json)。

本次发布只收录与路由 FFN 对比有关的部分；完整服务启动与 attention 兼容补丁仍属于源运行工程。
