# 路由 FFN 技术说明

| 文档 | 内容 |
|---|---|
| [官方原始数据流](architecture/routed-ffn-original.md) | 官方 MXFP4 权重、FP8 activation、dtype、shape 与专家归约 |
| [W4A8 v1/v2](architecture/routed-ffn-w4a8.md) | FP32 scale 的历史量化实现、分组和性能记录 |
| [v2 profile](architecture/w4a8-v2-profile.md) | 专家输出 INT8 伪量化的历史运行版本 |
| [PPU 参照官方顺序](architecture/routed-ffn-ppu-reference-order.md) | 与三列图中栏对应的补丁、路由位置和 FP32 归约 |
| [W4A8 HW](architecture/routed-ffn-w4a8-npu-aligned.md) | 本次 runtime 的 UE8M0 scale、整数 GEMM、SwiGLU 和舍入 |
| [发布验证](validation-2026-09-24.json) | 本次发布实际运行的 CPU 测试和环境 |

架构文档保留开发时的记录。文中的“当前服务”“尚未部署”、吞吐预测、评测进度和本机路径均以文档记录日期为准。
源工作区的历史 commit 和未收录的运行记录不属于本仓库历史；本次发布的范围及复现入口以根目录 README 为准。
