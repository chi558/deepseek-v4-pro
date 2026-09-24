# quantization —— 路由 FFN 的 W4A8

只量化主模型的 `layers.<l>.ffn.experts.<e>.w1/w3/w2`：61 层 × 384 个路由专家 = 70,272 个矩阵。
每 token 选 6 个专家。router（`ffn.gate`）、shared expert、attention、KV cache、norm、
embedding、LM head、mHC 都不量化。

## 本次发布的 runtime：hw（硬件算术对齐版本）

完整说明、内核优化和吞吐预测见 [`../docs/architecture/routed-ffn-w4a8-npu-aligned.md`](../docs/architecture/routed-ffn-w4a8-npu-aligned.md)。

`runtime/` 是 **hw**。本次发布包含其内核、转换器和 CPU 测试；`deploy/` 与三个旧 v2 测试保留源工作区的历史实现及绝对路径。
本仓库不代表正在运行的服务状态。v2 运行时保留在源工作区历史提交 `4275a2d`，该提交不属于本次发布的 Git 历史。

| 矩阵 | 逻辑 shape (N×K) | 权重 group (N×K) | 每专家 scale_W（UE8M0） | activation |
|---|---|---|---|---|
| W1 / Gate | 3072 × 7168 | 64 × 128 | 48 × 56 | 每 token 沿 K 每 128 一组，E_A 为 INT8 |
| W3 / Up | 3072 × 7168 | 64 × 128 | 48 × 56 | 与 W1 共用同一份量化输入 |
| W2 / Down | 7168 × 3072 | 128 × 64 | 56 × 48 | 每 token、每选中专家沿 K 每 128 一组 |

权重 INT4 `[-7,7]`、activation INT8 `[-127,127]`，scale 一律是 `2^E`。权重 scale 在 checkpoint 里是
UE8M0（`F8_E8M0`，字节 u = E + 127，u = 0 表示全零块），加载时换算成内核的有符号 INT8 指数（全零为 `-128`）；
activation 的 E_A 由内核直接产生 INT8。分组与 v2 相同：W1/W3 64 × 128（GEMM 按 N64 × K128 分块），W2 128 × 64（N128 × K64）。GEMM 就是 `hardware_grouped/kernels.py`：K64 INT18 部分积 → 移位对齐到
公共指数（INT41）→ INT48 累加 → 一次 RNE 转 BF16。与 v2 相比的数据流变化：

1. SwiGLU：BF16 进 → **FP32 裁剪、SiLU、相乘** → 一次 RNE 出 BF16（自有内核 `swiglu_fp32`，
   不再用 vLLM 的编译算子 `silu_and_mul_with_clamp`）。
2. 路由权重：W2 GEMM 先输出 BF16，**再**乘 FP32 路由权重（FP32 相乘 → BF16），
   然后 FP32 求和 → BF16（`weighted_sum_experts`）。v2 是 W2 的 FP32 累加结果直接乘路由权重。
3. **没有专家输出 INT8 伪量化。** 路由求和与 shared 仍分开做 TP 归约（runner 标志
   `chi_routed_separate_tp_reduce`）。

**需要新 checkpoint。** 分组不变，但 scale 从 FP32 改为 2 的幂（UE8M0），
INT4 码随之改变；旧 checkpoint 不能复用，也不能从旧 INT4 再量化（会叠加两次误差）。
`convert_checkpoint.py --format chi_routed_w4a8_hw_v1 --output <新目录>/checkpoint`
从原始 MXFP4 重新转换。实测真实权重的相对 L2 误差：v2 平均 0.178，hw 平均 0.250（约 1.4 倍，
9 个抽样矩阵）。

部署时仓库根目录必须在 `PYTHONPATH` 上（`routed_w4a8_kernels.py` 直接 import
`quantization.hardware_grouped.kernels`，不复制一份）。`check=False` 不做主机同步，便于 CUDA graph；
GEMM 出错的块写 NaN，activation 量化被拒的 token 整行置 NaN。

| 文件 | 作用 |
|---|---|
| `chi_routed_w4a8.py` | 量化方法主体，`apply()` 顺序：`quantize_act_hw` → W13 `grouped_gemm_hw` → `swiglu_fp32` → `quantize_act_hw` → W2 `grouped_gemm_hw`（BF16，无路由权重）→ `weighted_sum_experts` |
| `routed_w4a8_kernels.py` | 两个胶水内核（FP32 SwiGLU、BF16 输入的路由加权求和），BF16 舍入用显式位运算 RNE |
| `quant_config.py` | 把 `config.json` 里的 `chi_routed_ffn_quant` 认成量化方法，只对 FusedMoE 生效（未改） |
| `moe_runner.py` | 上游 runner 的打补丁版；只改了标志名和注释 |

## 历史版本 v1 / v2

v1 与 v2 的 GEMM 相同（FP32 scale，W1/W3 64×128），v2 多一步专家输出 INT8 伪量化。
已完成的 SimpleQA（420/1000）是 v1，Apex Shortlist 是 v2。
源工作区历史版本：v1 对应 `0c05634:quantization/runtime-v1/chi_routed_w4a8.py`；
v2 对应 `4275a2d:quantization/runtime/chi_routed_w4a8.py`。源工作区信息见根目录 `SOURCE_SNAPSHOT.json`。
历史流水线、判分协议及完整成绩保留在源评测工程，本次发布收录对应的 FFN 图和架构说明。

## 其他子目录

- `convert/` —— `convert_checkpoint.py` 流式读官方 checkpoint，只替换路由 FFN 张量；
  `verify_checkpoint.py` 校验 64 个分片头与非目标张量元数据；`test_conversion.py` 用独立参考量化器对比
- `deploy/` —— `prepare_profile.py` 生成只改 config 的 overlay（权重用软链接复用，不重新量化）；
  `prepare_runtime.py` 生成独立补丁文件；`activate.py` 先在隔离 helper 上验证再加载，失败回滚
- `tests/` —— `test_hw_pipeline_cpu.py`：在 Triton 解释器上跑真实 `apply()`，与独立 NumPy/整数
  oracle 逐位比对，并核对转换器与 reference 量化器一致。`test_kernels.py`、`test_moe_integration.py`、
  `test_placement_cpu.py` 是历史 v2 测试，与当前 HW runtime 不兼容，因此不在默认 pytest 收集范围。
  本次发布未收录 HW 的设备集成测试（真实 FusedMoE + TP + CUDA graph）。

本次发布的 CPU 验证记录见 [`../docs/validation-2026-09-24.json`](../docs/validation-2026-09-24.json)。
`hardware_grouped/validation_*.json` 是源工作区既有验证记录；完整容器状态及历史转换记录留在源评测工程。
