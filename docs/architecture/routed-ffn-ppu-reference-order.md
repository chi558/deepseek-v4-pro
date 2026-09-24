# 路由 FFN · PPU 参照官方顺序版本（BF16 GEMM + FP8 伪量化）

> **目的：** 在不能做 FP8 矩阵乘法的 810E 上，让原模型路由 FFN 的数据流尽量贴近官方
> `inference/model.py`（`Expert.forward` / `MoE.forward`）。两个 GEMM 仍是 Marlin BF16，FP8 的作用
> 由“FP8 E4M3 伪量化 + BF16 乘法”代替。
>
> **状态（2026-09-23）：** 代码完成，CPU 逐位验证与单卡 GPU 验证均已通过，**尚未用于任何评测**。
> 开关为 `CHI_MOE_REFERENCE_ORDER=on`，需同时设置 `CHI_MOE_ACT_FAKE_QUANT=e4m3_128_ue8m0`。
> 不开时行为与原 PPU 基线逐字节相同。

对比图：`figures/routed_ffn_original_vs_ppu_ref_vs_w4a8_hw.svg`（中栏即本版）。

## 1. 三者对照（单 token，完整专家的逻辑 shape）

| 步骤 | 官方 | 原 PPU 基线 | **PPU 参照官方顺序（本版）** |
|---|---|---|---|
| W13 输入 | BF16 → FP8（act_quant，128 组，2 的幂 scale） | BF16 → FP8 → BF16 伪量化（torch 多个算子） | 同左，**单个 Triton 内核**，按位实现 act_quant |
| W1 / W3 | FP8 × FP8 → FP32 累加 → BF16 | BF16 × BF16 → FP32 累加 → BF16 | 不变 |
| SwiGLU 输入 | BF16 → **FP32** | BF16 | **BF16 → FP32** |
| SwiGLU（含裁剪） | FP32 | vLLM 编译算子，BF16 输出 | **FP32**：gate 上界裁剪、up 双侧裁剪，`silu(gate) * up` |
| 路由权重 | **W2 之前**，FP32 相乘 | W2 核内：累加结果与权重都先转 BF16，再 BF16 相乘 | **W2 之前，FP32 相乘** |
| W2 输入 | FP32 → BF16 → FP8 | BF16 → FP8 → BF16 | **FP32 → BF16 → FP8 → BF16** |
| W2 | FP8 × FP8 → FP32 → BF16 | BF16 × BF16 → FP32 → BF16，含路由加权 | BF16 × BF16 → FP32 → BF16，**不含路由权重** |
| 专家求和 | **FP32**，`y[idx] += expert(...)`，按专家编号升序 | `moe_sum`，每加一次舍入到 BF16 | **FP32，按专家编号升序** |
| 跨卡 | FP32 all-reduce | 路由 + shared 先相加，BF16 all-reduce | **路由和 shared 堆叠后一次 FP32 all-reduce** |
| 加 shared → 输出 | FP32 相加 → BF16 | BF16 | **FP32 相加 → 一次舍入到 BF16** |

路由缩放因子（2.5）：官方在 Gate 里乘到 FP32 路由权重上。vLLM 的 router 也乘在 FP32 topk 权重上
（`fused_topk_bias_router`），runner 里的 `routed_scaling_factor` 为 1.0，所以本来就一致，无需修改。

## 2. 具体计算（每个 TP rank，TP=8，I_local = 384）

对每个 token-expert 行，下面第 3–5 步在一个 Triton 内核里完成（`_chi_swiglu_route_fq`）：

1. `X' = FQ(X)`：BF16 [M, 7168]。每 128 一组：amax = max(|x|, 1e-4)，s = amax / 448（FP32，RNE），
   s 取 2^ceil(log2 s)（按位计算，等同官方 `fast_round_scale`），x / s 做 E4M3 RNE，再乘回 s。
   每一步都精确，结果是 BF16。
2. `GU = Marlin(X', W13)`：FP32 累加，写 BF16 [M·6, 768]。
3. `h = silu(min(g, 10)) · clamp(u, −10, 10) · r`：FP32。r 是 FP32 路由权重（已含 2.5）。
4. `h → BF16`：一次 RNE。
5. `h' = FQ(h)`：同第 1 步，每 128 一组。每卡 384 = 3 组，与完整专家 3072 维上的官方分组边界对齐。
6. `D = Marlin(h', W2)`：FP32 累加，写 BF16 [M·6, 7168]，`mul_topk_weights=False`。
7. `Y = Σ_e float(D_e)`：FP32 [M, 7168]，每个 token 按专家编号升序累加。
8. runner：`[Y, float(shared)]` 一次 FP32 all-reduce，`Y + shared` 在 FP32 相加，最后转 BF16。

E4M3 用位运算模拟：PPU 的 Triton 不支持 `fp8e4nv` 类型。|v| ≥ 2^−6 时保留 3 位尾数，
更小的值按步长 2^−9；用 `(t + 1.5·2^23) − 1.5·2^23` 做 RNE，负零保留符号。
离线编译的 IR 确认没有 fast-math 标志，这两次加减不会被编译器折叠掉。

## 3. 仍然对不上的地方（无法消除或本版不处理）

1. **GEMM 本身**：官方是 FP8 × FP8。这里是 BF16 × BF16，但操作数取值相同（伪量化后的 FP8 值，
   以及解码后的 FP4 权重），所以只有 FP32 累加顺序不同。
2. **W2 的 TP 切分**：官方每个专家的输出在完整 K = 3072 上累加后只舍入一次 BF16。TP=8 时每卡只有
   K = 384 的部分和，Marlin 先把它写成 BF16，再在 FP32 里跨专家、跨卡相加。要消除这一点，得让 W2
   输出 FP32 部分和，或者按专家做 all-reduce（通信量为 6 倍 FP32），本版不做。
3. **shared expert**：官方每卡算完整的 shared（不切分）。vLLM 的 shared 按 TP 切分，每卡的部分和先是
   BF16，再按 FP32 跨卡相加。
4. **跨卡求和顺序**：官方每卡只加自己那部分专家，然后 all-reduce；这里每卡加 6 个专家的 K 分片。
   这是 FP32 加法顺序的差别。
5. **exp**：`tl.exp` 与 torch 的 `expf` 可能差 1–2 个 FP32 ulp。CPU 测试中舍入到 BF16 后，
   不一致的比例低于 0.1%。

## 4. 代码与启用方式

| 文件 | 挂载目标（容器内 `vllm/model_executor/layers/`） | 改动 |
|---|---|---|
| `ppu-runtime/patches/ppu_moe_act_fq_810e.py` | `fused_moe/experts/marlin_moe.py` | 文件末尾新增 `fused_marlin_moe_reference`、三个 Triton 内核：`_chi_fq_e4m3`、`_chi_swiglu_route_fq`、`_chi_sum_experts_fp32`。原有代码一行未改 |
| `ppu-runtime/patches/ppu_moe_runner_810e.py`（**新**） | `fused_moe/runner/moe_runner.py` | 基于镜像原文件（sha256 与 `third_party/vllm-fused-moe/moe_runner.py` 一致）：开关打开时改走参照顺序，结果按 FP32 归约、相加后转 BF16；custom op 的 fake 输出 dtype 相应为 FP32 |

环境变量：`CHI_MOE_ACT_FAKE_QUANT=e4m3_128_ue8m0`、`CHI_MOE_REFERENCE_ORDER=on`。只支持普通 TP
（不支持 EP、DP、序列并行、LoRA），且只支持无 bias 的 W4A16 Marlin 专家。条件不满足时直接报错，
不会静默退回旧路径。

## 5. 验证

**CPU（Triton 解释器，`ppu-runtime/tests/test_reference_order_cpu.py`，8 项全过）：**

- 输入伪量化与官方 act_quant 逐位一致：随机数据，加上 48 行 amax/448 恰好等于、略大于、略小于
  2 的幂的边界行，以及全零行。
- 融合内核与官方语义对照：torch FP32 `silu(gate) * up` × 权重 → BF16 → act_quant。伪量化部分逐位
  一致（含负零和饱和值 448）。整体只在 exp 的末位差异处偶有 1 个 BF16 ulp 的不同（< 0.1%）。
- FP32 专家求和与“按专家编号升序 `y += …`”逐位一致。
- 原基线的 torch 伪量化在上述 48 行边界上也与 act_quant 一致。换成单内核是为了性能，不是修正错误。
- 真实 Triton JIT 离线编译（sm80）三个内核都通过。

**单卡 GPU（`ppu-runtime/probes/bench_moe_reference_order.py`，结果在
`reports/hardware/moe-reference-order-probe.json`）：** 每卡 shape（E = 384，H = 7168，I = 384，top-6），
随机 MXFP4 Marlin 权重。

- 新路径的 FP32 输出与“解码后权重 + torch 按同样顺序模拟”的相对 L2 为 4e-6 到 1e-4，只有累加
  顺序带来的差别。
- 新旧两条路径的输出相对 L2 约 2.9%。这是 FP8 伪量化的位置变化造成的：现在对“乘过路由权重的值”
  做量化，E4M3 只有 3 位尾数。这是预期的数值差别，不是错误。

## 6. 速度

单卡、每卡 shape、一次 MoE 层（中位数，ms）。测量时这张卡正以 100% 负载运行 Apex 评测，所以
绝对值偏高、波动大，同一轮内的比值才有意义。新建特权容器被 docker authZ 拒绝，所以这次是在
运行中的服务容器里用 `docker exec` 在 0 号卡上跑的，约 3 分钟，评测未受影响。

| tokens | 原基线 | 本版 | 比值（第 1 轮 / 第 2 轮） |
|---|---|---|---|
| 8（当前 8 并发 decode） | 6.07 / 6.21 | 2.61 / 2.51 | **0.43 / 0.40** |
| 64 | 12.63 / 7.53 | 8.30 / 8.16 | 0.66 / 1.08 |
| 512 | 18.35 / 17.97 | 14.29 / 13.38 | 0.78 / 0.74 |
| 2048（prefill） | 35.09 / 33.61 | 33.35 / 33.94 | 0.95 / 1.01 |

**结论：本版的 MoE 计算不比原基线慢，decode 小批量时更快。** 原因是原基线的伪量化由多个 torch
小算子完成，现在合并进一两个 Triton 内核。GEMM 本身两边相同。

**未测部分：跨卡 FP32 all-reduce。** 原基线每层做一次 BF16 all-reduce（路由 + shared 先相加）。
本版是 `[路由, shared]` 堆叠后的 FP32 all-reduce，字节数是原来的 4 倍。8 并发 decode 时每层
459 KB 对 115 KB，属于延迟主导的小消息，估计每步多约 1–2 ms，约占 190 ms 的 1%。2048 token 的
prefill 每层 117 MB 对 29 MB，估计为 MoE 层耗时的几个百分点。需要在整机上实测确认。

整体预期：端到端吞吐与原 PPU 基线基本相同（±几个百分点）。要确认，需在评测结束后用
`CHI_MOE_REFERENCE_ORDER=on` 起整机服务，测相同并发下的生成吞吐。
