# 路由 FFN · W4A8 hw：与 NPU 完全对齐版本

> **版本标注：与 NPU 完全对齐版本（hw）。** 路由 FFN 的两个 GEMM 按 NPU 的硬件算术逐位实现
> （`figures/w4a8_hardware_grouped_gemm_algorithm.svg`），格式名 `chi_routed_w4a8_hw_v1`。
>
> **状态（2026-09-23）：代码完成、CPU 逐位验证通过、尚未部署。** 当前服务仍是 v2
> （`expert-output-int8-v2`，Apex Shortlist 在跑），本版的任何文件都没有进入服务容器。
> 部署需要**新的 checkpoint**（见第 4 节）和一次 GPU 集成验证（见第 7 节）。

代码：`quantization/runtime/`（方法与胶水内核）、`quantization/hardware_grouped/kernels.py`（GEMM 与
activation 量化）、`quantization/convert/convert_checkpoint.py --format chi_routed_w4a8_hw_v1`（权重转换）。

## 1. 与 v2 的区别

| 项目 | v2（当前服务） | hw（本版） |
|---|---|---|
| 权重分组 W1/W3 | 64 × 128（scale [48, 56]） | 64 × 128（scale [48, 56]），**不变**；GEMM 按 N64 × K128 分块，正好一块一个权重组 |
| 权重分组 W2 | 128 × 64（scale [56, 48]） | 128 × 64，不变；GEMM 按 N128 × K64 分块 |
| 权重 scale | FP32 任意值 | **2^E，以 UE8M0 存储**（字节 u = E + 127；u = 0 表示全零块），加载时转成内核的有符号 INT8 指数 |
| activation scale | FP32 任意值 | **2^E，E 为内核内的有符号 INT8 指数**；-128 表示全零组 |
| GEMM 累加 | 每组 INT32 → 乘两个 FP32 scale → FP32 跨组累加 | **每个 K 步一个 INT18 部分积 → 移位对齐公共指数（INT41）→ INT48 累加 → 一次 RNE 转 BF16** |
| SwiGLU | vLLM 编译算子 `silu_and_mul_with_clamp`，BF16 进出，内部精度无源码可查 | **自有内核：BF16 进，FP32 裁剪 / SiLU / 相乘，一次 RNE 出 BF16** |
| 路由权重的输入 | W2 的 FP32 累加结果 | **W2 输出的 BF16** |
| 专家输出 INT8 伪量化 | 有（求和前逐专家 group128） | **无** |
| 路由求和与 shared | 分开做 TP 归约后相加 | 不变 |

## 2. 数据流（单 token，每个 TP rank，TP=8）

每 token 选 6 个路由专家。每卡中间维 I = 3072 / 8 = 384，W1/W3 融合为 W13（N = 768）。

| # | 步骤 | 输入 | 输出 | 说明 |
|---|---|---|---|---|
| 1 | activation 量化 `quantize_act_hw` | X：BF16 [1, 7168] | qA：INT8 [1, 7168]；E_A：INT8 [1, 56] | 每 128 一组，E = ceil(log2(absmax / 127))，RNE，范围 [-127, 127]；全零组 E = -128 |
| 2 | W13 GEMM `grouped_gemm_hw` | qA, E_A；W13：INT4 [768, 7168]；E_W：INT8 [12, 56]（由 UE8M0 载入时换算） | GU：BF16 [1, 768] | 算法见第 3 节；6 个选中专家各算一行 |
| 3 | SwiGLU `swiglu_fp32` | GU：BF16 [1, 768]（前 384 gate，后 384 up） | H：BF16 [1, 384] | gate 只做上界裁剪 min(g, 10)，up 双侧裁剪 [-10, 10]；`g / (1 + exp(-g)) * u` 全程 FP32；一次 RNE 到 BF16 |
| 4 | activation 量化 | H：BF16 [1, 384] | qH：INT8；E_H：INT8 [1, 3] | 同第 1 步，每 token-expert 一行 |
| 5 | W2 GEMM | qH, E_H；W2：INT4 [7168, 384]；E_W：INT8 [56, 6] | D：BF16 [1, 7168] | 同第 3 节；**不含路由权重** |
| 6 | 路由加权与求和 `weighted_sum_experts` | 6 个 D：BF16；r：FP32 [1, 6] | Y：BF16 [1, 7168] | 每专家 BF16(D) × FP32 r 在 FP32 相乘、RNE 到 BF16；再按专家序 0..5 FP32 累加，RNE 到 BF16 |
| 7 | TP 归约与 shared | Y（路由）与 shared 输出 | FFN 输出 BF16 | 两路堆叠做一次 all-reduce，各自求和；路由输出做原有 transform 后加 shared。**不做任何输出量化** |

逻辑 shape（完整专家）：W1/W3 [3072, 7168]，scale_W [48, 56]；W2 [7168, 3072]，scale_W [56, 48]。

## 3. GEMM：硬件算术（与算法图逐位一致）

GEMM 的分块就是权重的量化块（`group = (GN, GK)`），与 `figures/w4a8_hardware_grouped_gemm_algorithm.svg` 一致：

| 矩阵 | 输出块 GN | K 步 GK | 每步 | 每卡轮数 | E_A 下标 | 每卡输出块数 |
|---|---|---|---|---|---|---|
| W13（W1/W3） | 64 | 128 | [1, 128] × [128, 64] | 7168 / 128 = 56 | g（一步正好一个 activation 组） | 768 / 64 = 12 |
| W2 | 128 | 64 | [1, 64] × [64, 128] | 384 / 64 = 6 | g // 2（相邻两步共用） | 7168 / 128 = 56 |

对一个输出块 j（GN 个输出通道）和一个 token-expert 行：

1. **公共指数（预扫描）。** 对每个 K 步 g，E_P[g] = E_A[g·GK / 128] + E_W[j, g]。只有两侧都不是
   全零组的步参与。E_common = max_g E_P[g] − 23。E_P、E_common 必须落在 INT8，否则报错。
2. **逐块整数乘法。** P_g = qA_g · qW_{j,g}ᵀ，INT8 × INT8。数值界是 INT18
   （|P| ≤ GK × 127 × 8，GK = 128 时为 130048 < 2^17），用 INT32 容器。
3. **移位对齐。** δ = E_P[g] − E_common ≤ 23。δ ≥ 0 时左移 δ，δ < 0 时**算术右移**（向负无穷
   截断，低位丢弃）。结果在 INT41 内。
4. **累加。** 符号扩展后 INT48 累加（K ≤ 8192 时最多 8192 / GK 项，|S| < 2^46，不会溢出）。
5. **输出。** K 循环结束后 C_j = BF16(S × 2^E_common)，只做一次 RNE。每个输出块各有自己的 E_common。

出错处理：指数越界、BF16 溢出的块写 NaN 并记录状态码；activation 量化被拒（NaN/Inf、指数越界）的
token 整行置 NaN。服务路径 `check=False` 不做主机同步，因此可以 CUDA graph 捕获。

## 4. 权重格式与 checkpoint

**需要重新生成 checkpoint，旧的 v1/v2 checkpoint 不能用。** 分组与 v2 相同（W1/W3 64×128，W2 128×64），
但 scale 从 FP32 任意值改为 2 的幂（UE8M0），INT4 码随之全部改变。也不能在旧 INT4 上再量化，那样会叠加两次舍入误差。

转换从原始 MXFP4 权重出发：先解码（FP4 × 2^E8M0，在 BF16 中精确），再对每个权重块（W1/W3 为 64 × 128，W2 为 128 × 64）取
E_W = ceil(log2(absmax / 7))，然后 RNE、裁剪到 [-7, 7]，并按“偶数 K 低半字节、奇数 K 高半字节”打包。
scale 以 **UE8M0** 存为 `…w{1,2,3}.scale`（safetensors dtype `F8_E8M0`，与官方 checkpoint 的专家 scale 同一格式）：
字节 u = E_W + 127 表示 2^E_W；u = 0 保留给全零块，因此数据指数范围是 [-126, 127]，超出时转换报错；u = 255（UE8M0 的 NaN）不会写出。
V4 的加载器把专家的 `F8_E8M0` scale 按 uint8 原样读入；`process_weights_after_loading` 一次性换算成内核用的 INT8 指数
（E = u − 127，u = 0 → −128），**硬件 GEMM 内核不变**。其余张量原样拷贝。

```
python quantization/convert/convert_checkpoint.py --format chi_routed_w4a8_hw_v1 \
    --output /workspace/chi/deepseek-v4-pro-w4a8-hw/checkpoint
```

上一次转换用 16 个进程约 27 分钟，产物约 760 GB。转换器对真实矩阵的输出与独立参考量化器
`hardware_grouped/reference.py` 逐位一致。

**精度代价（实测，9 个真实矩阵抽样，相对 L2 误差）：** v2 平均 0.178，hw 平均 0.250，约 1.4 倍。
这是 2 的幂 scale 本身的代价，不是实现问题。

## 5. 内核优化（全部逐位不变）

对 `grouped_gemm_hw` 做了四项改动。每一项都保持输出逐位相同，由 CPU 测试对照 INT64 参考路径和
NumPy 整数 oracle 验证。

| 改动 | 做法 | 为什么逐位不变 |
|---|---|---|
| INT32 双肢累加 | 每个对齐项拆成 t = hi · 2^23 + lo，hi、lo 分别用 INT32 累加，K 循环结束后一次合成 INT64 | 算术右移即 floor，拆分是恒等式。界：\|Σhi\| < 2^23，Σlo < 2^30 |
| 地址外提、去掉边界掩码 | 指针在循环外算好，每轮只加标量；N % 128 == 0 且 K % 64 == 0 时（V4 的每卡 shape 都满足）不加掩码 | 只改寻址；路由外的行读第 0 行，结果不写回、P 已清零 |
| 半字节符号扩展 | 在 INT8 上做 `(b << 4) >> 4` 和 `b >> 4` | 与“≥ 8 减 16”等价 |
| split-K（decode 小网格） | K 范围切成若干段，各自算 INT64 部分和，finalize 内核相加后一次转 BF16 | 整数加法满足结合律；E_common 仍按全 K 求 |

`split_k='auto'` 只在网格小于约 1024 个程序、且每段至少 8 个 K 步时才切。W2（每卡 K = 384，只有 6 步）和
prefill 都不切；decode 的 W13 是否切取决于命中的专家块数。split 模式下 BF16 溢出只毒化出错的那一行，不毒化整个 16 行块；
正常数值不受影响。1024 与最多 8 段是未实测的起点，需要在空闲卡上调。
`INT64` 参考路径保留在 `validate=True` 或 `right_shift='nearest_even'` 时使用。

**离线编译对比**（Triton → LLVM IR，sm80 目标，无需 GPU；K 循环体每轮）：

| 形状（每卡） | 改前 | 改后 |
|---|---|---|
| W13：N = 768，K = 7168 | 722 条，其中 64 位运算 63 条 | **454 条，64 位运算 5 条（−37%）** |
| W2：N = 7168，K = 384 | 722 条，其中 64 位运算 63 条 | **454 条，64 位运算 5 条（−37%）** |
| W13 改为 64 × 128 分块后 | — | 每步 492 条 × 56 步、64 个输出；折合每个输出约 430 条，与 128 × 64 分块的约 397 条相近 |

一条 64 位整数运算在机器层面是 2–4 条 32 位指令，所以机器指令的减少会大于 37%。
这是指令数，不是计时；计时要等空闲卡。

## 6. 吞吐预测：本版比全精度慢几倍

**结论：约 1.1 倍（区间 1.0–1.3 倍）。** 未优化的原版 hw 内核约 1.3 倍，当前服务的 v2 为 2 倍。
decode 场景，8 并发。

**实测锚点。**

- v2（当前服务）8 并发：生成吞吐 20.8–21.6 token/s（vLLM 日志，2026-09-23），每步约 381 ms。
- 全精度基线在同一并发下约为 v2 的 2 倍，即约 42 token/s、每步约 190 ms，每层约 3.1 ms（61 层）。
  所以 v2 每层多出约 3.1 ms。
- v2 各内核的分解（`routed-ffn-w4a8.md` §7.1，64 并发）：94% 在两个 grouped GEMM 里，W13 25.7 ms、
  W2 6.0 ms。主因是权重加载写法把每个字节取两遍并退化为逐元素 gather，这个问题 v2 至今未修。
  按 8 并发下命中的专家块数（约 46 / 384）缩放：W13 ≈ 3.1 ms，W2 ≈ 0.7 ms。
- hw 原版内核（`hardware_grouped/validation_review.json`）：1 token、top-8、N = 4096、K = 7168 耗时
  1.05 ms。这是 256 个程序 × 112 轮，与 decode 时 W13 的 276 个程序 × 112 轮几乎同规模。
  W2 按程序-轮次数折算约 0.5 ms。hw 路由 FFN 合计约 1.6 ms，另有胶水内核约 0.1 ms。

两组内核计时都是在卡上满载跑评测时测的，绝对值偏高，但条件相同，比值可用。

**模型。** 设 v2 路由 FFN 每层耗时为 M_v2，全精度的 Marlin 路由 FFN 为 M_m，其余部分不变。
v2 − 全精度 = M_v2 − M_m ≈ 3.1 ms；取 M_m ≈ 0.4–0.8 ms，则 M_v2 ≈ 3.5–3.9 ms。
hw 与 v2 的内核耗时比：原版约 0.42（1.6 / 3.8）。优化后乘以指令数比例约 0.6，
decode 的 W13 再加 split-K 的并行度收益，合计约 0.22–0.26。

| 版本 | 路由 FFN / 层 | 整层 / 层 | 相对全精度 | 8 并发吞吐 |
|---|---|---|---|---|
| 全精度 | 0.4–0.8 ms | 3.1 ms | 1.0× | ~42 token/s |
| v2（当前服务，实测） | 3.5–3.9 ms | 6.2 ms | **2.0×** | 21 token/s |
| hw 原版内核 | 1.5–1.65 ms | 3.9–4.2 ms | **~1.3×**（1.26–1.36） | ~32 token/s |
| hw 优化后（本版） | 0.8–1.0 ms | 3.1–3.7 ms | **~1.1×**（1.0–1.2） | ~38 token/s |

**为什么 hw 反而比 v2 快。** v2 慢的主因是权重加载缺陷，不是 INT8。hw 内核从一开始就是单次连续
读字节。hw 自身的额外代价（K64 小块 dot、移位对齐）比这个缺陷小。

**不确定性，需要实测确认：**
1. hw 的锚点只有一个代理形状（E = 32、N = 4096），而且是在满载卡上测的。
2. 37% 的指令减少是 LLVM IR 计数，PPU 实际指令和 IPC 未测。split-K 的收益取决于 PPU 的 SM 数和
   占用率，目前是估计值。
3. prefill 未计入。长 prompt 时 hw 内核仍比稠密 BF16 GEMM 慢 6–17 倍（`validation_review.json`）。
   Apex / SimpleQA 这类短 prompt、长输出的任务影响小，Terminal-Bench 这类长上下文任务影响大。
4. 全精度 2 倍这一比值来自当前 8 并发，并发变化时 MoE 占比会变。

## 7. 验证状态

已完成（全部 CPU，不占 GPU）：

- `quantization/tests/test_hw_pipeline_cpu.py`（9 项）：在 Triton 解释器上运行真实的 `apply()`，与独立
  NumPy/整数 oracle 逐位一致，权重 scale 以 UE8M0 字节载入后再换算；另外覆盖 UE8M0 → INT8 指数换算
  （含全零块、拒绝 NaN 码 255）、SwiGLU 的 FP32 语义、BF16 输入的路由加权、坏 token 置 NaN、
  拒绝旧 checkpoint 规格，以及转换器输出的 UE8M0 与参考量化器一致（含一个真实矩阵）。
- `quantization/hardware_grouped/tests/test_fast_paths.py`（11 项）：INT32 双肢与 INT64 参考路径、oracle
  逐位一致，且指数分布足够宽，覆盖左移 23 位和大幅右移；split_k 为 2/4/8/16 及不整除的 K 时逐位
  一致；出错时的毒化行为。
- `hardware_grouped/tests/test_hardware.py` 原有 35 项仍全部通过。
- 真实 Triton JIT 离线编译（sm80）：GEMM（含 split、validate/debug/RNE 路径）、finalize、两个胶水内核。

说明：Triton 解释器里 FP32→BF16 的转换是截断，不是 RNE，而且它不检查全局变量是否为 constexpr。
所以胶水内核的 BF16 舍入改用显式位运算实现 RNE；两个只有真实编译才暴露的错误也已修复。

未完成（需要空闲 GPU，当前评测结束后再做）：

- GPU 集成：真实 FusedMoE 加载 INT8 exponent 参数与 TP 切分、TP=8 / PP=2、CUDA graph 重放、
  split-K 在 PPU 上的逐位一致性。
- 空闲卡上的计时：`num_warps` / `num_stages` / split 阈值调参，以及第 6 节预测的实测核对。
- 新 checkpoint 的完整转换与 `verify_checkpoint` 校验。

## 8. 与 NPU 对齐的边界

GEMM（第 3 节）按算法规格逐位确定：整数运算与唯一一次 RNE，结果不依赖设备。以下三处是**浮点**，
逐位对齐的前提是 NPU 用同样的定义：

- **SwiGLU 的 exp**：GPU 上的 FP32 exp 实现（`tl.exp`）与 NPU 的 exp 可能差 1–2 个 FP32 ulp。结果再
  舍入到 BF16 时，极少数元素会差 1 个 BF16 ulp。若要求完全逐位，需要 NPU 给出 exp 的精确定义，或
  双方约定同一实现。
- **路由加权**：每专家 FP32 相乘后 RNE 到 BF16。
- **专家求和**：按选中专家的顺序 0..5 做 FP32 累加，最后 RNE 到 BF16。FP32 加法不满足结合律，
  NPU 必须用相同的求和顺序。

TP 归约与 shared 相加的顺序沿用 vLLM 的 all-reduce，这不属于路由 FFN 内核，本版未改动。
