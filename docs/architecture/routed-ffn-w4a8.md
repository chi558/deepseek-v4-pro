# DeepSeek-V4-Pro 路由 FFN：INT4 权重、INT8 activation 与专家输出 INT8 伪量化

更新日期：2026-09-22。当前已启用 **v2：在路由权重之后、专家求和之前，对每个专家的 BF16 输出做 INT8 伪量化**。独立设备验证、单卡/双卡 TP 与 CUDA graph、TP8/PP2 整模型生成检查均已通过，01:45:43 UTC 完成部署。Apex Shortlist 47 题已于 01:48:41 UTC 开始生成，High、8 并发，详见 本轮设置（源工作区：`../deepseek-v4-pro-w4a8/eval-apex-shortlist-v2/APEX_SHORTLIST_W4A8_V2_SETUP.md`）。**已完成的 SimpleQA 属于旧 v1：420/1000，42.0%**；其代码、配置和答案保持原有版本。

路由专家权重按指定二维分组保存为 INT4，计算时解包 INT8；两个 GEMM 阶段的 activation 均按 128 分组量化为 INT8。INT8 × INT8 → INT32 分组部分和恢复尺度为 FP32，W2 路由加权后写出 BF16；随后先逐专家做 group128 INT8 量化/反量化，再求和、TP 归约并合并 shared，最终输出 BF16。最新实现见第 3.1 节，已完成的 SimpleQA 旧协议见第 3.2 节及 W4A8_SIMPLEQA_SETUP.md（源工作区：`/mnt/data/chi/deepseek-v4-pro-w4a8/W4A8_SIMPLEQA_SETUP.md`）。

已完成的完整混合精度 checkpoint 继续复用；本文后半保留的 sidecar 内容是未采用的初始设计。第 7.1 节保留 Claude 对旧 v1 性能的分析，未因本次位置调整重测或改写。

## 1. 范围与固定约定

只处理主模型 `layers.<layer>.ffn.experts.<expert>.w1/w3/w2`。配置中的 61 层、每层 384 个路由专家，共对应 70,272 个权重矩阵；检查本地 checkpoint 索引得到相同数量。每个 token 选中 6 个路由专家。

以下 shape 和 group 始终按 **输出维度 N × 输入维度 K** 表示，转置、融合与 TP 切分不能改变其逻辑含义。

| 矩阵 | 逻辑 Shape（N × K） | 权重 Group（N × K） | 每个专家的权重 scale Shape | activation group |
|---|---|---|---|---|
| Gate / W1 | 3072 × 7168 | 64 × 128 | 48 × 56 | 每 token 沿 K 分组 128 |
| Up / W3 | 3072 × 7168 | 64 × 128 | 48 × 56 | 与 W1 共用同一份量化输入 |
| Down / W2 | 7168 × 3072 | 128 × 64 | 56 × 48 | 每 token、每个选中专家沿 K 分组 128 |

这里的 Gate/W1 是 FFN 内部的门控投影。决定选择哪些专家的 router（代码里的 `GateLinear`、`ffn.gate`）不在量化范围内。shared expert、attention、KV cache、norm、embedding、LM head、mHC，以及当前未加载的 MTP，均沿用现有配置和实现。

用户已确定 INT4/INT8 位宽与分组。以下未指定的细节，本文采用可直接实现的默认值，并要求写入新权重的元数据：

| 项目 | 本方案的默认定义 |
|---|---|
| activation 量化 | 动态、对称、每 token 每 128 个特征共享一个 scale |
| weight 量化 | 离线、对称、每个二维 block 共享一个 scale；初版使用 absmax |
| INT8 数值 | 有效量化范围 `[-127, 127]`，zero point 为 0 |
| INT4 数值 | 严格对称量化范围 `[-7, 7]`，zero point 为 0；有符号 4-bit 编码可表示 `-8`，本版量化器不产生该值 |
| 舍入 | round-to-nearest, ties-to-even；不能用整数 cast 的截断代替 |
| scale | 保存为 FP32；不要求 UE8M0，也不额外向 2 的幂取整 |
| 累加 | 每个 K 分组内部 INT32；乘 scale 后跨分组使用 FP32 累加 |
| 线性输出 | 恢复尺度后转 BF16，供现有激活函数、归约及后续模块使用 |
| 专家输出伪量化（v2） | 每 TP rank、每 token、每个选中专家独立沿 7168 维输出按 128 分组；BF16 → FP32 量化/反量化 → BF16 |
| 输出伪量化位置（v2） | W2 内核路由加权并写出 BF16 之后；top-k 专家求和和 TP 归约之前；求和后不再重复量化 |
| 校准/重参数化 | 初版不引入 GPTQ、AWQ、SmoothQuant、通道置换或额外裁剪搜索 |

这是一套新的量化方案。它不是论文原有的 MXFP4 权重与 FP8 activation 数值格式。

## 2. 改造前的代码与权重

核对的模型目录为 `/workspace/chi/v4-pro-eval/model-cache/DeepSeek-V4-Pro`，revision 为 `b5968e9190ef611bbf34a7229255be88a0e937c1`。

模型 `config.json` 声明 `hidden_size=7168`、`moe_intermediate_size=3072`、`expert_dtype="fp4"`、`swiglu_limit=10.0`、`routed_scaling_factor=2.5`。直接读取 safetensors 文件头，得到首层首个专家的以下存储信息：

| 张量 | checkpoint dtype | 实际存储 Shape |
|---|---|---|
| `w1.weight` / `w3.weight` | `I8` | 3072 × 3584 |
| `w1.scale` / `w3.scale` | `F8_E8M0` | 3072 × 224 |
| `w2.weight` | `I8` | 7168 × 1536 |
| `w2.scale` | `F8_E8M0` | 7168 × 96 |

这里的 `I8` 是两个 FP4 数值共用一个字节的存储载体，不能据此认定权重已经是 INT8。官方 `inference/model.py` 与 `inference/kernel.py` 明确规定：权重为 E2M1 FP4，沿 K 每 32 个元素配一个 E8M0 scale；activation 沿 K 每 128 个元素量化为 FP8，FP4 在计算内核中转换为 FP8。

原基线评测后端采用 vLLM 的 Marlin 路由专家路径。其挂载的 `runtime-patches/ppu_moe_act_fq_810e.py` 在 W1/W3 前和 W2 前各执行一次 E4M3 量化再恢复 BF16，随后进入 W4A16 GEMM。原容器中 `CHI_MOE_ACT_FAKE_QUANT=e4m3_128_ue8m0`，`VLLM_MARLIN_INPUT_DTYPE` 未设置。新服务已使用独立的 `RoutedW4A8MoEMethod`，并将旧 Marlin activation 伪量化开关设为 `off`。

虽然现有 Marlin Python 包装已经有 INT8 输入分支，但 `marlin_quant_input()` 调用的是整行 per-token INT8 量化，不是本文需要的每 128 个特征一个 scale。现有 MXFP4 权重加载、scale 布局与内核参数也对应原格式。因此，**只设置 `VLLM_MARLIN_INPUT_DTYPE=int8` 或替换 `_chi_fake_quant_act()` 不足以实现本方案**。

实施时应新增一个专门的 routed W4A8 quant method 与 expert kernel，保留原路径作为比较基线。

## 3. 数据流、量化公式与尺度恢复

三栏简图：[PNG](../../figures/routed_ffn_original_vs_w4a8.png) · [SVG](../../figures/routed_ffn_original_vs_w4a8.svg)。从左到右是官方 MXFP4/FP8 参考、PPU 原模型 Marlin 基线、独立 W4A8 v2。图按完整专家逻辑 shape 展开；PPU 实际 TP8 的每卡中间维为 384。右栏伪量化位于路由加权之后、专家求和之前，已在本轮 Apex Shortlist 启用。

```mermaid
flowchart TD
    X[MoE 输入 BF16] --> R[现有 router：选择专家与权重]
    X --> A[按 token、K=128 量化为 INT8]
    A --> G[W1 / W3：INT8 矩阵乘与分组尺度恢复]
    W13[INT4 W1 / W3] --> U13[内核内解包为 INT8]
    U13 --> G
    R --> G
    G --> S[BF16 gate/up；现有 clamp 与 SwiGLU]
    S --> A2[按 token-expert、K=128 再量化为 INT8]
    A2 --> D[W2：INT8 矩阵乘与分组尺度恢复]
    W2[INT4 W2] --> U2[内核内解包为 INT8]
    U2 --> D
    D --> O[post-W2 路由加权；FP32 相乘后写出 BF16]
    O --> F[每 TP rank、每个专家输出：group128 INT8 伪量化；BF16 输出]
    F --> SUM[top-k 专家求和；FP32 累加后写出 BF16]
    SUM --> T[TP 归约；原有 routed scale 与 output transform]
    X --> SH[原 shared expert 计算及其 TP 归约]
    T --> ADD[与 shared expert 相加；BF16 输出]
    SH --> ADD
```

**为什么有两次 activation 量化。** W1/W3 共用输入 X，量化一次即可供两个矩阵及选中的多个专家复用。SwiGLU 是浮点非线性计算，它的输出成为 W2 的新输入，因此还需要一次 BF16 → INT8。只量化 FFN 最外层入口，会使 W2 继续使用浮点 activation，无法让三个矩阵都执行要求的 INT8 计算。

**统一的 scale 定义。** 对一个量化组，令 `a` 为该组 FP32 数值的最大绝对值，定义：

```text
scale(a, Qmax) = 1                              if a == 0
                max(a / Qmax, FP32最小正规正数)  otherwise
Q(v) = clamp(round_to_nearest_even(v / scale), -Qmax, Qmax)
```

全零组对应全零整数，scale 取 1。最小正规正数保护极小 scale 的下溢；量化归约、除法均以 FP32 进行。NaN/Inf 属于输入异常，离线转换及验证应报告，不能默默替换后写成正常权重。

对 `X[M,K]`，每一行每 128 个连续输入特征取 `Qmax=127`，得到 `Aq[M,K]` 和 `Sa[M,K/128]`。不跨 token、不跨专家共享 activation 的动态最大值。送入 W1/W3 的 BF16 原始输入保留给 router 和 shared expert，量化输出写入独立 buffer。

对 `W[N,K]`，每一个 `[GN,GK]` block 取 `Qmax=7`：

```text
Sw[b_n, b_k] = scale(max(abs(W[b_n*GN:(b_n+1)*GN,
                               b_k*GK:(b_k+1)*GK])), 7)
Wq[n,k] = clamp(RNE(W[n,k] / Sw[n//GN,k//GK]), -7, 7)
W_hat[n,k] = Wq[n,k] * Sw[n//GN,k//GK]
```

二维分组意味着一个 scale 覆盖整个矩形，例如 W1 的连续 64 行 × 128 列，共 8192 个元素；不是先按行量化、再独立按列量化两次。

**INT4 保存与 INT8 解包。** 沿逻辑 K 维打包，每字节保存两个有符号二进制补码整数，偶数位置放低 4 bit，奇数位置放高 4 bit：

```text
packed[n,j] = (Wq[n,2*j] & 0xF) | ((Wq[n,2*j+1] & 0xF) << 4)
nibble = (packed_byte >> shift) & 0xF
q_int8 = int8(nibble - 16 if nibble >= 8 else nibble)
```

例如 `-1` 的 4-bit 编码是 `0xF`，解包必须得到 INT8 `-1`，不能得到 `15`。解包只改变整数存储宽度，数值与 scale 不变；不需要把 `[-7,7]` 再放大到 `[-127,127]`。权重保持 INT4 常驻，在计算 tile 内解包到寄存器或 shared memory，不常驻完整的 INT8 副本。

**每个 K 分组分别恢复尺度。** 设输出为 `Y = X @ W.T`，每个 K 子块的整数部分和为：

```text
P_g[m,n] = sum_{k=g*GK}^{(g+1)*GK-1} Aq[m,k] * Wq[n,k]   # INT32
```

W1/W3 的 `GN=64, GK=128`：

```text
Y[m,n] = sum_{g=0}^{55} float32(P_g[m,n]) * Sa[m,g] * Sw[n//64,g]
```

W2 的 `GN=128, GK=64`：

```text
Y[m,n] = sum_{g=0}^{47} float32(P_g[m,n]) * Sa[m,g//2] * Sw[n//128,g]
```

W2 中两个连续的 64 维权重子块共享一个 128 维 activation scale，但拥有各自的 weight scale。例如 K 的 `[0,64)` 和 `[64,128)` 分别使用 `Sw[:,0]`、`Sw[:,1]`，都使用 `Sa[:,0]`。不能先把两个整数部分和合并，再统一乘一个 weight scale，也不能为了方便把用户指定的 W2 分组改成 128 × 128。

内核可以用一次流水循环承载两个 64 维子块，但必须保留两个整数部分和及各自的 scale。在本版整数范围内，128 维部分和的绝对值上界为 `128*127*7=113792`，64 维为 `56896`，都可安全使用 INT32。每次恢复尺度后清零当前整数累加器，跨组继续累加到 FP32。

**SwiGLU 与路由权重的位置。** 保留当前激活函数的 BF16 输入/输出边界及内部浮点精度。`swiglu_limit=10` 对 gate 是上界裁剪，对 up 是 `[-10,10]` 裁剪；不能将 gate 也误改为双侧裁剪。可以复用现有 `apply_moe_activation`，初版不合并改变舍入边界的优化。

当前 Marlin 默认在 W2 处应用 `topk_weights`；官方参考实现则在 SwiGLU 后、W2 的 activation 量化前乘路由权重。这两种顺序在有量化及 BF16 舍入时不能假设等价。本次以现有评测后端为对照，固定 `router_weight_placement="post_w2"`，只替换本方案规定的权重和 activation 量化。若以后验证官方顺序，应建立另一个明确标注的配置，不能在这次量化改造中顺带移动。

`routed_scaling_factor=2.5` 的处理继续交给现有 router/归约流程，避免重复相乘。保持现有 top-k 权重与专家映射。v2 保留 v1 的 routed/shared 独立 TP 归约和最后合并，只将输出伪量化前移到加权专家部分输出；具体顺序见下一节。

`post_w2` 指 W2 线性计算完成后的路由加权位置。本次只读核对镜像附带的 Marlin 内核后进一步确认：PPU 原模型将 FP32 累加结果和路由权重分别转 BF16，再做 BF16 路由相乘；W4A8 的 `_grouped_gemm` 则先用 FP32 相乘，再写出 BF16。两者路由相乘的逻辑位置一致，但舍入边界不同，应作为数值差异记录。三栏图已将中栏两步拆开，仍标明在同一 W2 内核中执行；本次未改变代码、已有量化规则或当前测试。源码见 Marlin 输出转换与路由加权（源工作区：`/mnt/data/chi/v4-pro-eval/runtime-inspection/marlin-routing/marlin_template.h:1805`）。

### 3.1 每个专家加权输出的 INT8 伪量化（v2，已验证并部署）

**作用张量与插入位置。** 新顺序是 **W2 分组恢复尺度 → 乘路由权重 → 转 BF16 → 每专家 INT8 伪量化 → top-k 专家求和 → TP 归约 → 原有 routed scale/output transform → 加 shared expert**。伪量化在 `RoutedW4A8MoEMethod.apply()` 中接收 `down[M*top_k,7168]`，每一行对应当前 TP rank 上一个 token、一个选中专家的加权 W2 部分输出。每行独立分为 `7168/128=56` 组，不跨 token、专家或 TP rank 共享动态 scale。

**TP=8 的具体含义。** 每张卡计算专家中间维的 384 个通道；W2 产生的 7168 维向量仍是该卡的部分和。因此，本次实现是先伪量化各卡的加权专家部分输出，再做专家求和与 TP all-reduce；不是先跨卡得到完整专家输出再伪量化。这是图中将伪量化放在“专家求和 / TP 归约”上方的实际含义。改变 TP 数可能改变这种输出量化误差，比较结果时应保持 TP=8。

设 `p` 为 TP rank、`m` 为 token、`e` 为选中专家，`g` 为连续 128 个输出特征。`D` 已在 W2 内核中完成 FP32 路由加权并写出 BF16。使用第 3 节的 `scale()`：

```text
D[p,m,e,h] = BF16(r[m,e] * W2_p(H_p)[m,e,h])   # 恢复尺度、相乘均在 FP32
D32 = float32(D)
s[p,m,e,g] = scale(max(abs(D32[p,m,e,g*128:(g+1)*128])), 127)
q[p,m,e,h] = clamp(RNE(D32[p,m,e,h] / s[p,m,e,h//128]), -127, 127)
D_fake[p,m,e,h] = BF16(q[p,m,e,h] * s[p,m,e,h//128])
epsilon[p,m,e,h] = float32(D_fake[p,m,e,h]) - float32(D[p,m,e,h])

L[p,m,h] = BF16(sum_e float32(D_fake[p,m,e,h]))
R = AllReduce_BF16(L)                         # TP=1 时省略
R = existing_routed_scale_and_output_transform(R)
S = AllReduce_BF16(shared_partial)
MoE_output = BF16(R + S)
```

生产代码直接使用量化再反量化后的 `D_fake`，无需先构造误差再做一次低精度加法。`q` 仅需表示 INT8 范围内的整数格点，不必写出 INT8 输出 buffer；伪量化后传给专家求和的仍是 BF16。

**数值约定。** 动态对称、范围 `[-127,127]`、zero point=0、round-to-nearest、ties-to-even。absmax、scale、除法、舍入和反量化乘法使用 FP32；全零组 scale=1，非零 scale 下限为 FP32 最小正规正数。现有 `_quant128` 使用 `tl.div_rn` 和 `libdevice.nearbyint`，本次原样复用。W1/W3 与 W2 的真实 INT8 GEMM、两次 activation group128 量化和全部权重分组保持不变。

**BF16 边界与合并。** INT32 是具有不同 scale 的 K 分组部分和，不能对其套一个统一输出 scale；先恢复尺度并乘路由权重、转 BF16，再执行该专家的伪量化。只移动 W2 输出上的这一步，W1/W3 投影输出没有另外增加伪量化。runner 保留 v1 的 routed/shared 两个独立 BF16 平面的一次 all-reduce，以及原有 scale/transform 顺序；它不再在专家求和或 TP 后调用输出伪量化，最后才加 shared。shared 分支没有新增 INT8 误差。

v1 已采用的双平面 collective 载荷及 BF16 合并顺序被保留；相对于 PPU 原模型“先局部加 shared，再 TP 归约”的差异仍存在。本次没有同时优化通信或权重加载，以便单独定位输出伪量化位置的影响。

**实际独立代码。** 根目录为 `/workspace/chi/deepseek-v4-pro-w4a8/profiles/expert-output-int8-v2/`；供查看的镜像在 `/mnt/data/chi/deepseek-v4-pro-w4a8/profiles/expert-output-int8-v2/`。

| 文件与入口（相对独立目录） | 实现内容 |
|---|---|
| `runtime/chi_routed_w4a8.py`：`apply()` | `grouped_gemm(..., mul_router=True)` → `fake_quant_output(down)` → `sum_experts(down, topk)`；验证 v2 的 placement/scope，拒绝旧 v1 配置 |
| `runtime/routed_w4a8_kernels.py`：`_quant128` / `fake_quant_output` | 复用原内核，按输入行和 group128 独立量化/反量化，写出 BF16；文件内容与 v1 相同 |
| `runtime/moe_runner.py`：`forward()` | 识别 `chi_routed_expert_output_fake_quant=True`；保留归约和 shared 合并，删除求和后的输出伪量化 |
| `runtime/quant_config.py` | 原样保留路由专家分派；与另外三个 runtime 文件作为同一版本一起使用 |
| `model/config.json` / `profile.json` | 独立数值配置及代码 hash；权重分片复用既有 checkpoint，状态 `staged_not_deployed` |
| `setup/prepare_profile.py` | 校验 v1 身份后创建轻量配置目录，64 个 safetensors 分片使用符号链接；不加载模型、不部署服务 |
| `setup/test_placement_cpu.py` / `validation/placement-cpu.json` | 执行实际 Python `apply` / `forward`，用 CPU 替身隔离内核、调度与 all-reduce；检查新顺序、分组、chunk 和 shared 保护 |

核心调用顺序：

```python
down = grouped_gemm(..., mul_router=True)  # BF16 [M*topk,7168]，当前 TP rank
# 每行对应一个加权专家；量化时尚未 sum_experts 或 TP all-reduce。
down = fake_quant_output(down)
routed_partial = sum_experts(down, topk)
# runner 只归约 / transform / 加 shared，不再调用 fake_quant_output。
```

**验证状态（2026-09-22）。** 已保留 CPU 连接检查，并独立完成 v2 的真实 PPU 内核、单卡和双卡 TP MoE 检查。验证覆盖路由加权后的逐专家 BF16 输入、group128 INT8 伪量化对独立 CPU 参考、shared 分支、BF16 TP 归约边界、以及更换输入与路由后的 CUDA graph 重放。新旧伪量化位置的构造反例能够区分两者。TP8/PP2 完整模型已加载，实际 High 请求正常生成并解析出 `1+1=2`。独立记录在 `profiles/expert-output-int8-v2/validation/` 的 `kernels.json`、`moe-integration.json`、`moe-tp2.json`、`service-smoke.json` 和 `service-runtime.json`，均绑定本版代码 hash；这些是实现检查，不代表数据集精度结果。

### 3.2 已完成 SimpleQA 的 v1（历史结果协议）

已完成的 SimpleQA 使用 `/workspace/chi/deepseek-v4-pro-w4a8/runtime/` 和原 `checkpoint/config.json`：先专家加权求和、TP 归约和 routed transform，再对完整路由输出伪量化，最后加 shared。其 placement 是 `after_routed_expert_sum_and_tp_before_shared_add`。这轮运行的代码、配置、评测 plan 和已有答案没有因 v2 修改而变化，结果应继续标为 v1。

旧 v1 的详细设置和 GPU 验证记录见 W4A8_SIMPLEQA_SETUP.md（源工作区：`/mnt/data/chi/deepseek-v4-pro-w4a8/W4A8_SIMPLEQA_SETUP.md`）。该轮 1000 题已全部生成和评分：420 正确、540 错误、40 未作答，准确率 42.0%。v1 服务现已停止，保留原容器和结果。v2 使用独立 runtime、配置和新的 Apex Shortlist 结果目录，复用相同的 64 个 INT4 权重分片，无需重新转换权重。

## 4. 离线转换、存储与 TP 切分

**转换来源。** 当前拿到的是发布的 MXFP4 权重。应从原始 checkpoint 的打包字节与 E8M0 scale 解码出 FP32 数值，再对上述二维 block 计算 scale 并量化为线性 INT4：

```text
原始 checkpoint：packed FP4 + E8M0 scales（1 × 32）
    → 正确解码 E2M1 数值并乘原 scale
    → FP32 的局部权重块
    → 新的二维 absmax / 7 scale
    → INT4 packed bytes + FP32 block scales
```

FP4 的数值码本是带正负号的 `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`，与有符号 INT4 的均匀整数码本不同。源文件的 `I8` 字节应按原始 bit pattern 解释；E8M0 也需按浮点指数编码解码，不能直接把存储字节数值当作 scale。复用并验证官方/现有格式解码器，尤其检查 nibble 顺序与 E8M0 的异常编码。

因此，新模型应记录 `source_weight_format="mxfp4"` 和 `conversion="mxfp4_decode_then_int4_2d"`。从发布权重解码不能恢复量化前的原始 BF16 精度。如果以后提供原始 BF16 权重，可使用同一 INT4 量化器，但需要另存来源标识并重新评估。

**转换流程。** 在独立目录按层、专家、矩阵流式处理，按源文件组织读取顺序，避免为每个专家重新扫描整个 checkpoint。每次只解码当前完整量化组或少量专家；不将整个模型展开为 BF16/FP32，也不在当前服务启动中临时转换全部权重。校验输出后原子提交分片并写 manifest，支持按分片断点续作。

推荐使用“原模型 + 路由专家 sidecar”的加载方式：原文件提供所有非路由 FFN 张量，新 sidecar 仅提供路由 FFN 的 INT4 权重及其 scales。量化后的专家保存为全局逻辑坐标，运行时再切分，避免产物只能用于固定 TP。

以下是未采用的初始 sidecar 目录设计；实际转换器是 `setup/convert_checkpoint.py`，完整权重位于 `checkpoint/`：

```text
/workspace/chi/deepseek-v4-pro-w4a8/
  setup/convert_routed_weights.py       # 离线转换及续作
  quant_config.json                     # 新量化方案、输入来源和加载配置
  weights/experts.index.json            # 专家张量 → 分片映射
  weights/experts-*.safetensors         # 仅包含新路由 FFN 权重及 scales
  weights/manifest.json                 # 版本、校验和、张量数量与转换统计
  runtime/                             # 基于当前源码版本的独立改造
  profiles/w4a8/                       # 独立服务配置与未来测试记录
```

sidecar 每个源矩阵使用明确的新名字，如 `layers.0.ffn.experts.0.w1.qweight_packed` 与 `.block_scales`，由新 loader 处理。不要复用旧 `.scale` 名称却让旧 MXFP4 loader 按 `1 × 32` 解释。

拟议配置至少固定下列语义；这些是新实现需要读取的字段，不是声称现有 vLLM 已支持的命令行参数：

```json
{
  "format": "chi_routed_w4a8_v1",
  "source_model_dir": "/workspace/chi/v4-pro-eval/model-cache/DeepSeek-V4-Pro",
  "source_revision": "b5968e9190ef611bbf34a7229255be88a0e937c1",
  "source_weight_format": "mxfp4",
  "conversion": "mxfp4_decode_then_int4_2d",
  "target_scope": "main_model_routed_experts_only",
  "weight": {
    "storage": "int4_twos_complement_packed_in_uint8",
    "range": [-7, 7],
    "groups_out_in": {"w1": [64, 128], "w3": [64, 128], "w2": [128, 64]},
    "scale_dtype": "float32",
    "packing_axis": "input",
    "packing_order": "even_low_nibble_odd_high_nibble"
  },
  "activation": {
    "dtype": "int8",
    "range": [-127, 127],
    "group_size": 128,
    "dynamic": true,
    "scale_dtype": "float32",
    "sites": ["pre_w13", "post_swiglu_pre_w2"]
  },
  "output_fake_quant": {
    "enabled": true,
    "dtype": "int8",
    "range": [-127, 127],
    "group_size": 128,
    "compute_dtype": "float32",
    "input_output_dtype": "bfloat16",
    "placement": "after_router_weight_before_expert_sum_and_tp",
    "scope": "per_tp_rank_token_expert"
  },
  "rounding": "nearest_even",
  "zero_point": 0,
  "scale_policy": "absmax_div_qmax_fp32_tiny_floor_zero_group_scale_one",
  "integer_accumulator": "int32_per_k_group",
  "scaled_accumulator": "float32",
  "linear_output_dtype": "bfloat16",
  "router_weight_placement": "post_w2"
}
```

manifest 还需记录转换脚本版本、源文件/输出分片校验和、每个张量的逻辑 shape/存储 shape/group、异常值检查、误差统计及完成状态。源权重和现有结果不覆盖。

**融合布局。** W1/W3 按输出维拼接为 `w13=[W1;W3]`，保持先 gate 后 up 的约定；各自的二维 scales 同样拼接。全局 `w13` 逻辑 shape 为 `[E,6144,7168]`，packed shape 为 `[E,6144,3584]`，scale shape 为 `[E,96,56]`。W1/W3 的分界 3072 能被 64 整除，不会跨矩阵合并一个量化组。

**当前 TP8、PP2 的布局。** 当前服务没有启用 expert parallel。应以 `FusedMoE.moe_parallel_config` 与实际参数 shape 为准，不能仅凭外层模型中 `n_local_experts` 的辅助字段推断专家分布。在现有 TP 切 intermediate 的路径，`3072/8=384`：

| 张量，每个专家、每个 TP rank | 本地逻辑 Shape | 本地 packed Shape | 本地 scale Shape |
|---|---|---|---|
| W1 / W3 | 384 × 7168 | 384 × 3584 | 6 × 56 |
| 融合 W13 | 768 × 7168 | 768 × 3584 | 12 × 56 |
| W2 | 7168 × 384 | 7168 × 192 | 56 × 6 |
| W1/W3 activation | M × 7168 | INT8，不打包 | M × 56 |
| W2 activation | (M × top_k) × 384 | INT8，不打包 | (M × top_k) × 3 |

这里 E 是该 rank 实际持有的专家维度，M 是当前执行 chunk 的 token 数。TP8 下本地 intermediate 起点 `rank*384` 同时对齐 64 与 128；全局与本地 weight/activation 分组等价。W1/W3 分别切输出维后再拼接，不能直接均分全局 `[W1;W3]` 拼接矩阵而造成部分 rank 只加载 W1 或 W3。W2 沿输入维切分；scale 分别沿相应维度以 group 为单位切分。

W2 每个 rank 为每个 token-expert 产生 7168 维 BF16 加权部分输出。v2 按第 3.1 节先逐专家做 group128 伪量化，再 top-k 求和，最后独立完成 routed/shared 的 TP 归约。输出伪量化的 128 分组与本地 intermediate=384 是不同维度，不随 TP 改成其他 group。PP2 只决定层的归属，不改变每层分组。新 loader 必须验证有效 MoE TP 配置、全局 group 边界与本地 shard 起点；遇到切穿 group 的配置应明确拒绝，不能每个 rank 重新定义一套 scale。如果以后改为 EP，完整专家与专家 ID 的分配另行适配，不能套用这里的 384 维假设。

每个原始矩阵有 22,020,096 个权重元素。新 INT4 payload 为 10.5 MiB，2688 个 FP32 scales 为 10.5 KiB。发布权重本来已是 4-bit，新增收益主要取决于 scale 开销、activation 流量和 INT8 内核效率，不能声称相对当前权重存储还能压缩四倍。避免完整 INT8 常驻副本，否则权重 payload 会翻倍。

## 5. 具体代码改动与内核实现

运行容器中的 vLLM 包根目录为 `/usr/local/lib/python3.12/site-packages/vllm`。以下修改应在基于同一版本的独立源码/镜像中实施；`runtime-inspection` 和 `audits` 是已有检查快照，不能当作实际加载代码直接编辑。

| 代码位置，相对 vLLM 包根目录 | 拟议修改 |
|---|---|
| `models/deepseek_v4/quant_config.py`，`get_quant_method()` | 读取显式启用的新量化配置，仅为目标路由专家返回 `RoutedW4A8MoEMethod`；普通 FP8 linear 与 shared expert 继续原分支 |
| 同文件，`is_mxfp4_quant()` | 对新 INT4 路径返回 false，避免因为原 HF 配置 `expert_dtype="fp4"` 而继续进入 MXFP4 repack/后端选择 |
| `models/deepseek_v4/ppu/model.py`，`load_weights()` | 原加载流跳过被 sidecar 替代的路由专家 weight/scale，保持非目标权重原映射；增加 sidecar loader、完整性检查及 TP/PP 切分 |
| `models/deepseek_v4/nvidia/model.py`，`DeepseekV4MoE` | 复用路由、shared expert、clamp 和通信；仅在确有需要时传递新配置，不改路由语义 |
| 新文件 `model_executor/layers/quantization/routed_w4a8.py` | 实现 `create_weights()`、加载后处理、workspace 配置、`apply()` 及对当前 modular MoE 接口的适配 |
| 新文件 `model_executor/layers/fused_moe/experts/routed_w4a8_moe.py` | 串联排序、两次 activation 量化、两次 grouped GEMM、激活函数和现有归约；处理空专家、padding 与 expert map |
| 新文件 `model_executor/layers/fused_moe/kernels/routed_w4a8_int8.py` | Triton group128 activation 量化与 packed-INT4 解包、INT8 dot、分组 scale 累加内核 |
| 对应 custom-op 注册/编译接口 | 若当前编译路径要求，增加 fake/meta 实现、输出 shape/dtype、预分配 workspace 与 graph capture 支持 |
| `model_executor/layers/fused_moe/runner/moe_runner.py`（v2 独立版本） | 删除求和后的伪量化；保留 routed/shared 分别的 TP 归约、transform 和 shared 合并；逐专家伪量化移入 quant method 的 `apply()`，见第 3.1 节 |

新增 quant method 必须明确注册不同的整数类型和二维 scale 合同，不能把新 INT4 bytes 交给 `Mxfp4MoEMethod`，也不能继续调用 `prepare_moe_mxfp4_layer_for_marlin()`。原模型的 FP8 dense 配置及 scale 名称映射应保留；单独把原 HF `expert_dtype` 改成 `int4` 会触发现有其他 mapper 分支，不能作为完整接入方案。

新 sidecar loader 建议明确加载到 `w13_qweight`、`w2_qweight`、`w13_scales`、`w2_scales` 等新参数，校验字节数、FP32 scale shape、专家 ID、层 ID 及布局版本。它应在原始张量实际加载前完成替代筛选，避免同时加载全部旧专家权重与新专家权重。只加载当前 PP 层、当前 rank 需要的张量切片；所有目标都加载成功后才能进入推理。

**先实现可核对的分阶段内核。**

1. 复用现有 top-k routing 与 token/expert 排序，只量化 routed 输入；W1/W3 的 `Aq1/Sa1` 按原 token 保存，以排序后的 token ID 间接访问，避免按 6 个专家重复量化同一份输入。
2. W13 内核对同一 expert 的 token tile 计算 gate/up；加载 packed bytes 后在 tile 内解包 INT8，执行分组整数 dot 和 FP32 scale 累加，输出 BF16。
3. 调用现有 clamp/SwiGLU，得到每个 token-expert 的 BF16 中间值。对这个新的 activation 按 K=128 量化，得到 `Aq2/Sa2`。
4. W2 内核按 K=64 恢复尺度，保持 post-W2 路由加权，写出每个 token-expert 的 BF16 部分输出；立即逐行做第 3.1 节的 group128 INT8 伪量化。
5. 对上述 BF16 结果做 top-k 求和、routed/shared 分别的 TP 归约、原有 routed scale/output transform，再合并 shared expert，返回 BF16；求和后不再伪量化。

`Aq2/Sa2` 必须为每个 token-expert 单独计算；不同专家的 SwiGLU 结果不同，不能复用同一个 token 在其他专家的 scale。后续可融合 SwiGLU 与第二次量化来减少读写，但要保留与分阶段实现相同的 BF16 舍入边界和 clamp 语义。

第一版可以从以下 tile 开始实现和测量，不能把它们视为已验证最优配置：

| 内核 | BLOCK_M 候选 | BLOCK_N 初值 | K 尺度处理粒度 |
|---|---|---|---|
| W1/W3 | 16、32 | 64 | 128 |
| W2 | 16、32 | 128 | 64；两个子块共用一个 activation scale |

K 循环应在同一个内核内部完成，不要通过 Python 对每个 K 分组启动一次 GEMM。数值核心伪代码如下，真实实现还需包含排序索引、stride、mask 和 expert 维度：

```python
# 示意：w_packed 存储 [expert, N, K/2]，Sa 按 token/expert-row 定位。
acc_fp32 = zeros([BLOCK_M, BLOCK_N], float32)
for start_k in range(0, K_local, GROUP_K):
    a_int8 = load_a_tile(..., start_k, GROUP_K)
    bytes_u8 = load_weight_bytes(..., start_k // 2, GROUP_K // 2)
    b_int8_nk = unpack_signed_int4(bytes_u8)
    part_int32 = tl.dot(a_int8, transpose(b_int8_nk), out_dtype=tl.int32)
    a_scale = load_Sa(..., start_k // 128)            # 每行一个
    w_scale = load_Sw(..., n_indices // GROUP_N,
                     start_k // GROUP_K)            # 每输出 group 一个
    acc_fp32 += part_int32.to(float32) * a_scale[:, None] * w_scale[None, :]
store_output(acc_fp32.to(bfloat16), ...)
```

`GROUP_N/GROUP_K` 分别为 W13 的 `64/128`、W2 的 `128/64`。如果一个执行 tile 覆盖多个输出 group，必须按列索引选择各自的 scale；不能默认整个 BLOCK_N 共用一个 scale。转置后的乘法右操作数是 `[K,N]`，物理地址仍来自原始 `[N,K/2]` packed 布局。

已有 PPU 小规模记录证明 `tl.dot(int8,int8,out_dtype=int32)` 可以编译并返回 INT32；旧 v1 也已验证包含解包、排序、block scales 和求和后输出伪量化的 MoE 路径；v2 已独立通过真实设备 MoE、TP 与 graph 检查，记录见第 7 节。[Triton 官方 dot 接口](https://triton-lang.org/main/python-api/generated/triton.language.dot.html)列出 INT8 操作数与 INT32 accumulator；端到端性能需以实际运行观测为准。

**workspace、padding 和 graph。** 排序后的 token ID、expert ID、有效 token 数及 group scales 都应留在设备上。保留原调度的 chunking，按每次执行 chunk 预分配 `Aq1/Sa1`、gate/up、中间 activation、`Aq2/Sa2` 和输出 buffer。避免按模型最大上下文为所有 token-expert 一次性分配完整中间张量。

空专家、没有有效 token 的 tile、排序 padding、expert map 中的无效项，均需先 mask 再访问 activation、scales 和 weights；不能让 padding ID 触发越界 gather。量化 padding 用整数 0，scale 可置 1，归约不计入 padding。支持部分预填充块与实际非整 BLOCK_M 的 token 数。

graph capture 前完成内核编译和必要的 workspace 初始化；前向不使用 `.item()`、CPU 专家循环、按数据动态分配、隐式主机同步或首次编译。先用独立小规模 Eager 调试定位问题，之后验证 graph capture/replay；不能把调试时关闭 graph 自动带到正式速度比较中。原 `_chi_fake_quant_act()` 在新分支不执行，避免先 FP8 舍入再 INT8 量化；原基线分支继续保持原有行为。

## 6. 可用于核对分组语义的 CPU 参考代码

下面代码只定义量化、打包与 GEMM 的数值合同，不是生产 PPU 实现。输入用 FP32 载体；核对 activation 时应传入由 BF16 输入精确提升到 FP32 的值。返回 GEMM 结果为 FP32，实际后端在相同位置转换为 BF16。它没有实现 router、SwiGLU、TP 或 graph；v2 专家输出伪量化的位置与公式见第 3.1 节。

本文中的 CPU 参考已实际运行核对：覆盖全部 256 种字节的有符号 INT4 解包/回包、ties-to-even 舍入、全零组、两种二维分组与独立 FP64 反量化矩阵乘的一致性，以及 TP8 的 384 维切片边界；构造的 W2 相邻 scale 不同案例也能检出错误的统一缩放。TP 核对使用真实 intermediate=3072、缩小后的 hidden 维度，仅验证分组与切片，未执行分布式通信或整模型推理。

```python
import numpy as np


def make_scale(amax, qmax):
    amax = np.asarray(amax, dtype=np.float32)
    nonzero_scale = np.maximum(
        amax / np.float32(qmax), np.finfo(np.float32).tiny
    )
    return np.where(amax == 0, np.float32(1), nonzero_scale).astype(np.float32)


def quant_act128(x):
    x = np.asarray(x, dtype=np.float32)
    assert x.ndim == 2 and x.shape[1] % 128 == 0
    assert np.isfinite(x).all()
    m, k = x.shape
    blocks = x.reshape(m, k // 128, 128)
    scales = make_scale(np.max(np.abs(blocks), axis=2), 127)
    q = np.clip(np.rint(blocks / scales[..., None]), -127, 127)
    return q.astype(np.int8).reshape(m, k), scales


def quant_weight2d(w, gn, gk):
    w = np.asarray(w, dtype=np.float32)
    assert w.ndim == 2 and np.isfinite(w).all()
    n, k = w.shape
    assert n % gn == 0 and k % gk == 0 and k % 2 == 0
    blocks = w.reshape(n // gn, gn, k // gk, gk)
    scales = make_scale(np.max(np.abs(blocks), axis=(1, 3)), 7)
    q = np.clip(np.rint(blocks / scales[:, None, :, None]), -7, 7)
    q = q.astype(np.int8).reshape(n, k)
    nibble = (q.astype(np.int16) & 15).astype(np.uint8)
    packed = nibble[:, 0::2] | (nibble[:, 1::2] << 4)
    return packed, scales


def unpack_int4(packed):
    packed = np.asarray(packed, dtype=np.uint8)
    lo = (packed & 15).astype(np.int16)
    hi = (packed >> 4).astype(np.int16)
    pairs = np.stack([lo, hi], axis=-1)
    signed = np.where(pairs >= 8, pairs - 16, pairs)
    return signed.astype(np.int8).reshape(*packed.shape[:-1], packed.shape[-1] * 2)


def grouped_int8_gemm_ref(aq, sa, packed, sw, gn, gk):
    # 该参考支持本方案的 GK=64 或 128，量化输入已带齐所需 scales。
    wq = unpack_int4(packed)
    m, k = aq.shape
    n, kw = wq.shape
    assert aq.dtype == np.int8 and k == kw and gk in (64, 128)
    assert k % 128 == 0 and n % gn == 0
    assert sa.shape == (m, k // 128)
    assert sw.shape == (n // gn, k // gk)
    out = np.zeros((m, n), dtype=np.float32)
    for start in range(0, k, gk):
        stop = start + gk
        part = aq[:, start:stop].astype(np.int32) @ wq[:, start:stop].astype(np.int32).T
        ascale = sa[:, start // 128]
        wscale = np.repeat(sw[:, start // gk], gn)
        out += part.astype(np.float32) * ascale[:, None] * wscale[None, :]
    return out
```

## 7. 验证步骤与性能判断

以下列出验收维度。旧 v1 已通过离线转换、PPU 内核、单卡/双卡 MoE/graph 和 TP8/PP2 整模型检查，记录仍保留在主目录 `validation/`。本次 v2 保留 CPU 连接检查，并在旧测试完成后独立执行真实 PPU 内核、单卡/双卡 MoE/TP、CUDA graph 和整模型生成检查，均已通过；新记录集中在 `profiles/expert-output-int8-v2/validation/`，不与 v1 记录混用。

| 阶段 | 需要验证的内容 | 判断方式 |
|---|---|---|
| 离线格式 | FP4 解码、负数 sign extension、nibble 顺序、全零组、RNE、有限 scale | 小样本与独立参考核对；INT4 打包/解包整数逐项一致；全量张量数量和 shape 检查 |
| 分组索引 | W13 的 64×128、W2 的 128×64、activation 的 128 | 构造跨 64/128 边界且相邻 scales 不同的数据；不能只用全 1 scale 测试 |
| 单个 GEMM | INT32 部分和、FP32 分组累加、最终 BF16 舍入 | 整数部分和要求精确一致；浮点结果与相同量化操作数的参考比较，记录最大绝对误差和归一化误差 |
| 路由专家 | W1/W3 顺序、clamp/SwiGLU、router 权重、重复选中/空专家、padding | 固定输入及专家 ID，与同一量化合同的分阶段浮点参考逐层比较 |
| 并行 | TP8 分片、scale 切分、W2 归约、PP 层范围 | 对照未切分参考；特别检查 TP rank 边界及 W1/W3 的拼接边界 |
| 专家输出伪量化（v2） | 每 TP rank/token/expert 的 128 分组、全零组、RNE、BF16 输出；加权之后、求和之前 | CPU、单卡及双卡真实设备检查已通过；核对 `all_reduce(sum_experts(FQ(weighted_down))) + all_reduce(shared)` 的 BF16 舍入边界及 graph replay；求和后不重复 FQ |
| 执行 | M=1、小批量 decode、prefill、chunk 边界、graph replay | 形状与数值一致、无越界、无图捕获分配/同步错误；记录实际内核分支 |
| 模型质量 | 新量化相对当前发布权重后端的额外损失 | 固定 prompt/token ID、采样配置及评分方法；分开报告生成中断、环境故障与真实答错 |
| 性能 | activation 量化、解包、GEMM、SwiGLU、归约通信及端到端耗时 | 同一设备、TP/PP、graph 设置、请求并发和上下文长度；分别报告 prefill 与 decode。首轮 decode 实测与定位见第 7.1 节 |

区分两类误差：一是新的 INT4 权重、INT8 activation 和每专家输出 INT8 伪量化相对原 MXFP4/FP8 近似基线的数值变化；二是生产内核相对“相同量化整数、scales、BF16 边界与逐专家伪量化顺序的参考”的实现误差。误差可按第 3.1 节的逐专家 `epsilon` 单独记录，TP 数和 shared 合并顺序也需注明。实现验证应先消除第二类误差，不能要求新 INT4 模型与原 MXFP4 输出逐位相同，也不能把尺度索引错误归因于正常量化损失。浮点容差应结合累加长度、数值尺度和 BF16 输出舍入设定，避免只用接近零时失效的相对误差。

初期质量验证可使用固定少量样本和 teacher-forced logits，先检查层输出、异常值及输出变化。正式数据集比较沿用现有 Apex、SimpleQA-Verified、Terminal-Bench、IMOAnswerBench 和 Apex Shortlist 对应的输入选择与评分协议，并使用新的结果目录与量化 manifest。数学集 High、上下文、temperature、top_p、输出上限等保持各自已冻结的协议；Terminal-Bench 的环境有效性单列，IMO 的前 100 题范围保留，不更换分母。

现有 `int8-speed-probe.json` 记录：4096 方阵的 `torch._int_mm` 约 0.678 ms，BF16 `torch.mm` 约 1.235 ms；该记录只测了稠密 GEMM。另有 `cutlass_scaled_mm` 在 256 小样本成功、2048/4096 失败的记录。不能据此假设该入口支持新的分组尺度，也不能推断真实 token/s 会按上述比例提高。

解码时每个专家收到的 token 往往很少，权重读取、INT4 解包、分组 scale、调度和通信可能主导耗时。首轮 TP8/PP2、64 并发的实测已经证实这一判断，并把耗时定位到 `_grouped_gemm` 的权重加载写法，而不是 INT8 算力或带宽下界；分解数据、根因与修法见第 7.1 节。

建议实施顺序是：离线格式与 CPU 参考 → 单专家 INT8 内核 → routed MoE 接入 → TP/PP 与 graph → 小规模质量检查 → 相同协议的数据集与性能比较。启用新配置后，如果设备或布局不支持，应明确报错；不能静默退回 BF16 GEMM 却把结果标为 INT8 推理。

### 7.1 decode 慢 3 倍的实测定位与修法（待实施）

**结论先行：慢的不是 INT8 乘法，是 `_grouped_gemm` 里取权重的那一行 `tl.load`。**
有效 INT8 MAC 只占耗时的 0.3%–0.5%，必须读的权重字节只占 2.8%；其余 90% 以上来自一个可以修掉的加载模式。

**观测到的差距。** 同为 TP8/PP2、64 并发、SimpleQA-Verified：

| | 基线（Marlin W4A16 + E4M3 伪量化） | 本方案 W4A8 |
|---|---|---|
| 服务端生成吞吐（`Running` ≥ 60 时的日志均值） | 143.5 token/s | 44.5 token/s |
| 每个 decode step（64 token） | 446 ms | 1438 ms |
| 折合每层 | 7.3 ms | 23.6 ms |
| 单请求中位延迟（各自前 173 题） | 111 s | 302 s |

**逐步分解。** 一层、一个 TP rank、一个 decode step（`M=64`、`topk=6`、`E=384`、命中 239 个不同专家、`BM=16` 下 384 个 block）：

| 步骤 | ms | 占比 |
|---|---|---|
| `moe_align_block_size` | 0.031 | 0.1% |
| `quantize_act`（W13 输入） | 1.758 | 5.2% |
| **`_grouped_gemm` W13** | **25.697** | **76.5%** |
| SwiGLU | 0.018 | 0.1% |
| `quantize_act`（W2 输入） | 0.022 | 0.1% |
| **`_grouped_gemm` W2** | **6.002** | **17.9%** |
| `sum_experts` | 0.025 | 0.1% |
| `fake_quant_output` | 0.020 | 0.1% |
| 合计 | 33.573 | |

activation 量化、最终输出伪量化、SwiGLU 和排序合计不到 6%；**94% 在两个 grouped GEMM 内部**。其中 `quantize_act`（W13 输入）的 1.758 ms 与同一内核处理 W2 输入时的 0.022 ms 不成比例，疑为首次调用或测量期争用所致，需在空闲卡上单独复测，不要据此改内核。

**两条理论下界。** 同一配置下：

| 项目 | 数值 | 占 23.6 ms 的比例 |
|---|---|---|
| 有效 INT8 MAC：`384 × (768×7168 + 7168×384) × 2` = 6.34 GOP | 0.063 ms @100 TOP/s；0.127 ms @50 TOP/s | 0.3%–0.5% |
| 计入 `BM=16` padding 后实际执行的 MAC（每专家仅约 1.6 个有效 row） | 0.642–1.284 ms | 2.7%–5.4% |
| 必须读入的权重字节：239 个专家 × (`2I×H/2` + `H×I/2`) = 0.93 GiB | 0.67 ms @1.5 TB/s | 2.8% |

即便把两条下界都按最悲观取值相加也不到 8%。**因此不能把这次的慢归因于 PPU 的 INT8 算力、INT4 解包的固有成本或 MoE decode 的带宽下界。**

**根因：重复地址的权重加载。** 现行内核（`runtime/routed_w4a8_kernels.py` 的 `_grouped_gemm`）取权重的写法是

```python
packed = tl.load(W + expert*N*(K//2) + ns[:, None]*(K//2) + (kk[None, :] // 2),
                 mask=ns[:, None] < N, other=0).to(tl.int32)
nib = (packed >> ((kk[None, :] & 1) * 4)) & 15
```

`kk` 取 `0..GK-1`，`kk//2` 展开为 `[0,0,1,1,2,2,…]`。这带来两个独立的损失：

1. **每个权重字节被取两遍**：偶数 nibble 一遍、奇数 nibble 一遍，请求字节数直接翻倍；
2. **重复下标使该加载无法向量化**：连续下标 `0..GK/2-1` 可以合并成宽加载，而 `[0,0,1,1,…]` 退化为逐元素 gather。每次 K 迭代因此发出 `BN×GK`（W13 为 64×128 = 8192）个标量字节访问，而不是 `BN` 个向量访问。

第 2 条是主要的。W2 有同样的缺陷：`GK=64` 时 `kk//2` 只有 32 个不同字节，浪费比例更高。

**修法。** 按 `GK/2` 个连续字节加载，再在寄存器内拆低/高 nibble，与既有"偶数 K 放低半字节、奇数 K 放高半字节"的打包约定完全一致，不改变任何数值语义、scale 索引或输出边界：

```python
kb = group * (GK // 2) + tl.arange(0, GK // 2)
packed = tl.load(W + expert*N*(K//2) + ns[:, None]*(K//2) + kb[None, :],
                 mask=ns[:, None] < N, other=0).to(tl.int32)   # 连续，可向量化
lo = packed & 15
hi = (packed >> 4) & 15
nib = tl.join(lo, hi).reshape(BN, GK)                          # 偶低奇高
ww = tl.where(nib >= 8, nib - 16, nib).to(tl.int8)
```

**次要原因：`num_stages=2`。** K 循环有 `K/GK`（W13 为 56）次迭代，每次都要等权重加载返回才能进入解包和 `tl.dot`，几乎没有预取重叠。但它**必须排在加载模式之后修**——见下表第 5 行，在重复加载未修之前单独提高 pipelining 只有 1.15×。

**变体实测（W13 内核，同一轮、同一张卡、同一输入）：**

| 变体 | ms | 相对现状 |
|---|---|---|
| 现状：重复地址加载 + 解包 + dot，`num_stages=2, num_warps=4` | 27.03 | 1.00× |
| 仅改为单次连续字节加载，其余不动 | **5.63** | **4.80×** |
| 单次加载 + `num_stages=4, num_warps=8` | **3.14** | **8.62×** |
| 单次加载 + `num_stages=4, num_warps=8` + `BN=128` | **2.99** | **9.04×** |
| 保留重复加载，仅改 `num_stages=4, num_warps=8` | 23.50 | 1.15× |
| 保留重复加载，仅改 `num_stages=8, num_warps=8` | 28.48 | 0.95× |
| 参考：纯加载（单次连续、无解包无 dot） | 0.60 | — |
| 参考：重复加载 + 解包、无 dot | 7.91 | — |

**预期收益与必须重测的前提。** 按上表外推，W13 约 25.7 → 3.0 ms，W2 同类缺陷按 4–5× 估计约 6.0 → 1.3 ms，整个 MoE 约 33.6 → 6.2 ms/层（约 5.4×）。由于本方案读入的权重字节数与 Marlin W4A16 相同而算术更快，修复后有机会追平或超过 7.3 ms/层的基线。**这一段是外推，不是实测结论。**

本节全部计时取自容器 `chi-deepseek-v4-pro-w4a8-1789983763` 的 GPU 0，测量时该卡正以 100% 利用率承载 SimpleQA-Verified 生成，因此**绝对毫秒数偏高**；各变体之间的比值来自同一轮、同样的争用条件，可用于定位，但在采纳任何 tile/stage 配置前必须在空闲卡上复测。`BM`、`BN`、`num_stages`、`num_warps` 应做一次 autotune，不能把上表当作已验证的最优配置。

修改内核后需重新执行第 7 节的"单个 GEMM"与"路由专家"两行检查（`validation/kernels.json` 的参考核对），确认解包顺序与分组 scale 索引未被改动，再重测性能。本轮未修改任何运行代码。

## 8. 核对依据与本次交付状态

最初设计阶段的只读核对对象为原基线容器 `5e9159b462e8`，启动时间 `2026-09-18T05:51:47.931705239Z`，image ID 为 `sha256:9168c1a258c5ef3d5a3d3dfdc6dfa32436c5765174d220c527980e0157bd2eca`。当时对下列本地源码快照与容器实际文件计算 SHA256，内容一致；以下是改造前的 hash：

| 相对代码位置 | SHA256 |
|---|---|
| `models/deepseek_v4/quant_config.py` | `4124fb78b5c4526ca3a64f9fa7e47c1214adc7f45a0501d5724e2c609d688a77` |
| `models/deepseek_v4/nvidia/model.py` | `f7174a776f2d25b113694f7b941f8357e95f0e480fa20ea22801fe504bcb1c08` |
| `models/deepseek_v4/ppu/model.py` | `7e1c4b61a5731b5a62613d368b48bba3f99ae186fd42eff620a12ea353b19872` |
| 挂载的 `experts/marlin_moe.py` | `3dc3d07184ec696a0764a8b98e284c787e5ffffa36719eb62a14447cd1ccb642` |

主要本地依据：

- 模型配置（源工作区：`/workspace/chi/v4-pro-eval/model-cache/DeepSeek-V4-Pro/config.json`）与下载版本清单（源工作区：`/workspace/chi/v4-pro-eval/cache-source-manifest.json`）。
- 官方参考 Linear 与 Expert（源工作区：`/workspace/chi/v4-pro-eval/model-cache/DeepSeek-V4-Pro/inference/model.py:107`），以及官方 FP4 GEMM 的分组尺度处理（源工作区：`/workspace/chi/v4-pro-eval/model-cache/DeepSeek-V4-Pro/inference/kernel.py:442`）。
- [当前 routed activation 量化补丁](../../ppu-runtime/patches/ppu_moe_act_fq_810e.py#L91)。
- vLLM 量化分发快照（源工作区：`/workspace/chi/v4-pro-eval/runtime-inspection/models/deepseek_v4/quant_config.py:185`）、MoE 构造快照（源工作区：`/workspace/chi/v4-pro-eval/runtime-inspection/models/deepseek_v4/nvidia/model.py:480`）、PPU 加载快照（源工作区：`/workspace/chi/v4-pro-eval/runtime-inspection/models/deepseek_v4/ppu/model.py:142`）。
- MXFP4 参数创建快照（源工作区：`/workspace/chi/v4-pro-eval/runtime-inspection/mxfp4.py:546`）及Marlin 输入量化审计快照（源工作区：`/workspace/chi/v4-pro-eval/audits/2026-09-17-attempt08-numerics/runtime-source/model_executor/layers/quantization/utils/marlin_utils.py:505`）。
- 既有 PPU INT8 能力记录（源工作区：`/workspace/chi/v4-pro-eval/int-capability-probe.json`）、既有稠密矩阵速度记录（源工作区：`/workspace/chi/v4-pro-eval/int8-speed-probe.json`）、当前后端数值差异记录（源工作区：`/workspace/chi/terminal-bench-v4-pro/backend-alignment.md`）。

旧 v1 已完成 SimpleQA-Verified，分数 420/1000（42.0%）；原模型名 `chi-deepseek-v4-pro-w4a8` 的容器现已停止。当前服务为 `chi-deepseek-v4-pro-w4a8-v2`，执行第 3.1 节的 v2 规则；活动版本身份见 `/workspace/chi/deepseek-v4-pro-w4a8/active-profile.json`。

v2 已通过独立设备验证并重新加载，Apex Shortlist 在 `eval-apex-shortlist-v2/` 中持续运行，生成结束后自动使用冻结的 MathArena parser 评分。原 v1 runtime、checkpoint 与 SimpleQA plan 的 SHA256 保持不变，权重分片原样复用。第 7.1 节 Claude 的性能分析原文保留，对应的权重加载优化未在本次实施。
