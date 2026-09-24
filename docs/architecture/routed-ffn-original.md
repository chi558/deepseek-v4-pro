# DeepSeek-V4-Pro 原始路由 FFN：计算与传输数据类型

核查日期：2026-09-21。依据用户指定的**官方原始实现：MXFP4 权重、FP8 activation**，采用本地冻结的官方公开参考代码，模型 revision 为 `b5968e9190ef611bbf34a7229255be88a0e937c1`，以及随模型提供的 `inference/config.json` 和 `generate.py` 的 BF16 默认张量类型。

这里的“原始”指发布版 MXFP4 权重及其参考推理路径；新实现的 INT4 权重、INT8 activation 和最终输出 INT8 伪量化不在主图中。公开参考代码也不等同于 DeepSeek 未公开的内部评测框架。

图片版本：

- **三栏对比：官方原始 → PPU 原模型 Marlin 基线 → 独立 W4A8 v2（已启用）：**[PNG](../../figures/routed_ffn_original_vs_w4a8.png) · [SVG](../../figures/routed_ffn_original_vs_w4a8.svg)。v2 在路由加权之后、专家求和之前逐专家做 INT8 伪量化；当前 Apex Shortlist 使用 v2，已完成的 SimpleQA 属于旧 v1，详见 [实现文档第 3.1–3.2 节](routed-ffn-w4a8.md)。
- **简化流程图（含 dtype 和每次矩阵乘法的 shape）：**[PNG](../../figures/original_routed_ffn_simple.png) · [SVG](../../figures/original_routed_ffn_simple.svg)。
- 完整 FFN 流程图：[高清 PNG](../../figures/original_routed_ffn_flow.png) · [矢量 SVG](../../figures/original_routed_ffn_flow.svg)。
- GEMM 内部传输放大图：[高清 PNG](../../figures/original_routed_ffn_gemm.png) · [矢量 SVG](../../figures/original_routed_ffn_gemm.svg)。
- [两页 PDF](../../figures/original_routed_ffn.pdf) · [可复现的绘图脚本](../../figures/render/render_original_routed_ffn.py)。

图片依据下方流程绘制，使用 CPU 绘图，不访问模型服务。

对比图中的 scale 尺寸按单 token、单个完整专家列出；`scale_W` 使用原权重 `W[N,K]` 的逻辑分组坐标，不是图中 `W^T` 或 Marlin 重排后的物理布局。

| 位置 | 官方 MXFP4 / FP8 | PPU 原模型 Marlin | W4A8 v2 |
|---|---|---|---|
| W1 / W3 的 weight scale（各自） | `[3072,224]` | `[3072,224]`，逻辑布局 | `[48,56]` |
| W1 / W3 输入 activation scale | `[1,56]` | `[1,56,1]` | `[1,56]`，W1/W3 共用 |
| W2 的 weight scale | `[7168,96]` | `[7168,96]`，逻辑布局 | `[56,48]` |
| W2 输入 activation scale（每专家） | `[1,24]` | `[1,24,1]` | `[1,24]` |
| 加权专家输出 INT8 伪量化 scale | 无 | 无 | `[1,56]`，FP32 核内临时值，不单独存储张量 |

原 MXFP4 权重沿 K 每 32 个值一组，故 `7168/32=224`、`3072/32=96`；W4A8 权重按二维分组，故 W1/W3 为 `[3072/64,7168/128]=[48,56]`，W2 为 `[7168/128,3072/64]=[56,48]`。activation 沿 K 按 128 分组，分别为 56 / 24 个 scale。PPU FP8 伪量化的最后一个 `1` 是广播维，scale 数量不因此增加。

实际 PPU TP=8 下中间维为 384：原模型每卡 W1/W3 weight scale 各为 `[384,224]`、W2 为 `[7168,12]`，W2 activation scale 为 `[1,3,1]`；W4A8 分别为 `[6,56]`、`[56,6]`、`[1,3]`。W1/W3 输入维和输出伪量化的 7168 维不因 TP 切分而缩小。批量运行还包含 token/选中专家维；图按单 token、单专家展示。



中栏将 W2 与路由加权拆成两个框，表示逻辑顺序：先得到 W2 的 FP32 累加结果并转 BF16，再乘已转为 BF16 的路由权重，最后写出 BF16。两步仍在同一个 Marlin 内核内完成，图中的中间 BF16 是核内值；路由权重乘在投影结果上，不是加到 W2 参数矩阵或乘法输入上。

这一边界由镜像内附带的 BF16/MXFP4 Marlin 源码核对：`topk_weight` 转为输出类型（源工作区：`/mnt/data/chi/v4-pro-eval/runtime-inspection/marlin-routing/marlin_template.h:517`）、累加器转 BF16（源工作区：`/mnt/data/chi/v4-pro-eval/runtime-inspection/marlin-routing/marlin_template.h:1805`）、`__hmul2` 乘路由权重后写出（源工作区：`/mnt/data/chi/v4-pro-eval/runtime-inspection/marlin-routing/marlin_template.h:1886`）。右栏 W4A8 的相乘位置同样在 W2 后，但它先以 FP32 乘路由权重再转 BF16，因此这两个后端的舍入顺序不同。本次只澄清图示与文档，没有调整任一运行内核。

## 1. 图的边界和读法

- 起点是 FFN RMSNorm **之后**的 MoE 输入 `X`，BF16，展平为 `[M, 7168]`。`M` 是本次前向中的 token 数，`M_e` 是分给专家 `e` 的 token 数。
- 每层有 384 个路由专家，每个 token 选择 6 个；另有 1 个共享专家。图中的单专家流程对选中的专家重复执行。
- 箭头标注实际传递的张量类型；节点标注计算、类型转换及输出。除专门标出的 All-Reduce，箭头表示算子间或核内数据流，不能一概理解成跨卡通信。
- BF16 / FP8 / FP4 是浮点类型；UE8M0 是 8-bit、无符号、仅指数的 scale 格式。FP4 字节载体和 INT32 索引不代表整数矩阵乘法。
- RMSNorm、attention、mHC 的前后处理不属于本图的路由 FFN。为标清最后的输出边界，保留共享专家合并这一层。

## 2. 从输入到输出的完整流程

```mermaid
flowchart TD
    X["MoE 输入 X：BF16<br/>形状 M × 7168"]

    subgraph ROUTER["专家路由：与 W1 Gate 投影是不同矩阵"]
      RX["X 转为 FP32"]
      RW["W_router：384 × 7168<br/>BF16 存储 → FP32"]
      RG["路由 GEMM：X × W_routerᵀ<br/>FP32 输入、权重和输出；M × 384"]
      RS["sqrt(softplus(scores))<br/>计算与结果：FP32"]
      RT["前 3 层：input_ids INT64，tid2eid 表 INT32<br/>其余层：校正偏置 FP32，形状 384"]
      RI["选 6 个专家<br/>前 3 层：hash 查表，索引 INT32<br/>其余层：加 FP32 校正偏置后 top-k，索引 INT64"]
      RR["从未加偏置的分数取选中项<br/>归一化后乘 2.5<br/>路由权重 r：FP32，M × 6"]
      RX -->|"FP32"| RG
      RW -->|"FP32"| RG
      RG -->|"FP32"| RS
      RS -->|"FP32 分数"| RI
      RT -->|"按层使用对应的路由元数据"| RI
      RS -->|"原分数 FP32"| RR
      RI -->|"INT32 / INT64 索引"| RR
    end

    X -->|"BF16"| RX
    X -->|"BF16"| DISPATCH
    RI -->|"INT32 / INT64 索引"| DISPATCH
    DISPATCH["按专家 gather token<br/>X_e：BF16，M_e × 7168"]

    subgraph EXPERT["每个选中路由专家：3 次矩阵乘法"]
      Q1["W1 输入量化：每 token、K=128 一组<br/>scale 与归一化计算 FP32"]
      Q3["W3 输入量化：每 token、K=128 一组<br/>scale 与归一化计算 FP32"]
      W1["W1 Gate：3072 × 7168<br/>FP4 E2M1 打包 + UE8M0 scale<br/>权重组 1 × 32；核内 FP4 → FP32 → FP8"]
      W3["W3 Up：3072 × 7168<br/>FP4 E2M1 打包 + UE8M0 scale<br/>权重组 1 × 32；核内 FP4 → FP32 → FP8"]
      G1["W1 GEMM：X_q × W1_qᵀ<br/>FP8 × FP8 → FP32 分段累加<br/>FP32 分组尺度恢复与累加 → BF16 输出"]
      G3["W3 GEMM：X_q × W3_qᵀ<br/>FP8 × FP8 → FP32 分段累加<br/>FP32 分组尺度恢复与累加 → BF16 输出"]
      C1["BF16 → FP32<br/>gate = min(gate, 10)<br/>SiLU(gate)：FP32"]
      C3["BF16 → FP32<br/>up = clamp(up, -10, 10)<br/>计算与结果：FP32"]
      MUL["逐元素相乘：SiLU(gate) × up<br/>FP32 × FP32 → FP32；M_e × 3072"]
      WMUL["乘本专家路由权重 r_e<br/>FP32 × FP32 → FP32"]
      CAST["FP32 → BF16<br/>M_e × 3072"]
      Q2["W2 输入量化：每 token-expert、K=128 一组<br/>scale 与归一化计算 FP32"]
      W2["W2 Down：7168 × 3072<br/>FP4 E2M1 打包 + UE8M0 scale<br/>权重组 1 × 32；核内 FP4 → FP32 → FP8"]
      G2["W2 GEMM：H_q × W2_qᵀ<br/>FP8 × FP8 → FP32 分段累加<br/>FP32 分组尺度恢复与累加 → BF16 输出"]
      EO["单专家输出 Y_e<br/>BF16；M_e × 7168"]
      Q1 -->|"activation FP8 E4M3；scale UE8M0"| G1
      Q3 -->|"activation FP8 E4M3；scale UE8M0"| G3
      W1 -->|"乘法操作数 FP8；scale 转 FP32"| G1
      W3 -->|"乘法操作数 FP8；scale 转 FP32"| G3
      G1 -->|"BF16；M_e × 3072"| C1
      G3 -->|"BF16；M_e × 3072"| C3
      C1 -->|"FP32"| MUL
      C3 -->|"FP32"| MUL
      MUL -->|"FP32"| WMUL
      WMUL -->|"FP32"| CAST
      CAST -->|"BF16"| Q2
      Q2 -->|"activation FP8 E4M3；scale UE8M0"| G2
      W2 -->|"乘法操作数 FP8；scale 转 FP32"| G2
      G2 -->|"BF16"| EO
    end

    DISPATCH -->|"BF16"| Q1
    DISPATCH -->|"BF16，同一个 X_e"| Q3
    RR -->|"FP32；M_e × 1，按通道广播"| WMUL
    EO -->|"BF16 读入，提升为 FP32 相加"| SUM
    SUM["按原 token 位置汇总本卡专家<br/>计算与缓冲区：FP32；M × 7168"]
    SUM -->|"FP32"| AR
    AR["多卡参考实现：All-Reduce SUM<br/>通信张量与结果：FP32<br/>单卡直接通过"]
    X -->|"BF16"| SHARED
    SHARED["1 个共享专家：流程见图 3<br/>W1/W3/W2 均为 FP8 权重<br/>返回 BF16；M × 7168"]
    AR -->|"最终 routed 汇总：FP32"| ADD
    SHARED -->|"BF16，参与相加时提升为 FP32"| ADD
    ADD["routed + shared<br/>FP32 相加 → BF16"]
    ADD -->|"BF16"| OUT
    OUT["MoE / FFN 返回值<br/>BF16；恢复原输入形状"]

    classDef fp32 fill:#fff2dc,stroke:#b7791f,color:#362814;
    classDef bf16 fill:#e8f1ff,stroke:#4776ab,color:#17304b;
    classDef quant fill:#e7f5ef,stroke:#388169,color:#173b31;
    classDef weight fill:#eee9fa,stroke:#8061ad,color:#302344;
    class RX,RG,RS,RR,C1,C3,MUL,WMUL,SUM,AR,ADD fp32;
    class X,DISPATCH,CAST,EO,OUT,SHARED bf16;
    class Q1,Q3,Q2,G1,G3,G2 quant;
    class RW,W1,W3,W2 weight;
```

图中 W1/W3 使用同一个 BF16 输入，但参考代码分别调用两次 `linear()`，因此分别执行 `act_quant()`；没有在 Python 层融合成一次 W13 GEMM。这里画的是数据依赖，不表示参考代码并发执行两个分支。

**路由权重的位置必须保留：**参考代码先做 FP32 SwiGLU，再乘 FP32 路由权重，再转换 BF16，最后量化为 W2 使用的 FP8 activation。不能在有量化的情况下直接将这一步移到 W2 输出后，声称数值路径完全相同。

## 3. 图 2：每次 routed GEMM 内部的数据传输

下面的核用于 W1、W3 和 W2。权重的 `N × K` 表示输出维 × 输入维；GEMM 为 `[M_e,K] × [K,N] → [M_e,N]`。

```mermaid
flowchart TD
    A0["输入 activation：全局内存 BF16"]
    AQ["act_quant 独立量化核<br/>BF16 读取；每行 K=128 分组<br/>absmax、scale、除法、clamp：FP32<br/>舍入为 FP8 E4M3"]
    A["量化核输出 / GEMM 读取<br/>activation：全局内存 FP8 E4M3"]
    AS["activation scale：全局内存 UE8M0<br/>每行每 K=128 一个 scale"]
    W["权重：全局内存 packed FP4 E2M1<br/>每字节 2 个 FP4 数值"]
    WS["weight scale：全局内存 UE8M0<br/>每输出通道、每 K=32 一个 scale"]
    ASM["共享内存 A_shared：FP8"]
    WSM["共享内存 B_fp4_shared：FP4"]
    WC["核内解码与类型拓宽<br/>FP4 → FP32 临时值 → FP8<br/>此处未乘权重 scale"]
    BSM["共享内存 B_shared：FP8"]
    SF["scale fragment / 寄存器<br/>UE8M0 → FP32"]
    DOT["每 K=32 一段 T.gemm<br/>FP8 × FP8 → FP32 部分和<br/>C_local：FP32 fragment"]
    ACC["部分和 × activation scale × weight scale<br/>乘法与跨段累加：FP32<br/>C_local_accum：FP32 fragment"]
    CS["C_local_accum → C_shared<br/>FP32 → BF16；共享内存 BF16"]
    CO["写回全局内存：BF16<br/>GEMM 返回 [M_e,N]"]
    A0 -->|"BF16"| AQ
    AQ -->|"FP8"| A
    AQ -->|"FP32 scale → UE8M0 存储"| AS
    A -->|"FP8；每次加载 K=32"| ASM
    W -->|"packed FP4"| WSM
    WSM -->|"FP4"| WC
    WC -->|"FP8"| BSM
    AS -->|"UE8M0"| SF
    WS -->|"UE8M0"| SF
    ASM -->|"FP8"| DOT
    BSM -->|"FP8"| DOT
    DOT -->|"FP32"| ACC
    SF -->|"FP32 scale"| ACC
    ACC -->|"FP32"| CS
    CS -->|"BF16"| CO
```

一个 K=128 的 activation scale 对应 4 个 K=32 的 weight scale。每个 K=32 部分和分别恢复尺度，再累加；并非把整个 K 的原始部分和相加后只乘一个 scale。FP4 码值可以精确拓宽到 FP8，图中的 FP4 → FP8 本身不是重新估计 scale 的量化步骤。

量化规则，按每个 token 的 128 个连续输入通道：

```text
a       = max(max(abs(x_group)), 1e-4)             # FP32
s       = 2 ** ceil(log2(a / 448))                 # FP32 计算
s_store = UE8M0(s)                                # scale 存储/传递
q       = FP8_E4M3(clamp(FP32(x_group) / s, -448, 448))
```

`fast_round_scale` 内部使用整数位操作计算指数；这些 INT32/UINT32 临时量是 scale 计算的实现细节，不是 activation，也不是 GEMM 的累加器。

## 4. 图 3：共享专家与最终返回值

共享专家不接受路由权重；其权重为 FP8 E4M3，weight scale 采用 128 × 128 二维块、UE8M0 存储。它的三个矩阵形状与一个完整路由专家相同。

```mermaid
flowchart TD
    SX["共享专家输入 X：BF16；M × 7168"]
    SQ1["W1 输入量化：BF16 → FP8<br/>FP32 量化计算；K=128；scale UE8M0"]
    SQ3["W3 输入量化：BF16 → FP8<br/>FP32 量化计算；K=128；scale UE8M0"]
    SW1["共享 W1：3072 × 7168<br/>FP8 权重；scale UE8M0，块 128 × 128"]
    SW3["共享 W3：3072 × 7168<br/>FP8 权重；scale UE8M0，块 128 × 128"]
    SG1["W1 GEMM<br/>FP8 × FP8 → FP32 部分和<br/>FP32 尺度恢复与累加 → BF16"]
    SG3["W3 GEMM<br/>FP8 × FP8 → FP32 部分和<br/>FP32 尺度恢复与累加 → BF16"]
    SC1["BF16 → FP32<br/>gate 上限 10，再做 FP32 SiLU"]
    SC3["BF16 → FP32<br/>up 裁剪到 -10 至 10，FP32"]
    SM["逐元素乘法：FP32 × FP32 → FP32<br/>然后转换 BF16；不乘路由权重"]
    SQ2["W2 输入量化：BF16 → FP8<br/>FP32 量化计算；K=128；scale UE8M0"]
    SW2["共享 W2：7168 × 3072<br/>FP8 权重；scale UE8M0，块 128 × 128"]
    SG2["W2 GEMM<br/>FP8 × FP8 → FP32 部分和<br/>FP32 尺度恢复与累加 → BF16"]
    SO["共享专家输出 BF16；M × 7168<br/>送入图 1 的 FP32 合并缓冲区"]
    SX -->|"BF16"| SQ1
    SX -->|"BF16"| SQ3
    SQ1 -->|"FP8 + UE8M0 scale"| SG1
    SQ3 -->|"FP8 + UE8M0 scale"| SG3
    SW1 -->|"FP8 + UE8M0 scale"| SG1
    SW3 -->|"FP8 + UE8M0 scale"| SG3
    SG1 -->|"BF16；M × 3072"| SC1
    SG3 -->|"BF16；M × 3072"| SC3
    SC1 -->|"FP32"| SM
    SC3 -->|"FP32"| SM
    SM -->|"BF16；M × 3072"| SQ2
    SQ2 -->|"FP8 + UE8M0 scale"| SG2
    SW2 -->|"FP8 + UE8M0 scale"| SG2
    SG2 -->|"BF16"| SO
```

共享专家的 GEMM 直接从全局内存向共享内存加载 FP8 activation 和 FP8 weight，没有 FP4 解码环节。每 K=128 进行 FP32 部分和及尺度恢复，FP32 累加结果转成 BF16 共享内存并写回 BF16 全局内存。scale 从 UE8M0 读取后转 FP32 计算。

## 5. 矩阵、分组和输出类型一览

### 原始路由专家权重

| 矩阵 | 逻辑形状：输出 × 输入 | checkpoint 字节载体 | 原始 weight group：输出 × 输入 | weight scale 形状 / 类型 | activation / scale 形状 |
|---|---|---|---|---|---|
| W1 / Gate | 3072 × 7168 | I8，3072 × 3584，2 个 FP4 / 字节 | **1 × 32** | 3072 × 224，UE8M0 | `[M_e,7168]` FP8 / `[M_e,56]` UE8M0 |
| W3 / Up | 3072 × 7168 | I8，3072 × 3584，2 个 FP4 / 字节 | **1 × 32** | 3072 × 224，UE8M0 | `[M_e,7168]` FP8 / `[M_e,56]` UE8M0 |
| W2 / Down | 7168 × 3072 | I8，7168 × 1536，2 个 FP4 / 字节 | **1 × 32** | 7168 × 96，UE8M0 | `[M_e,3072]` FP8 / `[M_e,24]` UE8M0 |

上表的 I8 是 checkpoint 序列化容器；官方 `Linear` 中的参数视为 `torch.float4_e2m1fn_x2`。这不是 INT8 权重，也不是后来本地 INT4 方案的 64 × 128 / 128 × 64 分组。

### 所有 GEMM 的计算类型

| GEMM | 实际乘法输入 | 部分和 / 累加类型 | GEMM 返回 / 算子间传递类型 |
|---|---|---|---|
| Router，7168 → 384 | X 和 W_router 显式转 FP32 | FP32 API 数值路径，见下方说明 | FP32 |
| Routed W1，7168 → 3072 | FP8 activation × 从 FP4 拓宽的 FP8 weight | FP32 部分和、FP32 尺度恢复、FP32 累加 | BF16，随后显式转 FP32 |
| Routed W3，7168 → 3072 | 同上 | 同上 | BF16，随后显式转 FP32 |
| Routed W2，3072 → 7168 | 同上 | 同上 | BF16，加入 FP32 专家汇总缓冲区 |
| Shared W1，7168 → 3072 | FP8 activation × FP8 weight | FP32 部分和、FP32 尺度恢复、FP32 累加 | BF16，随后显式转 FP32 |
| Shared W3，7168 → 3072 | 同上 | 同上 | BF16，随后显式转 FP32 |
| Shared W2，3072 → 7168 | 同上 | 同上 | BF16，加入 FP32 routed 汇总结果 |

Router 通过 `F.linear(x.float(), weight.float())` 执行。FP32 是源码明确规定的操作数和结果类型；底层是否使用 TF32 等硬件数学模式取决于 PyTorch / 后端配置，不能仅凭 `.float()` 进一步断言物理乘法指令。其余 routed GEMM 类型按 TileLang 内核中显式声明的 FP8 操作数与 FP32 accumulator 标注。

### “最后输出”有三个不同边界

| 位置 | 数据类型 |
|---|---|
| 一个路由专家 W2 返回 | **BF16** |
| 参考实现将选中专家汇总并做 All-Reduce 之后，尚未合并 shared | **FP32** 内部缓冲区 |
| 合并 shared 后，整个 `MoE.forward()` 返回 | **BF16** |

参考实现按完整专家分配到各 rank：每卡负责 `384 / world_size` 个完整专家，图中 `3072` 不随卡数切分。`dist.all_reduce(y)` 的通信张量是 FP32；图中没有另行假设 activation 的 All-to-All。此前 PPU 的 TP=8 则切分专家中间维度，两种分配方式不能混画。

## 6. 可追溯来源

- 冻结配置：维度、专家数、路由方式和数值格式（源工作区：`/workspace/chi/v4-pro-eval/model-cache/DeepSeek-V4-Pro/inference/config.json`）。
- generate.py：BF16 默认张量类型（源工作区：`/workspace/chi/v4-pro-eval/model-cache/DeepSeek-V4-Pro/inference/generate.py:90`）。
- model.py：Linear 量化分派和权重存储（源工作区：`/workspace/chi/v4-pro-eval/model-cache/DeepSeek-V4-Pro/inference/model.py:108`）。
- model.py：Gate、Expert、MoE 全流程（源工作区：`/workspace/chi/v4-pro-eval/model-cache/DeepSeek-V4-Pro/inference/model.py:546`）。
- kernel.py：FP8 activation 量化（源工作区：`/workspace/chi/v4-pro-eval/model-cache/DeepSeek-V4-Pro/inference/kernel.py:41`）。
- kernel.py：共享专家 FP8 GEMM（源工作区：`/workspace/chi/v4-pro-eval/model-cache/DeepSeek-V4-Pro/inference/kernel.py:204`）。
- kernel.py：路由专家 FP4 存储、FP8 GEMM、FP32 累加与 BF16 写回（源工作区：`/workspace/chi/v4-pro-eval/model-cache/DeepSeek-V4-Pro/inference/kernel.py:442`）。
- 模型缓存来源清单（源工作区：`/workspace/chi/v4-pro-eval/cache-source-manifest.json`）。
- 公开项目入口：[官方 model.py](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/inference/model.py)、[官方 kernel.py](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/inference/kernel.py)。公开 `main` 可能更新；本文以以上本地冻结文件为准。

本次仅新增说明文档和图示，不改动推理代码、checkpoint 或测试进程。
