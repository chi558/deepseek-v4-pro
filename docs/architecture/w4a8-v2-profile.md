# Routed FFN W4A8 v2：路由加权后、专家求和前的 INT8 伪量化

状态（2026-09-22）：**v2 已通过独立设备验证并部署**。01:45:43 UTC 完成 TP8/PP2 整模型生成检查；01:48:41 UTC 启动 Apex Shortlist 47 题 / High / 8 并发（源工作区：`../../eval-apex-shortlist-v2/APEX_SHORTLIST_W4A8_V2_SETUP.md`）。SimpleQA v1 已完成，420/1000（42.0%），历史代码与答案保留。

## 计算顺序

```text
BF16 输入 → group128 INT8 activation
  → W1/W3：INT4 解包 INT8；INT8 × INT8 → INT32 → FP32 → BF16
  → 原 SwiGLU / clamp → group128 INT8 activation
  → W2：INT4 解包 INT8；INT8 × INT8 → INT32 → FP32
  → 乘 FP32 路由权重 → BF16 [token*topk,7168]
  → 每行、每组128：INT8 伪量化 → BF16
  → top-k 专家求和：FP32 累加 → BF16
  → routed/shared 分别 TP all-reduce → 原 routed scale/transform
  → 加 shared → BF16 输出
```

当前 TP=8，每卡专家中间维为 384。新伪量化的单位是**每 TP rank、每 token、每个选中专家的加权 W2 部分输出**，并未先 all-reduce 得到完整专家输出。求和后不再伪量化。它与 v1 对最终路由和做一次伪量化的数值结果不同，也不能假设改变 TP 后输出量化误差不变。

权重量化不变：W1/W3 `[3072,7168]`，group `[64,128]`；W2 `[7168,3072]`，group `[128,64]`。INT4 范围 `[-7,7]`；activation 和输出 INT8 范围 `[-127,127]`；FP32 scale，RNE，zero point=0。输出伪量化使用 FP32 计算，写回 BF16，不新增常驻 INT8 输出张量。shared 权重/计算不加 INT8 误差。

## 文件

| 路径 | 内容 |
|---|---|
| `runtime/chi_routed_w4a8.py` | 在 `apply()` 的加权 W2 GEMM 后调用 `fake_quant_output`，再 `sum_experts` |
| `runtime/moe_runner.py` | 保留独立 routed/shared 归约；移除求和后的伪量化 |
| `runtime/routed_w4a8_kernels.py` | 与 v1 相同的量化、GEMM 和求和内核 |
| `runtime/quant_config.py` | 与 v1 相同的路由层分派 |
| `model/config.json` | 独立配置，placement=`after_router_weight_before_expert_sum_and_tp`，scope=`per_tp_rank_token_expert` |
| `model/model-*.safetensors` | 指向主目录 checkpoint 的符号链接；复用 64 个分片，没有重新量化或复制权重 |
| `base-fingerprint.json` | 原运行代码、checkpoint 配置/manifest、当前 eval plan 的 SHA256 |
| `profile.json` | v2 runtime/config hash、权重复用与部署身份 |
| `setup/test_placement_cpu.py` | 实际 Python `apply` / `forward` 的 CPU 连接回归检查 |
| `validation/placement-cpu.json` | CPU 检查结果及受检源码 hash |
| `setup/activate.py` | 模型切换锁、先验证再加载，失败时恢复 v1 服务 |
| `setup/test_moe_integration.py` | 真实单卡/双卡 TP、逐专家伪量化独立参考及 graph 重放 |
| `validation/moe-integration.json`、`moe-tp2.json` | v2 真实设备检查记录 |
| `validation/service-smoke.json`、`service-runtime.json` | 整模型实际生成与服务身份 |
| `deployment-status.json` | 本版部署状态；主目录的同名文件属于历史 v1 |


运行目录 `/workspace/chi/.../expert-output-int8-v2/model` 包含实际权重符号链接。`/mnt/data/chi/` 只提供代码、文档、配置和验证记录镜像；该文件系统不支持符号链接，因此镜像不包含权重链接，模型位置见镜像中的 `MODEL_SOURCE.json`。上述准备和复查命令在 `/workspace/chi/` 目录执行。

`chi_routed_w4a8_v1` 是沿用的**权重存储格式**标识，不代表输出误差位置仍是 v1；新的 placement/scope 和 profile ID 区分本次执行规则。

## 本次验证

最初的 `placement-cpu.json` 只使用单线程 CPU，不调用 PPU 或模型 API。测试执行实际类方法/runner 的 Python AST；GEMM、dispatch、量化内核和 all-reduce 由 CPU 替身提供。检查加权后输入、独立分组/全零组、1025-token 分块、TP=1/2 与 shared 分支、拒绝旧配置，以及没有求和后的重复量化。反例能区分旧 v1 和新 v2 的位置。

随后在 SimpleQA 完成后的空闲设备上执行 v2 独立检查：真实整数内核、单卡与双卡 MoE/TP、逐专家 FQ 对独立 NumPy 参考、shared 保护、更换输入和路由后的 CUDA graph 重放，均已通过。完整模型按 TP8/PP2 重新加载，High 请求正常输出 `2`，45 个 completion tokens、正常 stop、完整 SSE 与原生解析。记录保存在本目录 `validation/`；旧 v1 记录继续归属于旧测试。

CPU 复查命令（不启动服务）：

```bash
cd /workspace/chi/deepseek-v4-pro-w4a8/profiles/expert-output-int8-v2
python setup/test_placement_cpu.py
```

`prepare_profile.py` 是初次准备工具，会重写配置与 profile 状态；当前版本已部署，不能在运行中重新准备。来源身份检查覆盖原 SimpleQA eval plan，旧协议保持冻结。

## 本次实际加载方式

模型路径使用 `/workspace/chi/deepseek-v4-pro-w4a8/profiles/expert-output-int8-v2/model`。四个 runtime 文件作为一个整体使用：

| 新版本文件/设置 | 运行时位置 |
|---|---|
| `runtime/quant_config.py` | `/usr/local/lib/python3.12/site-packages/vllm/models/deepseek_v4/quant_config.py`，只读挂载 |
| `runtime/moe_runner.py` | `/usr/local/lib/python3.12/site-packages/vllm/model_executor/layers/fused_moe/runner/moe_runner.py`，只读挂载 |
| `runtime/chi_routed_w4a8.py`、`runtime/routed_w4a8_kernels.py` | 将本目录 `runtime` 放在 Python 搜索路径首位 |
| `CHI_MOE_ACT_FAKE_QUANT=off` | 保持关闭原 Marlin activation 伪量化；新 routed method 自行执行 W4A8 |

沿用已冻结镜像、TP=8/PP=2、普通 TP、CUDA graph 及原兼容补丁。`setup/activate.py` 已在验证通过后创建并加载新容器；活动身份见主目录 `active-profile.json`。Apex 使用独立结果目录，并在运行期间持有模型切换共享锁。主目录 `setup/prepare_runtime.py` / `setup/deploy.py` 仍属于 v1，不能用来生成或部署本版本。

主说明：[ROUTED_FFN_W4A8_IMPLEMENTATION.md](routed-ffn-w4a8.md#L153)。

三栏对比：[PNG](../../figures/routed_ffn_original_vs_w4a8.png) · [SVG](../../figures/routed_ffn_original_vs_w4a8.svg)。
