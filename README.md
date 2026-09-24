# DeepSeek-V4-Pro · W4A8 量化与路由 FFN 对比

DeepSeek-V4-Pro 路由 FFN 的 W4A8 实现、权重转换、CPU 验证，以及官方实现、PPU 基线和 W4A8 的逐步数据流对比图。
本次发布取自 2026-09-24 的开发工作区，包含尚未提交的 HW 内核与测试；源文件校验记录见 [SOURCE_SNAPSHOT.json](SOURCE_SNAPSHOT.json)。

## FFN 对比图

### 官方实现 / PPU 参照官方顺序 / W4A8 HW

[高清 PNG](figures/routed_ffn_original_vs_ppu_ref_vs_w4a8_hw.png) · [矢量 SVG](figures/routed_ffn_original_vs_ppu_ref_vs_w4a8_hw.svg)

![官方、PPU 参考顺序与 W4A8 HW 的路由 FFN 数据流](figures/routed_ffn_original_vs_ppu_ref_vs_w4a8_hw.png)

### 官方实现 / PPU 原模型基线 / W4A8 v2

[高清 PNG](figures/routed_ffn_original_vs_w4a8.png) · [矢量 SVG](figures/routed_ffn_original_vs_w4a8.svg)

![官方、PPU 基线与 W4A8 v2 的路由 FFN 数据流](figures/routed_ffn_original_vs_w4a8.png)

矩阵分组、数据类型转换、整数移位与累加的细节图见 [figures/](figures/README.md)。
图中的完整专家 shape 与 TP=8 下的每卡 shape 分别标注；历史 v2 图和当前 HW 图对应不同的量化算术。

## 代码入口

| 目录 | 内容 |
|---|---|
| [quantization/runtime/](quantization/runtime/) | HW 版路由 FFN 量化方法、vLLM 对接、SwiGLU 和路由求和 |
| [quantization/hardware_grouped/](quantization/hardware_grouped/) | Triton 整数 GEMM、activation 量化、独立 NumPy 参考实现和测试 |
| [quantization/convert/](quantization/convert/) | 官方 MXFP4 checkpoint 到 W4A8 的转换及验证 |
| [quantization/deploy/](quantization/deploy/) | 源工作区历史部署工具，含 v1/v2 路径及服务约定 |
| [ppu-runtime/](ppu-runtime/README.md) | 对比图中 PPU 参考顺序的 MoE 补丁和 CPU 测试 |
| [figures/](figures/README.md) | 已生成的 PNG / SVG / PDF，以及绘图脚本 |
| [docs/](docs/README.md) | 原模型、v2、HW 算术和 PPU 参考顺序的具体说明 |

当前 `quantization/runtime/` 使用 `chi_routed_w4a8_hw_v1`：INT4 权重、INT8 activation、2 的幂 scale，
整数部分积经公共指数对齐和 INT48 累加后一次舍入到 BF16。只量化路由专家的 W1/W3/W2。
详细分组、舍入与算术边界见 [HW 说明](docs/architecture/routed-ffn-w4a8-npu-aligned.md)。

`quantization/tests/` 中三个旧 v2 测试文件及 `deploy/` 是历史代码，不构成本版 HW 的部署入口；默认 pytest 只收集当前 CPU 测试。
部署脚本仍保留源工作区的绝对路径，需要配套 checkpoint、厂商 vLLM 环境和相应硬件。
模型权重、完整评测数据与服务运行目录不在本次发布范围。

## CPU 验证

在仓库根目录运行：

```bash
python -m pip install -r requirements-test.txt
CUDA_VISIBLE_DEVICES='' TRITON_INTERPRET=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m pytest -q -ra
```

2026-09-24 对本次发布代码实测：**72 passed，1 skipped**。跳过的是需要显式开启的设备测试；
真实权重矩阵测试在源工作区权重可用时通过，在未放置权重的机器上会跳过。
测试覆盖真实 Triton 内核的 CPU 解释执行、整数 oracle、split-K、完整 HW `apply()` 和 PPU 参考顺序。
验证环境为 Python 3.12、NumPy 1.26.4、PyTorch 2.9.0、Triton 3.5.0+git43e6ef4d、pytest 9.1.1。
本次发布验证未启动模型服务或运行设备集成测试；结构化记录见 [验证记录](docs/validation-2026-09-24.json)。

## 重绘

已生成的图片可直接浏览。重绘需要 Matplotlib 和 Noto Sans CJK SC 字体：

```bash
python -m pip install -r requirements-figures.txt
export CHI_FFN_FONT=/path/to/NotoSansCJKsc-Regular.otf
python figures/render/render_routed_ffn_reference_vs_hw.py
python figures/render/render_w4a8_hardware_grouped_gemm_algorithm.py
```

也可把字体放到 `figures/assets/NotoSansCJKsc-Regular.otf`。绘图脚本只使用 CPU，默认输出到 `figures/`；
支持 `--font` 的脚本可用该参数覆盖字体。字体许可证保留在 `figures/assets/`。
本次已运行全部 8 个绘图脚本，重绘的 9 张 PNG 与收录图片逐像素一致，见 [绘图验证记录](docs/render-validation-2026-09-24.json)。
vLLM 派生文件保留原有 SPDX 声明；本次发布未改变其授权。
