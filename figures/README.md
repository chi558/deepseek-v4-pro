# 路由 FFN 对比与 GEMM 细节图

| 内容 | PNG | SVG |
|---|---|---|
| 官方 / PPU 参考顺序 / W4A8 HW 三列对比 | [PNG](routed_ffn_original_vs_ppu_ref_vs_w4a8_hw.png) | [SVG](routed_ffn_original_vs_ppu_ref_vs_w4a8_hw.svg) |
| 官方 / PPU 原模型基线 / W4A8 v2 三列对比 | [PNG](routed_ffn_original_vs_w4a8.png) | [SVG](routed_ffn_original_vs_w4a8.svg) |
| HW 分组 GEMM：矩阵与整数数据流 | [PNG](w4a8_hardware_grouped_gemm.png) | [SVG](w4a8_hardware_grouped_gemm.svg) |
| HW 分组 GEMM：公共指数、移位与累加算法 | [PNG](w4a8_hardware_grouped_gemm_algorithm.png) | [SVG](w4a8_hardware_grouped_gemm_algorithm.svg) |
| 历史 FP32 scale W4A8 分组 GEMM | [PNG](w4a8_grouped_gemm.png) | [SVG](w4a8_grouped_gemm.svg) |
| 历史 FP32 scale W4A8 GEMM 算法 | [PNG](w4a8_grouped_gemm_algorithm.png) | [SVG](w4a8_grouped_gemm_algorithm.svg) |
| 官方原始 FFN 完整流程 | [PNG](original_routed_ffn_flow.png) | [SVG](original_routed_ffn_flow.svg) |
| 官方原始 GEMM 类型转换细节 | [PNG](original_routed_ffn_gemm.png) | [SVG](original_routed_ffn_gemm.svg) |
| 官方原始 FFN 精简流程 | [PNG](original_routed_ffn_simple.png) | [SVG](original_routed_ffn_simple.svg) |

官方原始流程与 GEMM 另有 [两页 PDF](original_routed_ffn.pdf)。
三列图使用完整专家的逻辑 shape，图下方给出 TP=8 的每卡 shape。
v2 与 HW 图反映不同版本；图内历史状态文案以其生成时为准。

## 绘图脚本

`render/` 中提供全部 Python 源码，共用 `render_original_routed_ffn.py` 的 `Diagram` 画布。
绘图只使用 CPU，不读取模型权重或访问推理服务。数值说明见 [docs/](../docs/README.md)。

```bash
python -m pip install -r requirements-figures.txt
export CHI_FFN_FONT=/path/to/NotoSansCJKsc-Regular.otf
python figures/render/render_routed_ffn_reference_vs_hw.py
python figures/render/render_routed_ffn_comparison.py
python figures/render/render_w4a8_hardware_grouped_gemm_algorithm.py
```

以上命令在仓库根目录执行。也可将字体放到 `figures/assets/NotoSansCJKsc-Regular.otf`。
支持 `--font` 的脚本可单独指定字体；默认输出目录为 `figures/`。
已有 SVG 将文字转换为路径，浏览时不需要另装字体。
字体本体未收录，已有许可证见 [NotoSansCJK-LICENSE.txt](assets/NotoSansCJK-LICENSE.txt)。
