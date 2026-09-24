#!/usr/bin/env python3
"""Algorithm-first rendering of the separate hardware-arithmetic W4A8 path.

Keep the established matrix panels and operand colors. Distinguish per-slice
product exponents, selection of a common scale, and shifts of integer products.
Source: quantization/hardware_grouped/kernels.py. CPU-only figure generation;
no model imports, checkpoint access, or inference-service changes.
"""
from pathlib import Path
import argparse
import json

import matplotlib

from render_original_routed_ffn import Diagram, P, font_path
from render_w4a8_grouped_gemm import dimension, matrix_grid


def main():
    repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        default=repo / 'figures/w4a8_hardware_grouped_gemm_algorithm')
    parser.add_argument('--font', type=Path)
    args = parser.parse_args()
    font = font_path(args.font)

    matplotlib.rcParams['svg.fonttype'] = 'path'
    d = Diagram(2200, 2390, font)
    d.text(1100, 48, '新 W4A8 kernel：先选公共尺度，再逐块乘法、移位与累加', size=42)
    d.text(1100, 105, '单 token · 单专家 · W13（TP=8，权重组 64 × 128） · 左侧计算矩阵数据，右侧准备尺度指数',
           size=28, color=P['muted'])

    d.panel(50, 150, 1020, 425, '完整 activation A：BF16 [1,7168]', color='blue')
    d.panel(1130, 150, 1020, 425, '完整 weight W：BF16 [768,7168]', color='purple')
    matrix_grid(d, 150, 323, 820, 91, 1, 4, 'blue', selected=(0, 0), tile=(0, 1, 0, 1))
    dimension(d, (150, 295), (970, 295), 'K = 7168 · 每组 128', (560, 259))
    for col, label in enumerate(['A_0', 'A_1', '…', 'A_55']):
        d.text(150+(col+.5)*205, 368, label+' [1,128]' if label != '…' else label, size=28)
    d.text(560, 466, '分组量化：BF16 → INT8；scale_A = 2^E_A', size=29)
    d.text(560, 524, 'E_A：[1,56] · 有符号 INT8 指数', size=29, color=P['muted'])

    matrix_grid(d, 1360, 310, 730, 180, 4, 4, 'purple', selected=(0, 0), tile=(0, 1, 0, 4))
    dimension(d, (1360, 280), (2090, 280), 'K = 7168 · 每组 128', (1725, 244))
    dimension(d, (1306, 310), (1306, 490), 'N = 768 · 每组 64', (1248, 400), rotation=90)
    for row in range(4):
        for col in range(4):
            d.text(1360+(col+.5)*182.5, 310+(row+.5)*45,
                   '…' if row == 2 or col == 2 else '64 × 128', size=25)
    d.text(1640, 527, '分组量化：BF16 → INT4；scale_W = 2^E_W', size=27)
    d.text(1640, 559, 'scale_W：[12,56] UE8M0 → 载入为 INT8 指数 E_W', size=25, color=P['muted'])

    d.card('act', 150, 620, 820, 125, '每轮取当前 K 分块的 activation',
           ['qA_g：INT8 [1,128]', '每个 K128 块正好一个 E_A[g]'],
           color='blue', title_size=30, body_size=27, leading=33)
    d.card('weight', 1230, 620, 820, 125, '每轮取对应的 weight 分块',
           ['qW_j,g：INT4 [64,128]', '软件解包为 INT8，转置后为 [128,64]'],
           color='purple', title_size=30, body_size=27, leading=33)
    d.arrow([(560, 575), d.port('act', 't')])
    d.arrow([(1640, 575), d.port('weight', 't')])
    d.text(1100, 659, '固定输出块 j', size=24, bg=True)
    d.text(1100, 713, '遍历 K 块 g', size=24, color=P['muted'], bg=True)

    # The right branch is a metadata prepass. Its outputs never alter A/W codes.
    d.card('product_exp', 1370, 845, 780, 180, '① 合并 A、W 指数，得到每块乘法结果的指数',
           ['E_P[g] = E_A[g] + E_W[j,g]',
            '因为 scale_P[g] = scale_A × scale_W',
            'A、W 保留各自的指数；这里只计算结果尺度'],
           color='orange', title_size=29, body_size=27, leading=37)
    d.arrow([(1070, 524), (1100, 524), (1100, 778), (1300, 778),
             (1300, 822), (1560, 822), (1560, 845)],
            label='E_A', at=(1195, 778), dashed=True, label_size=25)
    d.arrow([(2150, 559), (2180, 559), (2180, 803), (1970, 803), (1970, 845)],
            label='E_W', at=(2040, 803), dashed=True, label_size=25)
    d.card('common', 1370, 1110, 780, 220, '② 为同一输出块确定公共 scale',
           ['E_common = max_g E_P[g] − 23',
            '公共 scale = 2^E_common',
            '同一 token、专家的 64 个输出，共用此尺度',
            '先扫描有效 K 块的指数；此时不移位矩阵数据'],
           color='orange', title_size=30, body_size=27, leading=38)
    d.arrow([d.port('product_exp', 'b'), d.port('common', 't')], dashed=True)

    d.panel(60, 840, 1210, 850, '右侧公共尺度确定后：S = 0，开始沿 K 循环', color='green')
    d.text(665, 930, 'g = 0, 1, …, 55；7168 ÷ 128 = 56 轮', size=28, color=P['muted'])
    d.card('dot', 250, 985, 950, 155, '③ 整数矩阵乘法：计算当前分块的贡献',
           ['P_g = qA_g × qW_j,g 的转置',
            '[1,128] × [128,64] → [1,64]',
            '逻辑 INT18（|P| ≤ 128×127×8 < 2^17）；INT32 保存'],
           color='green', title_size=30, body_size=27, leading=34)
    d.arrow([d.port('act', 'b'), (560, 790), (350, 790), (350, 840)])
    d.arrow([d.port('weight', 'b'), (1640, 790), (1000, 790), (1000, 840)])

    d.card('align', 250, 1210, 950, 235, '④ 对乘法结果移位，使其对应公共 scale',
           ['delta = E_P[g] − E_common',
            'delta ≥ 0：Q_g = P_g << delta（乘 2^delta）',
            'delta < 0：Q_g = P_g >> (−delta)（直接右移，低位截断）',
            'Q_g：INT41 [1,64]；移动的是整数的二进制位'],
           color='orange', title_size=30, body_size=27, leading=38)
    d.down('dot', 'align', '整数乘法结果 P_g')
    d.arrow([d.port('product_exp', 'l'), (1305, 935), (1305, 1175), (1130, 1175), (1130, 1210)],
            label='本块 E_P[g]', at=(1305, 1065), dashed=True, label_size=24)
    d.arrow([d.port('common', 'l'), (1335, 1220), (1335, 1327), d.port('align', 'r')],
            label='公共指数', at=(1335, 1290), dashed=True, label_size=24)

    d.card('sum', 250, 1510, 950, 125, '⑤ 立即加入同一组输出的累加结果',
           ['S ← S + SignExtend48(Q_g)',
            'S：INT48 [1,64]；每个位置分别累加'],
           color='orange', title_size=30, body_size=28, leading=35)
    d.down('align', 'sum')
    d.arrow([d.port('sum', 'l'), (140, 1572), (140, 1062), d.port('dot', 'l')],
            label='下一 K 块\ng ← g + 1', at=(140, 1340), label_size=25)

    # E_common is retained as separate metadata until final dequantization.
    d.card('dequant', 250, 1780, 950, 140, '⑥ K 循环结束：统一反量化并转 BF16',
           ['C_j = BF16(S × 2^E_common)',
            '得到当前输出块：BF16 [1,64]'],
           color='blue', title_size=30, body_size=29, leading=38)
    d.arrow([d.port('sum', 'b'), d.port('dequant', 't')],
            label='56 轮完成后', at=(725, 1730), label_size=27)
    d.arrow([d.port('common', 'b'), (1760, 1850), d.port('dequant', 'r')],
            label='保留 E_common，最后恢复数值尺度', at=(1760, 1650), dashed=True, label_size=24)
    d.text(1760, 1450, '公共 scale 属于乘法结果', size=29, color=P['muted'], bg=True)
    d.text(1760, 1502, '同一输出块的 K 贡献先对齐，再相加', size=25, color=P['muted'], bg=True)

    d.card('output', 130, 2010, 2020, 135, '⑦ 沿 N 写回各输出块，组成完整结果',
           ['C = [C_0 | C_1 | … | C_11]：BF16 [1,768]',
            '12 个输出块可各有自己的公共指数；直接写对应列位置'],
           color='blue', title_size=33, body_size=29, leading=37)
    d.arrow([d.port('dequant', 'b'), (725, 1970), (1140, 1970), d.port('output', 't')])

    d.text(1100, 2200, '实线：整数数据与结果。虚线：指数信息。scale = 2^E；Group 为一个 N64 输出块 × 全部有效 K。W2 不变：权重组 128 × 64，',
           size=25, color=P['muted'])
    d.text(1100, 2245, 'N128 输出块 × K64 步，每步 [1,64] × [64,128]，相邻两个 K64 步共用 E_A[g//2]。scale_W 以 UE8M0 存储，u = 0 表示全零组。',
           size=25, color=P['muted'])
    d.text(1100, 2290, '关键硬件行为：最大左移 23 位（INT18 → INT41）；INT41 符号扩展后用 INT48 累加；最后 BF16 最近偶数舍入。右移为补码算术右移。',
           size=25, color=P['muted'])
    d.text(1100, 2335, '零组（E = −128）相关 K 块贡献为 0，不参与最大指数选择。此图仅画 GEMM，不包含路由加权。',
           size=25, color=P['muted'])

    d.fig.canvas.draw()
    canvas = d.fig.bbox
    for item in d.text_items:
        box = item.get_window_extent(d.fig.canvas.get_renderer())
        if box.x0 < canvas.x0 or box.y0 < canvas.y0 or box.x1 > canvas.x1 or box.y1 > canvas.y1:
            raise RuntimeError('Text outside figure: '+item.get_text())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    d.save(args.output)
    for ext in ('png', 'svg'):
        print(args.output.with_suffix('.'+ext))


if __name__ == '__main__':
    main()
