#!/usr/bin/env python3
"""CPU-only figure for quantization/hardware_grouped; keeps the original figure.

Numerical source: data/W4A8算法数据类型转换流程.md and hardware_grouped/kernels.py.
The provisional rounding, overflow and Group choices are displayed in the figure.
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
    parser.add_argument('--output', type=Path, default=repo / 'figures/w4a8_hardware_grouped_gemm')
    parser.add_argument('--font', type=Path)
    args = parser.parse_args()
    font = font_path(args.font)
    matplotlib.rcParams['svg.fonttype'] = 'path'
    d = Diagram(2200, 2264, font)
    d.text(1100, 48, '硬件 W4A8 · 单 token：整数对齐累加后统一反量化', size=43)
    d.text(1100, 105, 'W13 · 一个选中专家 · TP=8 · 输出维 N 对应硬件文档中的 M', size=27, color=P['muted'])

    d.panel(50, 150, 1020, 425, '完整 activation A：BF16 [1,7168]', color='blue')
    d.panel(1130, 150, 1020, 425, '完整 weight W：BF16 [768,7168]', color='purple')
    matrix_grid(d, 150, 323, 820, 91, 1, 4, 'blue', selected=(0, 0), tile=(0, 1, 0, 1))
    dimension(d, (150, 295), (970, 295), 'K = 7168 · 每组 128', (560, 259))
    for col, label in enumerate(['A_0', 'A_1', '…', 'A_55']):
        d.text(150 + (col+.5)*205, 368, label+' [1,128]' if label != '…' else label, size=28)
    d.text(560, 466, 'BF16 → INT8；E_A：[1,56] · 有符号 INT8', size=29)
    d.text(560, 524, '每组 scale_A = 2^E_A', size=29, color=P['muted'])

    matrix_grid(d, 1360, 310, 730, 180, 4, 4, 'purple', selected=(0, 0), tile=(0, 1, 0, 1))
    dimension(d, (1360, 280), (2090, 280), 'K = 7168 · 每组 64', (1725, 244))
    dimension(d, (1306, 310), (1306, 490), 'N = 768 · 每组 128', (1248, 400), rotation=90)
    for row in range(4):
        for col in range(4):
            d.text(1360 + (col+.5)*182.5, 310+(row+.5)*45,
                   '…' if row == 2 or col == 2 else '128 × 64', size=25)
    d.text(1640, 527, 'BF16 → INT4；E_W：[6,112] · 有符号 INT8', size=28)
    d.text(1640, 559, 'scale_W = 2^E_W；每字节打包 2 个 INT4', size=24, color=P['muted'])

    d.card('act', 150, 620, 820, 120, '取第 g 个 K64 计算片',
           ['INT8 [1,64]；相邻两片共用 E_A[g//2]'], color='blue', title_size=31, body_size=28)
    d.card('weight', 1230, 620, 820, 120, '取权重组 W_j,g 并转置',
           ['INT4 [128,64] → 转置 [64,128]'], color='purple', title_size=31, body_size=28)
    d.arrow([(560, 575), d.port('act', 't')])
    d.arrow([(1640, 575), d.port('weight', 't')])
    d.text(1100, 650, '输出组 j', size=25)
    d.text(1100, 704, 'K 片 g', size=25, color=P['muted'])

    d.card('dot', 100, 820, 1100, 170, 'K64 整数矩阵乘法',
           ['[1,64] × [64,128] → [1,128]',
            '硬件：INT8 × INT4 → INT18 部分和 P_j,g',
            '软件：INT4 解包为 INT8；tl.dot 写入 INT32 容器'],
           color='green', title_size=31, body_size=28, leading=38)
    d.arrow([d.port('act', 'b'), (560, 780), (480, 780), (480, 820)])
    d.arrow([d.port('weight', 'b'), (1640, 780), (900, 780), (900, 820)])
    d.card('scale', 1320, 820, 780, 135, '合并每个计算片的指数',
           ['E_sum[g] = E_A[g//2] + E_W[j,g]',
            '有符号 8-bit；软件加法拓宽后检查范围'],
           color='orange', title_size=29, body_size=26, leading=34)
    d.arrow([d.port('act', 'r'), (1040, 680), (1040, 804), (1260, 804),
             (1260, 887), d.port('scale', 'l')],
            label='E_A', at=(1170, 804), dashed=True, label_size=24)
    d.arrow([d.port('weight', 'r'), (2125, 680), (2125, 780), (1950, 780), (1950, 820)],
            label='E_W', at=(2040, 780), dashed=True, label_size=24)

    d.card('align', 100, 1060, 1100, 155, '按公共指数对齐',
           ['delta[g] = E_sum[g] − E_common',
            'Q_j,g = Align41(P_j,g, delta[g])',
            '有符号 INT41 [1,128]；软件用 INT64 容器'],
           color='orange', title_size=31, body_size=29, leading=34)
    d.down('dot', 'align', 'INT18 [1,128]（INT32 容器）')
    d.card('common', 1320, 1030, 780, 190, '同一硬件 Group 共用一个指数',
           ['E_max = max E_sum', 'E_common = E_max − 23',
            '默认范围：一个 N128 输出块 × 全部有效 K',
            '每 token、专家独立；可配置多个 N128 块共享'],
           color='orange', title_size=28, body_size=25, leading=32)
    d.down('scale', 'common')
    d.arrow([d.port('common', 'l'), (1260, 1125), (1260, 1137), d.port('align', 'r')], dashed=True)

    d.card('sum', 100, 1290, 1100, 135, '沿 K 的 112 个计算片相加',
           ['S_j = Σ_g SignExtend48(Q_j,g)',
            '有符号 INT48 [1,128]；软件用 INT64 累加'],
           color='orange', title_size=32, body_size=29, leading=37)
    d.down('align', 'sum', '先符号扩展，再累加')
    d.card('dequant', 100, 1495, 1100, 145, '统一反量化，只舍入一次',
           ['O_j = BF16_RNE(S_j × 2^E_common)',
            'BF16 [1,128]；不经过逐 K 片 FP32 反量化'],
           color='blue', title_size=32, body_size=29, leading=38)
    d.down('sum', 'dequant')
    d.arrow([d.port('common', 'b'), (1710, 1567), d.port('dequant', 'r')],
            label='E_common · 有符号 INT8', at=(1710, 1460), dashed=True, label_size=26)
    d.text(1710, 1320, '最大 delta = 23', size=29, color=P['muted'], bg=True)
    d.text(1710, 1370, '全过程保留公共指数', size=28, color=P['muted'], bg=True)

    d.card('output', 100, 1720, 2000, 125, '沿 N 写入各输出块的位置',
           ['C = [O_0 | O_1 | … | O_5]：BF16 [1,768]；不同输出块不相加'],
           color='blue', title_size=33, body_size=31)
    d.arrow([d.port('dequant', 'b'), (650, 1678), (1100, 1678), d.port('output', 't')])

    d.text(1100, 1904, '与原图的区别：W13 分组 64×128 → 128×64；FP32 scale → INT8 指数；逐组 FP32 累加 → INT48 对齐累加',
           size=26, color=P['ink'])
    d.panel(50, 1960, 2100, 254, '本实现采用的约定（原硬件文档未定项）', color='gray')
    d.text(85, 2046, '量化：E = ceil(log2(absmax/qmax))；最近偶数舍入；A ∈ [−127,127]，W ∈ [−7,7]；数据指数 E ∈ [−127,127]。',
           size=26, ha='left')
    d.text(85, 2090, 'E = −128 保留表示“该组全零”：不产生部分和，也不参与 E_max，避免全零组把 E_common 抬高而移丢有效片。',
           size=26, ha='left')
    d.text(85, 2134, '对齐：默认算术右移，负数向负无穷取整；也支持最近偶数舍入。指数、整数位宽或 BF16 溢出时报错。',
           size=26, ha='left')
    d.text(85, 2178, '有效 K ≤ 8192；尾组补零且不参与 scale 的极值。独立软件数值实现，未模拟 MRAM/ADC 误差、未接入当前测试。',
           size=26, ha='left')
    d.text(1100, 2244, '代码：quantization/hardware_grouped/kernels.py · 本图仅到 GEMM 输出，路由加权和输出伪量化不在此图内',
           size=23, color=P['muted'])
    d.fig.canvas.draw()
    canvas = d.fig.bbox
    for item in d.text_items:
        box = item.get_window_extent(d.fig.canvas.get_renderer())
        if box.x0 < canvas.x0 or box.y0 < canvas.y0 or box.x1 > canvas.x1 or box.y1 > canvas.y1:
            raise RuntimeError('Text outside figure: ' + item.get_text())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    d.save(args.output)
    for ext in ('svg', 'png'):
        print(args.output.with_suffix('.' + ext))


if __name__ == '__main__':
    main()
