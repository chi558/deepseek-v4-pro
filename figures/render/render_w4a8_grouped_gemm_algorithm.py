#!/usr/bin/env python3
"""Algorithm-oriented view of the existing FP32-rescale W4A8 kernel.

CPU-only rendering. Does not import torch, change inference code, or access
the model server. Keeps both the detailed original and hardware-path figures.
"""
from pathlib import Path
import argparse
import json

import matplotlib
from matplotlib.patches import Rectangle

from render_original_routed_ffn import Diagram, P, font_path
from render_w4a8_grouped_gemm import dimension, matrix_grid


def main():
    repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        default=repo / 'figures/w4a8_grouped_gemm_algorithm')
    parser.add_argument('--font', type=Path)
    args = parser.parse_args()
    font = font_path(args.font)
    matplotlib.rcParams['svg.fonttype'] = 'path'
    d = Diagram(2000, 1860, font)
    d.text(1000, 48, '当前 W4A8：沿 K 分组循环，每轮计算并累加', size=43)
    d.text(1000, 102, '一个 token · 一个专家 · 以 TP=8 的 W13 为例 · C = A × W 的转置',
           size=28, color=P['muted'])

    d.panel(50, 145, 910, 400, '完整输入 A：BF16 [1,7168]', color='blue')
    d.panel(1040, 145, 910, 400, '完整权重 W：INT4 [768,7168]', color='purple')
    matrix_grid(d, 130, 320, 750, 82, 1, 4, 'blue', selected=(0, 0), tile=(0, 1, 0, 1))
    dimension(d, (130, 289), (880, 289), 'K = 7168 · 每组 128', (505, 252))
    for col, label in enumerate(['A0', 'A1', '…', 'A55']):
        d.text(130+(col+.5)*187.5, 361, label, size=32)
    d.text(505, 448, '每块 [1,128] → INT8 整数 + 一个 FP32 scale', size=27)
    d.text(505, 502, 'scale_A：[1,56] · FP32', size=29, color=P['muted'])

    matrix_grid(d, 1250, 299, 640, 180, 4, 4, 'purple', selected=(0, 0), tile=(0, 1, 0, 4))
    d.ax.add_patch(Rectangle((1250, 299), 640, 45, facecolor=P['purple'][1],
                             edgecolor='none', alpha=.16, zorder=2))
    dimension(d, (1250, 271), (1890, 271), 'K = 7168 · 每组 128', (1570, 238))
    dimension(d, (1195, 299), (1195, 479), 'N = 768 · 每组 64', (1138, 389), rotation=90)
    for row in range(4):
        for col in range(4):
            label = ['W0,0', 'W0,1', '…', 'W0,55'][col] if row == 0 else (
                '…' if row == 2 or col == 2 else '64 × 128')
            d.text(1250+(col+.5)*160, 299+(row+.5)*45, label, size=25)
    d.text(1500, 514, 'scale_W：[12,56] · FP32；计算前 INT4 → INT8',
           size=24, color=P['muted'])

    d.text(1000, 586, '固定一个 N 输出组：以高亮的前 64 个输出为例', size=30, bg=True)
    d.card('init', 540, 640, 920, 90, '初始化：g = 0，累加结果 S = 0',
           ['S：FP32 [1,64]'], color='blue', title_size=30, body_size=29, leading=32)
    d.arrow([(505, 545), (505, 615), (1000, 615), d.port('init', 't')])
    d.arrow([(1570, 545), (1570, 615), (1000, 615), d.port('init', 't')])

    d.panel(180, 780, 1640, 635, '沿 K 循环：g = 0, 1, …, 55；每轮只处理当前分块', color='green')
    d.card('dot', 500, 880, 1000, 145, '取当前 A_g 和 W0,g，整数相乘',
           ['P_g = qA_g × qW0,g 的转置',
            '[1,128] × [128,64] → [1,64]；INT8 × INT8 → INT32'],
           color='green', title_size=32, body_size=28, leading=36)
    d.arrow([d.port('init', 'b'), (1000, 758), (130, 758), (130, 952), d.port('dot', 'l')])
    d.card('rescale', 500, 1085, 1000, 115, '乘回当前分块的两个 scale',
           ['R_g = FP32(P_g) × scale_A[g] × scale_W[0,g]',
            'R_g：FP32 [1,64]'], color='orange', title_size=30, body_size=28, leading=31)
    d.down('dot', 'rescale')
    d.card('accumulate', 500, 1260, 1000, 105, '立刻加入累加结果：S ← S + R_g',
           ['S 始终保留为 FP32 [1,64]'], color='orange', title_size=31, body_size=29, leading=34)
    d.down('rescale', 'accumulate')
    d.arrow([d.port('accumulate', 'r'), (1690, 1312), (1690, 952), d.port('dot', 'r')],
            label='还有 K 块\ng ← g + 1', at=(1690, 1130), label_size=28)

    d.card('write', 540, 1485, 920, 100, '56 轮结束后，写出这 64 个输出',
           ['C0 = BF16(S)：BF16 [1,64]'], color='blue', title_size=31, body_size=30, leading=35)
    d.arrow([d.port('accumulate', 'b'), d.port('write', 't')],
            label='g = 55 已完成', at=(1000, 1443), label_size=26)
    d.card('out', 210, 1670, 1580, 110, '不同 N 输出组分别执行上述循环，写入各自的输出位置',
           ['C = [C0 | C1 | … | C11]：BF16 [1,768]'],
           color='blue', title_size=31, body_size=32, leading=38)
    d.down('write', 'out')
    d.text(1000, 1824, 'K 方向：同一输出块内顺序循环、逐块累加。N 方向：不同输出块由不同程序块计算，可并行。',
           size=27, color=P['muted'])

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
