#!/usr/bin/env python3
"""Render one token's logical W4A8 GEMM using the CPU-only diagram helper.

Source: quantization/runtime/routed_w4a8_kernels.py and chi_routed_w4a8.py.
This only writes figure artifacts; it does not import torch or use the service.
Only one valid token/expert row is illustrated. The runtime BM=16 tile and its
padding remain unchanged; BN=GN in both supported projections.
"""
from pathlib import Path
import argparse
import json

import matplotlib
from matplotlib.patches import FancyArrowPatch, Rectangle

from render_original_routed_ffn import Diagram, P, font_path


def matrix_grid(d, x, y, w, h, rows, cols, color, selected, tile):
    """Schematic full matrix: a cell is one scale group, not one element."""
    fill, edge = P[color]
    cw, rh = w / cols, h / rows
    for row in range(rows):
        for col in range(cols):
            d.ax.add_patch(Rectangle((x + col*cw, y + row*rh), cw, rh,
                                    facecolor=fill, edgecolor=edge,
                                    linewidth=0.8, zorder=1))
    row, col = selected
    d.ax.add_patch(Rectangle((x + col*cw, y + row*rh), cw, rh,
                            facecolor=edge, edgecolor=edge, alpha=0.32, zorder=2))
    d.ax.add_patch(Rectangle((x, y), w, h, facecolor='none',
                            edgecolor=edge, linewidth=1.8, zorder=3))
    r0, r1, c0, c1 = tile
    d.ax.add_patch(Rectangle((x + c0*cw, y + r0*rh),
                            (c1-c0)*cw, (r1-r0)*rh,
                            facecolor='none', edgecolor=P['ink'],
                            linewidth=2.4, linestyle=(0, (5, 3)), zorder=4))


def dimension(d, start, end, label, at, rotation=0):
    """Place a dimension and its quantization group directly on a matrix axis."""
    d.ax.add_patch(FancyArrowPatch(start, end, arrowstyle='<->',
                                  mutation_scale=17, linewidth=1.6,
                                  color=P['line'], zorder=2))
    d.text(*at, label, size=28, color=P['ink'], rotation=rotation)


def main():
    repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        default=repo / 'figures/w4a8_grouped_gemm')
    parser.add_argument('--font', type=Path)
    args = parser.parse_args()
    font = font_path(args.font)

    matplotlib.rcParams['svg.fonttype'] = 'path'
    d = Diagram(2200, 1820, font)
    d.text(1100, 48, 'W4A8 · 单 token：如何分组、计算和合并', size=44)
    d.text(1100, 106,
           '以 W13（W1/W3 融合）为例 · 一个选中专家 · 当前 TP=8 的单卡完整权重',
           size=28, color=P['muted'])

    d.panel(50, 150, 1020, 490, '完整 activation A：[1, 7168]', color='blue')
    d.panel(1130, 150, 1020, 490, '完整 weight W：[768, 7168]', color='purple')

    # Ellipsis cells stand for omitted groups. Both grids show the same K ranges.
    matrix_grid(d, 150, 350, 820, 92, 1, 4, 'blue',
                selected=(0, 0), tile=(0, 1, 0, 1))
    matrix_grid(d, 1340, 315, 760, 220, 4, 4, 'purple',
                selected=(0, 0), tile=(0, 1, 0, 1))
    dimension(d, (150, 317), (970, 317), 'K = 7168 · 每组 128', (560, 281))
    dimension(d, (1340, 282), (2100, 282), 'K = 7168 · 每组 128', (1720, 246))
    dimension(d, (1280, 315), (1280, 535), 'N = 768 · 每组 64', (1224, 425), rotation=90)
    agroups = [('A_0', '1 × 128'), ('A_1', '1 × 128'), ('…', ''), ('A_55', '1 × 128')]
    for col, (label, shape) in enumerate(agroups):
        cx = 150 + (col + .5)*205
        d.text(cx, 378 if shape else 396, label, size=29)
        if shape:
            d.text(cx, 416, shape, size=27)
    for row in range(4):
        cy = 315 + (row + .5)*55
        for col in range(4):
            cx = 1340 + (col + .5)*190
            label = '…' if col == 2 or row == 2 else '64 × 128'
            d.text(cx, cy, label, size=26)
    d.text(560, 502, '每组 1×128，共用 1 个 FP32 scale_A', size=30)
    d.text(560, 549, '量化：BF16 → INT8；scale_A：[1,56] · FP32', size=28)
    d.text(560, 601, '同一份 A 的 56 个组，供全部 12 个输出通道组使用',
           size=25, color=P['muted'])
    d.text(1640, 574, '每组 64×128，共用 1 个 FP32 scale_W', size=29)
    d.text(1640, 613, '权重 INT4（UINT8 打包）；scale_W：[12,56] · FP32',
           size=25, color=P['muted'])

    d.card('act', 180, 705, 760, 100, '取输入组 A_g',
           ['INT8 [1,128]'], color='blue',
           title_size=31, body_size=29, leading=34)
    d.card('weight', 1260, 705, 760, 100, '取权重组 W_j,g：64×128',
           ['INT4 → INT8，转置后 [128,64]'], color='purple',
           title_size=31, body_size=28, leading=34)
    d.arrow([(560, 640), d.port('act', 't')])
    d.arrow([(1640, 640), d.port('weight', 't')])
    d.text(1100, 727, '固定输出组 j', size=24)
    d.text(1100, 770, '遍历 g = 0 … 55', size=24, color=P['muted'])

    d.card('dot', 690, 855, 820, 130, '第 g 组矩阵乘法 · tl.dot',
           ['[1,128] × [128,64] → [1,64]',
            'INT8 × INT8 → INT32'], color='green',
           title_size=31, body_size=30, leading=35)
    d.arrow([d.port('act', 'b'), (560, 920), d.port('dot', 'l')])
    d.arrow([d.port('weight', 'b'), (1640, 920), d.port('dot', 'r')])

    d.card('rescale', 610, 1040, 980, 145, '恢复该组的数值尺度，得到部分结果 P_j,g',
           ['INT32 部分和转 FP32 × scale_A[g]（FP32）× scale_W[j,g]（FP32）',
            'P_j,g：FP32 [1,64]'],
           color='orange', title_size=30, body_size=27, leading=35)
    d.down('dot', 'rescale')

    d.panel(50, 1240, 2100, 240,
            '① 沿 K 相加：56 个输入分组共同算出同一组 64 个输出', color='orange')
    # The following P labels share a fixed output-group index j.
    for name, x, label in [('p0', 100, 'P_j,0'), ('p1', 405, 'P_j,1'), ('plast', 845, 'P_j,55')]:
        d.card(name, x, 1345, 245, 95, label, ['FP32 [1,64]'],
               color='orange', title_size=29, body_size=25, leading=31)
    for x, label in [(374, '+'), (678, '+'), (743, '…'), (810, '+')]:
        d.text(x, 1392, label, size=38)
    d.card('sum', 1180, 1345, 410, 95, 'FP32 相加',
           ['S_j：FP32 [1,64]'], color='orange',
           title_size=30, body_size=27, leading=32)
    d.card('cast', 1700, 1345, 430, 95, '写出这一组输出',
           ['O_j：BF16 [1,64]'], color='blue',
           title_size=29, body_size=27, leading=32)
    d.arrow([d.port('plast', 'r'), d.port('sum', 'l')])
    d.arrow([d.port('sum', 'r'), d.port('cast', 'l')],
            label='转 BF16', at=(1645, 1323), label_size=24)
    d.arrow([d.port('rescale', 'b'), (1100, 1240)])

    d.panel(50, 1530, 2100, 205,
            '② 沿 N 拼回：12 个输出通道组写到各自的位置，组成完整输出', color='blue')
    # "拼回" means disjoint output stores in the real kernel, not an extra concat.
    for idx, label in enumerate(['O_0', 'O_1', '…', 'O_11']):
        x = 125 + idx*255
        d.ax.add_patch(Rectangle((x, 1628), 255, 72,
                                facecolor=P['blue'][0], edgecolor=P['blue'][1],
                                linewidth=1.3, zorder=3))
        d.text(x+127.5, 1664, label if label == '…' else label+' [1,64]', size=27)
    d.card('full', 1350, 1608, 740, 100, '完整输出 C = [O_0 | O_1 | … | O_11]',
           ['BF16 [1,768]'], color='blue', title_size=29, body_size=30, leading=34)
    d.arrow([(1145, 1664), (1245, 1664), (1245, 1658), d.port('full', 'l')])
    d.arrow([d.port('cast', 'b'), (1915, 1530)])

    d.text(1100, 1781,
           '本图为 W13：activation 1×128，weight 64×128。W2 的 weight 为 128×64；单 token 示意省略内核补齐行。',
           size=25, color=P['muted'])

    # Check text fits the exported canvas before writing either artifact.
    d.fig.canvas.draw()
    bounds = d.fig.bbox
    for item in d.text_items:
        box = item.get_window_extent(d.fig.canvas.get_renderer())
        if (box.x0 < bounds.x0 or box.y0 < bounds.y0 or
                box.x1 > bounds.x1 or box.y1 > bounds.y1):
            raise RuntimeError('Text outside figure: ' + item.get_text())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    d.save(args.output)
    for ext in ('png', 'svg'):
        print(args.output.with_suffix('.' + ext))


if __name__ == '__main__':
    main()
