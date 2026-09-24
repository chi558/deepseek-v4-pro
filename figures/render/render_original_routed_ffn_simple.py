#!/usr/bin/env python3
"""Compact, CPU-only diagram of the original routed FFN's tensor path."""
from pathlib import Path
import matplotlib
from render_original_routed_ffn import Diagram, P, font_path

OUT = Path(__file__).resolve().parents[1]
FONT = font_path()
matplotlib.rcParams['svg.fonttype'] = 'path'

d = Diagram(1400,1510,FONT)
d.text(700,58,'DeepSeek-V4-Pro · 原始路由 FFN',size=43)
d.text(700,107,'单 token；中间为一个选中专家，最后汇总 6 个专家',size=25,color=P['muted'])

d.card('x',440,154,520,86,'输入 X',['BF16  [1,7168]'],
       title_size=31,body_size=29,leading=32)

for name,x,label in [('w1',95,'W1 / Gate'),('w3',785,'W3 / Up')]:
    d.card(name,x,345,520,174,label,
           ['W^T：FP4 → FP8',
            '[1,7168] × [7168,3072] → [1,3072]',
            'FP8 × FP8 → FP32 → BF16'],
           color='green',title_size=32,body_size=27,leading=35)
    cx=x+260
    d.arrow([d.port('x','b'),(700,278),(cx,278),d.port(name,'t')],
            'BF16 → FP8  [1,7168]',at=(cx,305),label_size=26)

d.card('swiglu',440,592,520,90,'SwiGLU（含裁剪）',
       ['FP32  [1,3072]'],color='orange',title_size=31,body_size=29,leading=34)
d.arrow([d.port('w1','b'),(355,544),(570,544),(570,592)],
        'BF16 → FP32  [1,3072]',at=(348,542),label_size=25)
d.arrow([d.port('w3','b'),(1045,544),(830,544),(830,592)],
        'BF16 → FP32  [1,3072]',at=(1053,542),label_size=25)

d.card('r',68,759,282,85,'路由权重 r_e',['FP32  [1,1]'],
       color='orange',title_size=28,body_size=27,leading=32)
d.card('weighted',440,755,520,92,'× 路由权重',
       ['FP32  [1,3072]'],color='orange',title_size=31,body_size=29,leading=34)
d.down('swiglu','weighted','FP32')
d.arrow([d.port('r','r'),d.port('weighted','l')])

d.card('w2',410,962,580,174,'W2 / Down',
       ['W^T：FP4 → FP8',
        '[1,3072] × [3072,7168] → [1,7168]',
        'FP8 × FP8 → FP32 → BF16'],
       color='green',title_size=32,body_size=28,leading=35)
d.down('weighted','w2','FP32 → BF16 → FP8  [1,3072]')

d.card('sum',410,1190,580,94,'专家求和 / 跨卡汇总',
       ['FP32  [1,7168]'],color='orange',title_size=30,body_size=29,leading=34)
d.down('w2','sum','BF16  [1,7168]')

d.card('shared',68,1370,282,88,'共享专家输出',
       ['BF16  [1,7168]'],title_size=28,body_size=25,leading=32)
d.card('out',410,1368,580,96,'与共享专家相加 → FFN 输出',
       ['BF16  [1,7168]'],title_size=29,body_size=29,leading=34)
d.down('sum','out','FP32')
d.arrow([d.port('shared','r'),d.port('out','l')])

d.save(OUT/'original_routed_ffn_simple')
print('Saved original_routed_ffn_simple.png and .svg')
