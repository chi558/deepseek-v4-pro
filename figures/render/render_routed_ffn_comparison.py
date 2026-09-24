#!/usr/bin/env python3
"""CPU-only three-column routed-FFN comparison; v2 deployed for Apex Shortlist on 2026-09-22.

Full logical expert shapes are shown. PPU TP=8 shards intermediate=3072 to
384 per rank. The v2 output fake quant is per TP-local token/expert row.
Sources: ../ORIGINAL_ROUTED_FFN_FLOW.md and ../ROUTED_FFN_W4A8_IMPLEMENTATION.md.
"""
from pathlib import Path
import matplotlib
from render_original_routed_ffn import Diagram, P, font_path

OUT = Path(__file__).resolve().parents[1]
FONT = font_path()
matplotlib.rcParams['svg.fonttype'] = 'path'

d = Diagram(4200,2510,FONT)
d.text(2100,62,'DeepSeek-V4-Pro · 路由 FFN 三种数据流',size=49)
d.text(2100,114,'单 token · 完整专家的逻辑 shape · 每 token 选择 6 个路由专家',
       size=27,color=P['muted'])
headers = [
    ('o',0,'官方原始实现：MXFP4 + FP8','green'),
    ('p',1400,'PPU 原模型基线：Marlin + FP8 伪量化','blue'),
    ('q',2800,'W4A8 v2：专家输出 INT8 伪量化（已启用）','purple'),
]
for prefix,offset,title,color in headers:
    d.panel(offset+38,157,1324,2124,title,color=color)
    quant,ppu = prefix == 'q',prefix == 'p'
    def card(name,x,y,w,h,title,body=(),color='blue',**kwargs):
        d.card(prefix+name,x+offset,y,w,h,title,body,color=color,**kwargs)
    def port(name,where):
        return d.port(prefix+name,where)
    def arrow(points,label=None,at=None,**kwargs):
        d.arrow([(x+offset,y) for x,y in points],label,
                at=None if at is None else (at[0]+offset,at[1]),**kwargs)

    card('x',440,265,520,88,'输入 X',['BF16  [1,7168]'],
         title_size=31,body_size=29,leading=33)
    weight = 'W^T：INT4 → INT8' if quant else ('W^T：FP4 → BF16' if ppu else 'W^T：FP4 → FP8')
    arithmetic = ('INT8 × INT8 → INT32 → FP32 → BF16' if quant else
                  ('BF16 × BF16 → FP32 → BF16' if ppu else 'FP8 × FP8 → FP32 → BF16'))
    input_cast = 'BF16 → INT8' if quant else ('BF16 → FP8 → BF16' if ppu else 'BF16 → FP8')
    # Weight scales use W[N,K] group coordinates, not transposed / repacked
    # kernel storage. PPU activation FQ retains its broadcast dimension of 1.
    w13_scale = 'scale_W：[48,56]' if quant else 'scale_W：[3072,224]'
    w2_scale = 'scale_W：[56,48]' if quant else 'scale_W：[7168,96]'
    a13_scale = 'scale_A：[1,56,1]' if ppu else 'scale_A：[1,56]'
    a2_scale = 'scale_A：[1,24,1]' if ppu else 'scale_A：[1,24]'
    for name,x,label in [('w1',95,'W1 / Gate'),('w3',785,'W3 / Up')]:
        card(name,x,478,520,218,label,
             [weight,'[1,7168] × [7168,3072] → [1,3072]',arithmetic,w13_scale],
             color='purple' if quant else ('blue' if ppu else 'green'),
             title_size=32,body_size=26,leading=36)
        cx=x+260
        arrow([(700,353),(700,396),(cx,396),(cx,478)],
              input_cast+'  [1,7168]',at=(cx,421),label_size=25)
        d.text(cx+offset,455,a13_scale,size=26,color=P['muted'],bg=True)

    card('swiglu',440,788,520,94,'SwiGLU（含裁剪）',
         ['FP32  [1,3072]' if prefix == 'o' else '输出 BF16  [1,3072]'],
         color='orange',title_size=30,body_size=29,leading=34)
    a='BF16 → FP32  [1,3072]' if prefix == 'o' else 'BF16  [1,3072]'
    arrow([(355,696),(355,740),(570,740),(570,788)],a,at=(344,738),label_size=25)
    arrow([(1045,696),(1045,740),(830,740),(830,788)],a,at=(1056,738),label_size=25)

    if prefix == 'o':
        card('r',68,984,282,85,'路由权重 r_e',['FP32  [1,1]'],
             color='orange',title_size=28,body_size=27,leading=32)
        card('weighted',410,980,580,94,'× 路由权重',
             ['FP32  [1,3072]'],color='orange',title_size=31,body_size=29,leading=34)
        d.down(prefix+'swiglu',prefix+'weighted','FP32')
        d.arrow([port('r','r'),port('weighted','l')])

    if ppu:
        # Both boxes are inside one Marlin kernel. The shipped BF16/MXFP4
        # template converts accumulator and router weight to BF16, then uses
        # __hmul2 on the output before writing it to global memory.
        card('w2',410,1195,580,218,'W2 / Down',
             [weight,'[1,3072] × [3072,7168] → [1,7168]',
              'BF16 × BF16 → FP32 → BF16',w2_scale],
             color='blue',title_size=32,body_size=27,leading=36)
        d.down(prefix+'swiglu',prefix+'w2','BF16 → FP8 → BF16  [1,3072]')
        d.text(offset+700,1074,a2_scale,size=27,color=P['muted'],bg=True)
        card('r',68,1505,282,85,'路由权重 r_e',['FP32 → BF16  [1,1]'],
             color='orange',title_size=28,body_size=24,leading=32)
        card('weighted',410,1490,580,115,'× 路由权重（W2 核内）',
             ['BF16 × BF16 → BF16  [1,7168]'],
             color='orange',title_size=30,body_size=27,leading=34)
        d.down(prefix+'w2',prefix+'weighted','BF16（核内） [1,7168]')
        d.arrow([port('r','r'),port('weighted','l')])
    else:
        w2_arithmetic = 'INT8 × INT8 → INT32 → FP32' if quant else arithmetic
        card('w2',410,1195,580,218,'W2 / Down',
             [weight,'[1,3072] × [3072,7168] → [1,7168]',w2_arithmetic,w2_scale],
             color='purple' if quant else 'green',title_size=32,body_size=28,leading=36)
        if quant:
            d.down(prefix+'swiglu',prefix+'w2','BF16 → INT8  [1,3072]')
            d.text(offset+700,1074,a2_scale,size=27,color=P['muted'],bg=True)
            card('r',68,1505,282,85,'路由权重 r_e',['FP32  [1,1]'],
                 color='orange',title_size=28,body_size=27,leading=32)
            card('weighted',410,1490,580,115,'× 路由权重（W2 核内）',
                 ['FP32 相乘 → BF16  [1,7168]'],
                 color='orange',title_size=30,body_size=28,leading=34)
            d.down(prefix+'w2',prefix+'weighted','FP32  [1,7168]')
            d.arrow([port('r','r'),port('weighted','l')])
            card('fake',410,1690,580,160,'每专家输出 INT8 伪量化',
                 ['FP32 量化 / 反量化；group = 128',
                  'BF16 → INT8 格点 → BF16  [1,7168]',
                  'scale_out：[1,56]（FP32，核内临时）'],
                 color='purple',title_size=30,body_size=26,leading=33)
            d.down(prefix+'weighted',prefix+'fake','BF16')
        else:
            d.down(prefix+'weighted',prefix+'w2','FP32 → BF16 → FP8  [1,3072]')
            d.text(offset+700,1168,a2_scale,size=27,color=P['muted'],bg=True)

    if quant:
        card('sum',410,1930,580,125,'专家求和 → TP 跨卡归约',
             ['FP32 求和 → BF16  [1,7168]','跨卡传输：BF16'],
             color='orange',title_size=30,body_size=27,leading=33)
        d.down(prefix+'fake',prefix+'sum','BF16  [1,7168]')
    elif ppu:
        card('sum',410,1930,580,94,'专家求和',
             ['输出 BF16  [1,7168]'],color='orange',title_size=30,body_size=29,leading=34)
        d.down(prefix+'weighted',prefix+'sum','BF16  [1,7168]')
    else:
        card('sum',410,1930,580,125,'专家求和 → 跨卡汇总',
             ['FP32 求和  [1,7168]','跨卡传输：FP32'],
             color='orange',title_size=30,body_size=27,leading=33)
        d.down(prefix+'w2',prefix+'sum','BF16  [1,7168]')

    card('shared',68,2170,282,86,'共享专家输出',
         ['BF16  [1,7168]'],title_size=28,body_size=25,leading=32)
    card('out',410,2150,580,114,
         '加 shared → TP 归约 → FFN 输出' if ppu else '加 shared → FFN 输出',
         ['BF16  [1,7168]；跨卡传输 BF16'] if ppu else ['BF16  [1,7168]'],
         title_size=28,body_size=27,leading=34)
    d.down(prefix+'sum',prefix+'out','FP32' if prefix == 'o' else 'BF16')
    d.arrow([port('shared','r'),port('out','l')])

d.text(70,2315,'scale_W 按原 W 的逻辑分组（输出 × 输入）列出；PPU 内核另有重排。scale_A 对应单 token / 单专家；PPU 伪量化保留末尾广播维 1。',
       size=27,ha='left',color=P['muted'])
d.text(70,2357,'PPU 原模型 TP=8 每卡：W1/W3 scale_W [384,224]，W2 [7168,12]；W2 scale_A [1,3,1]。',
       size=27,ha='left',color=P['muted'])
d.text(70,2399,'W4A8 TP=8 每卡：W1/W3 scale_W [6,56]，W2 [56,6]；W2 scale_A [1,3]。完整专家中间维 3072，每卡 384；W1/W3 融合执行。',
       size=27,ha='left',color=P['muted'])
d.text(70,2441,'W4A8 权重组：W1/W3 = 64 × 128，W2 = 128 × 64；activation / 输出伪量化 group=128。右栏先量化各卡加权专家输出，再求和与 TP 归约。',
       size=27,ha='left',color=P['muted'])
d.text(70,2483,'右栏 v2 已用于 Apex Shortlist；已完成的 SimpleQA 使用旧 v1。输出 scale_out 的逻辑 shape 为 [1,56]，不单独保存 scale 张量。',
       size=26,ha='left',color=P['muted'])

d.save(OUT/'routed_ffn_original_vs_w4a8')
print('Saved three-column routed_ffn_original_vs_w4a8.png and .svg')
