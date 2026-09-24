#!/usr/bin/env python3
"""CPU-only three-column routed-FFN comparison after the 2026-09-23 revisions.

Left: official reference (unchanged from routed_ffn_original_vs_w4a8).
Middle: PPU reference order (CHI_MOE_REFERENCE_ORDER=on, ppu-runtime/patches).
Right: W4A8 hw, the NPU-aligned version (quantization/runtime + hardware_grouped).
Full logical expert shapes are shown; footnotes give the TP=8 per-rank shapes.
Sources: ../../docs/architecture/routed-ffn-ppu-reference-order.md and
../../docs/architecture/routed-ffn-w4a8-npu-aligned.md.
"""
from pathlib import Path
import matplotlib
from render_original_routed_ffn import Diagram, P, font_path

OUT = Path(__file__).resolve().parents[1]
FONT = font_path()
matplotlib.rcParams['svg.fonttype'] = 'path'

d = Diagram(4200,2510,FONT)
d.text(2100,62,'DeepSeek-V4-Pro · 路由 FFN 三种数据流（修订版）',size=49)
d.text(2100,114,'单 token · 完整专家的逻辑 shape · 每 token 选择 6 个路由专家',
       size=27,color=P['muted'])
headers = [
    ('o',0,'官方原始实现：MXFP4 + FP8','green'),
    ('p',1400,'PPU 参照官方顺序：BF16 GEMM + FP8 伪量化','blue'),
    ('q',2800,'W4A8 hw：与 NPU 完全对齐版本','purple'),
]
for prefix,offset,title,color in headers:
    d.panel(offset+38,157,1324,2124,title,color=color)
    hw,ppu = prefix == 'q',prefix == 'p'
    def card(name,x,y,w,h,title,body=(),color='blue',**kwargs):
        d.card(prefix+name,x+offset,y,w,h,title,body,color=color,**kwargs)
    def port(name,where):
        return d.port(prefix+name,where)
    def arrow(points,label=None,at=None,**kwargs):
        d.arrow([(x+offset,y) for x,y in points],label,
                at=None if at is None else (at[0]+offset,at[1]),**kwargs)

    card('x',440,265,520,88,'输入 X',['BF16  [1,7168]'],
         title_size=31,body_size=29,leading=33)
    weight = 'W^T：INT4 → INT8' if hw else ('W^T：FP4 → BF16' if ppu else 'W^T：FP4 → FP8')
    arithmetic = ('INT8×INT8 → INT18 → 对齐 INT48 → BF16' if hw else
                  ('BF16 × BF16 → FP32 → BF16' if ppu else 'FP8 × FP8 → FP32 → BF16'))
    input_cast = 'BF16 → INT8' if hw else ('BF16 → FP8 → BF16' if ppu else 'BF16 → FP8')
    w13_scale = 'scale_W：[48,56] UE8M0' if hw else 'scale_W：[3072,224]'
    w2_scale = 'scale_W：[56,48] UE8M0' if hw else 'scale_W：[7168,96]'
    a13_scale = 'E_A：[1,56]' if hw else ('scale_A：[1,56,1]' if ppu else 'scale_A：[1,56]')
    a2_scale = 'E_A：[1,24]' if hw else ('scale_A：[1,24,1]' if ppu else 'scale_A：[1,24]')
    for name,x,label in [('w1',95,'W1 / Gate'),('w3',785,'W3 / Up')]:
        card(name,x,478,520,218,label,
             [weight,'[1,7168] × [7168,3072] → [1,3072]',arithmetic,w13_scale],
             color='purple' if hw else ('blue' if ppu else 'green'),
             title_size=32,body_size=24 if hw else 26,leading=36)
        cx=x+260
        arrow([(700,353),(700,396),(cx,396),(cx,478)],
              input_cast+'  [1,7168]',at=(cx,421),label_size=25)
        d.text(cx+offset,455,a13_scale,size=26,color=P['muted'],bg=True)

    # All three now run SwiGLU in FP32 on BF16 inputs.
    card('swiglu',440,788,520,94,'SwiGLU（含裁剪）',
         ['FP32 计算 → 输出 BF16  [1,3072]' if hw else 'FP32  [1,3072]'],
         color='orange',title_size=30,body_size=29,leading=34)
    a='BF16 → FP32  [1,3072]'
    arrow([(355,696),(355,740),(570,740),(570,788)],a,at=(344,738),label_size=25)
    arrow([(1045,696),(1045,740),(830,740),(830,788)],a,at=(1056,738),label_size=25)

    if not hw:
        # Official order, now also on the PPU: router weight before W2.
        card('r',68,984,282,85,'路由权重 r_e',['FP32  [1,1]'],
             color='orange',title_size=28,body_size=27,leading=32)
        card('weighted',410,980,580,94,'× 路由权重',
             ['FP32  [1,3072]'],color='orange',title_size=31,body_size=29,leading=34)
        d.down(prefix+'swiglu',prefix+'weighted','FP32')
        d.arrow([port('r','r'),port('weighted','l')])
        card('w2',410,1195,580,218,'W2 / Down',
             [weight,'[1,3072] × [3072,7168] → [1,7168]',arithmetic,w2_scale],
             color='blue' if ppu else 'green',title_size=32,body_size=27 if ppu else 28,leading=36)
        d.down(prefix+'weighted',prefix+'w2',
               'FP32 → BF16 → FP8 → BF16  [1,3072]' if ppu else 'FP32 → BF16 → FP8  [1,3072]')
        d.text(offset+700,1168,a2_scale,size=27,color=P['muted'],bg=True)
        card('sum',410,1930,580,160 if ppu else 125,'专家求和 → 跨卡汇总',
             ['FP32 求和  [1,7168]','按专家编号升序累加','跨卡传输：FP32'] if ppu else
             ['FP32 求和  [1,7168]','跨卡传输：FP32'],
             color='orange',title_size=30,body_size=27,leading=33)
        d.down(prefix+'w2',prefix+'sum','BF16  [1,7168]')
    else:
        card('w2',410,1195,580,218,'W2 / Down',
             [weight,'[1,3072] × [3072,7168] → [1,7168]',arithmetic,w2_scale],
             color='purple',title_size=32,body_size=24,leading=36)
        d.down(prefix+'swiglu',prefix+'w2','BF16 → INT8  [1,3072]')
        d.text(offset+700,1074,a2_scale,size=27,color=P['muted'],bg=True)
        card('r',68,1505,282,85,'路由权重 r_e',['FP32  [1,1]'],
             color='orange',title_size=28,body_size=27,leading=32)
        card('weighted',410,1490,580,115,'× 路由权重（W2 之后）',
             ['BF16 × FP32 → FP32 → BF16  [1,7168]'],
             color='orange',title_size=30,body_size=26,leading=34)
        d.down(prefix+'w2',prefix+'weighted','BF16  [1,7168]')
        d.arrow([port('r','r'),port('weighted','l')])
        card('sum',410,1930,580,125,'专家求和 → TP 跨卡归约',
             ['FP32 求和 → BF16  [1,7168]','跨卡传输：BF16'],
             color='orange',title_size=30,body_size=27,leading=33)
        d.down(prefix+'weighted',prefix+'sum','BF16  [1,7168]')

    card('shared',68,2170,282,86,'共享专家输出',
         ['BF16 → FP32' if ppu else 'BF16  [1,7168]'],title_size=28,body_size=25,leading=32)
    card('out',410,2150,580,114,'加 shared → FFN 输出',
         ['FP32 相加 → BF16  [1,7168]' if ppu else 'BF16  [1,7168]'],
         title_size=28,body_size=27,leading=34)
    d.down(prefix+'sum',prefix+'out','BF16' if hw else 'FP32')
    d.arrow([port('shared','r'),port('out','l')])

d.text(70,2315,'scale_W 按原 W 的逻辑分组（输出 × 输入）列出；PPU 内核另有重排。scale_A / E_A 对应单 token / 单专家；PPU 伪量化保留末尾广播维 1。',
       size=27,ha='left',color=P['muted'])
d.text(70,2357,'中栏（CHI_MOE_REFERENCE_ORDER=on）：TP=8 每卡 W2 部分和先由 Marlin 写成 BF16，再逐专家、跨卡按 FP32 相加；官方是整个专家输出只舍入一次 BF16。',
       size=27,ha='left',color=P['muted'])
d.text(70,2399,'中栏 shared 是 TP 部分和（BF16），与路由和一起按 FP32 跨卡归约后相加。W13 输入伪量化、E4M3 舍入与 2 的幂 scale 与官方 act_quant 逐位一致。',
       size=27,ha='left',color=P['muted'])
d.text(70,2441,'右栏权重组（N × K）：W1/W3 = 64 × 128 → scale_W [48,56]；W2 = 128 × 64 → [56,48]（与 v2 相同）。activation 每 128 一组。',
       size=27,ha='left',color=P['muted'])
d.text(70,2483,'右栏 scale_W 以 UE8M0 存储（2^(u−127)，u=0 表示全零块），加载时转成内核的 INT8 指数；E_A 为内核内 INT8 指数。TP=8 每卡：W1/W3 [12,56]，W2 [56,6]。',
       size=26,ha='left',color=P['muted'])

d.save(OUT/'routed_ffn_original_vs_ppu_ref_vs_w4a8_hw')
print('Saved routed_ffn_original_vs_ppu_ref_vs_w4a8_hw.png and .svg')
