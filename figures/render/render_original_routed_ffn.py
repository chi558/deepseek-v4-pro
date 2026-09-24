#!/usr/bin/env python3
"""Render the frozen official DeepSeek-V4-Pro FFN flow using CPU-only plotting.

Source of truth: ../../docs/architecture/routed-ffn-original.md.
The CJK font is Noto Sans CJK SC (SIL Open Font License).
This script does not import torch or contact the model server.
"""
from pathlib import Path
import argparse
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from matplotlib.backends.backend_pdf import PdfPages

P = {
    "ink": "#172C40", "muted": "#556A7B", "line": "#657D91",
    "blue": ("#EAF3FF", "#397CB5"),
    "orange": ("#FFF3DD", "#AD741D"),
    "green": ("#E6F6EF", "#31836A"),
    "purple": ("#F1EDFB", "#8060AA"),
    "gray": ("#F0F4F7", "#798D9C"),
}


def font_path(explicit=None):
    """Resolve a CJK font without depending on the original workstation."""
    candidate = explicit or os.environ.get("CHI_FFN_FONT")
    path = (Path(candidate).expanduser() if candidate else
            Path(__file__).resolve().parents[1] / "assets/NotoSansCJKsc-Regular.otf")
    if not path.is_file():
        raise FileNotFoundError(
            "Supply --font or CHI_FFN_FONT, or place NotoSansCJKsc-Regular.otf "
            "in figures/assets/.")
    return path


class Diagram:
    def __init__(self, w, h, font):
        self.w, self.h = w, h
        self.fig = plt.figure(figsize=(w / 100, h / 100), dpi=100, facecolor="white")
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, w)
        self.ax.set_ylim(h, 0)
        self.ax.axis("off")
        self.font = font
        self.nodes = {}
        self.smallest_font = 999
        self.text_items = []

    def text(self, x, y, s, size=28, color=None, ha="center", va="center", width=None,
             rotation=0, bg=False):
        t = self.ax.text(x, y, s, fontsize=size * .72,
                         fontproperties=FontProperties(fname=str(self.font)),
                         color=color or P["ink"], ha=ha, va=va,
                         rotation=rotation, zorder=6,
                         bbox=dict(facecolor="white", edgecolor="none", pad=3)
                         if bg else None)
        # Explicit fontproperties overrides fontsize, so set it after construction.
        t.set_fontsize(size * .72)
        if width and not rotation:
            actual = t.get_window_extent(self.fig.canvas.get_renderer()).width
            if actual > width:
                t.set_fontsize(size * .72 * width / actual)
        self.smallest_font = min(self.smallest_font, t.get_fontsize() / .72)
        self.text_items.append(t)
        return t

    def panel(self, x, y, w, h, title, subtitle=None, color="gray"):
        _, edge = P[color]
        self.ax.add_patch(FancyBboxPatch((x, y), w, h,
                          boxstyle="round,pad=0,rounding_size=22",
                          facecolor="#FAFCFE", edgecolor="#DCE5EC", linewidth=1.4, zorder=0))
        self.ax.plot([x+26, x+26], [y+30, y+67], color=edge, linewidth=5, zorder=1)
        self.text(x+48, y+48, title, size=34, ha="left", width=w-80)
        if subtitle:
            self.text(x+30, y+95, subtitle, size=24, color=P["muted"], ha="left", width=w-60)

    def card(self, name, x, y, w, h, title, body=(), color="blue", title_size=32,
             body_size=28, leading=37):
        fill, edge = P[color]
        self.ax.add_patch(FancyBboxPatch((x, y), w, h,
                          boxstyle="round,pad=0,rounding_size=17",
                          facecolor=fill, edgecolor=edge, linewidth=1.7, zorder=3))
        body = list(body)
        total = title_size + (leading * len(body)) + (8 if body else 0)
        yy = y + (h-total)/2 + title_size/2
        self.text(x+w/2, yy, title, size=title_size, width=w-36)
        yy += title_size/2 + 8 + leading/2
        for line in body:
            self.text(x+w/2, yy, line, size=body_size, width=w-34)
            yy += leading
        self.nodes[name] = (x, y, w, h)

    def port(self, name, where):
        x,y,w,h = self.nodes[name]
        return {"t":(x+w/2,y), "b":(x+w/2,y+h),
                "l":(x,y+h/2), "r":(x+w,y+h/2)}[where]

    def arrow(self, points, label=None, at=None, color=None, dashed=False,
              rotation=0, label_size=26):
        color=color or P["line"]
        xs,ys=zip(*points)
        self.ax.plot(xs,ys,color=color,linewidth=2.25,
                     linestyle=(0,(5,4)) if dashed else "-",zorder=2)
        a,b=points[-2:]
        self.ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",
                          mutation_scale=18,linewidth=0,color=color,zorder=2))
        if label:
            if at is None:
                at=((a[0]+b[0])/2, (a[1]+b[1])/2)
            self.text(*at,label,size=label_size,color=color,bg=True,rotation=rotation)

    def down(self,a,b,label=None):
        start,end=self.port(a,"b"),self.port(b,"t")
        self.arrow([start,end],label)

    def legend(self, x, y):
        for label,color,dx in [("BF16 传输 / 输出","blue",0),
                               ("FP32 计算 / 累加","orange",550),
                               ("FP8 量化 / 矩阵乘法","green",1130),
                               ("权重与 scale","purple",1790)]:
            fill,edge=P[color]
            self.ax.add_patch(FancyBboxPatch((x+dx,y-14),31,28,
                              boxstyle="round,pad=0,rounding_size=5",
                              facecolor=fill,edgecolor=edge,linewidth=1.5,zorder=3))
            self.text(x+dx+45,y,label,size=27,ha="left")

    def save(self, path):
        for ext in ("png","svg"):
            self.fig.savefig(path.with_suffix("."+ext),dpi=100,facecolor="white")


def main_diagram(font):
    d=Diagram(2800,3990,font)
    d.text(70,82,"DeepSeek-V4-Pro · 原始路由 FFN",size=62,ha="left")
    d.text(72,153,"官方公开参考实现  |  MXFP4 权重 + FP8 activation  |  箭头：传输类型；框内：计算类型",size=31,ha="left")
    d.legend(74,213)
    d.card("input",960,266,880,128,"FFN 输入 X · BF16",
           ["FFN RMSNorm 之后；形状 [M, 7168]"],body_size=31)

    d.panel(64,447,2672,405,"01  专家路由",color="orange")
    d.card("router",94,544,554,226,"Router GEMM · 7168 → 384",
           ["X：BF16 → FP32",
            "W_router [384,7168]：BF16 → FP32",
            "FP32 × FP32 → FP32"],color="orange",body_size=28)
    d.card("score",723,574,589,166,"路由分数",
           ["sqrt(softplus(scores))",
            "FP32 计算；结果 [M,384]"],color="orange")
    d.card("select",1390,544,630,226,"384 个专家中选择 6 个",
           ["前 3 层：hash 查表 → INT32 索引",
            "其余层：加 FP32 偏置后 top-k",
            "top-k 索引：INT64"],color="gray",body_size=27)
    d.card("routeweight",2100,544,600,226,"路由权重 r · FP32",
           ["按索引读取未加偏置的原分数",
            "选中分数归一化，再乘 2.5",
            "输出 [M,6]；按专家 / token 取 r_e"],color="orange",body_size=27)
    d.arrow([d.port("input","l"),(371,330),d.port("router","t")],"BF16",at=(371,480))
    d.arrow([d.port("router","r"),d.port("score","l")],"FP32",label_size=23)
    d.arrow([d.port("score","r"),d.port("select","l")],"FP32",label_size=23)
    d.arrow([d.port("select","r"),d.port("routeweight","l")],"索引",label_size=23)
    d.arrow([d.port("score","t"),(1017,522),(2400,522),d.port("routeweight","t")],
            "原始分数 · FP32",at=(1720,513),label_size=24)

    d.panel(64,947,610,2427,"原始数值格式",color="purple")
    d.panel(722,947,1356,2427,"02  每个选中路由专家：W1 / W3 → SwiGLU → W2",
            "W1 与 W3 分别调用 GEMM；二者使用同一个 BF16 输入。",color="green")
    d.panel(2126,947,610,2427,"03  共享专家",
            "1 个共享专家；不乘路由权重。",color="green")

    d.card("weightsnote",94,1080,550,302,"路由权重存储 · MXFP4",
           ["FP4 E2M1；每字节打包 2 个数",
            "W1 / W3：[3072,7168]",
            "W2：[7168,3072]",
            "以上形状均为：输出维 × 输入维",
            "每输出通道沿输入维 K=32 分组"],color="purple",body_size=27)
    d.card("scalenote",94,1430,550,236,"scale 存储与使用",
           ["weight scale：UE8M0，组 1 × 32",
            "activation scale：UE8M0，组 1 × 128",
            "读入计算核后转为 FP32",
            "FP32 恢复尺度与累加"],color="purple",body_size=26)
    d.card("qnote",94,1714,550,316,"activation 量化规则",
           ["每 token、连续 128 个输入通道一组",
            "a = max(absmax(x), 1e-4)",
            "s = 2^ceil(log2(a / 448))",
            "q = FP8(clamp(x / s, -448, 448))",
            "FP32 计算；s 存为 UE8M0",
            "q 存为 FP8 E4M3"],color="green",body_size=26,leading=36)
    d.card("widennote",94,2080,550,240,"FP4 在计算核中拓宽",
           ["packed FP4 → FP32 临时值 → FP8",
            "FP4 码值拓宽本身不产生新量化误差",
            "乘法：FP8 × FP8",
            "部分和与累加器：FP32"],color="green",body_size=26)
    d.card("boundarynote",94,2370,550,265,"三个输出边界",
           ["① 单个专家 W2 返回：BF16",
            "② routed 汇总 / All-Reduce：FP32",
            "③ routed + shared 后返回：BF16",
            "原始路径没有最终 INT8 输出伪量化"],color="blue",body_size=26)
    d.card("metanote",94,2685,550,240,"形状与路由元数据",
           ["M：本次前向的 token 数",
            "M_e：送入专家 e 的 token 数",
            "hash 输入 token ID：INT64",
            "tid2eid 表：INT32"],color="gray",body_size=27)
    d.card("rankenote",94,2975,550,252,"参考实现的分卡方式",
           ["完整专家分配到不同 rank",
            "每卡持有 384 / world_size 个专家",
            "专家中间维仍为 3072",
            "跨卡汇总张量：FP32"],color="gray",body_size=27)

    d.card("gather",934,1100,932,110,"按专家 gather · X_e：BF16",
           ["形状 [M_e,7168]"],body_size=29)
    d.card("q1",754,1300,600,158,"W1 输入量化 · K=128",
           ["读取 BF16；FP32 计算 scale 与量化",
            "输出 FP8 E4M3 + UE8M0 scale"],color="green",body_size=26)
    d.card("q3",1446,1300,600,158,"W3 输入量化 · K=128",
           ["读取 BF16；FP32 计算 scale 与量化",
            "输出 FP8 E4M3 + UE8M0 scale"],color="green",body_size=26)
    for name,x,wname in [("g1",754,"W1 · Gate"),("g3",1446,"W3 · Up")]:
        d.card(name,x,1538,600,231,f"{wname} 矩阵乘法",
               ["W：[3072,7168]；FP4 → FP32 → FP8",
                "FP8 × FP8 → FP32 分段部分和",
                "FP32 尺度恢复与累加 → BF16",
                "输出 [M_e,3072]"],color="green",body_size=26,leading=36)
    d.card("gateact",754,1845,600,159,"Gate activation · FP32",
           ["BF16 → FP32；gate = min(gate, 10)",
            "SiLU(gate)：FP32 计算与输出"],color="orange",body_size=26)
    d.card("upact",1446,1845,600,159,"Up activation · FP32",
           ["BF16 → FP32；up = clamp(up, -10, 10)",
            "裁剪计算与输出：FP32"],color="orange",body_size=26)
    d.card("swiglu",982,2090,836,112,"SwiGLU：SiLU(gate) × up",
           ["FP32 × FP32 → FP32；[M_e,3072]"],color="orange",body_size=29)
    d.card("weighted",982,2280,836,112,"乘本专家路由权重 r_e",
           ["FP32 × FP32 → FP32；在 W2 输入量化之前"],color="orange",body_size=28)
    d.card("q2",982,2475,836,164,"先转 BF16，再量化 W2 输入",
           ["FP32 → BF16；[M_e,3072]",
            "K=128 分组；量化计算 FP32 → FP8 + UE8M0 scale"],color="green",body_size=28)
    d.card("g2",900,2718,1000,200,"W2 · Down 矩阵乘法",
           ["W：[7168,3072]；FP4 → FP32 → FP8",
            "FP8 × FP8 → FP32 部分和；FP32 尺度恢复与累加",
            "单专家输出：BF16；[M_e,7168]"],color="green",body_size=29)
    d.card("sum",950,3000,900,130,"按原 token 位置汇总本卡专家",
           ["读取 BF16 专家输出，提升为 FP32 相加",
            "汇总缓冲区：FP32；[M,7168]"],color="orange",body_size=28,leading=32)
    d.card("allreduce",950,3210,900,110,"All-Reduce SUM · FP32",
           ["跨卡通信张量与结果均为 FP32；单卡跳过"],color="orange",body_size=28)

    d.arrow([d.port("input","l"),(48,330),(48,900),(698,900),(698,1155),d.port("gather","l")],
            "activation · BF16",at=(400,900),color=P["blue"][1])
    d.arrow([d.port("select","b"),(1705,882),(2054,882),(2054,1155),d.port("gather","r")],
            "索引 INT32 / INT64",at=(1830,883),label_size=25)
    d.arrow([d.port("routeweight","b"),(2400,817),(2102,817),(2102,2336),d.port("weighted","r")],
            "路由权重 r_e · FP32",at=(2102,1830),rotation=90,color=P["orange"][1])
    for q,x in [("q1",1054),("q3",1746)]:
        d.arrow([d.port("gather","b"),(1400,1248),(x,1248),d.port(q,"t")],
                "BF16",at=(x,1266),color=P["blue"][1])
    for q,g,a in [("q1","g1","gateact"),("q3","g3","upact")]:
        d.down(q,g,"FP8 + scale UE8M0")
        d.down(g,a,"BF16 · [M_e,3072]")
    d.arrow([d.port("gateact","b"),(1054,2050),(1280,2050),(1280,2090)],"FP32",at=(1098,2050))
    d.arrow([d.port("upact","b"),(1746,2050),(1520,2050),(1520,2090)],"FP32",at=(1700,2050))
    d.down("swiglu","weighted","FP32")
    d.down("weighted","q2","FP32")
    d.down("q2","g2","FP8 activation + UE8M0 scale")
    d.down("g2","sum","BF16 · [M_e,7168]")
    d.down("sum","allreduce","FP32")

    # The shared expert executes the same three logical projections with FP8 weights.
    d.card("sinput",2156,1100,550,110,"共享专家输入 · BF16",
           ["[M,7168]；FP8 权重，scale UE8M0"],body_size=26)
    d.card("sq13",2156,1300,550,158,"W1 与 W3 分别量化输入",
           ["BF16 → FP8；每 token、K=128",
            "FP32 量化计算；scale UE8M0"],color="green",body_size=27)
    d.card("sg13",2156,1538,550,301,"共享 W1、W3：各一次 GEMM",
           ["W1：[3072,7168]，FP8 权重",
            "W3：[3072,7168]，FP8 权重",
            "各自：FP8 × FP8 → FP32",
            "FP32 尺度恢复 / 累加 → BF16",
            "weight scale 的组：128 × 128",
            "两路输出各为 [M,3072]"],color="green",body_size=26,leading=36)
    d.card("sact",2156,1938,550,264,"共享专家 SwiGLU · FP32",
           ["Gate / Up：BF16 → FP32",
            "gate ≤ 10；up 裁剪到 ±10",
            "SiLU(gate) × up：FP32",
            "不乘路由权重；然后转回 BF16"],color="orange",body_size=26)
    d.card("sq2",2156,2300,550,158,"共享 W2 输入量化",
           ["BF16 → FP8；每 token、K=128",
            "FP32 量化计算；scale UE8M0"],color="green",body_size=27)
    d.card("sg2",2156,2558,550,264,"共享 W2 · Down GEMM",
           ["W2：[7168,3072]，FP8 权重",
            "FP8 × FP8 → FP32 部分和",
            "FP32 尺度恢复 / 累加 → BF16",
            "weight scale 的组：128 × 128"],color="green",body_size=26)
    d.card("sout",2156,3010,550,120,"共享专家输出 · BF16",
           ["形状 [M,7168]"],body_size=29)
    d.arrow([d.port("input","r"),(2752,330),(2752,1155),d.port("sinput","r")],
            "activation · BF16",at=(2630,900),color=P["blue"][1])
    for a,b,label in [("sinput","sq13","BF16"),("sq13","sg13","FP8 + scale UE8M0"),
                      ("sg13","sact","两路 BF16"),("sact","sq2","BF16"),
                      ("sq2","sg2","FP8 + scale UE8M0"),("sg2","sout","BF16")]:
        d.down(a,b,label)

    d.panel(64,3435,2672,395,"04  合并与返回",color="blue")
    d.card("merge",980,3522,930,115,"routed + shared",
           ["FP32 汇总 + BF16 共享输出 → FP32 相加 → BF16"],color="orange",body_size=27)
    d.card("output",980,3712,930,90,"FFN 最终输出 · BF16",
           ["[M,7168]；恢复原输入形状"],body_size=27,leading=30)
    d.arrow([d.port("allreduce","b"),(1400,3400),(1240,3400),(1240,3522)],
            "routed 汇总 · FP32",at=(1200,3400),color=P["orange"][1])
    d.arrow([d.port("sout","b"),(2431,3497),(1750,3497),(1750,3522)],
            "shared · BF16（相加时提升为 FP32）",at=(2250,3497),color=P["blue"][1],label_size=25)
    d.down("merge","output","BF16")
    d.text(72,3873,"数据流范围：FFN RMSNorm 之后至 MoE 返回。Router 标注为源码 API dtype；物理 TF32 模式取决于后端配置。",size=26,ha="left")
    d.text(72,3921,"来源：冻结的官方 inference/model.py 与 inference/kernel.py  ·  revision b5968e9190ef  ·  2026-09-21",size=25,ha="left",color=P["muted"])
    return d


def gemm_diagram(font):
    d=Diagram(2600,2070,font)
    d.text(68,75,"W1 / W3 / W2 · routed GEMM 内部传输",size=56,ha="left")
    d.text(70,144,"A [M_e,K] × W^T [K,N] → C [M_e,N]  |  每 K=32 一段计算  |  FP4 权重拓宽后执行 FP8 矩阵乘法",size=29,ha="left")
    d.panel(64,208,760,1245,"A  activation 路径",color="blue")
    d.panel(872,208,760,1245,"B  权重路径",color="purple")
    d.panel(1680,208,856,1245,"C  scale 路径",color="purple")

    d.card("ain",100,318,688,103,"输入 activation · 全局内存 BF16",["形状 [M_e,K]"],body_size=29)
    d.card("aq",100,502,688,243,"act_quant · 独立量化核",
           ["BF16 全局内存 → BF16 共享内存 / 局部值",
            "每 token、K=128；absmax / scale / 除法：FP32",
            "clamp 到 ±448，舍入为 FP8 E4M3",
            "scale 计算 FP32，存储 UE8M0"],color="green",body_size=26)
    d.card("ag",100,827,688,126,"量化 activation · 全局内存 FP8",["shape [M_e,K]；FP8 E4M3"],color="green",body_size=29)
    d.card("as",100,1080,688,126,"A_shared · 共享内存 FP8",["每次加载 K=32 个通道"],color="green",body_size=29)

    d.card("wg",908,318,688,158,"权重 · 全局内存 packed FP4",
           ["逻辑 [N,K]；字节载体 [N,K/2]",
            "FP4 E2M1；2 个 FP4 数值 / 字节"],color="purple",body_size=28)
    d.card("ws",908,562,688,125,"B_fp4_shared · 共享内存 FP4",["每次加载 K=32；权重组 1 × 32"],color="purple",body_size=28)
    d.card("wc",908,774,688,157,"核内解码与拓宽",
           ["FP4 → FP32 临时值 → FP8 E4M3",
            "未在此处乘 scale；码值可精确表示"],color="purple",body_size=28)
    d.card("bs",908,1080,688,126,"B_shared · 共享内存 FP8",["送入矩阵乘法的权重操作数"],color="green",body_size=29)

    d.card("sa",1716,318,784,158,"activation scale · 全局内存 UE8M0",
           ["shape [M_e,K/128]",
            "每 token、每 128 个输入通道一个 scale"],color="purple",body_size=28)
    d.card("sw",1716,566,784,158,"weight scale · 全局内存 UE8M0",
           ["shape [N,K/32]",
            "每输出通道、每 32 个输入通道一个 scale"],color="purple",body_size=28)
    d.card("sf",1716,864,784,158,"scale fragment / 寄存器 · FP32",
           ["UE8M0 → FP32；得到 s_a、s_w",
            "每 4 个 K=32 权重组共用一个 activation scale"],color="orange",body_size=28)
    d.card("snote",1716,1140,784,170,"两种分组对齐",
           ["activation：    |              128              |",
            "weight：          | 32 | 32 | 32 | 32 |"],color="gray",body_size=30,leading=40)

    for a,b,label in [("ain","aq","BF16"),("aq","ag","FP8 E4M3"),
                      ("ag","as","FP8；HBM → 共享内存"),
                      ("wg","ws","packed FP4"),("ws","wc","FP4"),
                      ("wc","bs","FP8")]:
        d.down(a,b,label)
    d.arrow([d.port("aq","r"),(846,623),(846,294),(2110,294),d.port("sa","t")],
            "量化核写出 scale · UE8M0",at=(1340,288),label_size=25,color=P["purple"][1])
    d.arrow([d.port("sa","r"),(2519,397),(2519,822),(2300,822),(2300,864)],
            "UE8M0",at=(2410,822),color=P["purple"][1])
    d.down("sw","sf","UE8M0")

    d.card("dot",474,1285,960,139,"T.gemm · 每 K=32 一段",
           ["FP8 × FP8 → FP32 部分和",
            "C_local：FP32 fragment / 累加器"],color="green",body_size=29,leading=33)
    d.arrow([d.port("as","b"),(444,1248),(740,1248),(740,1285)],"FP8",at=(550,1248),color=P["green"][1])
    d.arrow([d.port("bs","b"),(1252,1248),(1190,1248),(1190,1285)],"FP8",at=(1300,1248),color=P["green"][1])

    d.panel(64,1506,2472,393,"D  尺度恢复与写回",color="orange")
    d.card("acc",105,1595,1005,225,"恢复尺度并跨 K=32 各段累加",
           ["C_acc += C_local × s_a × s_w",
            "乘法与累加：FP32；C_local_accum：FP32",
            "每段部分和分别恢复尺度，再相加",
            "整个 K 完成后才转换输出类型"],color="orange",body_size=29,leading=35)
    d.card("cs",1210,1630,550,150,"输出共享内存 · BF16",
           ["C_local_accum → C_shared",
            "FP32 → BF16"],body_size=28)
    d.card("co",1865,1630,630,150,"GEMM 返回 · 全局内存 BF16",
           ["C_shared → C_global",
            "shape [M_e,N]"],body_size=28)
    d.arrow([d.port("dot","b"),(954,1476),(605,1476),d.port("acc","t")],
            "FP32 部分和",at=(825,1476),color=P["orange"][1])
    d.arrow([d.port("sf","r"),(2518,943),(2518,1485),(1090,1485),(1090,1555),(950,1555),(950,1595)],
            "FP32：s_a、s_w",at=(2010,1485),color=P["orange"][1])
    d.arrow([d.port("acc","r"),d.port("cs","l")],"FP32",label_size=24,color=P["orange"][1])
    d.arrow([d.port("cs","r"),d.port("co","l")],"BF16",label_size=24,color=P["blue"][1])
    d.text(70,1960,"W1 / W3：K=7168，N=3072    ·    W2：K=3072，N=7168    ·    FP8 = E4M3；scale = UE8M0",size=30,ha="left")
    d.text(70,2012,"来源：官方冻结 inference/kernel.py，act_quant_kernel 与 fp4_gemm_kernel。图中类型按源码显式声明标注。",size=27,ha="left",color=P["muted"])
    return d


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--font",type=Path)
    p.add_argument("--output-dir",type=Path,default=Path(__file__).resolve().parents[1])
    args=p.parse_args()
    args.font = font_path(args.font)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    matplotlib.rcParams["svg.fonttype"]="path"
    matplotlib.rcParams["pdf.fonttype"]=3
    diagrams=[("original_routed_ffn_flow",main_diagram(args.font)),
              ("original_routed_ffn_gemm",gemm_diagram(args.font))]
    report=[]
    with PdfPages(args.output_dir/"original_routed_ffn.pdf") as pdf:
        for name,d in diagrams:
            d.save(args.output_dir/name)
            pdf.savefig(d.fig,facecolor="white")
            report.append({"name":name,"width":d.w,"height":d.h,
                           "minimum_font_px":round(d.smallest_font,1),
                           "node_count":len(d.nodes)})
            plt.close(d.fig)
    (args.output_dir/"render_manifest.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
