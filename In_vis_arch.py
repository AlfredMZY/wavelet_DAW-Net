# -*- coding: utf-8 -*-
"""画当前 DAW-UNet（v2）的两张架构图，供 README / 使用说明引用。

图 1「前向数据流」：逐层算子、张量形状、skip / memory / 门控的走向，
                     与 `DAWUNet.forward()` 逐行对应；
图 2「模块内部」：WaveletDown / UpDual / SSA+CrossAttnFuse / 多尺度预测头四格拆解。

两张图都是纯 matplotlib 画的，改字改色后可直接重画；不需要 checkpoint，也不加载模型。

用法：
    python In_vis_arch.py                          # 两张都画到 vis_arch/
    python In_vis_arch.py --which flow             # 只画数据流图
    python In_vis_arch.py --out /tmp/a.png --dpi 300
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mp
from matplotlib.lines import Line2D

matplotlib.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS"]
matplotlib.rcParams["axes.unicode_minus"] = False

MONO = ["DejaVu Sans Mono", "PingFang SC"]
C_ENC, C_ENC_E = "#dce8f6", "#3f6591"
C_MEM, C_MEM_E = "#e6ddf5", "#63489a"
C_DEC, C_DEC_E = "#fde5cc", "#a8641f"
C_BOT, C_BOT_E = "#d7e9d2", "#3f6b36"
C_HEAD, C_HEAD_E = "#eef3d8", "#63702c"
C_ZERO, C_ZERO_E = "#fff3c4", "#a8891a"
C_EDGE = "#2b3644"
C_SKIP = "#b8352a"
C_UP = "#1f7a4d"
C_TXT = "#16212e"


def box(ax, x, y, w, h, title, lines, fc, ec, ts=8.4, fs=6.0, lw=1.6, ls="-",
        zorder=3, body_off=5.2, lsp=1.62):
    """(x, y) 为矩形左上角；y 轴向下，文字从 y 起向下排。"""
    ax.add_patch(mp.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.3",
                                   fc=fc, ec=ec, lw=lw, ls=ls, zorder=zorder))
    if title:
        ax.text(x + w / 2, y + 1.1, title, ha="center", va="top", fontsize=ts,
                fontweight="bold", color=C_TXT, zorder=zorder + 1)
    if lines:
        ax.text(x + 1.2, y + body_off, "\n".join(lines), ha="left", va="top",
                fontsize=fs, family=MONO, color=C_TXT, linespacing=lsp,
                zorder=zorder + 1)


def arrow(ax, p0, p1, color=C_EDGE, lw=1.35, ls="-", ms=10, zorder=2, rad=0.0):
    ax.annotate("", xy=p1, xytext=p0, zorder=zorder,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, linestyle=ls,
                                shrinkA=1.2, shrinkB=1.2, mutation_scale=ms,
                                connectionstyle=f"arc3,rad={rad}"))


def label(ax, x, y, s, fs=5.9, color="#33475b", ha="center", va="center", rot=0):
    ax.text(x, y, s, fontsize=fs, color=color, ha=ha, va=va, rotation=rot,
            family="DejaVu Sans Mono", zorder=7,
            bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.9))


# ===========================================================================
# 图 1：前向数据流
# ===========================================================================
def fig_flow(path, dpi: int = 200):
    fig, ax = plt.subplots(figsize=(13.4, 15.4))
    ax.set_xlim(0, 172)
    ax.set_ylim(198, 0)
    ax.axis("off")

    ax.text(86, 7.2, "DAW-UNet 前向数据流", ha="center", va="center",
            fontsize=16.5, fontweight="bold", color="#0f1a24")
    ax.text(86, 11.4, "与 In_model_daw.py 的 forward() 逐行对应 · 输入 512×512 · "
                      "宽度 aligned(48/96/192/384/768) · 5.19 M 参数 · 框内写 通道×高×宽",
            ha="center", va="center", fontsize=8.0, color="#3d4b5c")

    XE, WE = 4, 46
    XM, WM = 54, 28
    XD, WD = 87, 46
    XH, WH = 138, 31

    y_in, h_in = 17, 11
    ys, y1, y2, y3 = 33, 60, 87, 114
    HR = 20

    # ---------- 输入 ----------
    box(ax, XE, y_in, 38, h_in, "输入 x", ["1×512×512 单通道灰度 [0,1]"],
        "#f3f3f3", C_EDGE, ts=8.2, fs=5.9, body_off=5.4)
    box(ax, 62, y_in - 3, 55, 15, "局部对比先验 P（零参数，在任何下采样之前算）",
        ["P = max_j σ( (x − blur_j(x)) / (blur_j(x) + 1e−3) ),  j = 3,5,7",
         "1 像素的目标在这一步仍是满幅，v2⑤ 用它调制 s0 与 e1"],
        C_ZERO, C_ZERO_E, ts=7.6, fs=5.5, body_off=5.2)

    # ---------- 编码器 ----------
    box(ax, XE, ys, WE, HR, "Stem（1/1）  s0 : 48×512×512",
        ["x0 = Conv3×3(1→48)",
         "s0 = CA( MSBlock×2 ( CA(x0) ) )",
         "     MSBlock = [(3,1),(3,2),(5,1)] 并联相加",
         "s0 ← s0 ⊙ (1 + tanh δ0 ·(2P − 1))   δ0 零初始化"],
        C_ENC, C_ENC_E, ts=8.0)

    box(ax, XE, y1, WE, HR, "E1（1/2）  e1 : 96×256×256",
        ["y = WaveletDown(48→96, prior=(1.8,−1.8))",
         "  = ChanFuse2( DSConv(x) , 小波支路 )",
         "e1 = CA( MSBlock×2[(3,1),(3,2)] (y) )",
         "e1 ← e1 ⊙ (1 + tanh δ1 ·↓2(2P − 1))  δ1 零初始化"],
        C_ENC, C_ENC_E, ts=8.0)

    box(ax, XE, y2, WE, HR, "E2（1/4）  e2 : 192×128×128",
        ["y = WaveletDown(96→192, prior=(0.8,−0.8))",
         "e2 = CA( DW3×3 → DW5×5 → 1×1 + BN + GELU (y) )",
         "1/4 上目标仅约 1.6 px：任何 dilation 都采样不到，",
         "所以只允许 r=1 的 3×3 与 5×5 并联"],
        C_ENC, C_ENC_E, ts=8.0)

    box(ax, XE, y3, WE, HR, "E3（1/8）  e3 : 384×64×64",
        ["y = WaveletDown(192→384, prior=(0,0))",
         "e3 = CA( ASPPLite[r=1,2,4 + 全局池化] (y) )",
         "     x + 1×1( cat[三个 depthwise, GAP 分支] )",
         "必须带 r=1 与全局分支，否则 1/8 上会 gridding"],
        C_ENC, C_ENC_E, ts=8.0)

    yb = 141
    box(ax, XE, yb, WE, 18, "Bottleneck（1/16）  b : 768×32×32",
        ["b = SSA( WaveletDown(384→768, prior=(−0.5,0.5))(e3) )",
         "32×32 = 1024 token ≤ budget → 走整图注意力（v2③）"],
        C_BOT, C_BOT_E, ts=8.0)

    arrow(ax, (XE + 19, y_in + h_in), (XE + 19, ys), C_EDGE, 1.7)
    for y0, lab in ((ys, "WaveletDown 48→96"), (y1, "WaveletDown 96→192"),
                    (y2, "WaveletDown 192→384"), (y3, "WaveletDown 384→768")):
        arrow(ax, (XE + 19, y0 + HR), (XE + 19, y0 + HR + 7), C_ENC_E, 1.7)
        label(ax, XE + 20.5, y0 + HR + 3.4, lab, 5.7, C_ENC_E, ha="left")

    # 先验注入
    arrow(ax, (74, y_in + 12), (XE + 30, ys + 0.5), C_UP, 1.2, ls=(0, (3, 2)), ms=9, rad=0.1)
    ax.add_line(Line2D([62, 1.7], [29.6, 29.6], color=C_UP, lw=1.2, ls=(0, (3, 2)), zorder=2))
    ax.add_line(Line2D([1.7, 1.7], [29.6, 64.0], color=C_UP, lw=1.2, ls=(0, (3, 2)), zorder=2))
    arrow(ax, (1.7, 64.0), (XE, 64.0), C_UP, 1.2, ls=(0, (3, 2)), ms=9)
    ax.text(63.0, 31.6, "v2⑤ δ0", fontsize=5.6, color=C_UP, ha="left",
            bbox=dict(fc="white", ec="none", pad=0.5))
    ax.text(3.0, 47.0, "↓2 P → δ1", fontsize=5.6, color=C_UP, ha="left", rotation=90,
            bbox=dict(fc="white", ec="none", pad=0.5))

    # ---------- memory ----------
    for y0, ch, hw, i in ((y1, 96, "256×256", "1"), (y2, 192, "128×128", "2"),
                          (y3, 384, "64×64", "3")):
        box(ax, XM, y0 + 1.0, WM, 12, f"m{i} = SSA(e{i})   {ch}×{hw}",
            ["窗口 8×8，4 头，d=64，token 级 LN(q)/LN(k)"],
            C_MEM, C_MEM_E, ts=7.6, fs=5.3, body_off=5.0)
        arrow(ax, (XE + WE, y0 + 7.0), (XM, y0 + 7.0), C_MEM_E, 1.4)
        arrow(ax, (XM + WM, y0 + 10.5), (XD, y0 + 10.5), C_MEM_E, 1.3,
              ls=(0, (4, 2)), ms=9)

    # ---------- 解码器 ----------
    box(ax, XD, ys, WD, HR, "D0（1/1）  d0 : 48×512×512",
        ["up0 = UpDual(96→48)(d1)",
         "d0 = CA( DW3×3+1×1 ( 1×1+BN+GELU( cat[up0 ; s0] ) ) )",
         "1/1 不做空间注意力：s0 只在这里被拼接",
         "1/1 与 1/2 层只做保峰值操作"],
        C_DEC, C_DEC_E, ts=8.0)

    box(ax, XD, y1, WD, HR, "D1（1/2）  d1 : 96×256×256",
        ["up1 = UpDual(192→96)(d2)",
         "e1 ← e1 ⊙ (1 + tanh γ2 ·↑σ(Conv1×1(d2)))     v2④",
         "att1 = XATTN(up1, m1)   Q←up1，K/V←m1",
         "d1 = CA( DW3×3+1×1 ( e1 + up1 + att1 ) )"],
        C_DEC, C_DEC_E, ts=8.0)

    box(ax, XD, y2, WD, HR, "D2（1/4）  d2 : 192×128×128",
        ["up2 = UpDual(384→192)(d3)",
         "e2 ← e2 ⊙ (1 + tanh γ3 ·↑σ(Conv1×1(d3)))     v2④",
         "att2 = XATTN(up2, m2)",
         "d2 = CA( DW3×3+1×1 ( e2 + up2 + att2 ) )"],
        C_DEC, C_DEC_E, ts=8.0)

    box(ax, XD, y3, WD, HR, "D3（1/8）  d3 : 384×64×64",
        ["up3 = UpDual(768→384)(b)   b 直接当上采样输入",
         "att3 = XATTN(up3, m3)",
         "d3 = CA( DW3×3+1×1 ( e3 + up3 + att3 ) )",
         "同时给出注意力图 am3 → 门监督（BCE + Dice）"],
        C_DEC, C_DEC_E, ts=8.0)

    arrow(ax, (XE + WE, yb + 6), (XD - 4, yb + 6), C_BOT_E, 1.6)
    arrow(ax, (XD - 4, yb + 6), (XD - 4, y3 + 16), C_BOT_E, 1.6)
    arrow(ax, (XD - 4, y3 + 16), (XD, y3 + 16), C_BOT_E, 1.6)
    label(ax, XD - 5.0, 154, "UpDual 768→384", 5.7, C_BOT_E, ha="right")

    for ya, ybt in ((y3, y2 + HR), (y2, y1 + HR), (y1, ys + HR)):
        arrow(ax, (XD + WD - 4, ya), (XD + WD - 4, ybt), C_DEC_E, 1.7)

    # skip
    for y0, s in ((ys, "s0"), (y1, "e1"), (y2, "e2"), (y3, "e3")):
        yy = y0 + HR - 2.2
        arrow(ax, (XE + WE, yy), (XD, yy), C_SKIP, 1.6, ms=11)
        label(ax, (XE + WE + XD) / 2, yy - 1.9, f"skip {s}", 5.7, C_SKIP)

    # v2④ 门控
    for ya, ybt, txt in ((y3, y2, "γ3 门控 e2"), (y2, y1, "γ2 门控 e1")):
        arrow(ax, (XD + WD - 26, ya + 0.8), (XD + WD - 26, ybt + HR + 0.5),
              C_DEC_E, 1.0, ls=(0, (2, 2)), ms=8)
        ax.text(XD + WD - 27.2, ya + 0.2, txt, fontsize=5.2, color=C_DEC_E,
                ha="right", va="center",
                bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.9))

    # ---------- 预测头 ----------
    heads = [
        (ys, HR + 2, "1/1 头：唯一最终预测", 48, ["Conv1×1(48→2) → 2×512×512",
                                          "softmax → p1 就是网络输出",
                                          "main 损失只打在这一档"], 2.4),
        (y1, 13, "1/2 头", 96, ["Conv1×1(96→2) → 2×256×256",
                             "插值 512² 后做深监督，w=0.75"], 1.0),
        (y2, 13, "1/4 头", 192, ["Conv1×1(192→2) → 2×128×128",
                              "插值 512² 后做深监督，w=0.50"], 1.0),
        (y3, 13, "1/8 头", 384, ["Conv1×1(384→2) → 2×64×64",
                              "插值 512²，只算 focal，w=0.25"], 1.0),
    ]
    for y0, hh, t, ch, lines, lw in heads:
        box(ax, XH, y0 + (0.5 if hh > 14 else 2.5), WH, hh, t, lines,
            C_HEAD, C_HEAD_E, ts=7.6, fs=5.4, lw=lw, body_off=5.4)
        arrow(ax, (XD + WD, y0 + 8.0), (XH, y0 + 8.0), C_HEAD_E, 1.3)

    box(ax, XH - 6, yb - 1, WH + 6, 22, "损失（In_loss.py）",
        ["L = 1.0·Tversky + 1.0·Focal",
         "  + 0.25·Focal@1/8",
         "  + 0.50·L@1/4 + 0.75·L@1/2",
         "  + 0.1·(BCE + Dice)(am3, am2)"],
        "#f0f0f0", "#6b6b6b", ts=7.6, fs=5.3, body_off=5.2)

    # ---------- 图例 ----------
    lx, ly = 5, 168
    items = [
        (C_ENC_E, "-", "编码器主干 / 下采样"),
        (C_SKIP, "-", "原始 skip（相加，载体）"),
        (C_MEM_E, (0, (4, 2)), "memory → 交叉注意力 K/V"),
        (C_DEC_E, "-", "解码器主干 / 上采样"),
        (C_DEC_E, (0, (2, 2)), "v2④ 粗门控细 skip"),
        (C_UP, (0, (3, 2)), "v2⑤ 全分辨率先验调制"),
    ]
    for i, (c, ls, t) in enumerate(items):
        x0 = lx + (i % 3) * 55
        y0 = ly + (i // 3) * 6.5
        ax.add_line(Line2D([x0, x0 + 7], [y0, y0], color=c, lw=2.0,
                           ls=ls if isinstance(ls, tuple) else "-", zorder=5))
        ax.text(x0 + 8.4, y0, t, fontsize=6.8, color="#2b3644", va="center")

    notes = ("三条硬不变量：① 1/1 与 1/2 只做保峰值操作（小核、小 dilation、无池化、无低频加权）；"
             "② 注意力只以加法残差进入，原始 skip 永远是载体；\n"
             "③ v2 新增的每个门控在初始化时都精确等价于关闭（W_h=0、δ=0、γ 使乘性门恒等），"
             "所以 v2 与 v1 的差别只有训练之后才显现。")
    ax.text(5, 184, notes, fontsize=6.5, color="#4a4a4a", ha="left", va="top",
            linespacing=1.95)

    fig.subplots_adjust(left=0.004, right=0.996, top=0.996, bottom=0.004)
    fig.savefig(path, dpi=dpi, facecolor="white")
    plt.close(fig)


# ===========================================================================
# 图 2：模块内部
# ===========================================================================
def fig_modules(path, dpi: int = 200):
    W_PANEL = 60
    panels = [
        ("① WaveletDown：编码器每次下采样都是双分支", [
            ("x   (C_in × H × W)", [], "#f3f3f3", C_EDGE, 7.6),
            ("分支 A：DSConv（保峰值）",
             ["DW 4×4 stride 2 → 1×1 → BN → GELU",
              "k=4 让每个输出覆盖全部 4 个相位（v2②）",
              "→ y_c  (C_out × H/2 × W/2)"], C_ENC, C_ENC_E, 12.2),
            ("分支 B：Haar 零相位分解",
             ["LL, h = [LH, HL, HH]（2×2 stride 2，正交）",
              "E = √(LH² + HL² + HH²)  逐通道方向能量",
              "y_w = 1×1(LL ⊙ (1 + tanh β·E)) + 1×1(h)",
              "W_h 零初始化 ⇒ 高通回注开局关闭（v2①）"], C_ENC, C_ENC_E, 15.0),
            ("ChanFuse2：逐通道两路 softmax 加权",
             ["s = [GAP(y_c) ; GAP(y_w)] → MLP → (w_A, w_B)",
              "out = w_A ⊙ y_c + w_B ⊙ y_w",
              "fc2 零初始化 ⇒ 开局权重完全由 prior 决定"], C_ZERO, C_ZERO_E, 12.2),
        ], ["prior 四级取值：(1.8,−1.8) 1/2 → (0.8,−0.8) 1/4 → (0,0) 1/8 → (−0.5,0.5) 1/16。",
            "1/2 层压得更偏卷积：LL 是 2×2 均值，2–3 px 目标只剩 20–45% 对比度。"]),

        ("② UpDual：解码器每次上采样也是双分支", [
            ("x   (C_in × H × W)", [], "#f3f3f3", C_EDGE, 7.6),
            ("分支 A：逆小波合成",
             ["1×1 → 4·hid，split 成 (LL, h)",
              "HaarIWT：k=s=2 转置卷积 + 同一组正交核",
              "hid = max(C_out/2, 16) → 1×1 + BN + GELU"], C_ENC, C_ENC_E, 12.2),
            ("分支 B：双线性 ×2",
             ["bilinear(align_corners=False)",
              "→ 1×1 + BN + GELU（最稳、最锐）"], C_ENC, C_ENC_E, 9.4),
            ("ChanFuse2(prior=(1,−1))",
             ["开局 0.88 偏逆小波 / 0.12 偏双线性",
              "out  (C_out × 2H × 2W)"], C_ZERO, C_ZERO_E, 9.4),
        ], ["HaarIWT 的卷积核 requires_grad=False：合成算子结构性无棋盘格。",
            "消融：mode='deconv' 只留 k=4 转置卷积，'bilinear' 只留双线性。"]),

        ("③ SSA / CrossAttnFuse：先自注意力，再跨尺度", [
            ("输入：up（解码侧）、mem（编码侧 SSA 输出）", [], "#f3f3f3", C_EDGE, 7.6),
            ("y = SSA(up)：窗口化空间自注意力",
             ["GN → 1×1 出 q,k,v → 窗口 8×8 内全注意力",
              "q、k 各自 LayerNorm（per-token，SCTransNet 的做法）",
              "y = up + proj(A·V)  先压掉孤立噪声"], C_MEM, C_MEM_E, 12.6),
            ("交叉注意力：Q 来自解码侧，K/V 来自 memory",
             ["Q = LN(1×1(GN(y)))      K = LN(1×1(GN(mem)))",
              "V = 1×1(GN(mem))      A = softmax(Q·K^T / √d_h)",
              "att = proj(A·V)，4 头，d=64"], C_MEM, C_MEM_E, 12.6),
            ("d_i = e_i + up_i + att_i",
             ["三路相加，e_i 仍是载体（不用加权平均替换 skip）",
              "1/8 层另外把 am3 送去做门监督"], C_DEC, C_DEC_E, 9.4),
        ], ["预算：token ≤ 1024 走整图注意力，否则 pad 到 8 的倍数后切 8×8 窗口。",
            "512 输入时 1/2 层有 65536 token，全注意力 A 是 4.3 G 元素，MPS 直接爆。"]),

        ("④ 多尺度预测头：四张图各管一段", [
            ("四个解码特征  d3 / d2 / d1 / d0",
             ["384×64²   192×128²   96×256²   48×512²"], "#f3f3f3", C_EDGE, 8.0),
            ("每级一个 1×1 卷积 → 2 通道 logits",
             ["softmax 取前景通道 → 概率（有界）",
              "再双线性插值到 512×512（不插 logit）"], C_HEAD, C_HEAD_E, 9.4),
            ("最终预测图 = 1/1 头",
             ["默认不融合（ms_fuse_on=False）",
              "其余三档只贡献损失，不进入输出"], "#e8eef7", "#3d5a80", 9.4),
            ("深监督：三档各自回原尺寸算损失",
             ["1/8：只 focal，GT 换成 MaxPool8 + 3×3 高斯",
              "1/4、1/2：Tversky + focal，权重 0.50 / 0.75"], C_HEAD, C_HEAD_E, 9.4),
        ], ["1/8 档在原图上只剩约 1.6 个格子：若给全权重 Tversky，",
            "梯度方向会变成「把概率抹成一片」，实测卡在 0.94 降不下去。"]),
    ]

    GAP, ROW_GAP, HDR, NOTE_LH = 4.4, 9.0, 11.0, 3.9
    heights = []
    for _, steps, note in panels:
        h = HDR + sum(s[4] for s in steps) + GAP * (len(steps) - 1) + 4.0 + len(note) * NOTE_LH
        heights.append(h)

    top = 15.0
    row1 = max(heights[0], heights[1])
    row2 = max(heights[2], heights[3])
    total = top + row1 + ROW_GAP + row2 + 4

    fig, ax = plt.subplots(figsize=(10.6, total * 10.6 / 126.0))
    ax.set_xlim(0, 126)
    ax.set_ylim(total, 0)
    ax.axis("off")

    ax.text(63, 6.0, "四个关键模块的内部实现", ha="center", va="center",
            fontsize=17, fontweight="bold", color="#0f1a24")
    ax.text(63, 10.0, "每一格对应 In_model_daw.py 中同名类的 forward()；"
                      "所有可学习门控在初始化时恒等",
            ha="center", va="center", fontsize=9.0, color="#3d4b5c")

    pos = [(2, top), (64, top), (2, top + row1 + ROW_GAP), (64, top + row1 + ROW_GAP)]
    for (title, steps, note), (px, py) in zip(panels, pos):
        h = HDR + sum(s[4] for s in steps) + GAP * (len(steps) - 1) + 4.0 + len(note) * NOTE_LH
        ax.add_patch(mp.FancyBboxPatch((px, py), W_PANEL, h,
                                       boxstyle="round,pad=0.4,rounding_size=1.6",
                                       fc="white", ec="#c8d0da", lw=1.3, zorder=0))
        ax.add_patch(mp.Rectangle((px, py), 1.8, h, fc="#33475b", ec="none", zorder=1))
        ax.text(px + 4.2, py + 2.4, title, fontsize=10.2, fontweight="bold",
                color="#0f1a24", ha="left", va="top", zorder=2)

        y = py + HDR
        for i, (t, lines, fc, ec, bh) in enumerate(steps):
            box(ax, px + 4, y, W_PANEL - 8, bh, t, lines, fc, ec, ts=9.0, fs=7.3,
                body_off=5.6, lsp=1.62)
            if i + 1 < len(steps):
                arrow(ax, (px + W_PANEL / 2, y + bh), (px + W_PANEL / 2, y + bh + GAP),
                      C_EDGE, 1.1, ms=8)
            y += bh + GAP
        ax.text(px + 4.2, y + 1.4, "\n".join(note), fontsize=6.8, color="#3d4b5c",
                ha="left", va="top", linespacing=1.75)

    fig.subplots_adjust(left=0.004, right=0.996, top=0.996, bottom=0.004)
    fig.savefig(path, dpi=dpi, facecolor="white")
    plt.close(fig)


def main() -> None:
    import argparse
    import os

    here = os.path.dirname(os.path.abspath(__file__))
    d = os.path.join(here, "vis_arch")
    ap = argparse.ArgumentParser(description="画 DAW-UNet 当前结构的架构图")
    ap.add_argument("--which", default="both", choices=["both", "flow", "modules"])
    ap.add_argument("--out", default=os.path.join(d, "架构图1_前向数据流.png"))
    ap.add_argument("--modules", default=os.path.join(d, "架构图2_模块内部.png"))
    ap.add_argument("--dpi", type=int, default=200)
    a = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    if a.which in ("both", "flow"):
        fig_flow(a.out, a.dpi)
        print(f"→ {a.out}")
    if a.which in ("both", "modules"):
        os.makedirs(os.path.dirname(os.path.abspath(a.modules)), exist_ok=True)
        fig_modules(a.modules, a.dpi)
        print(f"→ {a.modules}")


if __name__ == "__main__":
    main()
