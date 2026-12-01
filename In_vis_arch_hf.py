"""In_vis_arch_hf.py —— **设想方案（未实现）**：小波从"下采样算子"改为"独立高频证据通路"。

⚠ 代码里没有这个网络，本文件只画设计图，不能训练、不能推理。当前实际结构见
`python In_vis_arch.py`（数据流 / 模块内部两张）。v2 已经吸收了本方案里最便宜的两条
（高通回注 W_h、全分辨率先验调制 P），剩下的"子带域判别 + 证据金字塔"没有落地。

与当前实现（In_model_daw.py）的区别：
  · 编码器 / 解码器里的小波双分支全部删除（灰虚线标注）
  · 小波只从**原图**取一次，形成金字塔，在子带域做"目标 vs 杂波"判别
  · 证据图 V 与背景模型 B 相比 → 局部对比度 R → m_hf
  · m_hf 与语义 memory 拼接，供给解码器的交叉注意力
  · 底部给出配套的四项小波域损失

    python In_vis_arch_hf.py --out vis_arch/arch_v2_hf.png
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mp

matplotlib.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS",
                                          "Songti SC", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

H = 145.0
MONO = ["DejaVu Sans Mono", "PingFang SC"]

C_ENC = "#dbe9f7"
C_WAV = "#ffe6a8"
C_MEM = "#e4ddf4"
C_DEC = "#fde3cd"
C_LOSS = "#ececec"
C_DEL = "#e2e2e2"
C_EDGE = "#2f3b4a"
C_HF = "#b8560c"      # 小波通路主色（橙）
C_SKIP = "#c0392b"
C_UP = "#1f7a4d"
C_ATT = "#6c3fb5"
C_SUP = "#2b6cb0"


def Y(yt: float, h: float) -> float:
    return H - yt - h


def bx(ax, x, yt, w, h, title, lines, fc, ec=C_EDGE, fs=5.1, tfs=7.0, lw=1.1,
       ls="-", lc="#16212e", tc="#16212e", lsp=1.42):
    y = Y(yt, h)
    ax.add_patch(mp.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.2",
                                   fc=fc, ec=ec, lw=lw, linestyle=ls, zorder=2))
    ax.text(x + w / 2, y + h - 0.7, title, ha="center", va="top", fontsize=tfs,
            fontweight="bold", color=tc, zorder=3)
    ax.text(x + 0.85, y + h - 3.6, "\n".join(lines), ha="left", va="top", fontsize=fs,
            family=MONO, color=lc, linespacing=lsp, zorder=3)


def ar(ax, p0, p1, color=C_EDGE, lw=1.3, ls="-", label=None, lfs=5.0, loff=(0, 0.8),
       lcolor=None, ha="center", rad=0.0):
    ax.annotate("", xy=p1, xytext=p0, zorder=1,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, linestyle=ls,
                                shrinkA=1.2, shrinkB=1.2, mutation_scale=10,
                                connectionstyle=f"arc3,rad={rad}"))
    if label:
        mx = (p0[0] + p1[0]) / 2 + loff[0]
        my = (p0[1] + p1[1]) / 2 + loff[1]
        ax.text(mx, my, label, ha=ha, va="bottom", fontsize=lfs, color=lcolor or color,
                zorder=4, bbox=dict(fc="white", ec="none", alpha=0.88, pad=0.4))


def build(path: str) -> None:
    fig, ax = plt.subplots(figsize=(15.4, 17.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, H)
    ax.axis("off")

    EX, EW = 1.8, 19.5
    WX, WW = 23.0, 21.5
    FX, FW = 46.6, 14.2
    DX, DW = 63.4, 24.2

    ax.text(1.8, H - 0.5, "DAW-UNet-HF 结构（小波旁路化）· lite 宽度 · 输入 1×1×512×512",
            ha="left", va="top", fontsize=12.5, fontweight="bold")
    ax.text(1.8, H - 4.8,
            "主干：纯卷积下采样 + 纯双线性上采样（无小波）   旁路：原图 → Haar 金字塔 → 子带判别 → 证据图 V / 背景 B → m_hf",
            ha="left", va="top", fontsize=7.0, color="#4a5568")

    # ---------------- 主干：输入 + 编码器 ----------------
    bx(ax, EX, 10.0, EW, 6.4, "输入（原图域）", [
        "x : 1 × 1 × 512 × 512  灰度",
        "直送，不 resize / 裁剪",
    ], "#f2f5f8")

    bx(ax, EX, 20.0, EW, 14.6, "Stem（1/1）", [
        "stem_gray : Conv3×3(1→32)",
        "stem_ms   : MSBlock ×2",
        "            (3×3 d1 / 3×3 d2 / 5×5)",
        "→ s0   [32,512,512]",
        "",
        "◆ 本层已无小波",
    ], C_ENC)

    bx(ax, EX, 38.0, EW, 15.6, "E1（1/2）", [
        "down1 : DSConv s2 (32→64)",
        "        普通 stride-2 卷积下采样",
        "→ e1   [64,256,256]",
        "",
        "◆ 小波双分支已删除",
        "◆ 融合模块 ChanFuse2 已删除",
    ], C_ENC)

    bx(ax, EX, 57.0, EW, 15.6, "E2（1/4）", [
        "down2 : DSConv s2 (64→128)",
        "→ e2   [128,128,128]",
        "",
        "◆ 小波双分支已删除",
    ], C_ENC)

    bx(ax, EX, 76.0, EW, 15.6, "E3（1/8）", [
        "down3 : DSConv s2 (128→256)",
        "→ e3   [256,64,64]",
        "",
        "◆ 小波双分支已删除",
        "（实测该尺度已无目标信息）",
    ], C_ENC)

    bx(ax, EX, 95.0, EW, 10.6, "Bottleneck（1/16）", [
        "down4 : DSConv s2 (256→512)",
        "→ b    [512,32,32]",
        "无 SSA / 无 memory / 无小波",
    ], C_ENC)

    for y0, y1 in ((16.4, 20.0), (34.6, 38.0), (53.6, 57.0), (72.6, 76.0), (91.6, 95.0)):
        ar(ax, (EX + EW / 2, Y(y0, 0)), (EX + EW / 2, Y(y1, 0)))

    # ---------------- 小波旁路 ----------------
    wx0 = WX
    wtop = 20.0
    wh = 62.0
    ax.add_patch(mp.FancyBboxPatch((WX - 0.5, Y(wtop, wh) - 0.4), WW + 1.0, wh + 0.8,
                                   boxstyle="round,pad=0.4,rounding_size=1.4",
                                   fc="#fff8e8", ec=C_HF, lw=1.5, ls="-", zorder=1.5))
    ax.text(WX + WW / 2, Y(wtop, 0) - 1.2, "小波高频证据通路（独立旁路 · 只在原图做一次）",
            ha="center", va="top", fontsize=8.6, fontweight="bold", color=C_HF, zorder=3)

    bx(ax, WX, 23.4, WW, 15.4, "① Haar 金字塔（固定正交核，零参数）", [
        "j=1 : x   ► LL1, LH1, HL1, HH1   @1/2 [1,256,256]",
        "j=2 : LL1 ► LL2 + 3 方向子带     @1/4 [1,128,128]",
        "j=3 : LL2 ► LL3 + 3 方向子带     @1/8 [1,64,64]",
        "",
        "注：只分解 LL，三路方向子带不继续分解",
    ], C_WAV, ec=C_HF)

    bx(ax, WX, 40.0, WW, 17.4, "② 子带判别头 jw_j（学「目标 vs 杂波」）", [
        "cat(LL_j, LH_j, HL_j, HH_j) = 4 ch",
        "dw3×3 → 1×1 → BN → GELU → s_j [32,·,·]",
        "",
        "◆ 3 方向子带分离送入：合成会丢方向",
        "◆ LL 一起进：提供邻域亮度上下文",
    ], C_WAV, ec=C_HF, fs=4.9)

    bx(ax, WX, 58.6, WW, 14.4, "③ 归一化 → 软阈值 → 背景比对", [
        "s ← s / quantile(s, 0.95)   逐图归一化",
        "s ← soft(s, τ)             可学习软阈值",
        "B_j = LL_{j+1} ↑2×         背景模型",
        "R_j = s_j / (B_j + ε)      局部对比度比",
        "◆ 整片亮 → B 大 → R 小（压云）",
        "◆ 小块亮 → R 大（保目标）",
    ], C_WAV, ec=C_HF, fs=4.9)

    # 原图 → 小波（绕开主干）
    ar(ax, (EX + EW, Y(12.2, 0)), (WX + 3.0, Y(wtop, 0) - 1.0),
       color=C_HF, lw=1.6, rad=-0.12,
       label="原图直取 · 不经 conv/BN", lfs=5.2, loff=(1.2, 0.9), lcolor=C_HF)

    # 三级输出箭头
    bx(ax, WX, 74.2, WW, 13.2, "④ 证据输出（三级）", [
        "m_hf_j = Conv1×1( R_j ⊙ s_j )",
        "",
        "j=1 → [64,256,256]  j=2 → [128,128,128]",
        "j=3 → [256,64,64]   （与 memory 同通道）",
    ], C_WAV, ec=C_HF, fs=4.9)

    # ---------------- 融合列 ----------------
    bx(ax, FX, 38.0, FW, 66.6, "证据融合：双路 memory", [
        "K_sem_j = W_k(SSA(e_j))",
        "K_hf_j  = W_k'(m_hf_j)",
        "",
        "K/V_j = [K_sem ; K_hf]",
        "        拼接，不替换",
        "",
        "Q_j = W_q(SSA(d_j))",
        "       来自解码侧",
        "",
        "A = softmax(QKᵀ/√d)",
        "",
        "分工：",
        " 语义 → 有没有东西",
        " 高频 → 在哪、多锐",
        "",
        "◆ 保留 −10.6 点",
    ], C_MEM, ec=C_ATT, tfs=6.4, fs=4.7)

    ar(ax, (WX + WW, Y(78.0, 0) - 2.0), (FX, Y(71.0, 0)),
       color=C_HF, lw=1.6, label="m_hf1/2/3", lfs=5.2, loff=(1.0, 1.4), lcolor=C_HF)

    # ---------------- 解码器 ----------------
    bx(ax, DX, 76.0, DW, 15.6, "D3（1/8）", [
        "up3 : bilinear ×2 (512→256)     ◆ 不再用逆小波",
        "d̂3  : SSA(up3)",
        "d3  : CrossAttn(Q=d̂3, K/V=K/V_3) + e3",
        "      → 3×3 conv + BN → d3 [256,64,64]",
    ], C_DEC)

    bx(ax, DX, 57.0, DW, 15.6, "D2（1/4）", [
        "up2 : bilinear ×2 (256→128)",
        "d2  : CrossAttn(Q=d̂2, K/V=K/V_2) + e2",
        "      → 3×3 conv + BN → d2 [128,128,128]",
    ], C_DEC)

    bx(ax, DX, 38.0, DW, 15.6, "D1（1/2）", [
        "up1 : bilinear ×2 (128→64)",
        "d1  : CrossAttn(Q=d̂1, K/V=K/V_1) + e1",
        "      → 3×3 conv + BN → d1 [64,256,256]",
    ], C_DEC)

    bx(ax, DX, 20.0, DW, 13.6, "D0（1/1）", [
        "up0 : bilinear ×2 (64→32)",
        "d0  : + s0 (skip) → 3×3 conv + BN",
        "      → d0 [32,512,512]",
    ], C_DEC)

    # b → up3
    ar(ax, (EX + EW, Y(100.0, 0)), (DX + DW / 2, Y(91.6, 0)), color=C_UP, lw=1.6, rad=0.10,
       label="b → up3（1/16 → 1/8）", lfs=5.0, loff=(0.5, 1.0), lcolor=C_UP)
    for y0, y1 in ((76.0, 72.6), (57.0, 53.6), (38.0, 34.6)):
        ar(ax, (DX + DW / 2, Y(y0, 0)), (DX + DW / 2, Y(y1, 0)), color=C_UP, lw=1.4)
    # 融合 → 解码三层
    for yt in (79.0, 60.0, 41.0):
        ar(ax, (FX + FW, Y(yt, 0)), (DX, Y(yt, 0)), color=C_ATT, lw=1.3)
    # skip e → d
    for yt in (80.0, 61.0, 42.0):
        ar(ax, (EX + EW, Y(yt, 0)), (FX, Y(yt, 0)), color=C_SKIP, lw=0.9, ls=":",
           label=None if yt != 80.0 else "skip e_j", lfs=4.8, loff=(2.0, 0.3), lcolor=C_SKIP)

    # head
    bx(ax, 89.6, 20.0, 9.4, 13.6, "Head", [
        "Conv1×1(32→2)",
        "",
        "logits",
        "[2,512,512]",
    ], "#dff2dc")
    ar(ax, (DX + DW, Y(26.8, 0)), (89.6, Y(26.8, 0)))

    # ---------------- 已删除清单 ----------------
    bx(ax, WX, 90.0, WW, 14.0, "本次删除（主干内所有小波）", [
        "✗ WaveletDown 小波支（LL+E）",
        "✗ UpDual 逆小波支",
        "✗ 1/8、1/16 的小波参与",
        "",
        "→ 小波改为独立证据通道，",
        "   不再进入主干梯度叠加",
    ], C_DEL, ec="#8a8a8a", ls="--", lc="#555555", tc="#555555", fs=4.7)


    # ---------------- 损失区 ----------------
    ax.add_patch(mp.FancyBboxPatch((1.8, Y(105.0, 30.6)), 97.2, 30.6,
                                   boxstyle="round,pad=0.4,rounding_size=1.2",
                                   fc="#f7fafc", ec=C_EDGE, lw=1.0, zorder=1.5))
    ax.text(3.0, Y(105.0, 0) - 0.9, "配套监督（四项小波域损失 + 原主任务损失）",
            ha="left", va="top", fontsize=8.4, fontweight="bold")

    bx(ax, 3.0, 109.8, 52.0, 23.4, "小波域监督（本方案的核心）", [
        "y_blk : 2×2 块级标签 = 块内是否存在目标（与 s_j 网格逐格对齐）",
        "        不用 GT 的 Haar 子带做标签 —— 二值 mask 的高频只标轮廓，会学成空心环",
        "",
        "L_hf     = Focal(s₁, y_blk) + Dice_per-image(s₁, y_blk)     权重 0.5",
        "L_rank   = Σ_p max(0, m + max_{n∈N_k} s_n − s_p)             权重 0.3",
        "           N_k = 每图得分最高的背景块（距 GT ≥ 8px，防误伤漏标）",
        "L_sparse = Σ(1−y_blk)|s| / Σ(1−y_blk)                       权重 0.05",
        "           只压背景，目标处完全不罚（否则压死弱目标）",
        "L_bg     = ‖ LL1 − up(LL2) ‖₁                                权重 0.1",
        "           自监督：保证 B 是真低频，R 的分母才有意义",
        "",
        "作用：hf 管召回 · rank 管虚警 · sparse 归零背景 · bg 管分母干净",
    ], "#fdf3e3", ec=C_HF, fs=4.9, tfs=6.8)

    bx(ax, 57.0, 109.8, 20.0, 23.4, "主任务监督（不变）", [
        "L_main = Tversky + Focal @1/1",
        "",
        "L_deep = 1/8 只 Focal",
        "         + 1/4、1/2 Tversky+Focal",
        "         cos 退火 → 0",
        "",
        "L_gate = 注意力门监督",
        "",
        "L = L_main + L_deep + L_gate",
        "    + 0.5 L_hf + 0.3 L_rank",
        "    + 0.05 L_sparse + 0.1 L_bg",
        "",
        "L_hf 不退火（证据源全程需要）",
    ], C_LOSS, fs=4.9, tfs=6.8)

    bx(ax, 78.8, 109.8, 19.4, 23.4, "训练策略", [
        "ep 1–5   : L_hf warmup 0→1",
        "           L_rank / L_sparse 关闭",
        "",
        "ep 5–20  : 开 L_rank（压杂波）",
        "",
        "ep 20+   : 开 L_sparse（定型）",
        "",
        "模型选择：Fa@Pd0.9",
        "          （不再只看 IoU）",
        "",
        "消融：off / 仅 hf / +rank",
        "      / +sparse+bg / 纯端到端",
    ], C_LOSS, fs=4.9, tfs=6.8)

    for x0 in (24.0, 42.0):
        ar(ax, (x0, Y(104.0, 0)), (x0 + 1.0, Y(105.0, 0)), ls=":", lw=1.0, color=C_SUP)
    ax.text(25.5, Y(104.4, 0), "s_j / LL1 / LL2 参与监督", fontsize=4.8, color=C_SUP, ha="left")

    # ---------------- 图例 ----------------
    leg = [("编码器（纯卷积，无小波）", C_ENC),
           ("小波旁路（黄）", C_WAV),
           ("双路 memory 融合（紫）", C_MEM),
           ("解码器（纯双线性，无逆小波）", C_DEC),
           ("已删除（灰虚线）", C_DEL)]
    for i, (t, c) in enumerate(leg):
        y = 13.0 - i * 1.9
        ax.add_patch(mp.Rectangle((1.9, y), 2.6, 1.25, fc=c, ec=C_EDGE, lw=0.7))
        ax.text(5.2, y + 0.62, t, va="center", fontsize=5.2)

    for i, (t, c) in enumerate([("高频证据流", C_HF), ("skip / b→up", C_SKIP),
                                ("注意力量 (Q,K/V)", C_ATT), ("上采样流", C_UP),
                                ("监督信号", C_SUP)]):
        ax.annotate("", xy=(22.6, 13.6 - i * 1.9), xytext=(18.2, 13.6 - i * 1.9),
                    arrowprops=dict(arrowstyle="-|>", color=c, lw=1.3, mutation_scale=9))
        ax.text(23.6, 13.6 - i * 1.9, t, va="center", fontsize=5.0, color=c)

    ax.text(36.0, 9.4, 
            "数据依据（IRSTD-1K，150 张实测）：j=1 目标处/背景处高频 = 10.4×，像素级 AUC 0.994；"
            "j=2 仅 0.93×（AUC 0.588）→ 深层高频无目标信息，只作背景模型。",
            fontsize=5.0, color="#4a5568", ha="left", va="bottom")

    fig.savefig(path, dpi=155, facecolor="white", bbox_inches="tight")
    print(f"→ {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="vis_arch/arch_v2_hf.png")
    a = ap.parse_args()
    build(a.out)
