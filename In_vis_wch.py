"""In_vis_wch.py —— 把 WCH（小波条件高通先验）拆开画出来，纯可视化，不训练。

⚠ **WCH 已于 2026-11-26（v2）移出网络**：当前 `DAWUNet` 只吃 1 通道灰度，先验改由
`In_model_daw.local_contrast_prior()`（零参数、三个尺度取 max）在内部算。这个脚本仍能跑，
是因为 `In_model_daw.WCH` 这个类还留在文件里没有删；它现在**只用于历史对照**——
想解释「当初为什么放弃三道门、换成零参数 P」，图从这里出；**不能**当作当前模型的证据。

算子与实现和当年训练时一致（同一份 `WCH` / `HaarWT`），不是另写一份"看起来差不多"的实现。

每个输入图输出两张 PNG：
    {stem}_subbands.png   3 级 Haar 分解的全部子带（每行一级：LL / LH / HL / HH）
                          —— LH=竖向差分、HL=横向差分、HH=对角差分
    {stem}_wch.png        WCH 流水线：原图 / E1 / E2 / 结构门 g / 各向同性 ρ /
                          跨尺度一致性 c / p1 / p2 / noisy-OR 后的 P / 叠加图

用法：
    # 指定路径的单张图
    python In_vis_wch.py --img ~/Desktop/TinyObj/datasets/NUDT-SIRST/images/000541.png

    # 从数据集里按 stem 取（自动定位 images/masks）
    python In_vis_wch.py --dataset NUDT-SIRST --stem 000541

    # 用训练过的 tau / tau_p（不传就用初始化值 τ=0.6, τ_p=0.5）
    python In_vis_wch.py --img x.png --ckpt runs/<tag>/last.pt

    # 批量：整个测试集里挑前 n 张有目标的
    python In_vis_wch.py --dataset NUDT-SIRST --n 4 --has_target
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 中文标题：macOS 上用 PingFang SC，找不到就依次回退
matplotlib.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS",
                                          "Songti SC", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

from In_model_daw import HaarWT, build_model
from In_utils import read_gray, read_mask, resolve_image, resolve_mask

FIG_DPI = 110


# --------------------------------------------------------------------------
# 数值映射（只做显示，不改算法）
# --------------------------------------------------------------------------
def _stretch(x: np.ndarray, lo: float = 0.5, hi: float = 99.5) -> np.ndarray:
    """百分位拉伸到 [0,1]，红外图动态范围很窄，直接 imshow 什么都看不见。"""
    a = np.asarray(x, dtype=np.float32)
    if a.max() <= 1e-8:
        return a
    v0, v1 = np.percentile(a, lo), np.percentile(a, hi)
    if v1 - v0 < 1e-6:
        v0, v1 = float(a.min()), float(a.max()) + 1e-6
    return np.clip((a - v0) / (v1 - v0), 0, 1)


def _abs_stretch(x: np.ndarray) -> np.ndarray:
    """子带显示：取绝对值后按 p99 拉伸（正负号对"哪里有边缘"不重要）。"""
    a = np.abs(np.asarray(x, dtype=np.float32))
    v = np.percentile(a, 99.0)
    if v < 1e-8:
        v = float(a.max()) + 1e-8
    return np.clip(a / v, 0, 1)


def _panel(ax, arr: np.ndarray, title: str, cmap: str = "gray", mode: str = "stretch"):
    if mode == "abs":
        shown = _abs_stretch(arr)
    elif mode == "fixed":
        shown = np.clip(np.asarray(arr, dtype=np.float32), 0, 1)
    else:
        shown = _stretch(arr)
    ax.imshow(shown, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
    ax.set_title(title, fontsize=8.5)
    ax.axis("off")


# --------------------------------------------------------------------------
# 1) 多级子带网格
# --------------------------------------------------------------------------
def subband_figure(img: np.ndarray, levels: int = 3) -> Tuple[plt.Figure, Dict[str, np.ndarray]]:
    """返回 (图, {名字: 子带数组})，全部裁平成 2D numpy。"""
    x = torch.from_numpy(img)[None, None]                  # (1,1,H,W)
    wt = HaarWT(1)
    cur = x
    bands: Dict[str, np.ndarray] = {}
    rows: List[Tuple[str, Dict[str, np.ndarray]]] = []
    for lv in range(1, levels + 1):
        if cur.shape[-2] % 2 or cur.shape[-1] % 2:
            cur = F.pad(cur, (0, cur.shape[-1] % 2, 0, cur.shape[-2] % 2), mode="replicate")
        y = wt(cur)
        ll, h = HaarWT.split(y)
        d = {"LL": ll, "LH": h[:, 0:1], "HL": h[:, 1:2], "HH": h[:, 2:3]}
        rows.append((f"j={lv}", {k: v[0, 0].detach().cpu().numpy() for k, v in d.items()}))
        for k, v in d.items():
            bands[f"{k}{lv}"] = v[0, 0].detach().cpu().numpy()
        cur = ll

    fig, axes = plt.subplots(levels, 4, figsize=(11, 2.9 * levels))
    axes = np.atleast_2d(axes)
    for r, (tag, d) in enumerate(rows):
        for c, k in enumerate(("LL", "LH", "HL", "HH")):
            v = d[k]
            name = {"LL": "LL 低通", "LH": "LH 竖向差分", "HL": "HL 横向差分", "HH": "HH 对角差分"}[k]
            _panel(axes[r, c], _stretch(v) if k == "LL" else _abs_stretch(v),
                   f"{tag}  {name}   {v.shape[0]}×{v.shape[1]}",
                   mode="fixed")
    fig.suptitle("Haar 3 级分解（子带绝对值按 p99 拉伸）", fontsize=11)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.02,
                        wspace=0.04, hspace=0.22)
    return fig, bands


# --------------------------------------------------------------------------
# 2) WCH 流水线
# --------------------------------------------------------------------------
def wch_figure(img: np.ndarray, wch, mask: Optional[np.ndarray] = None,
               overlay_gain: float = 3.0) -> Tuple[plt.Figure, Dict[str, float]]:
    x = torch.from_numpy(img)[None, None]
    with torch.no_grad():
        prior, parts = wch(x, return_parts=True)

    def g(t):
        return t[0, 0].detach().cpu().numpy()

    P = g(prior)
    p1, p2 = g(parts["p1"]), g(parts["p2"])
    gate, cons = g(parts["gate"]), g(parts["consistency"])
    e1, e2 = g(parts["energy1"]), g(parts["energy2"])

    # 各向同性 ρ 不在 return_parts 里，这里按定义从 j=1 子带重算（与 WCH._iso 完全一致）
    y1 = wch.wt(x)
    _, h1 = HaarWT.split(y1)
    lh = h1[0, 0].abs().cpu().numpy()
    hl = h1[0, 1].abs().cpu().numpy()
    rho = (2 * lh * hl) / (lh ** 2 + hl ** 2 + 1e-8)
    rho = cv2_resize_to(rho, P.shape) if rho.shape != P.shape else rho

    fig, axes = plt.subplots(2, 5, figsize=(15.5, 6.6))
    _panel(axes[0, 0], img, "原图（p0.5–99.5 拉伸）", mode="stretch")
    _panel(axes[0, 1], e1, "E1  细节能量 j=1", cmap="magma", mode="fixed")
    _panel(axes[0, 2], e2, "E2  细节能量 j=2", cmap="magma", mode="fixed")
    _panel(axes[0, 3], gate, "结构门 g = τ²/(τ²+S_b²)", cmap="viridis", mode="fixed")
    _panel(axes[0, 4], rho, "各向同性 ρ（一维细线→0）", cmap="viridis", mode="fixed")

    _panel(axes[1, 0], cons, "跨尺度一致性 c（坏点→0）", cmap="viridis", mode="fixed")
    _panel(axes[1, 1], p1, "p1（j=1 候选×三道门）", cmap="inferno", mode="fixed")
    _panel(axes[1, 2], p2, "p2（j=2 候选×三道门）", cmap="inferno", mode="fixed")
    _panel(axes[1, 3], P, "P = 1−∏(1−p) noisy-OR", cmap="inferno", mode="fixed")

    boosted = np.clip(img * (1.0 + overlay_gain * P), 0, 1)
    axo = axes[1, 4]
    axo.imshow(_stretch(boosted), cmap="gray", vmin=0, vmax=1)
    if mask is not None:
        axo.contour(mask, levels=[0.5], colors="lime", linewidths=0.9)
        axo.set_title("原图×(1+3P) + GT 轮廓（绿）", fontsize=8.5)
    else:
        axo.set_title("原图×(1+3P)", fontsize=8.5)
    axo.axis("off")

    fig.suptitle("WCH 小波条件高通流水线（P 已双线性插回原尺寸）", fontsize=11)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.03,
                        wspace=0.05, hspace=0.20)

    stats: Dict[str, float] = {"P_max": float(P.max()), "P_mean": float(P.mean()),
                               "gate_mean": float(gate.mean()), "cons_mean": float(cons.mean())}
    if mask is not None and mask.sum() > 0:
        m = mask > 0.5
        stats["P@目标"] = float(P[m].mean())
        stats["P@背景"] = float(P[~m].mean())
        stats["P比值"] = stats["P@目标"] / max(stats["P@背景"], 1e-9)
    return fig, stats


def cv2_resize_to(a: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    """numpy 双线性 resize 到指定 (H,W)，只用于可视化对齐。"""
    t = torch.from_numpy(a)[None, None]
    t = F.interpolate(t, size=tuple(shape), mode="bilinear", align_corners=False)
    return t[0, 0].numpy()


# --------------------------------------------------------------------------
# 入口
# --------------------------------------------------------------------------
def pick_images(a) -> List[Tuple[str, str, Optional[str]]]:
    """返回 [(stem, 图像路径, 掩膜路径或 None)]。"""
    if a.img:
        stem = os.path.splitext(os.path.basename(a.img))[0]
        m = a.mask
        return [(stem, a.img, m)]

    ds_dir = os.path.join(a.data_root, a.dataset)
    stems = None
    if a.splits_dir and os.path.isdir(a.splits_dir):
        sp = os.path.join(a.splits_dir, a.dataset, f"{a.split}.txt")
        if os.path.isfile(sp):
            stems = [ln.strip() for ln in open(sp, encoding="utf-8") if ln.strip()]
    if stems is None:
        stems = sorted(os.path.splitext(f)[0] for f in os.listdir(os.path.join(ds_dir, "images")))
    if a.stem:
        stems = [a.stem] + [s for s in stems if a.stem in s]
        stems = stems[:1]

    out = []
    for s in stems:
        ip = resolve_image(ds_dir, s)
        mp = resolve_mask(ds_dir, s)
        if a.has_target and mp is not None:
            if read_mask(mp).sum() <= 0:
                continue
        out.append((s, ip, mp))
        if a.n >= 1 and len(out) >= a.n:
            break
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="WCH / Haar 子带可视化")
    p.add_argument("--img", default=None, help="单张图的绝对路径（给了它就不用 --dataset）")
    p.add_argument("--mask", default=None, help="可选：同步画的 GT 掩膜路径")
    p.add_argument("--dataset", default="NUDT-SIRST")
    p.add_argument("--data_root", default="datasets")
    p.add_argument("--splits_dir", default="splits_std")
    p.add_argument("--split", default="test")
    p.add_argument("--stem", default=None, help="按文件名（不含扩展名）取一张")
    p.add_argument("--n", type=int, default=-1, help="批量时最多处理几张（-1=全部）")
    p.add_argument("--has_target", action="store_true", help="跳过没有目标的图")
    p.add_argument("--levels", type=int, default=3, help="Haar 分解级数（子带图的行数）")
    p.add_argument("--ckpt", default=None, help="读取训练后的 tau / tau_p")
    p.add_argument("--out", default="vis_wch")
    p.add_argument("--overlay_gain", type=float, default=3.0)
    a = p.parse_args()

    os.makedirs(a.out, exist_ok=True)

    model, wch = None, None
    if a.ckpt:
        model = build_model("lite")
        ck = torch.load(a.ckpt, map_location="cpu")
        sd = ck.get("model", ck)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"载入 {a.ckpt}：缺失 {len(missing)} 项，多余 {len(unexpected)} 项")
        wch = model.wch
    else:
        wch = build_model("lite").wch
        print("未给 --ckpt：使用初始化超参 τ=0.6、τ_p=0.5（未训练）")

    items = pick_images(a)
    if not items:
        raise SystemExit("没找到符合条件的图")

    for stem, ipath, mpath in items:
        img = read_gray(ipath)
        mask = read_mask(mpath) if mpath else None
        print(f"\n=== {stem} | {img.shape[0]}×{img.shape[1]} | {os.path.basename(ipath)} ===")

        fig1, bands = subband_figure(img, a.levels)
        f1 = os.path.join(a.out, f"{stem}_subbands.png")
        fig1.savefig(f1, dpi=FIG_DPI, bbox_inches="tight")
        plt.close(fig1)

        fig2, stats = wch_figure(img, wch, mask, a.overlay_gain)
        f2 = os.path.join(a.out, f"{stem}_wch.png")
        fig2.savefig(f2, dpi=FIG_DPI, bbox_inches="tight")
        plt.close(fig2)

        for k in sorted(bands):
            v = bands[k]
            print(f"  {k:5s} {v.shape[0]:3d}×{v.shape[1]:3d}  |max|={np.abs(v).max():.4f}"
                  f"  std={v.std():.4f}")
        print("  " + "  ".join(f"{k}={v:.4f}" for k, v in stats.items()))
        print(f"  → {f1}\n  → {f2}")

    print(f"\n完成：{a.out}/")


if __name__ == "__main__":
    main()
