"""In_probe.py —— 逐模块贡献量化探针。

回答一个问题：**网络里每个模块到底贡献了多少？** 三条互相独立的证据线：

1) `drop`（因果线）：把某个模块「关掉」（不是删参数，而是让它输出退化成恒等/单分支），
   再在测试集上重算 IoU / nIoU / Pd / Fa，得到 Δ = 关掉后 − 原始。
   Δ 越大，说明该模块在该数据集上越不可替代；Δ ≈ 0 说明它在当前权重下是「休眠」的。

2) `grad`（训练线）：在测试批上做一次 backward，统计每个顶层模块的梯度平方和占比。
   占比高 = 训练时它一直在被推；占比极低 = 它已经收敛成常数，训练不再动它。

3) `stat`（行为线）：前向 hook 记录每个模块输出的幅值（|out| 均值、跨样本标准差），
   判断它是「真的在变换特征」还是「近似恒等搬运」。

三个数字合起来才能下结论。单看 loss 降了多少会被尺度骗（1/8 的 Tversky 就卡在
0.94 的物理天花板，占 90% 的损失却带不来任何信息，见 README §17）。

用法：
    # 全部探针 + 全部测试图
    python In_probe.py --ckpt runs/A10_lite_NUDT-SIRST_cfull_b4_s42/last.pt \
        --datasets NUDT-SIRST --mode all

    # 只跑两个探针、每 5 张取 1 张（快速看趋势）
    python In_probe.py --ckpt <pt> --datasets NUDT-SIRST --n 120 --probes ca_off,ssa_off

产物：`<out>/probe_<tag>.csv`（原始数字）、`<out>/probe_<tag>.png`（两张条形图）。
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import types
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Subset

from In_dataset import build_dataset, PadCollate
from In_model_daw import CrossAttnFuse, UpDual, WaveletDown, build_model
from In_utils import (SegEvaluator, fa_at_pd, get_device, human_num, count_params)

matplotlib.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS",
                                          "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

THRS = np.arange(0.30, 1.001, 0.01)


# ---------------------------------------------------------------------------
# 探针定义：name → (中文说明, apply(model) -> None)
# ---------------------------------------------------------------------------
def _identify(mod, *names):
    for n in names:
        if hasattr(mod, n):
            setattr(mod, n, torch.nn.Identity())


def _up_conv_only(m) -> None:
    def fwd(self, x):
        target = (x.shape[-2] * 2, x.shape[-1] * 2)
        return self.outc(F.interpolate(x, size=target, mode="bilinear", align_corners=False))
    for mod in m.modules():
        if isinstance(mod, UpDual) and mod.mode == "haar":
            mod.forward = types.MethodType(fwd, mod)


def _up_wave_only(m) -> None:
    def fwd(self, x):
        target = (x.shape[-2] * 2, x.shape[-1] * 2)
        ll, h = type(self).__dict__  # 占位，真实实现在下面替换
        return None
    # HaarIWT 需要 split(proj(x))，直接复用原 forward 的 wave 半段
    def fwd2(self, x):
        from In_model_daw import HaarWT
        target = (x.shape[-2] * 2, x.shape[-1] * 2)
        ll, h = HaarWT.split(self.proj(x))
        yw = self.outw(self.iwt(ll, h))
        if yw.shape[-2:] != target:
            yw = F.interpolate(yw, size=target, mode="bilinear", align_corners=False)
        return yw
    for mod in m.modules():
        if isinstance(mod, UpDual) and mod.mode == "haar":
            mod.forward = types.MethodType(fwd2, mod)


def _down_wave_off(m) -> None:
    for mod in m.modules():
        if isinstance(mod, WaveletDown):
            mod.fuse.forward = lambda a, b: a          # 只用卷积分支


def _down_conv_off(m) -> None:
    for mod in m.modules():
        if isinstance(mod, WaveletDown):
            mod.fuse.forward = lambda a, b: b          # 只用小波分支


def _ssa_off(m) -> None:
    _identify(m, "spa1", "spa2", "spa3")


def _xattn_att0(m) -> None:
    def fwd(self, up, mem):
        return torch.zeros_like(up), up.new_zeros((up.shape[0], 1, 1, 1))
    for mod in m.modules():
        if isinstance(mod, CrossAttnFuse):
            mod.forward = types.MethodType(fwd, mod)


def _ca_off(m) -> None:
    # 按属性名关掉所有 *_ca（SE-lite）；Identity 不改变通道数，形状完全兼容
    for name in list(vars(m)):
        if name.endswith("_ca"):
            setattr(m, name, torch.nn.Identity())


def _aspp_off(m) -> None:
    _identify(m, "e3_aspp")          # 1/16 的 b_aspp 已删（恒等且零贡献）


PROBES: Dict[str, tuple] = {
    "ca_off":        ("全部通道注意力（SE-lite）关掉", _ca_off),
    "aspp_off":      ("只关 1/8 的 ASPPLite", _aspp_off),
    "down_wave_off": ("下采样只用卷积分支（小波分支关）", _down_wave_off),
    "down_conv_off": ("下采样只用小波分支（卷积分支关）", _down_conv_off),
    "up_wave_off":   ("上采样只用双线性（逆小波分支关）", _up_conv_only),
    "up_conv_off":   ("上采样只用逆小波（双线性分支关）", _up_wave_only),
    "ssa_off":       ("编码器 SSA 关掉（memory 退化为 e_i）", _ssa_off),
    "xattn_att0":    ("解码器交叉注意力输出置零（只剩 e+up）", _xattn_att0),
}


# ---------------------------------------------------------------------------
# 评估
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, loader, device, thr: float = 0.5) -> Dict[str, float]:
    model.eval()
    ev = SegEvaluator(thr=thr, keep_raw=True)
    for b in loader:
        x = b["image"].to(device)
        out = model(x)
        prob = torch.softmax(out["logits"].float(), dim=1)[:, 1:2]
        valid = b["valid"][:, 0].numpy()
        for j in range(x.shape[0]):
            ev.update(prob[j, 0].cpu().numpy(), b["mask"][j, 0].numpy(), valid[j], thr=thr)
    s = ev.summary()
    out = {"iou": s["iou"], "niou": s["niou"], "pd": s["pd"], "fa_ppm": s["fa_ppm"]}
    f = fa_at_pd(ev.raw, THRS)
    if f:
        out["fapd_ppm"] = f["fa_ppm"]
        out["fapd_thr"] = f["thr"]
    return out


def grad_share(model, batch, device) -> Dict[str, float]:
    model.train()
    model.zero_grad(set_to_none=True)
    x = batch["image"].to(device)
    out = model(x)
    loss = out["logits"].float().mean() * 0            # 只为走一遍反向，不污染权重
    loss = torch.nn.functional.cross_entropy(
        out["logits"].float(), (batch["mask"].to(device)[:, 0] > 0.5).long())
    loss.backward()
    acc: Dict[str, float] = {}
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        top = name.split(".")[0]
        acc[top] = acc.get(top, 0.0) + float(p.grad.detach().pow(2).sum())
    tot = sum(acc.values()) or 1.0
    model.zero_grad(set_to_none=True)
    return {k: v / tot for k, v in acc.items()}


@torch.no_grad()
def out_stats(model, loader, device, max_batch: int = 4) -> Dict[str, Dict[str, float]]:
    """记录每个顶层模块输出的 |out| 均值与跨样本标准差（近似恒等的模块 std≈0）。"""
    stats: Dict[str, List[float]] = {}
    stats_std: Dict[str, float] = {}
    stats_rel: Dict[str, List[float]] = {}       # ||out-in|| / ||in||：≈0 说明近似恒等
    stats_ratio: Dict[str, List[float]] = {}     # |out|/|in|：SE 饱和成 1.0 就是没在做事
    hooks = []

    def mk(name):
        def hook(mod, inp, outp):
            t = outp[0] if isinstance(outp, (tuple, list)) else outp
            if not torch.is_tensor(t) or t.numel() == 0:
                return
            stats.setdefault(name, []).append(float(t.detach().abs().mean()))
            if len(stats[name]) <= 2:
                stats_std[name] = float(t.detach().float().std())
            x = inp[0] if isinstance(inp, (tuple, list)) and len(inp) else None
            if torch.is_tensor(x) and x.shape == t.shape and x.numel():
                xf, tf = x.detach().float(), t.detach().float()
                den = float(xf.norm()) + 1e-8
                stats_rel.setdefault(name, []).append(float((tf - xf).norm()) / den)
                stats_ratio.setdefault(name, []).append(
                    float(tf.abs().mean()) / (float(xf.abs().mean()) + 1e-8))
        return hook

    for name, mod in model.named_children():
        hooks.append(mod.register_forward_hook(mk(name)))
    n = 0
    for b in loader:
        model(b["image"].to(device))
        n += 1
        if n >= max_batch:
            break
    for h in hooks:
        h.remove()
    out = {}
    for k, v in stats.items():
        out[k] = {"abs_mean": float(np.mean(v)), "std": stats_std.get(k, 0.0),
                  "rel": float(np.mean(stats_rel.get(k, [float("nan")]))),
                  "ratio": float(np.mean(stats_ratio.get(k, [float("nan")])) )}
    return out


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="DAW-UNet 模块贡献量化探针")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--datasets", default="NUDT-SIRST")
    ap.add_argument("--splits_dir", default="splits_std")
    ap.add_argument("--data_root", default="datasets")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=0, help="每 N 张取 1 张；0 = 全用")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--mode", default="all", choices=["drop", "grad", "stat", "all"])
    ap.add_argument("--probes", default="all", help="逗号分隔的探针名，或 all")
    ap.add_argument("--out", default="vis_probe")
    ap.add_argument("--no_plot", action="store_true")
    a = ap.parse_args()

    device = get_device(a.device)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = ck.get("cfg", {})
    width = cfg.get("width", "lite")
    kw = {k: v for k, v in cfg.items()
          if k in ("ca", "spa", "xattn", "up_mode", "deep", "msblock", "dsconv",
                   "attn_dim", "attn_heads", "win", "attn_budget", "ms_fuse_on", "xa_v")}
    model = build_model(width if isinstance(width, str) else "lite",
                        width=None if isinstance(width, str) else width,
                        deep=kw.pop("deep", True), **kw).to(device)
    r = model.load_state_dict(ck["model"], strict=False)
    if r.unexpected_keys:
        print(f"  (旧 ckpt 有 {len(r.unexpected_keys)} 个键已不再使用；b_aspp/b_ca 实测输出差 <1.2e-7)")
    model.eval()
    print(f"载入 {a.ckpt}\n  宽度 {width} | 参数 {human_num(count_params(model))} "
          f"| epoch {ck.get('epoch')} | best_iou {ck.get('best_iou')}")

    datasets = [s.strip() for s in a.datasets.split(",") if s.strip()]
    ds = build_dataset(a.data_root, a.splits_dir, datasets, a.split, crop=0, augment=False)
    idx = list(range(0, len(ds), a.n)) if a.n else list(range(len(ds)))
    loader = DataLoader(Subset(ds, idx), batch_size=a.batch,
                        collate_fn=PadCollate(), shuffle=False)
    tag = os.path.join(a.out, f"probe_{datasets[0]}_{int(ck.get('epoch') or 0)}")
    os.makedirs(a.out, exist_ok=True)
    print(f"  评估集 {datasets[0]} {a.split}：{len(idx)} 张，batch {a.batch}")

    pnames = list(PROBES) if a.probes == "all" else [s.strip() for s in a.probes.split(",")]
    for p in pnames:
        if p not in PROBES:
            raise SystemExit(f"未知探针 {p}，可选：{sorted(PROBES)}")

    rows: List[Dict] = []
    base = None
    if a.mode in ("drop", "all"):
        base = evaluate(model, loader, device)
        print(f"\n[基线] IoU {base['iou']:.4f} nIoU {base['niou']:.4f} Pd {base['pd']:.4f} "
              f"Fa {base['fa_ppm']:.1f} ppm"
              + (f" Fa@Pd0.9 {base['fapd_ppm']:.1f}" if "fapd_ppm" in base else ""))
        for p in pnames:
            desc, fn = PROBES[p]
            m2 = copy.deepcopy(model)
            fn(m2)
            r = evaluate(m2, loader, device)
            d = {k: r[k] - base[k] for k in ("iou", "niou", "pd", "fa_ppm")}
            rows.append(dict(probe=p, desc=desc, mode="drop", iou=r["iou"], niou=r["niou"],
                             pd=r["pd"], fa_ppm=r["fa_ppm"],
                             fapd_ppm=r.get("fapd_ppm", float("nan")),
                             d_iou=d["iou"], d_niou=d["niou"], d_pd=d["pd"],
                             d_fa=d["fa_ppm"]))
            print(f"  {p:14s} IoU {r['iou']:.4f} ({d['iou']:+.4f}) | "
                  f"nIoU {r['niou']:.4f} ({d['niou']:+.4f}) | Fa {r['fa_ppm']:7.1f} "
                  f"({d['fa_ppm']:+7.1f})")
            del m2

    if a.mode in ("grad", "all"):
        b0 = next(iter(loader))
        gs = grad_share(model, b0, device)
        print("\n[梯度占比] 前 12 名：")
        for k, v in sorted(gs.items(), key=lambda kv: -kv[1])[:12]:
            print(f"  {k:12s} {v*100:5.1f}%")
            rows.append(dict(probe=k, desc="grad_share", mode="grad", iou=float("nan"),
                             niou=float("nan"), pd=float("nan"), fa_ppm=float("nan"),
                             fapd_ppm=float("nan"), d_iou=v * 100, d_niou=float("nan"),
                             d_pd=float("nan"), d_fa=float("nan")))

    if a.mode in ("stat", "all"):
        st = out_stats(model, loader, device)
        print("\n[输出幅值]")
        for k, v in sorted(st.items(), key=lambda kv: -kv[1]["abs_mean"]):
            print(f"  {k:12s} |out| {v['abs_mean']:7.3f}  std {v['std']:6.3f} "
                  f"  |out-in|/|in| {v['rel']:6.3f}  |out|/|in| {v['ratio']:6.3f}")
            rows.append(dict(probe=k, desc="abs_mean", mode="stat", iou=float("nan"),
                             niou=float("nan"), pd=float("nan"), fa_ppm=float("nan"),
                             fapd_ppm=float("nan"), d_iou=v["abs_mean"], d_niou=v["std"],
                             d_pd=float("nan"), d_fa=float("nan")))

    with open(f"{tag}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n→ {tag}.csv")

    if not a.no_plot and a.mode in ("drop", "all"):
        drops = [r for r in rows if r["mode"] == "drop"]
        drops.sort(key=lambda r: r["d_iou"])
        fig, ax = plt.subplots(1, 2, figsize=(13.5, 0.55 * len(drops) + 2.6))
        y = np.arange(len(drops))
        ax[0].barh(y, [r["d_iou"] * 100 for r in drops],
                   color=["#c0392b" if r["d_iou"] < 0 else "#27ae60" for r in drops])
        ax[0].set_yticks(y)
        ax[0].set_yticklabels([r["probe"] for r in drops], fontsize=9)
        ax[0].axvline(0, color="#333", lw=0.8)
        ax[0].set_xlabel("关掉该模块后 ΔIoU（百分点，越负越重要）")
        ax[0].set_title("(a) 因果贡献：逐模块关掉后的 IoU 变化")
        xmin = min(r["d_iou"] * 100 for r in drops)
        xmax = max(r["d_iou"] * 100 for r in drops)
        pad = max(abs(xmin), abs(xmax)) * 0.12 + 1.0
        ax[0].set_xlim(xmin - pad if xmin < 0 else -pad, xmax + pad if xmax > 0 else pad)
        for i, r in enumerate(drops):
            v = r["d_iou"] * 100
            if abs(v) < 0.005:      # 近零：标签统一放轴右侧，避免压线
                ax[0].text(0.02 * pad, i, "≈0", va="center", ha="left",
                           fontsize=8.5, color="#555")
            elif v < 0:
                ax[0].text(v - 0.02 * pad, i, f"{v:.2f}", va="center", ha="right", fontsize=8.5)
            else:
                ax[0].text(v + 0.02 * pad, i, f"{v:+.2f}", va="center", ha="left", fontsize=8.5)
        gs = [r for r in rows if r["mode"] == "grad"]
        gs.sort(key=lambda r: r["d_iou"])
        y2 = np.arange(len(gs))
        ax[1].barh(y2, [r["d_iou"] for r in gs], color="#2c7fb8")
        ax[1].set_yticks(y2)
        ax[1].set_yticklabels([r["probe"] for r in gs], fontsize=9)
        ax[1].set_xlabel("梯度平方和占比 (%)")
        ax[1].set_title("(b) 训练贡献：参数被推动的份额")
        fig.suptitle(f"模块贡献探针 · {datasets[0]} {a.split} · {len(idx)} 张 · "
                     f"base IoU {base['iou']:.4f}", fontsize=11, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(f"{tag}.png", dpi=150, facecolor="white")
        print(f"→ {tag}.png")


if __name__ == "__main__":
    main()
