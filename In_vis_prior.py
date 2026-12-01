"""WCH 先验图可视化与零成本验证（不需要训练）。

⚠ **这是历史分析脚本**：`WCH`（三道门 + noisy-OR 的先验）已于 2026-11-26（v2）移出网络，
当前模型用的是 `In_model_daw.local_contrast_prior()`（零参数、三尺度取 max）。本脚本能跑，
是因为 `WCH` 类仍在文件里；它回答的是「当初那套先验值不值」，**不代表当前模型的行为**。
要看当前 P 图，直接用 `python In_vis_compare.py --mid prior`（对任意 ckpt 都能出图）。

设计文档 §09 有一条失败预案：「P 图还不如 info —— 先不训练，直接算 P 图与 info 图的
Fa@Pd0.9 对比」。这个脚本就是干这件事的：把 WCH 的三道门、两个尺度的候选、noisy-OR
结果全部落到 PNG，同时用同一套指标口径直接评估 P 图本身。

它有两个用途：
    1) 调 j_d / j_b / τ 时看图，比在训练里试快两个数量级；
    2) 论文里交代「为什么要退到零参数 P」时，对比图从这里出。

用法：
    python In_vis_prior.py --dataset IRSTD-1k --split test --n 6 --out vis_prior
    python In_vis_prior.py --dataset IRSTD-1k --split test --n 20 --eval     # 只算指标
"""

from __future__ import annotations

import argparse
import csv
import os

import cv2
import numpy as np
import torch

from In_dataset import TinyObjDataset
from In_model_daw import WCH
from In_utils import (SegEvaluator, fmt_metrics, get_device, save_gray, sweep_thresholds)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="WCH 先验图可视化 / 零成本评估")
    p.add_argument("--data_root", default="datasets")
    p.add_argument("--splits_dir", default="splits_std")
    p.add_argument("--dataset", default="IRSTD-1k")
    p.add_argument("--split", default="test")
    p.add_argument("--n", type=int, default=6, help="可视化前 N 张")
    p.add_argument("--out", default="vis_prior")
    p.add_argument("--device", default="auto")
    p.add_argument("--gate", dest="gate", action="store_true", default=True)
    p.add_argument("--no_gate", dest="gate", action="store_false", help="关掉结构门（对应 A2）")
    p.add_argument("--iso", dest="iso", action="store_true", default=True)
    p.add_argument("--no_iso", dest="iso", action="store_false")
    p.add_argument("--cross", dest="cross", action="store_true", default=True)
    p.add_argument("--no_cross", dest="cross", action="store_false")
    p.add_argument("--eval", action="store_true", help="在 split 上算 P 图自身的指标")
    p.add_argument("--eval_n", type=int, default=0, help="--eval 时只评估前 N 张（0=整个 split）")
    return p.parse_args()


@torch.no_grad()
def main() -> None:
    a = parse_args()
    dev = get_device(a.device)
    wch = WCH(use_gate=a.gate, use_iso=a.iso, use_cross=a.cross).to(dev).eval()
    ds = TinyObjDataset(a.data_root, a.splits_dir, a.dataset, a.split)
    os.makedirs(a.out, exist_ok=True)

    # ---- 可视化
    for i in range(min(a.n, len(ds))):
        item = ds[i]
        g = item["image"][0].numpy()
        gt = item["mask"][0].numpy()
        t = TinyObjDataset.pad_to_multiple(item["image"].unsqueeze(0), 32, "reflect").to(dev)
        prior, parts = wch(t, return_parts=True)
        h, w = g.shape
        P = prior[0, 0, :h, :w].cpu().numpy()
        stem = item["stem"]

        save_gray(os.path.join(a.out, f"{stem}_prior.png"), P)
        for k, v in parts.items():
            save_gray(os.path.join(a.out, f"{stem}_{k}.png"), v[0, 0, :h, :w].cpu().numpy())
        # 三联图：灰度 | P | 叠加（P 红、GT 绿）
        base = cv2.cvtColor((g * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        heat = cv2.applyColorMap((P * 255).astype(np.uint8), cv2.COLORMAP_JET)
        ov = base.copy()
        ov[P > 0.5] = (0, 0, 255)
        ov[gt > 0.5] = (0, 255, 0)
        tile = np.concatenate([base, heat, ov], axis=1)
        cv2.imwrite(os.path.join(a.out, f"{stem}_tile.png"), tile)
        print(f"{stem}: 图 {w}x{h}，P 峰值 {P.max():.3f}，P>0.5 像素 {int((P > 0.5).sum())}，"
              f"GT {int(gt.sum())} px")

    # ---- 零成本评估：P 图 vs 原始灰度（同一套指标口径）
    if a.eval:
        n = a.eval_n if a.eval_n else len(ds)
        ev_p = SegEvaluator(thr=0.5, keep_raw=True)
        ev_g = SegEvaluator(thr=0.5, keep_raw=True)
        aggr = []
        for i in range(n):
            item = ds[i]
            g = item["image"][0].numpy()
            gt = item["mask"][0].numpy()
            va = item["valid"][0].numpy()
            t = TinyObjDataset.pad_to_multiple(item["image"].unsqueeze(0), 32, "reflect").to(dev)
            P = wch(t)[0, 0, :g.shape[0], :g.shape[1]].cpu().numpy()
            ev_p.update(P, gt, va, thr=0.5)
            ev_g.update(g, gt, va, thr=0.5)          # 灰度原图当分数，作对照
            aggr.append((P, g, gt, va))
            if (i + 1) % 50 == 0:
                print(f"  {i+1}/{n} …")

        thrs = [round(x, 2) for x in np.arange(0.05, 0.96, 0.05)] + [0.96, 0.97, 0.98, 0.99] + [0.96, 0.97, 0.98, 0.99]
        # 灰度动态范围和 P 不同，各自用分位数归一化后再扫，否则阈值不可比
        def norm99(x):
            hi = np.percentile(x, 99) + 1e-6
            return np.clip(x / hi, 0, 1)

        raw_p = [((np.clip(P, 0, 1) * 255).astype(np.uint8), gtb.astype(np.uint8), va.astype(np.uint8))
                 for P, _, gtb, va in aggr]
        raw_g = [((norm99(g) * 255).astype(np.uint8), gtb.astype(np.uint8), va.astype(np.uint8))
                 for _, g, gtb, va in aggr]
        sw_p = sweep_thresholds(raw_p, thrs)
        sw_g = sweep_thresholds(raw_g, thrs)
        bp = next((r for r in sw_p if r.get("is_fa_pd09")), None)
        bg = next((r for r in sw_g if r.get("is_fa_pd09")), None)

        print(f"\n[{a.dataset}/{a.split}] P 图本身 @0.5: {fmt_metrics(ev_p.summary())}")
        print(f"[{a.dataset}/{a.split}] 灰度原图   @0.5: {fmt_metrics(ev_g.summary())}")
        print(f"Fa@Pd0.9  P: {bp['fa_ppm']:.1f} ppm @{bp['thr']:.2f}" if bp else "Fa@Pd0.9  P: N/A")
        print(f"Fa@Pd0.9  gray: {bg['fa_ppm']:.1f} ppm @{bg['thr']:.2f}" if bg else "Fa@Pd0.9 gray: N/A")
        print("判据：P 的 Fa@Pd0.9 若明显低于 gray，说明小波先验本身有判别力，值得上网络；"
              "若持平或更差，先调 j_b≥2j_d / τ 再谈训练。")

        with open(os.path.join(a.out, f"prior_eval_{a.dataset}_{a.split}.csv"), "w",
                  newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["score", "thr", "iou", "niou", "pd", "fa_ppm"])
            for tag, rows in (("P", sw_p), ("gray", sw_g)):
                for r in rows:
                    w.writerow([tag, r["thr"], f"{r['iou']:.4f}", f"{r['niou']:.4f}",
                                f"{r['pd']:.4f}", f"{r['fa_ppm']:.2f}"])


if __name__ == "__main__":
    main()
