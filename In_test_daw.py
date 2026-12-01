"""测试 / 评估 DAW-UNet。

两种用法：
    1) 在 split 上批量评估（默认 test）：
        python In_test_daw.py --ckpt runs/<tag>/best_fapd.pt --datasets IRSTD-1k
       输出：metrics.json（含 Fa@Pd0.9）、sweep.csv（阈值扫描）、per_image.csv、
             可选 --save_dir 存叠加图。
    2) 对单张图/一个目录推理：
        python In_test_daw.py --ckpt ... --image path/to.png --save_dir pred
       输出：_prob.png（概率）、_pred.png（二值）、_overlay.png（GT/预测叠加，有掩膜时）

口径见 In_utils.SegEvaluator 的注释：Pd 按连通域、Fa 按全局背景像素（ppm）。
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
from typing import Dict, List

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from In_dataset import PadCollate, TinyObjDataset, build_dataset
from In_train_daw import build_from_cfg
from In_utils import (SegEvaluator, fmt_metrics, get_device, human_num, overlay, read_gray,
                      read_mask, resolve_mask, save_gray, save_json, sweep_thresholds)

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="测试 DAW-UNet", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--ckpt", required=True, help="checkpoint（best_fapd.pt / best_iou.pt / last.pt）")
    p.add_argument("--data_root", default="datasets")
    p.add_argument("--splits_dir", default="splits_std")
    p.add_argument("--datasets", default="IRSTD-1k", help="逗号分隔，多数据集分别评估")
    p.add_argument("--split", default="test", choices=["test", "val", "train"])
    p.add_argument("--batch", type=int, default=1, help="评估用 1 最稳（每张图尺寸可以不同）")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--thr", type=float, default=0.5, help="二值化阈值（主指标之外用）")
    p.add_argument("--sweep", action="store_true", default=True, help="做阈值扫描求 Fa@Pd0.9")
    p.add_argument("--no_sweep", dest="sweep", action="store_false")
    p.add_argument("--limit", type=int, default=0, help="只测前 N 张（0=全部）")
    p.add_argument("--image", default="", help="不走 split，直接推理单张图或一个目录")
    p.add_argument("--dataset_for_image", default="", help="--image 时用于找掩膜的数据集名（可空）")
    p.add_argument("--save_dir", default="", help="保存叠加图/概率图的目录")
    p.add_argument("--out", default="", help="metrics.json 的输出目录（默认与 ckpt 同目录）")
    p.add_argument("--device", default="auto")
    return p.parse_args()


def load_model(ckpt_path: str, device: torch.device):
    ck = torch.load(ckpt_path, map_location=device)
    cfg = ck.get("cfg") or ck.get("args", {}).get("model_cfg")
    if cfg is None:
        raise KeyError("checkpoint 里没有 model_cfg，无法重建结构")
    model = build_from_cfg(cfg).to(device)
    state = ck.get("model") or ck.get("state_dict")
    model.load_state_dict(state, strict=False)
    model.eval()
    meta = {k: ck.get(k) for k in ("epoch", "best_iou", "best_fa", "val") if k in ck}
    return model, cfg, meta


@torch.no_grad()
def predict_batch(model, batch, device):
    img = batch["image"].to(device, non_blocking=True)
    prob = torch.softmax(model(img)["logits"], dim=1)[:, 1:2]
    return prob.float().cpu().numpy()[:, 0]


def eval_split(model, args, device, dataset: str) -> Dict:
    ds = TinyObjDataset(args.data_root, args.splits_dir, dataset, args.split)
    if args.limit:
        ds.stems = ds.stems[: args.limit]
    loader = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=args.workers,
                        collate_fn=PadCollate())
    ev = SegEvaluator(thr=args.thr, keep_raw=args.sweep)
    rows: List[Dict] = []
    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
    for batch in loader:
        probs = predict_batch(model, batch, device)
        for i, stem in enumerate(batch["stem"]):
            gt = batch["mask"][i, 0].numpy()
            va = batch["valid"][i, 0].numpy()
            pr = probs[i]
            ev.update(pr, gt, va, thr=args.thr)
            pred = (pr >= args.thr) & (va > 0.5)
            gtb = gt > 0.5
            inter = float((pred & gtb).sum())
            union = float((pred | gtb).sum())
            rows.append({"stem": stem, "iou": inter / union if union else 1.0,
                         "n_gt_px": int(gtb.sum()), "n_pred_px": int(pred.sum())})
            if args.save_dir:
                g = read_gray(os.path.join(args.data_root, dataset, "images", stem + ".png"))
                save_gray(os.path.join(args.save_dir, f"{dataset}_{stem}_prob.png"), pr)
                cv2.imwrite(os.path.join(args.save_dir, f"{dataset}_{stem}_pred.png"),
                            (pred * 255).astype(np.uint8))
                cv2.imwrite(os.path.join(args.save_dir, f"{dataset}_{stem}_overlay.png"),
                            overlay(g, gtb.astype(np.float32), pred.astype(np.float32)))
    s = ev.summary()
    if args.save_dir:
        with open(os.path.join(args.save_dir, f"{dataset}_{args.split}_per_image.csv"), "w",
                  newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    if args.sweep:
        thrs = [round(x, 2) for x in np.arange(0.05, 0.96, 0.05)] + [0.96, 0.97, 0.98, 0.99] + [0.96, 0.97, 0.98, 0.99]
        sweep = sweep_thresholds(ev.raw, thrs)
        fapd = next((r for r in sweep if r.get("is_fa_pd09")), None)
        s["sweep"] = sweep
        s["fapd"] = fapd
    return s


@torch.no_grad()
def eval_images(model, args, device) -> None:
    paths = []
    if os.path.isdir(args.image):
        for e in IMG_EXTS:
            paths += glob.glob(os.path.join(args.image, "*" + e))
        paths = sorted(paths)
    else:
        paths = [args.image]
    out_dir = args.save_dir or "predict_out"
    os.makedirs(out_dir, exist_ok=True)
    for p in paths:
        g = read_gray(p)
        h, w = g.shape
        t = TinyObjDataset.pad_to_multiple(
            torch.from_numpy(g).unsqueeze(0).unsqueeze(0), 32, "reflect")
        pad_h, pad_w = t.shape[-2], t.shape[-1]
        prob = predict_batch(model, {"image": t.to(device)}, device)[0][:h, :w]
        stem = os.path.splitext(os.path.basename(p))[0]
        save_gray(os.path.join(out_dir, f"{stem}_prob.png"), prob)
        cv2.imwrite(os.path.join(out_dir, f"{stem}_pred.png"),
                    ((prob >= args.thr) * 255).astype(np.uint8))
        gt = None
        if args.dataset_for_image:
            try:
                gt = read_mask(resolve_mask(os.path.join(args.data_root, args.dataset_for_image), stem))
            except FileNotFoundError:
                gt = None
        if gt is not None:
            cv2.imwrite(os.path.join(out_dir, f"{stem}_overlay.png"),
                        overlay(g, gt, (prob >= args.thr).astype(np.float32)))
        print(f"{stem}: {w}x{h} → prob 峰值 {prob.max():.3f}，"
              f"二值像素 {int((prob >= args.thr).sum())}，输出 {out_dir}/")


def main() -> None:
    a = parse_args()
    device = get_device(a.device)
    model, cfg, meta = load_model(a.ckpt, device)
    n = sum(p.numel() for p in model.parameters())
    print(f"device={device} | 参数 {human_num(n)} | cfg={cfg}")
    if meta:
        print(f"ckpt meta: {meta}")
    if a.image:
        eval_images(model, a, device)
        return

    out_dir = a.out or os.path.dirname(os.path.abspath(a.ckpt))
    os.makedirs(out_dir, exist_ok=True)
    results = {}
    for ds_name in [s.strip() for s in a.datasets.split(",") if s.strip()]:
        s = eval_split(model, a, device, ds_name)
        results[ds_name] = s
        print(f"\n=== {ds_name} / {a.split} @thr={a.thr} ===")
        print("  " + fmt_metrics(s))
        if s.get("fapd"):
            print(f"  Fa@Pd0.9 = {s['fapd']['fa_ppm']:.1f} ppm @ thr={s['fapd']['thr']:.2f} "
                  f"(Pd {s['fapd']['pd']:.3f})")
        else:
            print("  Fa@Pd0.9 = N/A（没有任何阈值达到 Pd≥0.9，检查训练是否收敛）")
        print(f"  TP/FP/FN = {s['tp']}/{s['fp']}/{s['fn']}，目标 {s['n_obj']} 个，检出 {s['n_hit']} 个")
    save_json(os.path.join(out_dir, f"metrics_{a.split}.json"), results)
    if a.sweep and any("sweep" in v for v in results.values()):
        with open(os.path.join(out_dir, f"sweep_{a.split}.csv"), "w", newline="",
                  encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["dataset", "thr", "iou", "niou", "pd", "fa_ppm", "precision", "recall"])
            for d, v in results.items():
                for r in v.get("sweep", []):
                    w.writerow([d, r["thr"], f"{r['iou']:.4f}", f"{r['niou']:.4f}",
                                f"{r['pd']:.4f}", f"{r['fa_ppm']:.2f}",
                                f"{r['precision']:.4f}", f"{r['recall']:.4f}"])
    print(f"\n指标已写入 {out_dir}/metrics_{a.split}.json")


if __name__ == "__main__":
    main()
