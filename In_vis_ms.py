"""多尺度预测图可视化：一张图 2×4 格 —— 原图 / 1/8 / 1/4 / 1/2 / 1/1 / 最终图 / GT。

用途：确认「每级各出一张预测图、各自插回原尺寸算损失，最终预测取 1/1 头」这条设计真的在跑，而且
粗档确实在做定位、细档在做边界；论文里 SCTransNet Fig.4 那种 M1..M5 + MΣ 图就是这个。

用法：
    python In_vis_ms.py --ckpt runs/<tag>/best_iou.pt --datasets NUDT-SIRST \
        --splits_dir splits_std --n 6 --has_target --out vis_ms --sheet sheet.png
"""

from __future__ import annotations

import argparse
import math
import os
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch

from In_dataset import TinyObjDataset
from In_model_daw import MS_ORDER, build_model
from In_train_daw import build_from_cfg, get_device
from In_vis_compare import _bw, _heat, _panel, put_text


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="多尺度预测图（1/8 … 1/1 + 最终图）")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data_root", default="datasets")
    p.add_argument("--splits_dir", default="splits_std")
    p.add_argument("--datasets", default="NUDT-SIRST", help="逗号分隔")
    p.add_argument("--split", default="test", choices=["test", "val", "train"])
    p.add_argument("--n", type=int, default=6, help="每个数据集出图张数")
    p.add_argument("--thr", type=float, default=0.5)
    p.add_argument("--cell", type=int, default=256, help="每格边长")
    p.add_argument("--has_target", action="store_true", help="只挑有目标的图")
    p.add_argument("--out", default="vis_ms")
    p.add_argument("--sheet", default="", help="总览图名字（相对 --out）")
    p.add_argument("--device", default="auto")
    return p.parse_args()


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = float(((a > 0.5) & (b > 0.5)).sum())
    union = float(((a > 0.5) | (b > 0.5)).sum())
    return inter / union if union else 1.0


def _cell(p: np.ndarray, size: int) -> np.ndarray:
    return cv2.resize(p, (size, size), interpolation=cv2.INTER_AREA if p.shape[0] > size else cv2.INTER_LINEAR)


def _heat_fixed(p: np.ndarray) -> np.ndarray:
    """固定 [0,1] 归一：不同尺度、不同图之间颜色可比。In_vis_compare._heat 是按 99 分位拉伸的，
    单目标图会把背景噪声拉到满色，看不清"粗档背景有多脏"。"""
    return cv2.applyColorMap((np.clip(p, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)


@torch.no_grad()
def run_one(model, ds, idx: int, device, thr: float, cell: int) -> Tuple[np.ndarray, Dict]:
    item = ds[idx]
    img = item["image"]
    h, w = img.shape[-2], img.shape[-1]
    t = TinyObjDataset.pad_to_multiple(img.unsqueeze(0), 32, "reflect").to(device)
    out = model(t, return_parts=False)
    gt = item["mask"][0].numpy()

    def crop(a: np.ndarray) -> np.ndarray:
        return a[:h, :w]

    fused = crop(torch.softmax(out["logits"], 1)[0, 1].float().cpu().numpy())
    cells: List[Tuple[np.ndarray, str]] = [(_panel(crop(img[0].numpy())), "原图")]
    stats = {}
    for k in MS_ORDER:
        p = crop(out["ms"]["prob"][k][0, 0].float().cpu().numpy())
        stats[k] = float(np.percentile(p, 99))
        cells.append((_heat_fixed(p), f"{k}  IoU {_iou(p >= thr, gt):.3f}"))
    stats["最终图"] = float(np.percentile(fused, 99))
    tag = "融合（消融）" if out.get("ms_fused") else "最终图=1/1头"
    cells.append((_heat_fixed(fused), f"{tag}  IoU {_iou(fused >= thr, gt):.3f}"))
    cells.append((_bw(gt), "掩膜 GT"))

    rows = 2
    cols = math.ceil(len(cells) / rows)
    tile = np.full((rows * (cell + 26) + 28, cols * (cell + 3) + 3, 3), 16, np.uint8)
    for i, (p, title) in enumerate(cells):
        r, c = divmod(i, cols)
        y, x = r * (cell + 26), c * (cell + 3)
        tile[y + 26:y + 26 + cell, x:x + cell] = _cell(p, cell)
        cv2.rectangle(tile, (x, y), (x + cell, y + 25), (32, 32, 32), -1)
        tile = put_text(tile, title, org=(x + 6, y + 4), size=15, center=False)
    n_lab, gt_lab = cv2.connectedComponents((gt > 0.5).astype(np.uint8), connectivity=8)
    n_obj = n_lab - 1
    pred = fused >= thr
    n_hit = sum(1 for k in range(1, n_lab) if np.any((gt_lab == k) & pred))
    info = f"{item['stem']}   最终 IoU {_iou(fused >= thr, gt):.3f}   目标 {n_hit}/{n_obj}   阈值 {thr:.2f}"
    bar = np.full((28, tile.shape[1], 3), 20, np.uint8)
    bar = put_text(bar, info, org=(6, 4), size=14)
    return np.vstack([tile, bar]), {"stem": item["stem"], "iou": _iou(fused >= thr, gt),
                                   "n_obj": n_obj, "n_hit": n_hit, "p99": stats}


def make_sheet(tiles: List[np.ndarray], cols: int, out_path: str) -> None:
    if not tiles:
        return
    rows = math.ceil(len(tiles) / cols)
    th, tw = tiles[0].shape[:2]
    sheet = np.full((rows * (th + 4) + 4, cols * (tw + 4) + 4, 3), 16, np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet[4 + r * (th + 4):4 + r * (th + 4) + th, 4 + c * (tw + 4):4 + c * (tw + 4) + tw] = t
    cv2.imwrite(out_path, sheet)
    print(f"总览 → {out_path}")


def main() -> None:
    a = parse_args()
    device = get_device(a.device)
    ck = torch.load(a.ckpt, map_location=device)
    cfg = ck.get("cfg") or ck.get("args", {}).get("model_cfg")
    if cfg is None:
        raise KeyError("checkpoint 里没有 model_cfg")
    model = build_from_cfg(cfg).to(device)
    model.load_state_dict(ck.get("model") or ck.get("state_dict"))
    model.eval()
    os.makedirs(a.out, exist_ok=True)
    print(f"ckpt epoch={ck.get('epoch')} | thr={a.thr} | 输出 {a.out}/")

    for ds_name in [s.strip() for s in a.datasets.split(",") if s.strip()]:
        ds = TinyObjDataset(a.data_root, a.splits_dir, ds_name, a.split)
        tiles, picked = [], 0
        for i in range(len(ds)):
            if a.has_target and float(ds[i]["mask"].sum()) <= 0:
                continue
            tile, info = run_one(model, ds, i, device, a.thr, a.cell)
            cv2.imwrite(os.path.join(a.out, f"{ds_name}_{info['stem']}_ms.png"), tile)
            tiles.append(tile)
            print(f"  {ds_name}/{info['stem']}: 最终 IoU {info['iou']:.3f}，目标 {info['n_hit']}/{info['n_obj']}")
            picked += 1
            if picked >= a.n:
                break
        if a.sheet and tiles:
            base = os.path.splitext(os.path.basename(a.sheet))[0] or "sheet"
            make_sheet(tiles, 1 if len(tiles) < 2 else 2, os.path.join(a.out, f"{base}_{ds_name}.png"))


if __name__ == "__main__":
    main()
