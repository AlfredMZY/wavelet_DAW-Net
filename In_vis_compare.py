"""四联对比图：原图 / 网络处理后的图 / 预测 / 掩膜。

In_test_daw.py 的 --save_dir 只存散装的三张（prob / pred / overlay），做图不方便。
这个脚本把同一张图的四格拼成一张 PNG：

    [ 原图 ]        [ 网络处理后的图 ]      [ 预测（二值）]      [ 掩膜（GT）]
    gray            prob / prior / attn / gate / energy        白目标 / 黑底   白目标 / 黑底

「网络处理后的图」可以选（全部取自当前模型，不再依赖已删除的 WCH）：
    prob     前景概率热力（默认）+ 阈值等值线
    prior    `local_contrast_prior()` 算出的全分辨率先验 P（零参数，v2⑤ 用它调制 s0/e1）
    attn     1/8 层交叉注意力图 am3：解码侧每个 token 看了编码 memory 的哪里
    gate     `gate_head3(am3)` 得到的门 g（越亮 = 越保留），供门监督的那个量
    energy   输入图 1/2 分辨率的 Haar 高频能量 √(LH²+HL²+HH²)（零参数，看边缘响应）

预测与掩膜都用「黑底白目标」，方便并排做差；数值指标直接印在图顶/图底。

用法：
    # 前 8 张，默认 prob 热力
    python In_vis_compare.py --ckpt runs/<tag>/best_fapd.pt --datasets IRSTD-1k --n 8

    # 只挑有目标的图，第二格换成小波先验，另外拼一张总览图
    python In_vis_compare.py --ckpt ... --n 10 --has_target --mid prior --sheet sheet.png

    # 三个数据集各来一组
    python In_vis_compare.py --ckpt ... --datasets IRSTD-1k,NUAA-SIRST,NUDT-SIRST --n 4
"""

from __future__ import annotations

import argparse
import math
import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from In_dataset import TinyObjDataset
from In_model_daw import HaarWT, local_contrast_prior
from In_train_daw import build_from_cfg
from In_utils import get_device, read_gray, resolve_image

# ---------------------------------------------------------------------------
# 文本：有 Pillow + 中文字体就写中文，否则退回 cv2 的 ASCII 标签
# ---------------------------------------------------------------------------
_CN_FONTS = [
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "C:/Windows/Fonts/msyh.ttc",
]


def _font(size: int):
    try:
        from PIL import ImageFont

        for p in _CN_FONTS:
            if os.path.isfile(p):
                return ImageFont.truetype(p, size)
    except Exception:
        pass
    return None


def put_text(img: np.ndarray, text: str, org: Tuple[int, int] = (6, 4),
             size: int = 16, color: Tuple[int, int, int] = (255, 255, 255),
             bg: Optional[Tuple[int, int, int]] = None, center: bool = False) -> np.ndarray:
    """在 BGR 图上写字。有中文字体走 PIL，没有就 cv2.putText（只支持 ASCII）。"""
    font = _font(size)
    if font is not None:
        from PIL import Image, ImageDraw

        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(pil)
        bbox = d.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        x = (img.shape[1] - tw) // 2 if center else org[0]
        y = org[1]
        if bg is not None:
            rgb = (bg[2], bg[1], bg[0])
            d.rectangle([x - 3, y - 2, x + tw + 3, y + th + 3], fill=rgb)
        d.text((x, y), text, font=font, fill=(color[2], color[1], color[0]))
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    x = (img.shape[1] - 6 * len(text)) // 2 if center else org[0]
    if bg is not None:
        cv2.rectangle(img, (x - 2, org[1] - 1), (x + 7 * len(text), org[1] + size), bg, -1)
    cv2.putText(img, text, (x, org[1] + size), cv2.FONT_HERSHEY_SIMPLEX, size / 32.0, color, 1, cv2.LINE_AA)
    return img


def _norm(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(np.percentile(x, 99))
    return np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1)


def _fit(x: np.ndarray, h: int, w: int) -> np.ndarray:
    """把任意分辨率的单通道图拉到原图尺寸（最近邻/线性都行，这里用线性）。"""
    if x.shape[:2] != (h, w):
        x = cv2.resize(x, (w, h), interpolation=cv2.INTER_LINEAR)
    return x


def _bw(mask: np.ndarray) -> np.ndarray:
    """二值图：黑底白目标（3 通道）。"""
    m = (mask > 0.5).astype(np.uint8) * 255
    return cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)


def _heat(x: np.ndarray) -> np.ndarray:
    return cv2.applyColorMap((_norm(x) * 255).astype(np.uint8), cv2.COLORMAP_JET)


def _panel(gray: np.ndarray) -> np.ndarray:
    return cv2.cvtColor((np.clip(gray, 0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


# ---------------------------------------------------------------------------
# 中间图提取
# ---------------------------------------------------------------------------
def get_mid(out: Dict, parts: Dict, name: str, hw: Tuple[int, int], thr: float,
            maps: Optional[Dict[str, np.ndarray]] = None) -> Tuple[np.ndarray, str]:
    """返回 (BGR 面板图, 标题)。parts/maps 里的图分辨率不一定等于原图，统一放大回去。"""
    h, w = hw
    maps = maps or {}

    def to_hw(t: torch.Tensor) -> np.ndarray:
        a = t[0, 0, :, :].float().cpu().numpy()
        if a.shape[:2] != (h, w):
            a = cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)
        return a

    if name == "prob":
        prob = torch.softmax(out["logits"], dim=1)[0, 1, :h, :w].float().cpu().numpy()
        panel = _heat(prob)
        ct, _ = cv2.findContours((prob >= thr).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(panel, ct, -1, (255, 255, 255), 1)
        return panel, f"前景概率（白线 = {thr:.2f}）"
    if name == "prior":
        if "prior" not in maps:
            raise KeyError("prior 需要输入图（run_one 里算）")
        return _heat(_fit(maps["prior"], h, w)), "局部对比先验 P（零参数）"
    if name in ("attn", "rarity"):
        if "attn3" not in parts:
            raise KeyError("attn 需要 xattn 打开（A9/A10）")
        return _heat(to_hw(parts["attn3"])), "注意力图（1/8 交叉注意力）"
    if name == "gate":
        if "gate_logit3" not in parts:
            raise KeyError("gate 需要 xattn 打开（A9/A10）")
        return _heat(to_hw(parts["gate_logit3"])), "门 g（越亮越保留）"
    if name == "energy":
        if "energy" not in maps:
            raise KeyError("energy 需要输入图（run_one 里算）")
        return _heat(_fit(maps["energy"], h, w)), "1/2 层 Haar 高频能量"
    raise ValueError(f"未知 mid: {name}")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="四联对比图：原图 / 中间量（--mid）/ 预测 / 掩膜",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--ckpt", required=True, help="checkpoint")
    p.add_argument("--data_root", default="datasets")
    p.add_argument("--splits_dir", default="splits_std")
    p.add_argument("--datasets", default="IRSTD-1k", help="逗号分隔，各出一组")
    p.add_argument("--split", default="test", choices=["test", "val", "train"])
    p.add_argument("--n", type=int, default=8, help="每个数据集出图张数")
    p.add_argument("--thr", type=float, default=0.5, help="二值化阈值")
    p.add_argument("--mid", default="prob", choices=["prob", "prior", "attn", "gate", "energy", "rarity"],
                   help="第二格画什么：prob=前景概率、prior=local_contrast_prior 的 P 图、attn=1/8 交叉注意力、"
                        "gate=gate_head3 的门图、energy=1/2 层 Haar 高频能量、rarity=attn 的兼容别名")
    p.add_argument("--has_target", action="store_true", help="只挑有目标的图（论文配图用）")
    p.add_argument("--out", default="vis_compare", help="输出目录")
    p.add_argument("--panel", type=int, default=256, help="总览图里每格的显示边长")
    p.add_argument("--sheet", default="", help="拼一张总览图的名字（相对 --out）")
    p.add_argument("--device", default="auto")
    return p.parse_args()


@torch.no_grad()
def input_maps(t: torch.Tensor, haar) -> Dict[str, np.ndarray]:
    """从输入图现算两张零参数图：v2⑤ 的局部对比先验 P、1/2 层 Haar 高频能量。"""
    p = local_contrast_prior(t)[0, 0].float().cpu().numpy()
    ll, hf = HaarWT.split(haar(t))
    e = hf.pow(2).sum(dim=1).sqrt()[0].float().cpu().numpy()
    return {"prior": p, "energy": e}


@torch.no_grad()
def run_one(model, ds, idx: int, device, mid: str, thr: float, haar=None) -> Tuple[np.ndarray, Dict]:
    item = ds[idx]
    stem = item["stem"]
    img = item["image"]
    h, w = img.shape[-2], img.shape[-1]
    t = TinyObjDataset.pad_to_multiple(img.unsqueeze(0), 32, "reflect").to(device)
    out = model(t, return_parts=True)
    parts = {k: v for k, v in out.items()
             if k in ("attn3", "gate_logit3", "attn2", "gate_logit2")}
    maps = input_maps(t, haar) if haar is not None and mid in ("prior", "energy") else {}

    gray = img[0].numpy()
    gt = item["mask"][0].numpy()
    prob = torch.softmax(out["logits"], dim=1)[0, 1, :h, :w].float().cpu().numpy()
    pred = (prob >= thr).astype(np.float32)

    mid_img, mid_title = get_mid(out, parts, mid, (h, w), thr, maps)
    panels = [
        (_panel(gray), "原图"),
        (mid_img, mid_title),
        (_bw(pred), "预测（二值）"),
        (_bw(gt), "掩膜 GT"),
    ]

    # 指标：逐图 IoU + 目标检出（与 In_test_daw 同口径）
    inter = float(((pred > 0.5) & (gt > 0.5)).sum())
    union = float(((pred > 0.5) | (gt > 0.5)).sum())
    iou = inter / union if union else 1.0
    n_obj, gt_lab = cv2.connectedComponents((gt > 0.5).astype(np.uint8), connectivity=8)
    n_obj -= 1
    n_hit = 0
    for k in range(1, n_obj + 1):
        if np.any((gt_lab == k) & (pred > 0.5)):
            n_hit += 1

    H = max(p.shape[0] for p, _ in panels)
    tile = np.zeros((H + 26, sum(p.shape[1] for p, _ in panels) + 3 * 3, 3), np.uint8)
    x = 0
    for p, title in panels:
        if p.shape[0] != H:
            p = cv2.copyMakeBorder(p, 0, H - p.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        tile[26:26 + H, x:x + p.shape[1]] = p
        cv2.rectangle(tile, (x, 0), (x + p.shape[1], 25), (32, 32, 32), -1)
        tile = put_text(tile, title, org=(x + 6, 4), size=15, center=False)
        x += p.shape[1] + 3
    # 底部信息条
    info = f"{stem}   IoU {iou:.3f}   目标 {n_hit}/{n_obj}   阈值 {thr:.2f}"
    bar = np.full((24, tile.shape[1], 3), 20, np.uint8)
    bar = put_text(bar, info, org=(6, 3), size=14)
    tile = np.vstack([tile[:26 + H], bar])
    return tile, {"stem": stem, "iou": iou, "n_obj": n_obj, "n_hit": n_hit, "prob_max": float(prob.max())}


def make_sheet(tiles: List[np.ndarray], panel: int, out_path: str, cols: int = 0) -> None:
    """把若干张四联图拼成一张总览：按 panel 宽度缩放，行优先排列。"""
    if not tiles:
        return
    k = panel / tiles[0].shape[1]
    res = [cv2.resize(t, (panel, int(t.shape[0] * k)), interpolation=cv2.INTER_AREA) for t in tiles]
    cols = cols or min(2, len(res))
    rows = math.ceil(len(res) / cols)
    th, tw = res[0].shape[:2]
    sheet = np.zeros((rows * (th + 4) + 4, cols * (tw + 4) + 4, 3), np.uint8)
    for i, t in enumerate(res):
        r, c = divmod(i, cols)
        y, x = 4 + r * (th + 4), 4 + c * (tw + 4)
        sheet[y:y + t.shape[0], x:x + t.shape[1]] = t
    cv2.imwrite(out_path, sheet)
    print(f"总览图 → {out_path}")


@torch.no_grad()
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
    print(f"ckpt epoch={ck.get('epoch')} | mid={a.mid} | thr={a.thr} | 输出 {a.out}/")

    from In_model_daw import HaarWT

    haar = HaarWT(1).to(device)

    rows: List[Dict] = []
    for ds_name in [s.strip() for s in a.datasets.split(",") if s.strip()]:
        ds = TinyObjDataset(a.data_root, a.splits_dir, ds_name, a.split)
        picked = 0
        tiles = []
        for i in range(len(ds)):
            if a.has_target and float(ds[i]["mask"].sum()) <= 0:
                continue
            tile, info = run_one(model, ds, i, device, a.mid, a.thr, haar)
            path = os.path.join(a.out, f"{ds_name}_{info['stem']}_{a.mid}.png")
            cv2.imwrite(path, tile)
            tiles.append(tile)
            info["dataset"] = ds_name
            rows.append(info)
            picked += 1
            print(f"  {ds_name}/{info['stem']}: IoU {info['iou']:.3f}，"
                  f"目标 {info['n_hit']}/{info['n_obj']}，prob 峰值 {info['prob_max']:.3f}")
            if picked >= a.n:
                break
        if a.sheet and tiles:
            base = os.path.splitext(os.path.basename(a.sheet))[0] or "sheet"
            make_sheet(tiles, a.panel, os.path.join(a.out, f"{base}_{ds_name}.png"))

    if rows:
        ious = [r["iou"] for r in rows]
        print(f"\n共 {len(rows)} 张：平均 IoU {np.mean(ious):.4f}，"
              f"检出 {sum(r['n_hit'] for r in rows)}/{sum(r['n_obj'] for r in rows)}")


if __name__ == "__main__":
    main()
