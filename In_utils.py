"""DAW-UNet 项目公共工具：设备、种子、IO、指标。

指标口径（与设计文档一致，也和 BasicIRSTD 的 eval 对齐）：
    IoU   逐图 IoU 后取平均（小目标场景天然偏低，0.3 已属可用）
    nIoU  逐目标 IoU 后取平均：每个 GT 连通域取其与所有预测连通域的最大 IoU
    Pd    逐图统计：任一连通域与某个 GT 目标有重叠即记该目标被检出，Pd = 检出数/目标数
    Fa    全局假阳性像素 / 全局背景像素，单位 ppm（不是逐图平均，避免小图主导）
    Fa@Pd0.9  阈值扫描中 Pd≥0.9 的阈值里 Fa 最小的那个；这是本文的主指标

为什么不用像素级 AUC 拍板：正像素只占 0.03%，像素 AUC 在 0.99 以上没有区分度。
"""

from __future__ import annotations

import json
import os
import random
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch


# ---------------------------------------------------------------------------
# 设备与可复现性
# ---------------------------------------------------------------------------
def get_device(prefer: str = "auto") -> torch.device:
    """显式 --device 优先；否则 CUDA > MPS > CPU。"""
    prefer = (prefer or "auto").lower()
    if prefer in ("cpu", "mps", "cuda"):
        return torch.device(prefer if prefer != "cuda" or torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sync_device(device: torch.device) -> None:
    """计时前必须调用：MPS 是异步的，不同步测出来的是排队时间。"""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def human_num(n: float) -> str:
    for unit in ("", "K", "M", "G"):
        if abs(n) < 1000:
            return f"{n:.1f}{unit}" if unit else str(int(n))
        n /= 1000.0
    return f"{n:.1f}T"


# ---------------------------------------------------------------------------
# 图像 / 掩膜读取
# ---------------------------------------------------------------------------
IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def _first_existing(paths: Sequence[str]) -> Optional[str]:
    for p in paths:
        if os.path.isfile(p):
            return p
    return None


def resolve_image(ds_dir: str, stem: str) -> str:
    """datasets/<ds>/images/<stem>.<ext>"""
    cands = [os.path.join(ds_dir, "images", stem + e) for e in IMG_EXTS]
    p = _first_existing(cands)
    if p is None:
        raise FileNotFoundError(f"找不到图像 {stem}（{ds_dir}/images）")
    return p


def resolve_mask(ds_dir: str, stem: str) -> str:
    """掩膜命名三个数据集不统一，按下面的顺序找：
       masks/<stem>.png            IRSTD-1k / NUDT-SIRST
       masks/<stem>_pixels0.png    NUAA-SIRST
       masks/<stem>_pixels*.png    NUAA-SIRST 变体
       masks/<stem>_mask.png       少量第三方转换产物
    """
    base = os.path.join(ds_dir, "masks")
    cands = [os.path.join(base, stem + e) for e in IMG_EXTS]
    cands += [os.path.join(base, f"{stem}_pixels0.png"), os.path.join(base, f"{stem}_mask.png")]
    p = _first_existing(cands)
    if p is None:
        import glob

        hits = glob.glob(os.path.join(base, f"{stem}_pixels*.png"))
        if hits:
            p = sorted(hits)[0]
    if p is None:
        raise FileNotFoundError(f"找不到掩膜 {stem}（{base}）")
    return p


def read_gray(path: str) -> np.ndarray:
    """读成单通道 float32 [0,1]。红外图没有 ImageNet 统计量意义，不做 mean/std 标准化。"""
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise IOError(f"读不出图像：{path}")
    if im.ndim == 3:
        # NUAA 有 37% 的图带轻微色差，转灰度按 BT.601 加权即可
        im = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    if im.dtype != np.uint8:
        # 16 bit 红外图按分位数拉伸，避免整图落在 [0,1] 的低端
        im = im.astype(np.float32)
        lo, hi = np.percentile(im, 0.5), np.percentile(im, 99.5)
        im = np.clip((im - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        return im
    return im.astype(np.float32) / 255.0


def read_mask(path: str) -> np.ndarray:
    """读成 {0,1} float32。

    注意 IRSTD-1k 的掩膜里暗弱目标像素是 64 而不是 255，所以必须用 >0 判定，
    不能先 /255 再用 >0.5（那会把 64 判成背景，直接丢目标）。
    """
    m = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if m is None:
        raise IOError(f"读不出掩膜：{path}")
    if m.ndim == 3:
        m = m[:, :, 0]
    return (m > 0).astype(np.float32)


def save_gray(path: str, arr: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    cv2.imwrite(path, np.clip(arr * 255.0, 0, 255).astype(np.uint8))


def overlay(gray: np.ndarray, gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """GT 绿、预测红、重叠黄。"""
    base = cv2.cvtColor((np.clip(gray, 0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    gt_b = gt > 0.5
    pr_b = pred > 0.5
    base[gt_b] = (0, 200, 0)
    base[pr_b] = (0, 0, 230)
    base[gt_b & pr_b] = (0, 210, 220)
    return base


# ---------------------------------------------------------------------------
# 指标
# ---------------------------------------------------------------------------
def _components(binary: np.ndarray) -> Tuple[np.ndarray, int]:
    """8 连通域。binary 为 uint8/0-1。"""
    n, lab = cv2.connectedComponents(binary.astype(np.uint8), connectivity=8)
    return lab, n - 1


class SegEvaluator:
    """累加器：一次 update 传一张图。

    用法：
        ev = SegEvaluator()
        for prob, gt, valid in loader:
            ev.update(prob, gt, valid, thr=0.5)
        print(ev.summary())
    """

    def __init__(self, thr: float = 0.5, keep_raw: bool = False):
        self.thr = thr
        self.keep_raw = keep_raw
        self.reset()

    def reset(self) -> None:
        self.n_img = 0
        self.tp = self.fp = self.fn = 0
        self.bg_px = 0
        self.fp_bg = 0
        self.iou_sum = 0.0
        self.niou_sum = 0.0
        self.n_obj = 0
        self.n_hit = 0
        self.raw: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def update(self, prob: np.ndarray, gt: np.ndarray, valid: Optional[np.ndarray] = None,
               thr: Optional[float] = None) -> None:
        thr = self.thr if thr is None else thr
        prob = np.asarray(prob, dtype=np.float32)
        gt = np.asarray(gt, dtype=np.float32) > 0.5
        if valid is None:
            valid = np.ones_like(gt, dtype=bool)
        else:
            valid = np.asarray(valid) > 0.5

        pred = (prob >= thr) & valid
        g = gt & valid

        tp = int(np.count_nonzero(pred & g))
        fp = int(np.count_nonzero(pred & ~g))
        fn = int(np.count_nonzero(~pred & g))
        self.tp += tp
        self.fp += fp
        self.fn += fn
        self.bg_px += int(np.count_nonzero(valid & ~g))
        self.fp_bg += fp
        denom = tp + fp + fn
        self.iou_sum += (tp / denom) if denom else 1.0
        self.n_img += 1

        # Pd 与 nIoU：按连通域算
        gt_lab, gt_n = _components(g)
        if gt_n > 0:
            pred_lab, pred_n = _components(pred)
            for k in range(1, gt_n + 1):
                obj = gt_lab == k
                hit_pixels = int(np.count_nonzero(pred & obj))
                if hit_pixels == 0:
                    self.niou_sum += 0.0
                    continue
                self.n_hit += 1
                best = 0.0
                if pred_n > 0:
                    ids = np.unique(pred_lab[obj & pred])
                    ids = ids[ids > 0]
                    for pid in ids:
                        pm = pred_lab == pid
                        inter = int(np.count_nonzero(pm & obj))
                        union = int(np.count_nonzero(pm | obj))
                        best = max(best, inter / union if union else 0.0)
                self.niou_sum += best
        self.n_obj += gt_n

        if self.keep_raw:
            # 存 uint8 便于后面做阈值扫描（1/255 ≈ 0.004 的分辨率足够 0.05 步长）
            # nan/inf 在这里就先清成 0：否则 astype(uint8) 会报
            # "invalid value encountered in cast"，而且会污染阈值扫描
            if not np.all(np.isfinite(prob)):
                print("  ⚠ 预测概率含 nan/inf，已按 0 处理（该图指标必然为 0）")
                prob = np.nan_to_num(prob, nan=0.0, posinf=0.0, neginf=0.0)
            self.raw.append(((prob * 255).astype(np.uint8), g.astype(np.uint8), valid.astype(np.uint8)))

    def summary(self) -> Dict[str, float]:
        iou = self.iou_sum / max(self.n_img, 1)
        niou = self.niou_sum / max(self.n_obj, 1)
        pd = self.n_hit / max(self.n_obj, 1)
        fa = self.fp_bg / max(self.bg_px, 1)
        prec = self.tp / max(self.tp + self.fp, 1)
        rec = self.tp / max(self.tp + self.fn, 1)
        return {
            "n_img": self.n_img,
            "iou": iou,
            "niou": niou,
            "pd": pd,
            "fa": fa,          # 比例
            "fa_ppm": fa * 1e6,
            "precision": prec,
            "recall": rec,
            "tp": self.tp, "fp": self.fp, "fn": self.fn,
            "n_obj": self.n_obj, "n_hit": self.n_hit,
        }


def sweep_thresholds(raw: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]],
                     thresholds: Iterable[float]) -> List[Dict[str, float]]:
    """对已缓存的 (prob_u8, gt_u8, valid_u8) 逐个阈值重算指标，并给出 Fa@Pd0.9。"""
    out = []
    for t in thresholds:
        ev = SegEvaluator(thr=t)
        for prob_u8, gt_u8, valid_u8 in raw:
            ev.update(prob_u8.astype(np.float32) / 255.0, gt_u8.astype(np.float32),
                      valid_u8.astype(np.float32), thr=t)
        s = ev.summary()
        s["thr"] = float(t)
        out.append(s)
    # Fa@Pd0.9：Pd≥0.9 里 Fa 最小；若没有阈值能达到就返回 None，不硬编
    cand = [r for r in out if r["pd"] >= 0.9]
    best = min(cand, key=lambda r: r["fa_ppm"]) if cand else None
    for r in out:
        r["is_fa_pd09"] = bool(best is not None and r is best)
    return out


def fa_at_pd(raw: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]],
             thresholds: Iterable[float]) -> Optional[Dict[str, float]]:
    rows = sweep_thresholds(raw, thresholds)
    return next((r for r in rows if r.get("is_fa_pd09")), None)


# ---------------------------------------------------------------------------
# 杂项
# ---------------------------------------------------------------------------
def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


class Timer:
    def __init__(self, device: Optional[torch.device] = None):
        self.device = device

    def __enter__(self):
        if self.device is not None:
            sync_device(self.device)
        self.t0 = time.time()
        return self

    def __exit__(self, *exc):
        if self.device is not None:
            sync_device(self.device)
        self.dt = time.time() - self.t0


def fmt_metrics(s: Dict[str, float], digits: int = 4) -> str:
    return (f"IoU {s['iou']:.{digits}f} | nIoU {s['niou']:.{digits}f} | "
            f"Pd {s['pd']:.{digits}f} | Fa {s['fa_ppm']:.1f} ppm")
