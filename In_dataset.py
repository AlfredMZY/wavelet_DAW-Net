"""TinyObj 数据层：只提供「灰度原图 + 掩膜」。

与旧版的区别（用户要求：不要预处理）
    旧版返回 (gray, info, mask, stem)，info 来自 In_preprocess.py 的块熵增强图；
    新版不读任何预处理产物，第二个通道 P 由网络自己的 WCH 模块在第 0 层现算。
    所以这里的 __getitem__ 只返回 image（1 通道）与 mask。

尺寸策略
    不 resize。红外小目标在 resize 后会直接消失（256 下 NUAA 往返 IoU 上限只有 0.426），
    所以原图直送网络，只 pad 到 32 的整数倍（4 次下采样 + 1/16 处要能池化到 32×32）。
    pad 产生的区域用 valid 掩膜标出来，loss 与指标都只算 valid 区域。

增强
    只做随机水平/垂直翻转（红外图旋转会破坏辐射方向性的先验，但不影响翻转）+ 可选随机裁剪。
    不做亮度/对比度抖动：小目标靠的就是绝对辐射对比，抖亮度等于抖标签。
"""

from __future__ import annotations

import math
import os
import struct
from typing import Dict, Iterator, List, Optional, Sequence

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, Dataset, Sampler

from In_utils import read_gray, read_mask, resolve_image, resolve_mask

PAD_MULTIPLE = 32


def _read_split(path: str) -> List[str]:
    """splits/<ds>/<split>.txt 每行一个 stem（也兼容带扩展名/带子目录的写法）。"""
    stems: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            s = os.path.basename(s)
            stems.append(os.path.splitext(s)[0])
    return stems


def _png_size(path: str) -> Optional[tuple]:
    """只读 PNG 的 IHDR（第 16–24 字节）拿 (H, W)，不解码像素。"""
    if not path.lower().endswith(".png"):
        return None
    try:
        with open(path, "rb") as f:
            head = f.read(33)
        if head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
            return None
        w, h = struct.unpack(">II", head[16:24])
        return int(h), int(w)
    except Exception:
        return None


class TinyObjDataset(Dataset):
    def __init__(self, data_root: str, splits_dir: str, dataset: str, split: str,
                 crop: int = 0, augment: bool = False, pad_multiple: int = PAD_MULTIPLE,
                 pos_bias: float = 0.8):
        self.ds_dir = os.path.join(data_root, dataset)
        split_file = os.path.join(splits_dir, dataset, f"{split}.txt")
        if not os.path.isfile(split_file):
            raise FileNotFoundError(f"缺划分文件：{split_file}（先跑 make_splits_std.py）")
        self.stems = _read_split(split_file)
        self.dataset = dataset
        self.split = split
        self.crop = int(crop)
        self.augment = augment
        self.pad_multiple = int(pad_multiple)
        self.pos_bias = float(pos_bias)   # 仅 crop>0 时生效
        self._size_cache: dict = {}

    def image_size(self, idx: int) -> tuple:
        """(H, W)，读 PNG 头，不解码像素（分桶采样器要为上千张图问尺寸）。"""
        if idx in self._size_cache:
            return self._size_cache[idx]
        p = resolve_image(self.ds_dir, self.stems[idx])
        hw = _png_size(p)
        if hw is None:
            im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
            hw = (im.shape[0], im.shape[1])
        self._size_cache[idx] = hw
        return hw

    def __len__(self) -> int:
        return len(self.stems)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        stem = self.stems[idx]
        img = read_gray(resolve_image(self.ds_dir, stem))          # HxW float32 [0,1]
        msk = read_mask(resolve_mask(self.ds_dir, stem))           # HxW {0,1}

        if img.shape != msk.shape:
            # NUAA-SIRST 里有 1 张（Misc_111）的掩膜是 400×592、图像是 220×325，
            # 两边的缩放比例一致（1.82），用最近邻把掩膜拉到图像尺寸即可，
            # 不要直接报错退出——1/427 的脏数据不该挡掉整轮训练。
            print(f"[warn] {self.dataset}/{stem}: 掩膜 {msk.shape} 与图像 {img.shape} 不一致，"
                  f"已按最近邻缩放对齐")
            msk = cv2.resize((msk * 255).astype(np.uint8), (img.shape[1], img.shape[0]),
                             interpolation=cv2.INTER_NEAREST)
            msk = (msk > 0).astype(np.float32)

        if self.augment:
            if np.random.rand() < 0.5:
                img, msk = img[:, ::-1], msk[:, ::-1]
            if np.random.rand() < 0.5:
                img, msk = img[::-1, :], msk[::-1, :]
            if self.crop > 0 and (img.shape[0] > self.crop or img.shape[1] > self.crop):
                h, w = img.shape
                ch, cw = min(self.crop, h), min(self.crop, w)
                y0, x0 = self._crop_origin(msk, ch, cw)
                img = img[y0:y0 + ch, x0:x0 + cw]
                msk = msk[y0:y0 + ch, x0:x0 + cw]

        img = torch.from_numpy(np.ascontiguousarray(img)).unsqueeze(0)   # 1xHxW
        msk = torch.from_numpy(np.ascontiguousarray(msk)).unsqueeze(0)   # 1xHxW
        valid = torch.ones_like(msk)
        return {"image": img, "mask": msk, "valid": valid, "stem": stem}

    def _crop_origin(self, msk: np.ndarray, ch: int, cw: int) -> tuple:
        """随机裁剪的起点。

        pos_bias 比例的样本把窗口怼在某个目标像素上（再加 ±1/4 窗口的抖动），
        其余仍随机。原因：IRSTD 每图 1–3 个目标，随机 256 裁窗有近一半完全没有目标，
        空掩膜 batch 会把「全阴性」和「全阳性」两种信号同时喂给网络，正负样本互相抵消。
        """
        h, w = msk.shape
        max_y, max_x = h - ch, w - cw
        if max_y <= 0 and max_x <= 0:
            return 0, 0
        if getattr(self, "pos_bias", 0.8) > 0 and np.random.rand() < self.pos_bias:
            ys, xs = np.nonzero(msk > 0.5)
            if len(ys):
                j = np.random.randint(len(ys))
                y0 = int(ys[j] - ch // 2 + np.random.randint(-ch // 4, ch // 4 + 1))
                x0 = int(xs[j] - cw // 2 + np.random.randint(-cw // 4, cw // 4 + 1))
                return int(np.clip(y0, 0, max(0, max_y))), int(np.clip(x0, 0, max(0, max_x)))
        return int(np.random.randint(0, max(0, max_y) + 1)), int(np.random.randint(0, max(0, max_x) + 1))

    @staticmethod
    def pad_to_multiple(x: torch.Tensor, mult: int, mode: str = "reflect",
                        value: float = 0.0) -> torch.Tensor:
        """把 H,W 补到 mult 的整数倍。gray 用 reflect（不引入黑边），mask/valid 用常数。"""
        _, h, w = x.shape[-3:]     # 兼容 (C,H,W) 与 (B,C,H,W)
        ph = (mult - h % mult) % mult
        pw = (mult - w % mult) % mult
        if ph == 0 and pw == 0:
            return x
        if mode == "constant":
            return F.pad(x, (0, pw, 0, ph), mode="constant", value=value)
        # reflect 要求 pad < 输入尺寸，极小图退化用 replicate
        if ph and ph >= h or pw and pw >= w:
            return F.pad(x, (0, pw, 0, ph), mode="replicate")
        return F.pad(x, (0, pw, 0, ph), mode="reflect")


def pad_collate(batch: Sequence[Dict], pad_multiple: int = PAD_MULTIPLE) -> Dict:
    """把同 batch 内不同尺寸的图补到同一尺寸（且为 pad_multiple 的倍数）。

    valid 掩膜记录原始区域：模型输出在 pad 区没有意义，loss 与指标只看 valid=1。
    """
    h = max(int(b["image"].shape[1]) for b in batch)
    w = max(int(b["image"].shape[2]) for b in batch)
    h = ((h + pad_multiple - 1) // pad_multiple) * pad_multiple
    w = ((w + pad_multiple - 1) // pad_multiple) * pad_multiple

    images, masks, valids, stems = [], [], [], []
    for b in batch:
        img, msk, val = b["image"], b["mask"], b["valid"]
        _, ih, iw = img.shape
        if (ih, iw) != (h, w):
            img = TinyObjDataset.pad_to_multiple(
                F.pad(img, (0, w - iw, 0, h - ih), mode="reflect"), pad_multiple, "reflect")
            msk = F.pad(msk, (0, w - iw, 0, h - ih), mode="constant", value=0.0)
            val = F.pad(val, (0, w - iw, 0, h - ih), mode="constant", value=0.0)
        images.append(img)
        masks.append(msk)
        valids.append(val)
        stems.append(b["stem"])
    return {
        "image": torch.stack(images),
        "mask": torch.stack(masks),
        "valid": torch.stack(valids),
        "stem": stems,
    }


class PadCollate:
    """给 DataLoader 用的可调用对象（顺带把 pad_multiple 绑进去）。"""

    def __init__(self, pad_multiple: int = PAD_MULTIPLE):
        self.pad_multiple = pad_multiple

    def __call__(self, batch):
        return pad_collate(batch, self.pad_multiple)


class SizeBucketBatchSampler(Sampler):
    """按「原图尺寸」分桶拼 batch：不改图、不缩放，只改拼批顺序。

    为什么需要：三个数据集的原始尺寸从 196×291 到 512×512，混在一批里要 pad 到
    batch 内最大尺寸，512 与 224×352 同批时小的那张有 60% 是无效 pad 区——算力白烧。
    分桶后同批尺寸接近，padding 浪费从 2–3 倍降到 5% 以内。

    做法：把 (H,W) 按 64 量化成分桶键 → 桶内打乱 → 桶间按打乱顺序取 → 尾批合并。
    这样既保证每批尺寸接近，又保证每个 epoch 的样本顺序不同。
    """

    def __init__(self, dataset, batch_size: int, shuffle: bool = True,
                 drop_last: bool = False, quantum: int = 64, seed: int = 42):
        self.ds = dataset
        self.batch_size = int(batch_size)
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.quantum = int(quantum)
        self.seed = seed
        self.epoch = 0
        self._keys = None

    def _build_keys(self) -> List[tuple]:
        keys = []
        for i in range(len(self.ds)):
            h, w = self._size_of(i)
            keys.append((h // self.quantum, w // self.quantum))
        return keys

    def _size_of(self, i: int) -> tuple:
        ds = self.ds
        if isinstance(ds, ConcatDataset):
            for sub in ds.datasets:
                if i < len(sub):
                    return sub.image_size(i)
                i -= len(sub)
            return (0, 0)
        return ds.image_size(i)

    def __len__(self) -> int:
        n = len(self.ds)
        return n // self.batch_size if self.drop_last else math.ceil(n / self.batch_size)

    def __iter__(self) -> Iterator[List[int]]:
        if self._keys is None:
            self._keys = self._build_keys()
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1

        order = rng.permutation(len(self.ds))
        if self.shuffle:
            # 桶间顺序也要打乱，否则每轮都从"最小的图"开始
            buckets: Dict[tuple, List[int]] = {}
            for i in order:
                buckets.setdefault(self._keys[i], []).append(i)
            bkeys = list(buckets.keys())
            rng.shuffle(bkeys)
            flat: List[int] = []
            for k in bkeys:
                idxs = buckets[k]
                perm = rng.permutation(len(idxs))
                flat.extend([idxs[j] for j in perm])
            # 全部按桶顺序排好后按 batch 切，桶尾的零头会与下一个桶的头部同批（尺寸接近）
            batches = [flat[i:i + self.batch_size] for i in range(0, len(flat), self.batch_size)]
        else:
            flat = list(order)
            batches = [flat[i:i + self.batch_size] for i in range(0, len(flat), self.batch_size)]

        if self.drop_last and len(batches[-1]) < self.batch_size:
            batches.pop()
        for b in batches:
            yield b


def build_dataset(data_root: str = "datasets", splits_dir: str = "splits_std",
                  datasets: Sequence[str] = ("IRSTD-1k",), split: str = "train",
                  crop: int = 0, augment: bool = False,
                  pad_multiple: int = PAD_MULTIPLE) -> Dataset:
    """支持多个数据集拼接训练（--datasets IRSTD-1k,NUDT-SIRST）。"""
    parts = [TinyObjDataset(data_root, splits_dir, d, split, crop=crop,
                            augment=augment, pad_multiple=pad_multiple) for d in datasets]
    return parts[0] if len(parts) == 1 else ConcatDataset(parts)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="数据层自检：打印张量形状与像素统计")
    ap.add_argument("--data_root", default="datasets")
    ap.add_argument("--splits_dir", default="splits_std")
    ap.add_argument("--dataset", default="IRSTD-1k")
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=3)
    a = ap.parse_args()

    ds = TinyObjDataset(a.data_root, a.splits_dir, a.dataset, a.split)
    print(f"{a.dataset}/{a.split}: {len(ds)} 张")
    items = [ds[i] for i in range(min(a.n, len(ds)))]
    b = pad_collate(items)
    print("image", tuple(b["image"].shape), "mask", tuple(b["mask"].shape),
          "valid", tuple(b["valid"].shape))
    for i in range(len(items)):
        m = b["mask"][i]
        print(f"  {b['stem'][i]}: 图 {tuple(items[i]['image'].shape[1:])} "
              f"目标像素 {int(m.sum())} 灰度范围 "
              f"[{float(b['image'][i].min()):.3f}, {float(b['image'][i].max()):.3f}]")
