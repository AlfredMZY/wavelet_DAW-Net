#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
生成「标准划分」splits_std/ —— 逐张采用 BasicIRSTD(IRSTD-Toolbox) 公开的 img_idx。

  NUDT-SIRST   663 / 664           (1:1，DNA-Net / SCTransNet 用的那份)
  NUAA-SIRST   213 / 214           (1:1)
  IRSTD-1k     800 / 201           (8:2，官方)

注意：
  * train.txt / test.txt 是**下载来的原文件**，一个字符都不改，保证与论文逐张一致。
  * 标准协议**没有 val**。SCTransNet 是固定 1000 epoch、取末轮，不做 val 选模型。
    In_train_daw.py 只读 train/test，**不读 val**；这里仍按 seed 从 train 抽 10% 写一份
    val.txt，纯粹是用来人工看曲线（例如自己拿它画 loss 图），报数一律只能看 test.txt。

用法：
    python make_splits_std.py                # 默认输出 splits_std/，val 比例 0.10
    python make_splits_std.py --val_ratio 0  # 严格标准：不生成 val.txt（推荐，少一个文件少一个误会）
"""
import argparse
import json
import os
import random
import sys
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

BASE = ("https://raw.githubusercontent.com/XinyiYing/BasicIRSTD/main/"
        "datasets/{remote}/img_idx/{split}_{remote}.txt")

# 本地目录名 -> 远端目录名（IRSTD-1k 在仓库里叫 IRSTD-1K）
DS_MAP = {
    "NUDT-SIRST": "NUDT-SIRST",
    "NUAA-SIRST": "NUAA-SIRST",
    "IRSTD-1k": "IRSTD-1K",
}
EXPECT = {  # 用于断言，防止换源后数字悄悄变了
    "NUDT-SIRST": (663, 664),
    "NUAA-SIRST": (213, 214),
    "IRSTD-1k": (800, 201),
}
CACHE = "/tmp/std_splits"


def fetch(remote: str, split: str) -> str:
    """优先用 /tmp/std_splits 里的缓存，没有再下载。返回文件正文。"""
    name = f"{split}_{remote}.txt"
    cache_path = os.path.join(CACHE, name)
    if os.path.isfile(cache_path) and os.path.getsize(cache_path) > 0:
        with open(cache_path, "r", encoding="utf-8") as f:
            return f.read()
    url = BASE.format(remote=remote, split=split)
    print(f"  [net] {url}")
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read().decode("utf-8")


def parse_stems(text: str):
    stems = []
    for line in text.splitlines():
        s = line.strip().replace("\\", "/").split("/")[-1]
        s = os.path.splitext(s)[0]
        if s:
            stems.append(s)
    return stems


def write_txt(path: str, stems):
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(stems) + ("\n" if stems else ""))


def check_resolvable(ds_dir: str, stems, tag: str):
    from In_utils import resolve_image, resolve_mask
    bad = []
    for s in stems:
        try:
            resolve_image(ds_dir, s)
            resolve_mask(ds_dir, s)
        except FileNotFoundError:
            bad.append(s)
    if bad:
        raise SystemExit(f"[FAIL] {tag}: {len(bad)} 张找不到图/掩膜，例如 {bad[:5]}")
    return len(stems)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default=os.path.join(ROOT, "datasets"))
    ap.add_argument("--out_dir", default=os.path.join(ROOT, "splits_std"))
    ap.add_argument("--val_ratio", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    summary = {"source": "BasicIRSTD (XinyiYing/IRSTD-Toolbox) img_idx",
               "note": "train/test 为公开标准划分原文件；val 为 train 子集，训练脚本不读",
               "seed": a.seed, "val_ratio": a.val_ratio, "datasets": {}}

    for ds, remote in DS_MAP.items():
        ds_dir = os.path.join(a.data_root, ds)
        out = os.path.join(a.out_dir, ds)
        os.makedirs(out, exist_ok=True)
        print(f"[{ds}]")

        train = parse_stems(fetch(remote, "train"))
        test = parse_stems(fetch(remote, "test"))

        exp_tr, exp_te = EXPECT[ds]
        if (len(train), len(test)) != (exp_tr, exp_te):
            raise SystemExit(f"[FAIL] {ds} 数量不对：得到 {len(train)}/{len(test)}，"
                             f"应为 {exp_tr}/{exp_te}（换源了？）")
        if len(set(train)) != len(train) or len(set(test)) != len(test):
            raise SystemExit(f"[FAIL] {ds} 有重复 stem")
        inter = set(train) & set(test)
        if inter:
            raise SystemExit(f"[FAIL] {ds} train/test 交集 {len(inter)}")

        # 全量覆盖检查：标准 train+test 应当恰好等于本地 images 里所有图
        n_img = len([f for f in os.listdir(os.path.join(ds_dir, "images"))
                     if os.path.splitext(f)[1].lower() in (".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff")])
        if n_img != len(train) + len(test):
            print(f"  [warn] 本地 {n_img} 张 != train+test {len(train)+len(test)}")
        check_resolvable(ds_dir, train, f"{ds}/train")
        check_resolvable(ds_dir, test, f"{ds}/test")

        write_txt(os.path.join(out, "train.txt"), train)
        write_txt(os.path.join(out, "test.txt"), test)

        n_val = 0
        val_path = os.path.join(out, "val.txt")
        if a.val_ratio > 0:
            rng = random.Random(a.seed)
            n_val = max(10, int(round(len(train) * a.val_ratio)))
            val = rng.sample(train, n_val)
            write_txt(val_path, val)
        elif os.path.isfile(val_path):
            os.remove(val_path)  # 只删本脚本自己生成的那个

        summary["datasets"][ds] = {
            "train": len(train), "test": len(test), "val": n_val,
            "val_note": ("val 取自 train，仅监控，不可用 best_* 报数"
                         if n_val else "无 val（严格标准）"),
            "total_images_local": n_img,
        }
        print(f"  train {len(train)} | test {len(test)} | val {n_val}"
              f" | 覆盖 {len(train)+len(test)}/{n_img} 张")

    with open(os.path.join(a.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n完成 → {a.out_dir}")


if __name__ == "__main__":
    main()
