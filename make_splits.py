#!/usr/bin/env python3
"""【已废弃】旧的自定义划分脚本，保留此文件只为不让历史命令直接报 "No such file"。

它原来做的是「IRSTD-1k 680/120、NUAA 289/51、NUDT 随机 70/15/15」这套自建划分，
和 BasicIRSTD 的公开协议（800/201、213/214、663/664）**不是同一套，数字无法与他人对比**。
2026-11-24 起统一改用 `make_splits_std.py`（逐张对齐 SCTransNet / DNA-Net 用的 img_idx）。

现在这个脚本什么都不切，只是把参数转发给 `make_splits_std.py`，并把输出目录默认指向
`splits_std/`。训练脚本（`In_train_daw.py`）只读 `splits_std/`，也不再需要 val。

用法：
    python make_splits.py                  # == python make_splits_std.py
    python make_splits.py --val_ratio 0    # 严格标准：不生成 val.txt
"""

import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def main():
    print("[deprecate] make_splits.py 已废弃，转发到 make_splits_std.py（BasicIRSTD 公开划分）。\n"
          "            旧的自建 680/120 划分不再生成；训练只读 splits_std/。\n")
    from make_splits_std import main as std_main
    sys.argv = [sys.argv[0], *sys.argv[1:]]
    std_main()


if __name__ == "__main__":
    main()
