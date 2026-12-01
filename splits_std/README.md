# splits_std —— 标准划分（与 SCTransNet / DNA-Net / BasicIRSTD 逐张一致）

> 生成脚本：`../make_splits_std.py`（`make_splits.py` 已废弃，只会转发到这里）

## 1. 三个数据集的划分数

| 数据集 | train | test | 比例 | 论文里对应谁 |
|---|---|---|---|---|
| NUDT-SIRST | **663** | **664** | 1:1 | DNA-Net 的原划分，SCTransNet 直接沿用 |
| NUAA-SIRST | **213** | **214** | 1:1 | 同上 |
| IRSTD-1k | **800** | **201** | 8:2 | IRSTD-1k 官方划分（`datasets/IRSTD-1k/test.txt`） |

- `train.txt` / `test.txt` 是 **BasicIRSTD（XinyiYing/IRSTD-Toolbox）`img_idx/` 下的公开原文件**，
  未做任何增删改，逐张与 SCTransNet 论文 Table I 使用的划分一致。
- IRSTD-1k 的 201 张 test 已与本地官方 `datasets/IRSTD-1k/test.txt` 做过交集校验：**201/201 完全相同**。
- 三份 train∪test 均**恰好覆盖本地全部图像**（1327 / 427 / 1001），无遗漏、无重复、train/test 交集为 0。

## 2. `val.txt` 的重要警告

标准协议**没有验证集**：SCTransNet 是固定 1000 epoch、取末轮权重，不靠 val 选模型。

`In_train_daw.py` **根本不读 val**——它只用 `train.txt` 训练、用 `test.txt` 评估。
这里的 `val.txt` 是从 train 里按 seed=42 抽的 10%（NUDT 66 / NUAA 21 / IRSTD 80），
仅用于你自己画曲线时备用，因此：

- ✅ 想看「训练集内部的 held-out 曲线」可以自己读它画图；
- ❌ 训练脚本不会用它，也不会有任何 `best_iou.pt` / `best_fapd.pt` 产出
  （现在只有 `last.pt` 与 `best_test_iou.pt`，后者是按 test 挑的，不能报数）；
- ❌ 论文只报 `test.txt` 上的结果。

想少一个文件少一个误会，直接 `python make_splits_std.py --val_ratio 0` 删掉 val.txt。

## 3. 用法

```bash
# 训练（只用 train；test 每 50 轮评一次，仅观察收敛）
python In_train_daw.py --datasets NUDT-SIRST --splits_dir splits_std \
    --width aligned --epochs 200 --batch 4 --tag std_NUDT_s42

# 测试（报数只用 test）
python In_test_daw.py --ckpt runs/std_NUDT_s42/last.pt \
    --datasets NUDT-SIRST --splits_dir splits_std --split test

# 三个数据集一起报
python In_test_daw.py --ckpt <ckpt> --datasets IRSTD-1k,NUAA-SIRST,NUDT-SIRST \
    --splits_dir splits_std --split test
```

## 4. 与旧 `splits/` 的差异（对比时别混用）

| | 旧 `splits/` | 本目录 `splits_std/` |
|---|---|---|
| NUDT | 929 / 199 / 199 | 663 / 664（+66 监控） |
| NUAA | 290 / 51 / 86 | 213 / 214（+21 监控） |
| IRSTD | 680 / 120 / 201 | 800 / 201（+80 监控） |
| test 集 | 比标准小很多 | 标准；IRSTD 与官方一致 |

两套划分的 test 不是同一批图，**指标不可互相引用**。旧结果（如 NUDT 91.66 nIoU）
只能在旧划分内部比较；要和 SCTransNet 的 94.38 对话，必须在 `splits_std` 上重训。

## 5. 复现

```bash
python make_splits_std.py                 # 重新生成（有 /tmp/std_splits 缓存则离线）
python make_splits_std.py --val_ratio 0   # 严格标准，不生成 val.txt
python make_splits.py                     # 已废弃，等价于上面第一条（只转发，不产生旧划分）
```

脚本内含断言：数量不符（663/664、213/214、800/201）、有重复、train/test 有交集、
有图片或掩膜找不到，任一出现都会直接 `SystemExit`，不会悄悄产出错误划分。
