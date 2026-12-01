# TinyObj · DAW-UNet

面向红外小目标（5–6 px）分割的小波—双注意力 U 型网络。**本文档与 `In_model_daw.py`（v2）逐行对齐**；
更细的模块推导、逐参数说明和全部可视化脚本，见同目录 **`使用说明.md`**（或 `使用说明.html`，图片内嵌、可直接打印）。
英文版：`README_EN.md`（对应手册 `使用说明_EN.md`）。

**一句话**：网络只吃 1 通道灰度；先验 P 在 `forward()` 内部用零参数算子现算，不是第二路输入。
四次下采样停在 1/16，每次下采样/上采样都是「普通卷积 + Haar 小波」双分支、通道注意力融合；
编码器每级出空间自注意力 memory，解码器用交叉注意力搬到同尺度，**原始 skip 始终是特征载体**；
四个预测头（1/8、1/4、1/2、1/1）各出一张图，**只有 1/1 是最终输出**，其余三档只做深监督。

## 0. 版本状态

`README`（本文件）、`使用说明.md`、`train_config.json`、`splits_std/README.md` 已于 2026-12-01 按代码重写；
`DAW-UNet网络设计.html` 是 11-21 的设计稿，**顶部已加版本提示**，只保留设计动机与推导，结构以代码为准。

当前代码里仍存在、但**不属于网络**的符号（读代码时别被绕进去）：

| 符号 | 状态 |
|---|---|
| `WCH` 类 | 保留但 `DAWUNet` 不实例化；`In_vis_wch.py` / `In_vis_prior.py` 用它做历史分析 |
| `WTConv2d` / `WTBlock` | 保留但不用；`In_model_daw.py --test` 仍会自检它们 |
| `wtconv` / `wt_level` / `wch*` / `learn_lambda` / `token_cap` | 构造参数仍被接受，**不影响任何一层** |
| `dsra` / `csfa` | 不是空转：它们是向后兼容别名，`dsra→spa`、`csfa→xattn`（写成 `False` 真的会关掉模块） |
| `loss(w_prior=…)` | 模型不输出 `prior`，该项永不触发 |
| `loss(w_deep=…)` | 深监督总量由 `ms_w` 决定，该项不参与计算 |

## 文件地图

| 文件 | 作用 | 备注 |
|---|---|---|
| `In_model_daw.py` | 网络全部模块 + `build_model` + 自检 | 主文件，见 §6 |
| `In_loss.py` | 逐图 Tversky + 类别归一化 focal + 存在性 GT + 门监督 | 无命令行 |
| `In_dataset.py` | 数据集、pad 拼批、尺寸分桶采样器 | `--n 3` 可自检 |
| `In_train_daw.py` | 训练：AdamW + 余弦 + 每 `--test_every` 轮测试集评估 + 阈值扫描 | 无 val |
| `In_test_daw.py` | 评估 / 单图 / 目录推理 | 写 `metrics_test.json`、`sweep_test.csv` |
| `In_utils.py` | 设备、读图读掩膜、`SegEvaluator`、json 工具 | — |
| `In_bench.py` | 模块级基准：WaveletDown vs 单分支下采样、UpDual 三档、WTConv 历史对照 | 见 §12 |
| `In_probe.py` | 模块贡献探针：drop / grad / stat 三类证据 | 需要 matplotlib |
| `In_vis_arch.py` | **画当前结构的两张架构图**（数据流 / 模块内部） | `--which flow/modules` |
| `In_vis_ms.py` | 多尺度预测图：原图 / 1/8 / 1/4 / 1/2 / 1/1 / 最终图 / GT | — |
| `In_vis_compare.py` | 四联对比图：原图 / prob·prior·attn·gate·energy / 预测 / GT | — |
| `In_vis_prior.py` | WCH 三道门的可视化与零成本评估 | **历史分析**：WCH 已不在网络 |
| `In_vis_wch.py` | Haar 子带 + WCH 流水线拆解图 | 同上 |
| `In_vis_arch_hf.py` | 「小波只做高频证据」的设想方案图 | **未实现**，纯设计图 |
| `make_splits_std.py` | 生成 `splits_std/`（BasicIRSTD 公开划分） | 主入口 |
| `make_splits.py` | 旧的自建划分脚本 | **已废弃**，只转发到上面 |
| `requirements.txt` | 依赖 + 实测吞吐 + 平台坑 | 含 matplotlib |
| `vis_arch/架构图1_前向数据流.png` | §6 的数据流图 | 由 `In_vis_arch.py` 生成 |
| `vis_arch/架构图2_模块内部.png` | §6 的模块内部图 | 同上 |
| `vis_arch/DAW-UNet_v2_*.png` | 11-30 画的 v2 结构图 | 与当前代码基本一致，历史留档 |
| `vis_arch/arch_pipeline.png` | 11-22 的 lite 1.82 M 旧流水线图 | **已过时**，仅留档，不再被任何文档引用 |

## 1. 环境

```bash
cd /Users/alfredma/Desktop/TinyObj
python3 -m venv .venv                 # 只要原生 arm64（platform.machine() == arm64）
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt       # 含 matplotlib（画图脚本要用）
python -c "import torch; print(torch.__version__, torch.backends.mps.is_available())"
# 期望：2.15.0 True
```

## 2. 数据

```
datasets/<数据集>/images/<stem>.png        # 8bit 灰度或伪彩，代码统一转灰度
datasets/<数据集>/masks/<stem>.png         # IRSTD-1k / NUDT-SIRST
datasets/<数据集>/masks/<stem>_pixels0.png # NUAA-SIRST（代码自动识别四种命名）
splits_std/<数据集>/{train,test}.txt      # 每行一个 stem
```

划分由 `make_splits_std.py` 生成，直接取自 BasicIRSTD 的公开 idx（与 SCTransNet 同协议）：
IRSTD-1k **800/201**、NUAA-SIRST **213/214**、NUDT-SIRST **663/664**。
**只有 train / test 被代码使用**；`val.txt`（train 的 10%）只是给你自己画曲线用的，`In_train_daw.py` 不读。

两个数据坑，代码里已经处理：

- **IRSTD-1k 的暗弱目标像素值是 64 不是 255**。掩膜用 `>0` 判定（`read_mask`），
  不能先 `/255` 再 `>0.5`，否则 64 会被当背景丢掉目标。
- **NUAA 的 `Misc_111` 图像 220×325、掩膜 400×592**（427 张里仅此 1 张）。
  缩放比例一致，用最近邻把掩膜拉到图像尺寸并打一行 warning，不中断训练。

**尺寸策略：不 resize。** 512 的 IRSTD、240×320 的 NUAA、256 的 NUDT 都按原始分辨率进网络。
只做一件事：pad 到 32 的倍数（4 次下采样 + 1/16 网格要能整除），pad 区用 `valid` 掩膜标出，
**loss 与所有指标只在 valid 区里算**。原图直送时默认开 `--bucket`：按 (H,W)/64 分桶拼批，
把一批内的无效 pad 从约 60% 压到 15% 以内。

`--crop 384` 只作调试/极限提速：它把视野从 512 缩到 384，等于换了输入分布，论文主结果不要用。

## 3. 跑之前先自检（30 秒）

```bash
python In_model_daw.py --test                 # Haar 往返 / 形状 / 参数量 / 512 单步耗时
python In_model_daw.py --params               # 只打印 lite 与 aligned 的参数量
python In_dataset.py --dataset IRSTD-1k --n 3 # 一个 batch 的形状与目标像素统计
python In_bench.py --only module --ch 64      # 下采样双分支 vs 单分支、上采样三档
```

`[1] Haar 往返重构最大误差` 应约 1e-7；变成 0.5 或 2.0 说明小波归一化系数被改坏了。

## 4. 训练

**没有验证集**：只有 `train` 和 `test`。训练轮只打训练指标；每 `--test_every`（默认 50）轮和最后一轮，
才用当前权重在 test 上评一次，并做阈值扫描拿 Fa@Pd0.9。

```bash
# 正式训练：IRSTD-1k 原图 512 直送，aligned（默认宽度，5.19 M）
python In_train_daw.py --datasets IRSTD-1k --width aligned --batch 8 --epochs 200 --tag irstd_aligned

# NUDT-SIRST（256 原图），显存/时间宽松
python In_train_daw.py --datasets NUDT-SIRST --width aligned --batch 4 --epochs 200

# 三个数据集一起训（各自原始尺寸，靠分桶拼批）
python In_train_daw.py --datasets IRSTD-1k,NUAA-SIRST,NUDT-SIRST --batch 4 --epochs 150

# 断点续训（改总轮数会自动重建余弦调度，lr 不会卡在 0）
python In_train_daw.py --datasets IRSTD-1k --resume runs/irstd_aligned/last.pt --epochs 250

# 只跑 20 步，验证链路
python In_train_daw.py --datasets IRSTD-1k --width lite --batch 2 --epochs 1 --max_steps 20

# 深监督退火：后 2/3 训练把粗档权重压到 0
python In_train_daw.py --datasets IRSTD-1k --ms_anneal cos --ms_anneal_pow 1.0
```

日志（`runs/<tag>/log.csv`，同时打到终端）：

```
[ 50] train 1.4119 | main 0.4494 | deep 0.8574 | IoU 0.685 | nIoU 0.685 | lr 8.5e-04 |
      TEST IoU 0.6568 | nIoU 0.6708 | Pd 0.9461 | Fa 85.6 ppm | Fa@Pd0.9 32.6 ppm @thr=0.99 | 248s
```

两个口径别混：训练轮那对 `IoU/nIoU` 是 `model.train()` + 增广 + 批统计下的数，只用来判断有没有在学；
里程碑轮的 `TEST ...` 才是 `model.eval()` + 无增广的 test 划分。

**报数纪律**：`best_test_iou.pt` 是按测试集挑的，有选择偏差。论文数字用固定轮次的 `last.pt`
（SCTransNet 就是跑满固定 epoch 取末轮）。

产物（`runs/<tag>/`）：`config.json`、`log.csv`、`history.json`、`sweep_last.json`、
`last.pt`（每轮覆盖，报数用它）、`best_test_iou.pt`（只当回滚点）。

关键参数：`--ablate`（A1–A10）、`--width`/`--width_list`、`--crop`、`--bucket/--no_bucket`、
`--test_every`、`--ms_w`、`--ms_anneal`、`--ms_fuse`、`--no_deep`、`--xa_v`、
`--attn_dim/--attn_heads/--win/--attn_budget`。完整表见 `使用说明.md` §6.2。

### 4.1 两个数值护栏

- `In_loss.py` 把 Tversky 的 `(1 − tv)` 夹了下限 `1e-3`（详见 §15 的 NaN 事故）。
- `train_one_epoch` 检查梯度范数是否有限，非有限就丢 batch 不 step；存盘前再查权重，
  含 NaN 就不覆盖 `last.pt` 并终止。

## 5. 测试 / 推理

```bash
# test 划分评估：写 metrics_test.json + sweep_test.csv
python In_test_daw.py --ckpt runs/<tag>/last.pt --datasets IRSTD-1k

# 同时存 prob / pred / overlay（GT 绿、预测红、重叠黄）
python In_test_daw.py --ckpt runs/<tag>/last.pt --datasets IRSTD-1k --save_dir pred/IRSTD

# 多数据集 / 换阈值
python In_test_daw.py --ckpt runs/<tag>/last.pt --datasets IRSTD-1k,NUDT-SIRST,NUAA-SIRST
python In_test_daw.py --ckpt runs/<tag>/last.pt --datasets NUAA-SIRST --thr 0.7

# 单张图 / 一个目录（不需要 split）
python In_test_daw.py --ckpt runs/<tag>/last.pt --image some.png --dataset_for_image IRSTD-1k --save_dir out
python In_test_daw.py --ckpt runs/<tag>/last.pt --image ./imgs/ --dataset_for_image IRSTD-1k
```

checkpoint 里带 `cfg`，`load_model` 按它重建结构，**不用手动指定 --width**。

## 6. 结构

![前向数据流](vis_arch/架构图1_前向数据流.png)

![模块内部](vis_arch/架构图2_模块内部.png)

| 阶段 | 算子 | 输出（512 输入，aligned） |
|---|---|---|
| 输入 | 单通道灰度 [0,1] | 1×512×512 |
| 先验 | `local_contrast_prior`（零参数，j=3,5,7 取 max） | 1×512×512 |
| Stem | Conv3×3(1→48) → CA → 2×MSBlock → CA，× (1 + tanh δ0(2P−1)) | s0: 48×512×512 |
| E1 | `WaveletDown(48→96)` → 2×MSBlock → CA，× (1 + tanh δ1·↓2(2P−1)) | e1: 96×256×256 |
| E2 | `WaveletDown(96→192)` → DW3×3+DW5×5 → CA | e2: 192×128×128 |
| E3 | `WaveletDown(192→384)` → `ASPPLite(1,2,4)` → CA | e3: 384×64×64 |
| B | `WaveletDown(384→768)` → SSA（1024 token → 整图注意力） | b: 768×32×32 |
| memory | m1/m2/m3 = SSA(e1/e2/e3)，窗口 8×8 | 同尺度 |
| D3 | `UpDual(768→384)` → XATTN(up3,m3) → e3+up3+att3 → conv → CA | d3: 384×64×64 |
| D2 | `UpDual(384→192)` → 用 d3 门控 e2 → XATTN(up2,m2) → 相加 → conv → CA | d2: 192×128×128 |
| D1 | `UpDual(192→96)` → 用 d2 门控 e1 → XATTN(up1,m1) → 相加 → conv → CA | d1: 96×256×256 |
| D0 | `UpDual(96→48)` → 与 s0 拼接 → 1×1 → DW3×3+1×1 → CA | d0: 48×512×512 |
| 头 | 四个 `Conv1×1(→2)`，softmax 取前景、插值回原尺寸 | 1/8、1/4、1/2、1/1 |

参数量分布很不均：`down4`(384→768) 占 34.3%、`up3` 占 20.0%，1/16 上下吃掉一半以上；四个头合计 <0.1%。

### 6.1 每个新模块都「开局恒等」

正像素只占 0.03%–0.07%，新模块开局若搅乱特征，训练前期会被背景淹没、直接塌成"全阴性"。
所以：`ChannelAttention.fc2` 零初始化（gate = 2σ(0) = 1）、`WaveletDown.hproj` 零初始化、
`delta0/delta1` = 0、`guide3/guide2` 零初始化、`ChanFuse2.fc2` 零初始化（权重 = softmax(prior)）、
预测头 bias = [+2.3, −2.3]（开局 p1 ≈ 1%）。
例外是 `gam3/gam2 = 0.5`：γ=0 会把 W_guide 的梯度整体乘没，0.5 既保证开局恒等又让第一步就有梯度。

### 6.2 v2 相对上一版的六处改动（全部零初始化开局等价）

| 编号 | 改动 | 解决什么 |
|---|---|---|
| ① | `WaveletDown` 高通回注 `y_w = W_l(LL⊙(1+tanhβ·E)) + W_h[LH;HL;HH]` | 2 px 目标在 1/4 层只剩直流，边缘能量满幅却以前被丢掉 |
| ② | 下采样卷积核 3→4（k=4,s=2 覆盖全部 4 个相位） | 2 px 目标骑在两个输出交界被切半 |
| ③ | bottleneck 重新加 SSA（32×32=1024 → 整图） | 窗口注意力看不到云边、海岸线这类结构化背景 |
| ④ | 粗门控细 skip：`e_i ← e_i ⊙ (1 + tanh γ·↑σ(Conv(d_{i+1})))` | 粗层给 ROI，细 skip 在 ROI 内被放大 |
| ⑤ | 全分辨率先验调制 P（只作用于 s0、e1） | 1 px 目标在任何下采样前是满幅的 |
| ⑥ | 1/8 档 GT 改 `MaxPool8 + 3×3 高斯` | 3–6 px 目标在 1/8 网格上是亚像素，监督退化成噪声 |

### 6.3 LL 到底会不会削峰（实测，64×64、背景 0.10、目标 0.90 的圆盘）

| 目标直径 | 原图对比度 | LL 对比度 | 相对 |
|---|---|---|---|
| 5 px | 0.80 | 1.60 | ×2，完全不掉（窗内 4 个目标像素） |
| 3 px | 0.80 | 1.60 | ×2 |
| 2 px | 0.80 | 1.20 | ×1.5 |

LL 是 2×2 均值 ×2（正交性带来的能量守恒），所以 1/2、1/4 层可以直接用 LL；
只有 2 px 级目标要靠卷积分支兜底——这就是 `ChanFuse2` 在浅层把 prior 压向卷积的原因。

## 7. 损失（`In_loss.DAWUNetLoss`）

```
L = 1.0·Tversky(1/1 头) + 1.0·Focal(1/1 头)
  + Σ w_i·s·L_i,  w = (0.25, 0.50, 0.75), i ∈ {1/8, 1/4, 1/2}
  + 0.1·[BCE + Dice](am3, am2)
```

- **Tversky 逐图**（α=0.6 压 FP、β=0.4 保 FN、γ=0.75）：`pos_weight` 是全局标量，调到 20 会塌成全阴性、
  调到 2000 假阳性爆炸；真正需要的是「每张图内部重新配平」。
- **Focal 类别归一化**（γ=2，w_neg=0.5）：正负两项各按自己的像素数归一化，一张 9 个目标像素的图
  与一张 500 像素的图权重相同。旧版 `focal * target` 让负样本梯度恒为 0，背景杂波全变假阳性。
- **1/8 档只给 focal**，GT 换成 `presence_target`（MaxPool8 + 高斯）：该档只回答「这一格附近有没有目标」。
  给它全权重 Tversky，梯度会变成"把概率抹成一片"，实测卡在 0.94 降不下去。
- **门监督**：`am3/am2` 用 BCE + Dice 对着降采样 GT 监督（Dice 是因为门图很稀疏，纯 BCE 会退化成全 0）。

## 8. 指标口径

| 指标 | 定义 | 为什么这么定 |
|---|---|---|
| IoU | 逐图 IoU 后取平均 | 小目标天然偏低，0.3 已属可用 |
| nIoU | 逐目标 IoU 后取平均（每个 GT 连通域取与所有预测连通域的最大 IoU） | 不被大目标/多目标图稀释 |
| Pd | 逐图按连通域：任一连通域与某个 GT 重叠即算检出 | 与 BasicIRSTD 一致 |
| Fa | 全局假阳性像素 / 全局背景像素，ppm | 逐图平均会让小图主导 |
| **Fa@Pd0.9** | 阈值 0.05–0.95（步长 0.05）加 0.96–0.99 细扫，取 Pd≥0.9 时 Fa 最小的那一档 | 论文主指标，单点阈值会骗人；实际最优阈值常在 0.99 |

不报像素级 AUC：正像素 0.029%–0.066%，AUC 恒 >0.99，没有区分度。

## 9. 消融档位（`--ablate`）

| 档 | msblock | dsconv | ca | spa | xattn | up_mode | 说明 |
|---|---|---|---|---|---|---|---|
| A1 | ✗ | ✗ | ✗ | ✗ | ✗ | bilinear | 最朴素 U 形参照 |
| A2 / A3 | ✗ | ✗ | ✗ | ✗ | ✗ | bilinear | **与 A1 等价**（旧档位的 WCH 门已删，键保留） |
| A4 | ✓ | ✗ | ✗ | ✗ | ✗ | bilinear | 浅层换多半径 MSBlock |
| A5 | ✓ | ✓ | ✗ | ✗ | ✗ | bilinear | 下采样换 stride-2 depthwise（保峰值） |
| A6 | ✓ | ✓ | ✗ | ✗ | ✗ | bilinear | **与 A5 等价**（旧 WTConv 档） |
| A7 | ✓ | ✓ | ✓ | ✗ | ✗ | bilinear | 加 9 处通道注意力 |
| A8 | ✓ | ✓ | ✓ | ✓ | ✗ | bilinear | 编码器出 memory，解码器仍拼接 |
| A9 | ✓ | ✓ | ✓ | ✓ | ✓ | bilinear | 加交叉注意力 |
| A10 | ✓ | ✓ | ✓ | ✓ | ✓ | haar | 完整模型（默认） |

论文消融表按 A1→A4→A5→A7→A8→A9→A10 走。**A2/A3/A6 不要再进表**——它们与相邻档参数完全相同，
跑出来的差异只来自随机种子。

另有两条与结构无关的开关：`--xa_v query|memory`（交叉注意力 V 的来源）、
`--ms_fuse`（四档 logit 域融合，默认关）。`--up_mode deconv|bilinear` 可单独退化上采样。

## 10. 模块贡献探针（`In_probe.py`）

```bash
python In_probe.py --ckpt runs/<tag>/last.pt --datasets IRSTD-1k --mode all
python In_probe.py --ckpt runs/<tag>/last.pt --datasets NUDT-SIRST --probes ca_off,ssa_off --n 120
```

| 模式 | 做法 | 怎么看 |
|---|---|---|
| `drop` | 把模块临时换成恒等/单分支，重算 IoU/nIoU/Pd/Fa | ΔIoU 越负越重要；≈0 说明该模块在当前权重下休眠 |
| `grad` | 一次 backward，统计各顶层模块梯度平方和占比 | 占比高 = 训练时一直在被推 |
| `stat` | hook 记录每层输出的幅值、`‖out−in‖/‖in‖` | ≈0 说明近似恒等搬运，饱和说明在输出常数 |

可用探针（8 个）：`ca_off`、`aspp_off`（只关 1/8 的 ASPPLite）、`down_wave_off`、`down_conv_off`、`up_wave_off`、`up_conv_off`、`ssa_off`、`xattn_att0`（交叉注意力输出置零，只剩 e+up）。
三个数字要一起看：loss 降多少会被尺度骗（1/8 档正式权重只有 0.25，但它的 Tversky 值长期卡在 0.94）。

## 11. 可视化

```bash
# 结构图（与代码一致的两张）
python In_vis_arch.py

# 多尺度预测：原图 / 1/8 / 1/4 / 1/2 / 1/1 / 最终图 / GT
python In_vis_ms.py --ckpt runs/<tag>/last.pt --datasets IRSTD-1k --n 6 --has_target --sheet ms.png

# 四联对比：--mid 可选 prob / prior / attn / gate / energy / rarity
python In_vis_compare.py --ckpt runs/<tag>/last.pt --datasets IRSTD-1k --n 8 --has_target --mid prior
```

`--mid` 六种取值都取自当前模型或原图：`prob` = 前景概率、`prior` = `local_contrast_prior()` 的 P 图、
`attn` = 1/8 层交叉注意力 `am3`、`gate` = `gate_head3(am3)`（sigmoid 后）、
`energy` = 输入图的 1/2 层 Haar 高频能量、`rarity` = `attn` 的兼容别名（同一张 1/8 交叉注意力图）。

`In_vis_prior.py` / `In_vis_wch.py` 仍可用，但它们分析的是**已移出网络的 WCH**，只作历史对照；
`In_vis_arch_hf.py` 画的是一个未实现的设想方案。

## 12. 参数与速度（本机实测：M5 Pro / MPS / batch=4）

| 项 | 数值 |
|---|---|
| 参数量 lite / aligned | **2.48 M** / **5.19 M** |
| aligned 单步 512（前+反+AdamW） | 1196 ms（3.35 img/s）；纯前向 389 ms |
| aligned 单步 384 / 256 | 689 ms / 316 ms |
| lite 单步 512 | 834 ms（4.79 img/s）；纯前向 260 ms |
| batch4@512 显存 | aligned 85 MB / lite 51 MB（MPS 建议上限 53 GB） |
| 下采样 256×256, 64→128 ch | WaveletDown 17.6 ms（前+反）vs DSConv k=4 3.95 ms vs maxpool+1×1 3.97 ms |
| 上采样 32→64, 128→64 ch | haar 2.95 ms / deconv 1.74 ms / bilinear 0.99 ms |
| WTConv（已不在网络）vs depthwise 7×7 | 1/8：前向 4.6×、反向 2.4× 慢（FLOPs 只有 1/10） |

复现：`python In_bench.py --only model --width aligned --batch 4`。
IRSTD-1k batch 8 实测约 240–250 s/epoch（训练中，见 `runs/A10_aligned_IRSTD-1k_cfull_b8_s42/log.csv`）。

## 13. 结构不变量（改代码别碰）

1. **1/1、1/2 只做保峰值操作**：小核、小 dilation、无池化、无低频加权。
2. **下采样停在 1/16**：5–6 px 目标到 1/16 只剩 0.4 px，再下一层没有像素意义。
3. **注意力只以加法残差进入，原始 skip 永远是载体**；1/1 不做空间注意力。
4. **dilation 硬上限 r ≤ d_s/2**：1/1 最多 3（stem 用 (3,1)、(3,2)、(5,1)）、1/2 最多 2、1/4 只能 1。
5. **窗口注意力预算 1024 token**：超过就切 8×8 窗；1/16 的 32×32 刚好走整图。
6. **粗门控只作用于 skip，不替换 skip**；门是乘性、中心化的（σ(0)=0.5 → 门=1）。
7. **GA 合成用固定正交 Haar 核**（`requires_grad=False`）：结构上不可能产生棋盘格。

## 14. 故障排查

| 现象 | 先看这里 |
|---|---|
| 训练 loss 不降 / 一直 0.69 附近 | `python In_dataset.py --n 3`，看目标像素数是不是 0 |
| Pd 一直是 1.0 且 Fa 1e6 ppm | 输出全正（未训练或 lr 太大），看 `sweep_last.json` 的 0.05 档 |
| Fa@Pd0.9 = N/A | 没有任何阈值达到 Pd≥0.9，看 `log.csv` 的 pd 列 |
| MPS 报算子不支持 | `PYTORCH_ENABLE_MPS_FALLBACK=1 python ...`（回落 CPU，变慢） |
| 想省显存 | 没用：batch4@512 只占 85 MB。要快就 `--crop` 或 `--width lite` |
| 输入尺寸报错 | H、W 必须是 16 的倍数；数据层已 pad 到 32 |
| 训练到某轮 `train nan` | 已修（TV_FLOOR + 梯度护栏），见 §15 |
| `invalid value encountered in cast` | 同一件事的下游反应：概率里有 NaN；`SegEvaluator` 会先 `nan_to_num` 再转 uint8 |
| 训练被 bad batch 搞塌 | `--resume runs/<tag>/best_test_iou.pt` 回退；`last.pt` 不会被 NaN 覆盖 |
| `ImportError: WaveletUp` / `list_images` | 那是 11 月中的旧脚本，已在 2026-12-01 修好；若仍出现说明文件被回滚了 |

## 15. 一次真实的 NaN 事故（已修复，值得写进论文附录）

NUDT-SIRST 原图直送、batch 4、A10 lite：第 22–29 轮稳定在 IoU 0.79–0.81、Fa@Pd0.9 40–80 ppm，
**第 30 轮 loss 直接变 nan，283 个参数全部变 nan，之后每轮都是 nan**。

根因在损失，不在网络：

```
tv = (tp + s) / (tp + α·fp + β·fn + s),   loss = (1 - tv)^γ,   γ = 0.75
```

某张图整图无目标、网络又把全图 p 压到 ~1e-16 时，`fp` 被平滑项淹没，`tv` 在 fp32 里正好等于 1.0
→ `(1-tv)=0` → 反传 `γ·0^(γ-1)=inf`，再乘 `dtv≈0` 就是 `inf×0=NaN`。
**损失值是有限的（0.0000），只有梯度是 NaN**，日志上看不到征兆；而 `clip_grad_norm_` 一拿到
NaN 的 total_norm，`coef = clip/nan = nan`，会把全部参数一次乘成 NaN。

修复两层：`In_loss.py` 给 `(1-tv)` 夹 `TV_FLOOR=1e-3`（tv≥0.999 的图损失恒 0、梯度被 clamp 断掉），
focal 的 `p^γ` 改成 `exp(γ·log p)` 避免 subnormal 溢出；`In_train_daw.py` 检查梯度范数与权重有限性，
非有限就丢 batch / 不覆盖 `last.pt`。验证：固定空目标、logit gap 从 5 扫到 300，修前 gap≥35 必出 NaN，
修后 10 组全绿；再人工注入两种坏 batch，护栏各丢 1 个、权重保持有限。

## 16. 与文献的边界（写论文必须写清）

- **WTConv**（Finder et al., ECCV 2024）：试过，**已从网络移除**。它做全局感受野的主干替换，
  在 MPS 上串行小算子开销压过收益（§12 的表）。代码保留类只为复现旧实验。
- **空间自注意力**（Swin / ViT）：本文 SSA 是**窗口化**多头自注意力（8×8 token 窗），
  512 输入在 1/2 层是 65536 token，全注意力不可行；token ≤ 1024（1/16）时自动走全局。
  不做位置编码（变尺寸输入下 PE 要插值，会毁掉 5 px 目标的绝对位置）。
- **跨层 skip / 交叉注意力**（TransUNet / UCTransNet-CCT / Attention Gate）：XATTN 的 K/V 来自
  **同尺度**编码 memory（不是跨层拼接），且**原始 skip 始终是载体**，注意力只做加法残差
  ——加权平均会削掉 5 px 目标的峰值，这点和 attention gate 不同。
- **通道注意力**（SE / CBAM-channel）：9 处 CA 保留，空间注意力不替代通道注意力。
- **小波上采样**：固定 Haar 合成核（k=s=2、正交、不训练），结构性无棋盘，且保住 5 px 峰值；
  双线性分支负责放准边界。
- **零参数先验**：`local_contrast_prior` 只做「比周围亮多少」的局部对比，不含学习参数，
  与 WCH（学习门 + noisy-OR）是两代方案，别混着写。

## 17. 结构演进（按时间，含被回退的改动）

| 时间 | 改动 | 结果 |
|---|---|---|
| 11-21 | 初版：WCH 先验 + WTConv + AttentionUNet 底座 | 32.5 M，可跑 |
| 11-22 | 删 DSRA/CSFA（实测输出 one-hot / γ≈0），换 SSA + XATTN；下采样/上采样换双分支 | 结构定型 |
| 11-22 | 删 1/16 的 `b_aspp` + `b_ca`（probe：ΔIoU 0.0000，省 74 万参数） | 变轻 |
| 11-23 | 删 1/16 SSA 与 1/16 预测头（m4 从未当过 K/V） | 只剩三档深监督 |
| 11-26 | WCH 移出网络（改零参数 P 内部计算）；WTConv 删除；MSBlock/dsconv 定型 | 结构收敛 |
| 11-30 | v2：高通回注、k=4、**1/16 SSA 重新加回**（v2③）、粗门控细 skip、全分辨率先验调制、1/8 GT 改 MaxPool8 | lite 2.48 M / aligned 5.19 M |

**注意 §17 那条「删 1/16 SSA」后来被 v2③ 回退了**：1/16 的 32×32=1024 token 刚好在预算内，
可以走整图注意力，用来补窗口注意力看不到的结构化背景；而且它现在只服务于 `up3`，不再产 memory。
删掉 1/16 预测头这件事没有回退。

## 18. 遗留与已知问题

- `vis_arch/arch_pipeline.png` 是 11-22 的 lite 1.82 M 旧图，已被 `架构图1_前向数据流.png` / `架构图2_模块内部.png` 取代，未删除，仅留档。
- `In_bench.py` 的 WTConv 部分测的是**不在网络里**的类，留着是因为它是"为什么删 WTConv"的证据。
- `In_loss.py` 的 `w_prior`、`In_train_daw.py` 的 `--w_deep` 是历史参数，空转，不报错。
- 三个数据集一起训时 `--bucket` 必须开（默认开），否则 512 与 224×352 同批会有 60% 无效 pad。
- 测试脚本的阈值扫描把 0.96–0.99 加了两次，`sweep_test.csv` 末尾 4 行重复，不影响 Fa@Pd0.9。
