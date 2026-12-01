# TinyObj · DAW-UNet

A wavelet–dual-attention U-shaped network for infrared small-target (5–6 px) segmentation.
**This document is aligned line by line with `In_model_daw.py` (v2)**; the fuller manual — per-module derivations,
every argument, and all visualization scripts — is in **`使用说明.md`** (or `使用说明.html`, self-contained and print-ready).

**In one sentence**: the network takes a single-channel grayscale image; the prior P is computed *inside*
`forward()` by a zero-parameter operator, not fed as a second input.
Four downsampling stages stop at 1/16; every down/up stage is a dual branch of "plain convolution + Haar wavelet"
fused by channel attention. Each encoder level emits a spatial-self-attention memory, which the decoder brings to
the same scale via cross-attention, and **the raw skip is always the carrier of the features**.
Four heads (1/8, 1/4, 1/2, 1/1) each produce a map, and **only the 1/1 head is the final output**; the other three
serve deep supervision only.

## 0. Version status

`README` (this file), `使用说明.md`, `train_config.json` and `splits_std/README.md` were rewritten against the code on 2026-12-01.
`DAW-UNet网络设计.html` is the 11-21 design draft; **a version notice has been added at its top**. It keeps the design
rationale and derivations, but the architecture follows the code.

Symbols that still exist in the code but are **not part of the network** (do not be misled while reading):

| Symbol | Status |
|---|---|
| `WCH` class | Kept, but `DAWUNet` never instantiates it; `In_vis_wch.py` / `In_vis_prior.py` use it for historical analysis |
| `WTConv2d` / `WTBlock` | Kept but unused; `In_model_daw.py --test` still self-checks them |
| `wtconv` / `wt_level` / `wch*` / `learn_lambda` / `token_cap` | Accepted as constructor arguments, **affecting no layer** |
| `dsra` / `csfa` | Not inert: backward-compatible aliases, `dsra→spa`, `csfa→xattn` (passing `False` really disables the module) |
| `loss(w_prior=…)` | The model does not output `prior`, so this term never fires |
| `loss(w_deep=…)` | The total deep-supervision weight is set by `ms_w`; this argument takes no part |

## File map

| File | Purpose | Notes |
|---|---|---|
| `In_model_daw.py` | All network modules + `build_model` + self-test | Main file, see §6 |
| `In_loss.py` | Per-image Tversky + class-normalized focal + presence GT + gate supervision | No CLI |
| `In_dataset.py` | Dataset, pad-collate, size-bucketed sampler | `--n 3` self-check |
| `In_train_daw.py` | Training: AdamW + cosine + test-set evaluation every `--test_every` epochs + threshold sweep | No val |
| `In_test_daw.py` | Evaluation / single image / directory inference | Writes `metrics_test.json`, `sweep_test.csv` |
| `In_utils.py` | Device, image/mask readers, `SegEvaluator`, json helpers | — |
| `In_bench.py` | Module-level benchmarks: WaveletDown vs single-branch downsampling, three UpDual modes, WTConv historical comparison | See §12 |
| `In_probe.py` | Module-contribution probes: drop / grad / stat evidence | Needs matplotlib |
| `In_vis_arch.py` | **Draws the two current architecture figures** (data flow / module internals) | `--which flow/modules` |
| `In_vis_ms.py` | Multi-scale prediction sheet: image / 1/8 / 1/4 / 1/2 / 1/1 / final map / GT | — |
| `In_vis_compare.py` | Four-panel comparison: image / prob·prior·attn·gate·energy / prediction / GT | — |
| `In_vis_prior.py` | Visualization and zero-cost evaluation of the three WCH gates | **Historical analysis**: WCH is no longer in the network |
| `In_vis_wch.py` | Haar sub-band + WCH pipeline breakdown | Same as above |
| `In_vis_arch_hf.py` | Concept drawing for "wavelets as high-frequency evidence only" | **Not implemented**, design figure only |
| `make_splits_std.py` | Generates `splits_std/` (public BasicIRSTD splits) | Main entry point |
| `make_splits.py` | Old self-made split script | **Deprecated**, forwards to the script above |
| `requirements.txt` | Dependencies + measured throughput + platform pitfalls | Includes matplotlib |
| `vis_arch/架构图1_前向数据流.png` | Data-flow figure for §6 | Produced by `In_vis_arch.py` |
| `vis_arch/架构图2_模块内部.png` | Module-internals figure for §6 | Same |
| `vis_arch/DAW-UNet_v2_*.png` | v2 architecture figures drawn on 11-30 | Largely consistent with current code, kept for the record |
| `vis_arch/arch_pipeline.png` | Old lite 1.82 M pipeline figure from 11-22 | **Obsolete**, kept only as an archive, no longer referenced by any document |

## 1. Environment

```bash
cd /Users/alfredma/Desktop/TinyObj
python3 -m venv .venv                 # native arm64 only (platform.machine() == arm64)
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt       # includes matplotlib (needed by the plotting scripts)
python -c "import torch; print(torch.__version__, torch.backends.mps.is_available())"
# Expected: 2.15.0 True
```

## 2. Data

```
datasets/<dataset>/images/<stem>.png        # 8-bit grayscale or false color; converted to grayscale
datasets/<dataset>/masks/<stem>.png         # IRSTD-1k / NUDT-SIRST
datasets/<dataset>/masks/<stem>_pixels0.png # NUAA-SIRST (four naming conventions are auto-detected)
splits_std/<dataset>/{train,test}.txt       # one stem per line
```

Splits are generated by `make_splits_std.py` from the public BasicIRSTD indices (the same protocol as SCTransNet):
IRSTD-1k **800/201**, NUAA-SIRST **213/214**, NUDT-SIRST **663/664**.
**Only train / test are read by the code**; `val.txt` (10% of train) exists solely for your own curves, and
`In_train_daw.py` never reads it.

Two data traps, already handled in the code:

- **Dim targets in IRSTD-1k have pixel value 64, not 255.** Masks are thresholded with `>0` (`read_mask`);
  dividing by 255 and then testing `>0.5` would classify 64 as background and drop the target.
- **NUAA `Misc_111` has a 220×325 image but a 400×592 mask** (1 of 427 images). The scale factors match, so the mask
  is resized to the image size with nearest-neighbour interpolation and a single warning is printed; training is not interrupted.

**Size policy: no resize.** IRSTD at 512, NUAA at 240×320 and NUDT at 256 all enter the network at native resolution.
Only one operation is applied: padding to a multiple of 32 (four downsampling stages plus the 1/16 grid must divide
evenly), with the padded area flagged by a `valid` mask, and **loss and every metric computed on valid pixels only**.
With native-resolution input, `--bucket` is on by default: images are bucketed by (H, W)/64, which cuts invalid
padding within a batch from roughly 60% to under 15%.

`--crop 384` is for debugging or extreme speed only: it shrinks the field of view from 512 to 384, i.e. changes the
input distribution, so do not use it for the main results in the paper.

## 3. Self-check before anything else (30 s)

```bash
python In_model_daw.py --test                 # Haar round trip / shapes / parameter count / 512 step time
python In_model_daw.py --params               # print parameter counts for lite and aligned only
python In_dataset.py --dataset IRSTD-1k --n 3 # one batch: shapes and target-pixel statistics
python In_bench.py --only module --ch 64      # dual-branch vs single-branch downsampling, three upsampling modes
```

`[1] Haar round-trip max error` should be about 1e-7; a value of 0.5 or 2.0 means the wavelet normalization
coefficients have been corrupted.

## 4. Training

**There is no validation set**: only `train` and `test`. Training epochs log training metrics only; every
`--test_every` epochs (default 50) and on the last epoch, the current weights are evaluated once on test, together
with a threshold sweep for Fa@Pd0.9.

```bash
# Main run: IRSTD-1k, native 512, aligned (default width, 5.19 M)
python In_train_daw.py --datasets IRSTD-1k --width aligned --batch 8 --epochs 200 --tag irstd_aligned

# NUDT-SIRST (native 256), comfortable in memory/time
python In_train_daw.py --datasets NUDT-SIRST --width aligned --batch 4 --epochs 200

# All three datasets jointly (native sizes, batched by bucketing)
python In_train_daw.py --datasets IRSTD-1k,NUAA-SIRST,NUDT-SIRST --batch 4 --epochs 150

# Resume (changing the total epoch count rebuilds the cosine schedule, so lr does not stick at 0)
python In_train_daw.py --datasets IRSTD-1k --resume runs/irstd_aligned/last.pt --epochs 250

# 20 steps only, to verify the pipeline
python In_train_daw.py --datasets IRSTD-1k --width lite --batch 2 --epochs 1 --max_steps 20

# Deep-supervision annealing: drive the coarse-level weights to 0 over the last 2/3 of training
python In_train_daw.py --datasets IRSTD-1k --ms_anneal cos --ms_anneal_pow 1.0
```

Log (`runs/<tag>/log.csv`, also printed to the terminal):

```
[ 50] train 1.4119 | main 0.4494 | deep 0.8574 | IoU 0.685 | nIoU 0.685 | lr 8.5e-04 |
      TEST IoU 0.6568 | nIoU 0.6708 | Pd 0.9461 | Fa 85.6 ppm | Fa@Pd0.9 32.6 ppm @thr=0.99 | 248s
```

Do not mix the two protocols: the `IoU/nIoU` on training epochs come from `model.train()` with augmentation and
batch-level statistics, and only tell you whether the model is learning; the `TEST ...` on milestone epochs are
`model.eval()` without augmentation on the test split.

**Reporting discipline**: `best_test_iou.pt` is selected on the test set and therefore biased. Paper numbers must
come from a fixed-epoch `last.pt` (SCTransNet reports the final epoch after a fixed number of epochs).

Artifacts (`runs/<tag>/`): `config.json`, `log.csv`, `history.json`, `sweep_last.json`,
`last.pt` (overwritten every epoch, use this for reporting), `best_test_iou.pt` (rollback point only).

Key arguments: `--ablate` (A1–A10), `--width`/`--width_list`, `--crop`, `--bucket/--no_bucket`,
`--test_every`, `--ms_w`, `--ms_anneal`, `--ms_fuse`, `--no_deep`, `--xa_v`,
`--attn_dim/--attn_heads/--win/--attn_budget`. Full table in `使用说明.md` §6.2.

### 4.1 Two numerical guard rails

- `In_loss.py` clamps the Tversky term `(1 − tv)` from below at `1e-3` (see the NaN incident in §15).
- `train_one_epoch` checks that the gradient norm is finite and drops the batch without stepping if it is not; weights
  are checked again before saving, and `last.pt` is not overwritten if they contain NaN — training terminates instead.

## 5. Test / inference

```bash
# Evaluate on the test split: writes metrics_test.json + sweep_test.csv
python In_test_daw.py --ckpt runs/<tag>/last.pt --datasets IRSTD-1k

# Also save prob / pred / overlay (GT green, prediction red, overlap yellow)
python In_test_daw.py --ckpt runs/<tag>/last.pt --datasets IRSTD-1k --save_dir pred/IRSTD

# Multiple datasets / different threshold
python In_test_daw.py --ckpt runs/<tag>/last.pt --datasets IRSTD-1k,NUDT-SIRST,NUAA-SIRST
python In_test_daw.py --ckpt runs/<tag>/last.pt --datasets NUAA-SIRST --thr 0.7

# Single image / a whole directory (no split needed)
python In_test_daw.py --ckpt runs/<tag>/last.pt --image some.png --dataset_for_image IRSTD-1k --save_dir out
python In_test_daw.py --ckpt runs/<tag>/last.pt --image ./imgs/ --dataset_for_image IRSTD-1k
```

The checkpoint stores `cfg`, and `load_model` rebuilds the architecture from it, so **you never pass `--width` by hand**.

## 6. Architecture

![Forward data flow](vis_arch/架构图1_前向数据流.png)

![Module internals](vis_arch/架构图2_模块内部.png)

| Stage | Operators | Output (512 input, aligned) |
|---|---|---|
| Input | Single-channel grayscale [0,1] | 1×512×512 |
| Prior | `local_contrast_prior` (zero-parameter, max over j=3,5,7) | 1×512×512 |
| Stem | Conv3×3(1→48) → CA → 2×MSBlock → CA, × (1 + tanh δ0(2P−1)) | s0: 48×512×512 |
| E1 | `WaveletDown(48→96)` → 2×MSBlock → CA, × (1 + tanh δ1·↓2(2P−1)) | e1: 96×256×256 |
| E2 | `WaveletDown(96→192)` → DW3×3+DW5×5 → CA | e2: 192×128×128 |
| E3 | `WaveletDown(192→384)` → `ASPPLite(1,2,4)` → CA | e3: 384×64×64 |
| B | `WaveletDown(384→768)` → SSA (1024 tokens → global attention) | b: 768×32×32 |
| memory | m1/m2/m3 = SSA(e1/e2/e3), 8×8 windows | same scales |
| D3 | `UpDual(768→384)` → XATTN(up3,m3) → e3+up3+att3 → conv → CA | d3: 384×64×64 |
| D2 | `UpDual(384→192)` → gate e2 with d3 → XATTN(up2,m2) → add → conv → CA | d2: 192×128×128 |
| D1 | `UpDual(192→96)` → gate e1 with d2 → XATTN(up1,m1) → add → conv → CA | d1: 96×256×256 |
| D0 | `UpDual(96→48)` → concat with s0 → 1×1 → DW3×3+1×1 → CA | d0: 48×512×512 |
| Heads | Four `Conv1×1(→2)`, softmax to foreground probability, interpolated back to full size | 1/8, 1/4, 1/2, 1/1 |

The parameter distribution is very uneven: `down4` (384→768) holds 34.3% and `up3` 20.0%, so the 1/16 stage alone
accounts for more than half of all parameters; the four heads together account for less than 0.1%.

### 6.1 Every new module is identity at initialization

Positive pixels are only 0.03%–0.07% of the image; a new module that scrambles features at the start lets the
background dominate in the first epochs and the model collapses to all-negative. Hence:
`ChannelAttention.fc2` zero-initialized (gate = 2σ(0) = 1), `WaveletDown.hproj` zero-initialized,
`delta0/delta1` = 0, `guide3/guide2` zero-initialized, `ChanFuse2.fc2` zero-initialized (weights = softmax(prior)),
head bias = [+2.3, −2.3] (p1 ≈ 1% at the start).
The exception is `gam3/gam2 = 0.5`: γ=0 would multiply the gradient of W_guide by zero, while 0.5 keeps the initial
identity and still allows a gradient on the very first step.

### 6.2 The six v2 changes relative to the previous version (all identity at initialization)

| # | Change | What it solves |
|---|---|---|
| ① | `WaveletDown` reinjects the high-pass term: `y_w = W_l(LL⊙(1+tanhβ·E)) + W_h[LH;HL;HH]` | a 2 px target at 1/4 is pure DC, while its edge energy was previously discarded |
| ② | Downsampling kernel 3→4 (k=4, s=2 covers all four phases) | a 2 px target straddling a boundary is cut in half |
| ③ | SSA restored at the bottleneck (32×32=1024 → global) | windowed attention cannot see structured background such as cloud edges or coastlines |
| ④ | Coarse gating of fine skips: `e_i ← e_i ⊙ (1 + tanh γ·↑σ(Conv(d_{i+1})))` | the coarse level supplies the ROI, the fine skip is amplified inside it |
| ⑤ | Full-resolution prior modulation P (applied to s0 and e1 only) | a 1 px target is still full-amplitude before any downsampling |
| ⑥ | GT for the 1/8 level becomes `MaxPool8 + 3×3 Gaussian` | at 1/8 a 3–6 px target is sub-pixel, so supervision degenerates into noise |

### 6.3 Does LL actually flatten peaks? (measured on a 64×64 disk, background 0.10, target 0.90)

| Target diameter | Contrast in image | Contrast in LL | Ratio |
|---|---|---|---|
| 5 px | 0.80 | 1.60 | ×2, no loss at all (4 target pixels per window) |
| 3 px | 0.80 | 1.60 | ×2 |
| 2 px | 0.80 | 1.20 | ×1.5 |

LL is a 2×2 mean times 2 (energy conservation of the orthogonal transform), so the 1/2 and 1/4 levels can consume LL
directly; only 2 px targets rely on the convolutional branch as a fallback — which is exactly why `ChanFuse2` biases
towards the convolution at shallow levels.

## 7. Loss (`In_loss.DAWUNetLoss`)

```
L = 1.0·Tversky(1/1 head) + 1.0·Focal(1/1 head)
  + Σ w_i·s·L_i,  w = (0.25, 0.50, 0.75), i ∈ {1/8, 1/4, 1/2}
  + 0.1·[BCE + Dice](am3, am2)
```

- **Tversky per image** (α=0.6 suppressing FP, β=0.4 preserving FN, γ=0.75): `pos_weight` is a global scalar —
  raising it to 20 collapses to all-negative, raising it to 2000 blows up false positives. What is actually needed is
  rebalancing *inside each image*.
- **Class-normalized focal** (γ=2, w_neg=0.5): the positive and negative terms are each normalized by their own pixel
  count, so an image with 9 target pixels carries the same weight as one with 500. The old `focal * target` made the
  negative gradient identically zero, and background clutter all turned into false positives.
- **The 1/8 level receives focal only**, with GT replaced by `presence_target` (MaxPool8 + Gaussian): that level only
  answers "is there a target near this cell". Giving it a full-weight Tversky makes the gradient smear the probability
  into a blob; measured, it sticks at 0.94 and will not go lower.
- **Gate supervision**: `am3/am2` are supervised by BCE + Dice against downsampled GT (Dice because gate maps are very
  sparse and plain BCE degenerates to all zeros).

## 8. Metric definitions

| Metric | Definition | Why so |
|---|---|---|
| IoU | Per-image IoU, then averaged | Inherently low for small targets; 0.3 is already usable |
| nIoU | Per-target IoU (each GT component takes its best IoU over all predicted components), then averaged | Not diluted by large or multi-target images |
| Pd | Per image, by connected component: a component overlapping any GT counts as a detection | Matches BasicIRSTD |
| Fa | Global false-positive pixels / global background pixels, in ppm | Per-image averaging would be dominated by small images |
| **Fa@Pd0.9** | Thresholds 0.05–0.95 (step 0.05) plus a fine sweep 0.96–0.99; take the smallest Fa with Pd≥0.9 | Main metric of the paper; a single threshold is misleading, and the optimum often lands at 0.99 |

Pixel-level AUC is not reported: with 0.029%–0.066% positive pixels it is always above 0.99 and has no discriminative power.

## 9. Ablation tiers (`--ablate`)

| Tier | msblock | dsconv | ca | spa | xattn | up_mode | Note |
|---|---|---|---|---|---|---|---|
| A1 | ✗ | ✗ | ✗ | ✗ | ✗ | bilinear | Plainest U-shaped reference |
| A2 / A3 | ✗ | ✗ | ✗ | ✗ | ✗ | bilinear | **Equivalent to A1** (the old WCH gates are gone, keys retained) |
| A4 | ✓ | ✗ | ✗ | ✗ | ✗ | bilinear | Multi-radius MSBlock at shallow levels |
| A5 | ✓ | ✓ | ✗ | ✗ | ✗ | bilinear | Downsampling switches to stride-2 depthwise (peak preserving) |
| A6 | ✓ | ✓ | ✗ | ✗ | ✗ | bilinear | **Equivalent to A5** (the old WTConv tier) |
| A7 | ✓ | ✓ | ✓ | ✗ | ✗ | bilinear | Adds the nine channel attentions |
| A8 | ✓ | ✓ | ✓ | ✓ | ✗ | bilinear | Encoder emits memory, decoder still concatenates |
| A9 | ✓ | ✓ | ✓ | ✓ | ✓ | bilinear | Adds cross-attention |
| A10 | ✓ | ✓ | ✓ | ✓ | ✓ | haar | Full model (default) |

Run the paper's ablation table as A1→A4→A5→A7→A8→A9→A10. **Do not put A2/A3/A6 in the table** — they are exactly
equivalent to their neighbours, so any difference is seed noise.

Two switches unrelated to architecture: `--xa_v query|memory` (source of V in cross-attention) and
`--ms_fuse` (logit-domain fusion of the four levels, off by default). `--up_mode deconv|bilinear` degrades the
upsampling on its own.

## 10. Module-contribution probes (`In_probe.py`)

```bash
python In_probe.py --ckpt runs/<tag>/last.pt --datasets IRSTD-1k --mode all
python In_probe.py --ckpt runs/<tag>/last.pt --datasets NUDT-SIRST --probes ca_off,ssa_off --n 120
```

| Mode | Procedure | How to read it |
|---|---|---|
| `drop` | Temporarily replace a module with identity / a single branch, recompute IoU/nIoU/Pd/Fa | The more negative ΔIoU, the more important the module; ≈0 means it is dormant at the current weights |
| `grad` | One backward pass, then the share of squared gradient norm per top-level module | High share = it is being pushed throughout training |
| `stat` | Hooks record output magnitude and `‖out−in‖/‖in‖` | ≈0 means near-identity transport; saturation means it outputs a constant |

Available probes (8): `ca_off`, `aspp_off` (disables only the 1/8 ASPPLite), `down_wave_off`, `down_conv_off`,
`up_wave_off`, `up_conv_off`, `ssa_off`, `xattn_att0` (zeroes the cross-attention output, leaving e+up only).

Read all three numbers together: how much the loss drops is fooled by scale (the 1/8 level only carries weight 0.25
yet its Tversky has long been stuck at 0.94).

## 11. Visualization

```bash
# Architecture figures (the two consistent with the code)
python In_vis_arch.py

# Multi-scale predictions: image / 1/8 / 1/4 / 1/2 / 1/1 / final map / GT
python In_vis_ms.py --ckpt runs/<tag>/last.pt --datasets IRSTD-1k --n 6 --has_target --sheet ms.png

# Four-panel comparison: --mid accepts prob / prior / attn / gate / energy / rarity
python In_vis_compare.py --ckpt runs/<tag>/last.pt --datasets IRSTD-1k --n 8 --has_target --mid prior
```

All six `--mid` options come from the current model or the input image: `prob` = foreground probability,
`prior` = the P map from `local_contrast_prior()`, `attn` = the 1/8 cross-attention `am3`,
`gate` = `gate_head3(am3)` (after sigmoid), `energy` = Haar high-frequency energy of the input at 1/2,
`rarity` = a compatibility alias for `attn` (the same 1/8 cross-attention map).

`In_vis_prior.py` / `In_vis_wch.py` still run, but they analyse the **WCH that has been removed from the network**
and serve as historical comparisons only; `In_vis_arch_hf.py` draws an unimplemented design proposal.

## 12. Parameters and speed (measured on this machine: M5 Pro / MPS / batch=4)

| Item | Value |
|---|---|
| Parameters, lite / aligned | **2.48 M** / **5.19 M** |
| aligned, one step at 512 (forward+backward+AdamW) | 1196 ms (3.35 img/s); forward only 389 ms |
| aligned, one step at 384 / 256 | 689 ms / 316 ms |
| lite, one step at 512 | 834 ms (4.79 img/s); forward only 260 ms |
| Memory, batch4@512 | aligned 85 MB / lite 51 MB (MPS recommended limit 53 GB) |
| Downsampling 256×256, 64→128 ch | WaveletDown 17.6 ms (fwd+bwd) vs DSConv k=4 3.95 ms vs maxpool+1×1 3.97 ms |
| Upsampling 32→64, 128→64 ch | haar 2.95 ms / deconv 1.74 ms / bilinear 0.99 ms |
| WTConv (not in the network) vs depthwise 7×7 | at 1/8: 4.6× slower forward, 2.4× slower backward (with 1/10 of the FLOPs) |

Reproduce with `python In_bench.py --only model --width aligned --batch 4`.
IRSTD-1k with batch 8 runs at about 240–250 s/epoch (during training; see `runs/A10_aligned_IRSTD-1k_cfull_b8_s42/log.csv`).

## 13. Architectural invariants (do not break these)

1. **1/1 and 1/2 perform peak-preserving operations only**: small kernels, small dilation, no pooling, no low-pass weighting.
2. **Downsampling stops at 1/16**: a 5–6 px target is only 0.4 px at 1/16; one more level has no pixel meaning.
3. **Attention enters only as an additive residual, and the raw skip is always the carrier**; no spatial attention at 1/1.
4. **Hard dilation limit r ≤ d_s/2**: at most 3 at 1/1 (stem uses (3,1), (3,2), (5,1)), 2 at 1/2, only 1 at 1/4.
5. **Windowed-attention budget of 1024 tokens**: beyond that, 8×8 windows are used; 32×32 at 1/16 fits exactly and runs globally.
6. **Coarse gating acts on the skip, never replaces it**; the gate is multiplicative and centred (σ(0)=0.5 → gate = 1).
7. **GA synthesis uses a fixed orthogonal Haar kernel** (`requires_grad=False`): checkerboard artifacts are structurally impossible.

## 14. Troubleshooting

| Symptom | Look here first |
|---|---|
| Loss does not drop / hovers around 0.69 | `python In_dataset.py --n 3`; check whether target pixel counts are 0 |
| Pd stuck at 1.0 with Fa of 1e6 ppm | Output is all-positive (untrained or lr too large); inspect the 0.05 bin of `sweep_last.json` |
| Fa@Pd0.9 = N/A | No threshold reaches Pd≥0.9; check the `pd` column of `log.csv` |
| MPS reports an unsupported operator | `PYTORCH_ENABLE_MPS_FALLBACK=1 python ...` (falls back to CPU, slower) |
| Want to save memory | Pointless: batch4@512 uses only 85 MB. For speed use `--crop` or `--width lite` |
| Input-size error | H and W must be multiples of 16; the data layer already pads to 32 |
| `train nan` at some epoch | Fixed (TV_FLOOR + gradient guard rails), see §15 |
| `invalid value encountered in cast` | The downstream symptom of the same issue: NaNs in the probabilities; `SegEvaluator` applies `nan_to_num` before casting to uint8 |
| Training wrecked by a bad batch | Roll back with `--resume runs/<tag>/best_test_iou.pt`; `last.pt` is never overwritten with NaN |
| `ImportError: WaveletUp` / `list_images` | Old script copies from mid-November, fixed on 2026-12-01; if it persists the files were rolled back |

## 15. A real NaN incident (fixed, worth an appendix in the paper)

NUDT-SIRST at native resolution, batch 4, A10 lite: epochs 22–29 were stable at IoU 0.79–0.81 and Fa@Pd0.9 40–80 ppm,
then **epoch 30 turned the loss into nan, all 283 parameters became nan, and every epoch after that was nan**.

The root cause was in the loss, not the network:

```
tv = (tp + s) / (tp + α·fp + β·fn + s),   loss = (1 - tv)^γ,   γ = 0.75
```

For an image with no target at all, when the network pushes every probability down to ~1e-16, `fp` is swamped by the
smoothing term and `tv` becomes exactly 1.0 in fp32 → `(1-tv)=0` → the backward pass evaluates `γ·0^(γ-1)=inf`, which
multiplied by `dtv≈0` gives `inf×0=NaN`. **The loss value itself is finite (0.0000); only the gradient is NaN**, so
nothing shows in the log. Then `clip_grad_norm_` receives a NaN `total_norm`, computes `coef = clip/nan = nan`, and
multiplies every parameter into NaN in one step.

Two layers of fix: `In_loss.py` clamps `(1-tv)` at `TV_FLOOR=1e-3` (images with tv≥0.999 then have identically zero
loss and the clamped gradient path is cut), and replaces `p^γ` in focal with `exp(γ·log p)` to avoid subnormal
overflow; `In_train_daw.py` checks the finiteness of the gradient norm and of the weights, dropping the batch and
protecting `last.pt`. Verification: with a fixed empty target, sweeping the logit gap from 5 to 300 produced NaN at
gap≥35 before the fix and 10/10 green after; injecting two kinds of bad batch by hand, the guard rails dropped one
each and the weights stayed finite.

## 16. Boundaries with the literature (state these clearly in the paper)

- **WTConv** (Finder et al., ECCV 2024): tried, **removed from the network**. It replaces the backbone for global
  receptive field, but on MPS the serial small-operator overhead outweighs the benefit (table in §12). The class is
  kept only to reproduce the old experiment.
- **Spatial self-attention** (Swin / ViT): our SSA is **windowed** multi-head self-attention (8×8 token windows);
  at 512 input the 1/2 level has 65536 tokens, so full attention is infeasible, and global attention is used whenever
  tokens ≤ 1024 (1/16). No positional encoding is used (with variable-size input, PE would need interpolation and would
  destroy the absolute position of a 5 px target).
- **Cross-level skip / cross-attention** (TransUNet / UCTransNet-CCT / Attention Gate): the K/V of XATTN come from the
  **same-scale** encoder memory (not a cross-level concatenation), and **the raw skip is always the carrier**; attention
  only adds a residual — weighted averaging would flatten the peak of a 5 px target, which is where it differs from an
  attention gate.
- **Channel attention** (SE / CBAM-channel): nine CAs are kept; spatial attention does not replace channel attention.
- **Wavelet upsampling**: a fixed Haar synthesis kernel (k=s=2, orthogonal, not trained) — structurally free of
  checkerboard artifacts while preserving the 5 px peak; the bilinear branch places boundaries accurately.
- **Zero-parameter prior**: `local_contrast_prior` only measures "how much brighter than the surroundings" and has no
  learned parameters; it and WCH (learned gates + noisy-OR) belong to two different generations — do not conflate them.

## 17. Architecture evolution (chronological, including reverted changes)

| Date | Change | Outcome |
|---|---|---|
| 11-21 | Initial version: WCH prior + WTConv + AttentionUNet backbone | 32.5 M, runnable |
| 11-22 | Removed DSRA/CSFA (measured one-hot output / γ≈0), added SSA + XATTN; dual branches for down/up sampling | Architecture settled |
| 11-22 | Removed `b_aspp` + `b_ca` at 1/16 (probe: ΔIoU 0.0000, saves 740 k parameters) | Lighter |
| 11-23 | Removed 1/16 SSA and the 1/16 prediction head (m4 never served as K/V) | Only three deep-supervision levels |
| 11-26 | WCH moved out of the network (zero-parameter P computed internally); WTConv deleted; MSBlock/dsconv settled | Architecture converged |
| 11-30 | v2: high-pass reinjection, k=4, **1/16 SSA restored** (v2③), coarse gating of fine skips, full-resolution prior modulation, 1/8 GT switched to MaxPool8 | lite 2.48 M / aligned 5.19 M |

**Note that the "remove 1/16 SSA" entry in §17 was later reverted by v2③**: 32×32=1024 tokens at 1/16 fits the
budget exactly, so it can run global attention and compensate for structured background that windowed attention
cannot see; it now serves `up3` only and no longer produces a memory. Removing the 1/16 prediction head was not reverted.

## 18. Legacy and known issues

- `vis_arch/arch_pipeline.png` is the old lite 1.82 M figure from 11-22, superseded by `架构图1_前向数据流.png` / `架构图2_模块内部.png`; kept for the record, not deleted.
- The WTConv part of `In_bench.py` benchmarks a class that is **not in the network**; it is kept as the evidence for "why WTConv was removed".
- `w_prior` in `In_loss.py` and `--w_deep` in `In_train_daw.py` are historical arguments; they do nothing and raise nothing.
- When training on all three datasets jointly, `--bucket` must stay on (it is the default), otherwise 512 and 224×352
  in the same batch produce 60% invalid padding.
- The threshold sweep in the test script adds 0.96–0.99 twice, leaving 4 duplicated rows at the end of `sweep_test.csv`;
  this does not affect Fa@Pd0.9.
