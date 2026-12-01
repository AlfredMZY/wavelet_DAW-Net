# DAW-UNet User Manual (TinyObj)

A complete manual for the infrared small-target (5–6 px) segmentation network: environment, data, training, testing,
visualization, and what every layer in `In_model_daw.py` actually does.

Chinese version: `使用说明.md`; the matching English README: `README_EN.md`.

---

## 0. Scope and code baseline

This document describes **only the current code**. The baseline is `DAWUNet` in `In_model_daw.py` (default width
`aligned`, 5.19 M parameters). Where documentation and code disagree, the code wins. Three commands tell you whether
the tree you are holding is the one this manual was written for:

```bash
python In_model_daw.py --params     # lite should report 2.48 M, aligned 5.19 M
python In_model_daw.py --test       # [1] Haar error ~1e-7; in [3] ms_final is always "1/1"
python In_dataset.py --dataset IRSTD-1k --n 3   # should print (3,1,512,512) plus target-pixel counts
```

The network does **not** contain any of the following. Older notes may suggest otherwise:

| Item | Current status |
|---|---|
| `WCH` class | Still defined, but `DAWUNet` never instantiates it and `forward()` never calls it; the prior is computed by the parameter-free `local_contrast_prior()` |
| `WTConv2d` / `WTBlock` | Still defined, unused by the network; `In_bench.py` keeps it only as a historical reference point |
| `wtconv` / `wt_level` / `wch` / `wch_gate` / `wch_iso` / `wch_cross` / `learn_lambda` / `token_cap` | Accepted by the constructor and **ignored** (`wch*` are not even stored) |
| `dsra` / `csfa` | Not no-ops: backward-compatible aliases, `dsra→spa`, `csfa→xattn`; passing `False` really disables the module |
| `w_prior` | The model emits no `prior`, so this term never fires |
| `w_deep` | Total deep supervision is set by `ms_w`; this argument is only stored |
| `In_vis_wch.py` / `In_vis_prior.py` / `In_vis_arch_hf.py` | Runnable, but they visualise the retired WCH and one unimplemented proposal; not part of the current workflow |
| `make_splits.py` | Deprecated shell that just forwards to `make_splits_std.py` |

`train_config.json`, `splits_std/README.md` and `README.md` were rewritten against this code; `DAW-UNet网络设计.html`
is an early design draft with a version banner at the top.

---

## 1. In one paragraph, plus the numbers

A single-channel infrared grey image is downsampled four times to 1/16 and upsampled symmetrically back to full size.
Every down/up step is a dual branch — plain convolution plus Haar wavelet — fused by per-channel attention. Each
encoder level produces a spatial-self-attention memory (the 1/16 level produces none; it only feeds `up3`), and the
decoder pulls the same-scale memory in through cross-attention. Four heads (1/8, 1/4, 1/2, 1/1) each emit a map, but
**only the 1/1 head is the final output**; the other three only contribute deep supervision.

| Item | Value |
|---|---|
| Width preset `lite` | 32/64/128/256/512, **2.48 M** parameters |
| Width preset `aligned` (default) | 48/96/192/384/768, **5.19 M** parameters |
| Width preset `wide` | 64/128/256/512/1024 (not benchmarked) |
| Input constraint | 1 channel; H and W must be multiples of 16 (the data layer pads to 32) |
| Output | 2-channel logits (background / foreground), same shape as input, **no sigmoid at the end** |
| Downsampling | 4 steps, coarsest 1/16 |
| Channel attention | 9 SE-lite blocks |
| Spatial attention | 4 SSA in the encoder (1/2, 1/4, 1/8, 1/16), 3 cross-attention blocks in the decoder (1/8, 1/4, 1/2) |
| Measured (M5 Pro / MPS, batch 4) | 512: 1196 ms per fwd+bwd+AdamW step (3.35 img/s), 389 ms forward only; 85 MB allocated; IRSTD-1k at batch 8 ≈ 240–250 s/epoch |

---

## 2. Environment

```bash
cd /Users/alfredma/Desktop/TinyObj
python3 -m venv .venv            # must be native arm64: python3 -c "import platform;print(platform.machine())"
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.backends.mps.is_available())"
# measured here: 2.15.0 True
```

`requirements.txt` lists only what the code imports: numpy / opencv-python / torch / tqdm / matplotlib / pillow.
matplotlib serves `In_probe.py`, `In_vis_arch.py`, `In_vis_prior.py`, `In_vis_wch.py` and `In_vis_arch_hf.py`;
pillow is used only by `In_vis_compare.py` / `In_vis_ms.py` for Chinese titles (without it, labels fall back to ASCII).

Platform notes:

- On an NVIDIA box, install the CUDA build of torch first: `pip install torch --index-url https://download.pytorch.org/whl/cu124`.
- `--amp` is off by default on MPS (it saves no unified-memory bandwidth). If you enable it, it is autocast fp16 with no GradScaler.
- A few ops fall back to CPU silently on MPS (slower): `PYTORCH_ENABLE_MPS_FALLBACK=1`.

---

## 3. File map

The `In_` prefix is historical ("IR small-target detection") and is kept so existing imports stay valid.

| File | Purpose | How to use |
|---|---|---|
| `In_model_daw.py` | All blocks + `build_model` + self-test | `python In_model_daw.py --test` / `--params`, see §8 |
| `In_loss.py` | Per-image Tversky, class-normalised focal, presence GT, gate loss | Imported by the trainer; no CLI, see §9 |
| `In_dataset.py` | Dataset, pad-collate, size-bucket sampler, random crop | `python In_dataset.py --dataset IRSTD-1k --n 3` |
| `In_train_daw.py` | Training (AdamW + cosine + milestone test eval + threshold sweep) | See §5, §6 |
| `In_test_daw.py` | Evaluation / single-image / directory inference | See §7 |
| `In_utils.py` | Device, image/mask IO, `SegEvaluator`, json helpers | Imported by other scripts |
| `In_bench.py` | Benchmarks: four downsamplers, three upsample modes, WTConv reference, whole-model throughput | `--only module` / `--only model`, see §13.1 |
| `In_probe.py` | Module-contribution probes (drop / grad / stat) | See §12 |
| `In_vis_arch.py` | Draws the two architecture figures | `python In_vis_arch.py`, see §13 |
| `In_vis_ms.py` | Multi-scale prediction panels | See §13 |
| `In_vis_compare.py` | Four-panel comparison (six intermediate maps) | See §13 |
| `make_splits_std.py` | Builds `splits_std/` (BasicIRSTD public splits) | See §4 |
| `make_splits.py` | Deprecated shell | Forwards to `make_splits_std.py` |
| `In_vis_wch.py` / `In_vis_prior.py` / `In_vis_arch_hf.py` | WCH dissection, WCH prior evaluation, unimplemented proposal | Not part of the current workflow |
| `vis_arch/架构图1_前向数据流.png`, `架构图2_模块内部.png` | The two figures used in §8 | Generated by `In_vis_arch.py` |
| `vis_arch/arch_pipeline.png` | Early lite pipeline figure | Outdated, kept for the record |
| `runs/<tag>/` | Training artefacts (see §6.3) | — |
| `splits_std/` | Per-dataset train/val/test filename lists + `summary.json` | Already generated |

---

## 4. Data

### 4.1 Layout

```
datasets/<dataset>/images/<stem>.png          # 8-bit grey or pseudo-colour; read_gray converts and scales to [0,1]
datasets/<dataset>/masks/<stem>.png           # IRSTD-1k / NUDT-SIRST
datasets/<dataset>/masks/<stem>_pixels0.png   # NUAA-SIRST (resolve_mask handles all four naming patterns)
splits_std/<dataset>/{train,val,test}.txt     # one stem per line, no extension
```

Three datasets are present locally: IRSTD-1k (1001), NUAA-SIRST (427), NUDT-SIRST (1327).

### 4.2 Splits

```bash
python make_splits_std.py                  # regenerate splits_std/ (val_ratio=0.10 by default)
python make_splits_std.py --val_ratio 0    # skip val.txt (recommended: the trainer never reads it)
```

| Dataset | train | test | val (10% of train, for your own curves) | Source |
|---|---|---|---|---|
| IRSTD-1k | 800 | 201 | 80 | IRSTD-1k official split |
| NUAA-SIRST | 213 | 214 | 21 | BasicIRSTD `img_idx` (same as SCTransNet) |
| NUDT-SIRST | 663 | 664 | 66 | same |

`In_train_daw.py` builds **only train and test** and never reads `val.txt`. `In_test_daw.py --split val` works only if
you generated `val.txt` yourself, and its numbers are for monitoring only — never report them.

### 4.3 Two data traps (already handled; do not "fix" them)

- In IRSTD-1k masks, faint targets are **64, not 255**. `read_mask` thresholds `>0`; if you normalise by 255 and then
  threshold at 0.5, every faint target becomes background.
- NUAA-SIRST `Misc_111` has 220×325 images but 400×592 masks. The loader nearest-neighbour-resizes the mask to the image
  size and prints a warning instead of aborting.

### 4.4 Size policy

**No resizing.** A 5 px infrared target vanishes at 256. Images go in at native size and `PadCollate` reflect-pads each
batch to a multiple of 32; the padded region is marked in a `valid` mask and every loss and metric only looks at
`valid=1`.

`--crop 384` crops rather than scales: `_crop_origin` puts the window centre on a target pixel with probability 0.8
(`pos_bias`) and jitters it by ±1/4 of the window, because IRSTD has only 1–3 targets per image and a purely random
window is empty nearly half the time. Cropping applies only to the training set with `augment=True`; the test set is
always full-size.

With native sizes and `--crop 0`, `--bucket` is on by default: batches are grouped by `(H,W)/64`, cutting padding waste
from 2–3× to under 10%. The test set is bucketed too (without shuffling) because one evaluation means hundreds of
forwards and batch 1 is far too slow.

---

## 5. Five-minute smoke test

```bash
cd /Users/alfredma/Desktop/TinyObj && source .venv/bin/activate

# 1) model self-test: Haar round trip, WTConv shapes, three input sizes, three up modes, params, step time
python In_model_daw.py --test

# 2) data self-test: tensor shapes and target-pixel statistics
python In_dataset.py --dataset IRSTD-1k --split train --n 3

# 3) one epoch of 20 steps to validate the whole chain
python In_train_daw.py --datasets IRSTD-1k --width lite --batch 2 --epochs 1 --max_steps 20

# 4) real training (IRSTD-1k native size, aligned width)
python In_train_daw.py --datasets IRSTD-1k --width aligned --batch 8 --epochs 200 --tag irstd_aligned

# 5) test (report from last.pt only)
python In_test_daw.py --ckpt runs/irstd_aligned/last.pt --datasets IRSTD-1k --save_dir pred_irstd
```

In the self-test, `[1] Haar round-trip max error` must be around 1e-7. If it reads 0.5 or 2.0, the wavelet
normalisation has been corrupted.

---

## 6. Training: `In_train_daw.py`

### 6.1 Common commands

```bash
# NUDT-SIRST (256×256 native), default aligned width
python In_train_daw.py --datasets NUDT-SIRST --width aligned --batch 4 --epochs 150

# IRSTD-1k (512×512 native), random-crop 384 if time/memory is tight (changes input distribution — not for main results)
python In_train_daw.py --datasets IRSTD-1k --width aligned --batch 4 --epochs 150 --crop 384

# all three datasets at once (native sizes, bucketed batching)
python In_train_daw.py --datasets IRSTD-1k,NUAA-SIRST,NUDT-SIRST --batch 4 --epochs 150

# resume (changing the total epoch count rebuilds the cosine schedule, so lr does not stick at 0)
python In_train_daw.py --datasets IRSTD-1k --resume runs/irstd_aligned/last.pt --epochs 250

# deep-supervision annealing: push coarse-level weights to 0 late in training
python In_train_daw.py --datasets IRSTD-1k --ms_anneal cos --ms_anneal_pow 1.0
```

### 6.2 Key arguments

| Argument | Default | Meaning |
|---|---|---|
| `--datasets` | `IRSTD-1k` | Comma-separated; multiple sets are joined with `ConcatDataset` |
| `--splits_dir` | `splits_std` | Split directory |
| `--width` | `aligned` | `lite` / `aligned` / `wide` |
| `--width_list` | empty | Five channel counts, e.g. `32,64,128,256,512`; overrides `--width` |
| `--ablate` | `A10` | A1–A10, see §11 |
| `--crop` | 0 | 0 = native size; >0 = random crop of that side length during training |
| `--bucket` / `--no_bucket` | on | Size-bucketed batching; only active with `--crop 0` |
| `--workers` | 0 | DataLoader workers (0 is simplest on macOS) |
| `--batch` / `--epochs` / `--lr` | 4 / 150 / 1e-3 | AdamW, weight_decay 1e-4, CosineAnnealingLR |
| `--weight_decay` | 1e-4 | — |
| `--grad_clip` | 1.0 | 0 = no clipping (internally 1e9 so the norm is still returned) |
| `--amp` | off | No benefit on MPS |
| `--test_every` | 50 | Evaluate on test every N epochs; the final epoch always evaluates |
| `--max_steps` | 0 | Cap steps per epoch, for debugging |
| `--ms_w` | `0.25,0.5,0.75,0.0` | Deep-supervision weights for 1/8, 1/4, 1/2, 1/1; the last is 0 because the main head covers it |
| `--ms_anneal` / `--ms_anneal_pow` | `none` / 1.0 | `cos` / `linear` decay `ms_w` to 0 over training |
| `--ms_fuse` | off | Fuse the four levels in logit space into the final map (ablation only; default final map = 1/1 head) |
| `--no_deep` | off | Drops deep supervision and gate supervision; main-head loss only |
| `--up_mode` | `auto` | `auto` follows `--ablate`; force `haar` / `deconv` / `bilinear` |
| `--xa_v` | `memory` | Value source for cross-attention; `query` is ablation-only |
| `--attn_dim/--attn_heads/--win/--attn_budget` | 64/4/8/1024 | Attention projection dim, heads, window side, global budget in tokens |
| `--w_tversky` / `--w_focal` | 1.0 / 1.0 | Main-head weights |
| `--w_gate` | 0.1 | Gate-supervision weight |
| `--neg_weight` | 0.5 | Focal negative-class weight `w_neg` |
| `--seed` | 42 | Seed (also fixes bucket order) |
| `--device` | `auto` | `auto` / `cpu` / `mps` / `cuda` |
| `--out` / `--tag` | `runs` / auto | Default tag: `{ablate}_{width}_{dataset}_c{crop or full}_b{batch}_s{seed}` |
| `--w_deep` / `--w_prior` / `--wt_level` | — | **Inert**, accepted for old command lines only |

### 6.3 Artefacts

```
runs/<tag>/
├── config.json          # full argparse namespace + model_cfg + parameter count + train/test sizes + device
├── log.csv              # one row per epoch: lr, ms_scale, three loss terms, train IoU/nIoU, milestone test metrics
├── history.json         # same content as json (survives a crash)
├── sweep_last.json      # full threshold sweep of the most recent milestone evaluation
├── last.pt              # overwritten every epoch (skipped if weights contain nan); **report from this**
└── best_test_iou.pt     # epoch with the best test IoU; a rollback point only
```

**Reporting discipline**: `best_test_iou.pt` was selected on the test set, so it carries selection bias. Paper numbers
come from a fixed-length run's `last.pt` (SCTransNet's convention is train for a fixed number of epochs and report the
last one).

### 6.4 Two numerical guard rails

- The Tversky term clamps `(1 − tv)` at `1e-3`: with γ=0.75 < 1, an image with no targets where the network is already
  fully confident gives `1−tv == 0` exactly, whose backward is `inf × 0 = NaN` while the loss value itself is finite
  (see §9).
- `train_one_epoch` checks the loss for finiteness after backward, then checks the gradient norm returned by
  `clip_grad_norm_`; if either is non-finite, the batch is dropped and no step is taken. Before saving `last.pt` each
  epoch it checks the weights for nan/inf; if found, the previous `last.pt` is kept and training stops.

---

## 7. Testing and inference: `In_test_daw.py`

```bash
# evaluate on the test split; writes metrics_test.json + sweep_test.csv
python In_test_daw.py --ckpt runs/irstd_aligned/last.pt --datasets IRSTD-1k

# also save prob / pred / overlay images (overlay: GT green, prediction red, overlap yellow)
python In_test_daw.py --ckpt runs/irstd_aligned/last.pt --datasets IRSTD-1k --save_dir pred_irstd

# evaluate several datasets separately
python In_test_daw.py --ckpt runs/xxx/last.pt --datasets IRSTD-1k,NUAA-SIRST,NUDT-SIRST

# override the threshold (Fa@Pd0.9 still reports its own optimum)
python In_test_daw.py --ckpt runs/xxx/last.pt --datasets NUDT-SIRST --thr 0.3

# single image or directory (no split needed; pass --dataset_for_image to get overlays)
python In_test_daw.py --ckpt runs/xxx/last.pt --image datasets/IRSTD-1k/images/XDU189.png --dataset_for_image IRSTD-1k --save_dir pred
```

- Artefacts: `metrics_{split}.json` (`metrics_test.json` by default; one metrics block plus the full sweep per dataset),
  `sweep_{split}.csv`, `<save_dir>/*_prob.png`, `*_pred.png`, `*_overlay.png`, and `{dataset}_{split}_per_image.csv`
  (per-image IoU and pixel counts) inside `--save_dir`.
- The checkpoint carries `cfg`; `load_model` rebuilds the architecture from it, so **`--width` is not needed**.
  `load_state_dict(strict=False)` means keys of removed modules in old checkpoints are ignored.
- `--split val` works only if `val.txt` exists; val comes from train, so monitor only.
- Known blemish: `eval_split` appends `0.96–0.99` twice (the trainer's list has no duplicates), leaving four duplicate
  rows at the end of `sweep_test.csv`. It does not affect `Fa@Pd0.9`.

---

## 8. Model logic (`In_model_daw.py`)

### 8.1 Interface contract

```python
from In_model_daw import build_model
m = build_model("aligned")                 # or build_model(width=(48,96,192,384,768), ca=..., spa=...)
out = m(x)                                 # x: (B,1,H,W); H and W must be multiples of 16
logits = out["logits"]                     # (B,2,H,W), **not softmaxed**
prob = m.predict(x)                        # (B,1,H,W), foreground probability (softmax inside)
```

The dict returned by `forward()`:

| Key | Content |
|---|---|
| `logits` | Final 2-channel logits (1/1 head by default; the fused result when `ms_fuse_on=True`) |
| `ms` | `{"logits": {...}, "prob": {...}}` for the four levels `{"1/8","1/4","1/2","1/1"}`, probs interpolated to input size |
| `ms_final` | Always `"1/1"`; `None` when `ms_fuse_on=True` |
| `ms_fused` | Whether fusion mode is active (False by default) |
| `aux` | Legacy callers: logits for `{"1/2","1/4","1/8"}` |
| `gates` | With `deep=True`, `[gate_logit3, gate_logit2]` (already sigmoided); empty list otherwise |
| `attn3` / `attn2` / `pred_1_8` … | Only with `return_parts=True`; used by visualisation and gate supervision |

**Note**: `forward()` ends without a sigmoid; the output is logits. Downstream either does
`softmax(dim=1)[:,1:2]` or calls `predict()`.

### 8.2 Forward pass (512×512, aligned width)

![DAW-UNet forward data flow](vis_arch/架构图1_前向数据流.png)

| Stage | Operators | Output shape |
|---|---|---|
| Input | Single-channel grey in [0,1] | 1×512×512 |
| Prior | `local_contrast_prior` (parameter-free, max over j=3/5/7) | 1×512×512 |
| Stem | Conv3×3(1→48) → CA → 2×MSBlock → CA, then × `1+tanh δ0·(2P−1)` | s0: 48×512×512 |
| E1 | `WaveletDown(48→96)` → 2×MSBlock → CA, then × `1+tanh δ1·↓2(2P−1)` | e1: 96×256×256 |
| E2 | `WaveletDown(96→192)` → parallel DW3×3 + DW5×5 → CA | e2: 192×128×128 |
| E3 | `WaveletDown(192→384)` → `ASPPLite(1,2,4)` → CA | e3: 384×64×64 |
| Bottleneck | `WaveletDown(384→768)` → SSA (1024 tokens, global) | b: 768×32×32 |
| Memory | m1/m2/m3 = SSA(e1/e2/e3), 8×8 windows | 96/192/384 at the same scales |
| D3 | `UpDual(768→384)` → XATTN(up3, m3) → e3+up3+att3 → DW3×3+1×1 → CA | d3: 384×64×64 |
| D2 | `UpDual(384→192)` → gate e2 with d3 → XATTN(up2, m2) → add → DW3×3+1×1 → CA | d2: 192×128×128 |
| D1 | `UpDual(192→96)` → gate e1 with d2 → XATTN(up1, m1) → add → DW3×3+1×1 → CA | d1: 96×256×256 |
| D0 | `UpDual(96→48)` → concat with s0 → 1×1+BN+GELU → DW3×3+1×1 → CA | d0: 48×512×512 |
| Heads | Four 1×1 convs to 2 channels | one probability map each at 1/8, 1/4, 1/2, 1/1 |

Parameters are very unevenly distributed: `down4` (384→768) is 34.3%, `up3` 20.0%, `down3` 8.6%, `e3_aspp` 5.9% — more
than half the model sits around 1/16. All four heads together are under 0.1%.

### 8.3 Block by block

![Block internals](vis_arch/架构图2_模块内部.png)

**（1）`HaarWT` / `HaarIWT`: orthonormal 2×2 wavelets**

Fixed kernels 0.5×[[1,1],[1,1]], [[1,−1],[1,−1]], [[1,1],[−1,−1]], [[1,−1],[−1,1]], implemented as analysis by a
`groups=C` 2×2 stride-2 convolution and synthesis by `ConvTranspose2d(k=s=2, groups=C)`. **Weights are locked and not
trainable.** Being orthonormal, the round-trip error is ~1e-7; being zero-phase, downsampling introduces no aliasing. Odd
sizes are internally replicate-padded by 1 px and cropped back.

**（2）`ChannelAttention`: SE-lite, 9 instances, identity at init**

    s = σ( fc2( GELU( fc1( GAP(x) ) ) ) )
    out = x · 2s

`fc2` is zero-initialised, so at step 0 `gate = 2σ(0) = 1` and the multiply is an identity. The factor `2σ(·)` rather than
`σ(·)` exists precisely to get that initial 1. Instances: `stem_ca`, `stem_out_ca`, `e1_ca`, `e2_ca`, `e3_ca`, `d3_ca`,
`d2_ca`, `d1_ca`, `d0_ca`.

**（3）`MSBlock`: parallel multi-radius depthwise**

    y = GELU( BN( x + Σ_i DW_{k_i,r_i}(x) → 1×1 ) )

Default branches `[(3,1),(3,2),(5,1)]`. Dilation is hard-constrained to **r ≤ half the downsampling factor**: 1/1 allows up
to 3 (stem uses (3,1), (3,2), (5,1)), 1/2 up to 2, and 1/4 only r=1 (there `e2_blk` becomes parallel DW3×3 + DW5×5).
This is not a tuning preference — at 1/4 a target is 1.6 px, so dilation-2 taps skip over it onto background.

**（4）`ASPPLite`: deep dilated pyramid**

    out = x + 1×1( BN( GELU( cat[ DW3×3(r=1,2,4) → 1×1(hid), GAP → 1×1(hid) ] ) ) )

Used once, at 1/8 (`e3_aspp`). The r=1 branch and the global branch are mandatory; without them 1/8 shows gridding.
`hid = max(ch//4, 16)`.

**（5）`SpatialSelfAttn` (SSA): windowed spatial self-attention**

    x̂ = GN(x)
    q,k,v = 1×1(x̂).chunk(3)
    q,k = LN(q), LN(k)                  # per-token, the key trick inherited from SCTransNet
    A = softmax(q kᵀ / √head_dim)
    out = x + proj(A v)

The rule is `H*W ≤ attn_budget(1024)` → global, otherwise pad to a multiple of the window and tile 8×8. At 512 input,
1/16 (32×32 = 1024) is global while 1/2, 1/4, 1/8 are windowed (full attention at 1/2 would need a 4.3 G-element
matrix). `return_map=True` additionally returns a mass map of how much query attention each token receives.

**（6）`CrossAttnFuse` (XATTN): decoder cross-scale attention**

    y = SSA(up)                                    # self-attention first, suppresses isolated noise
    Q = LN(1×1(GN(y)))                             # Q from the decoder side
    K = LN(1×1(GN(mem)))   V = 1×1(GN(mem))        # K, V from the encoder memory
    att = proj(softmax(Q Kᵀ/√d_h) V)
    d_i = e_i + up_i + att_i                       # three-way sum

The output is an **additive residual**; the original skip `e_i` always remains the carrier. `xa_v="query"` takes V from
the decoder side too (degenerating to "weight decoder features by encoder similarity") and is ablation-only. `am3/am2`
are attention mass maps fed straight to the gate heads.

**（7）`ChanFuse2`: per-channel weighting of two streams**

    s = [GAP(a) ; GAP(b)]
    w = softmax_2( fc2(GELU(fc1(s))) + prior )     # one (w_a, w_b) pair per channel
    out = w_a ⊙ a + w_b ⊙ b

`fc2` is zero-initialised, so at step 0 the weights come entirely from `prior`. `WaveletDown` uses priors
`(1.8,−1.8)`, `(0.8,−0.8)`, `(0,0)`, `(−0.5,0.5)` from shallow to deep — shallower levels favour the conv branch (LL is a
2×2 mean, where a 2–3 px target retains only 20–45% contrast). `UpDual` uses `(1,−1)`, i.e. 0.88 / 0.12 after softmax,
favouring the inverse wavelet.

**（8）`WaveletDown`: dual-branch downsampling**

    y_c = DSConv(x)                                        # DW4×4 s2 → 1×1 → BN → GELU
    LL, h = HaarWT(x);  E = √(LH²+HL²+HH²)
    y_w = 1×1( LL ⊙ (1 + tanh β · E) ) + 1×1(h)            # second term W_h zero-initialised
    out = ChanFuse2(y_c, y_w)

- Stride-2 depthwise instead of maxpool: maxpool averages away the peak and a 2 px target disappears.
- Kernel 4 (`padding=1, stride=2`): with k=3 each output covers only 2×2 phases, so a 2 px target straddling the boundary
  between two outputs is halved in each; k=4 lets every output see all four phases.
- High-pass re-injection: high subbands are added downstream (`W_h` zero-init means nothing is added at step 0), while
  `β` starts at 0.5 so the LL detail gain exists from the first step.
- If the wavelet branch is off by 1 px on odd sizes, `y_w` is bilinearly aligned to `y_c`.

**（9）`UpDual`: dual-branch upsampling**

    y_w = 1×1+BN+GELU( HaarIWT( split(1×1(x) → 4·hid) ) )     # hid = max(c_out//2, 16)
    y_c = 1×1+BN+GELU( bilinear×2(x) )
    out = ChanFuse2(y_w, y_c)                                # prior=(1,−1)

The inverse-wavelet synthesis kernel is fixed and orthonormal, so **checkerboard artefacts are structurally impossible**;
the bilinear branch handles boundary placement. `mode="deconv"` / `"bilinear"` are single-branch degenerations used in
ablations.

**（10）`DSConv` / `PlainBlock`**: ablation controls. `DSConv(use_depthwise=False)` replaces the downsampler with maxpool;
`PlainBlock` is a single DW3×3+1×1 residual block of comparable parameter count to MSBlock, separating "multi-radius
parallel" from "more parameters".

**（11）`local_contrast_prior`: parameter-free full-resolution prior**

    P = max_{j∈{3,5,7}} σ( (x − blur_j(x)) / max(blur_j(x), 1e−3) )

It measures only "how much brighter than the surroundings", never absolute brightness, and takes the max over three
scales to cover 1 px and 5 px alike. It modulates two places:

    s0 ← s0 ⊙ (1 + tanh δ0 · (2P − 1))
    e1 ← e1 ⊙ (1 + tanh δ1 · ↓2(2P − 1))

`2P−1` is a centring: flat regions with no contrast are multiplied by 1, targets are amplified. `δ0 = δ1 = 0` keeps it an
identity at step 0.

**（12）`MultiScaleHead`: four-level prediction**

One `Conv1×1(C→2)` per level (1/8 on d3, 1/4 on d2, 1/2 on d1, 1/1 on d0). Softmax gives the foreground probability,
which is then bilinearly interpolated to input size (**probabilities are interpolated, not logits**, so saturated ±∞
logits cannot poison the result). `ms_fuse_on=False` by default, so the final output is exactly the 1/1 head; the `ms_fuse`
4→2 1×1 only participates when enabled.

**（13）`WCH` (kept, unused)**

The class is still defined (three gates + noisy-OR), but `DAWUNet.__init__` never builds it and `forward()` never calls
it. Only `In_vis_wch.py` / `In_vis_prior.py` reference it, as historical comparison.

### 8.4 Initialisation: why everything is an identity at step 0

Positive pixels are only 0.03%–0.07% of the image. Any new block that scrambles features at step 0 gets drowned by
background early and collapses to all-negative. Every added block therefore has an exact identity initial value:

| Location | Init | Effect |
|---|---|---|
| `ChannelAttention.fc2` | zeros | gate = 2σ(0) = 1, multiplicative identity |
| `WaveletDown.hproj` (W_h) | zeros | high-pass re-injection off |
| `WaveletDown.beta` | 0.5 (not 0) | LL detail gain `1+tanh(0.5)E ≈ 1+0.46E` active from step 0 while `W_h` stays zero |
| `delta0 / delta1` | 0 | tanh(0)=0, prior modulation off |
| `guide3 / guide2` (W_guide) | zeros | σ(0)=0.5, centred gate is an exact identity at step 0 |
| `gam3 / gam2` | **0.5, not 0** | gate = 1+tanh(γ)(2σ(g)−1); γ=0 would multiply W_guide's gradient away, 0.5 keeps the identity and still allows a first-step gradient |
| `ChanFuse2.fc2` | zeros | fusion weights = softmax(prior) |
| Head biases | +2.3 / −2.3 | initial foreground probability ≈ 1%, so Tversky's fp term is not swamped by 250k background pixels |
| `ms_fuse` weights | ±0.1 | Only with `ms_fuse_on=True`; at step 0 fusion equals the single head |
| Other conv biases | 0 | Applied by `_init_weights` |

### 8.5 Three hard invariants

Do not break these when editing; small targets disappear immediately if you do:

1. **1/1 and 1/2 only perform peak-preserving operations**: small kernels, small dilation, no pooling, no low-frequency
   weighting. High-frequency content is most valuable at these two levels.
2. **Attention only enters as an additive residual; the original skip is always the carrier.** Never replace a skip with an
   attention-weighted average — that flattens the peak.
3. **No spatial attention at 1/1** (no downsampling, no skip produced); from 1/2 upward it is allowed, but the skip
   remains the carrier.

### 8.6 Six key design choices and what they fix

| Mechanism | Implementation | Problem it solves |
|---|---|---|
| High-pass re-injection | `y_w = W_l(LL⊙(1+tanhβ·E)) + W_h[LH;HL;HH]`, W_h zero-init | A 2 px target at 1/4 is pure DC; its edge energy is full-swing yet would be discarded |
| Downsample kernel 4 | `DSConv` with k=4, s=2, p=1 | A 2 px target on the boundary between two outputs gets split in half |
| Global attention at 1/16 | `spa4` on the bottleneck, 1024 tokens ≤ budget | Window attention cannot see structured background such as cloud edges or coastlines |
| Coarse gating of fine skips | `e_i ← e_i ⊙ (1 + tanh γ·↑σ(Conv(d_{i+1})))`, guide zero-init, γ=0.5 | Coarse levels propose ROIs; fine skips are amplified (≥1×) inside ROIs and untouched elsewhere |
| Full-resolution prior modulation | `P` applied only to s0 and e1 | A 1 px target is still full-swing before any downsampling |
| Presence GT at 1/8 | `presence_target`: MaxPool8 + 3×3 Gaussian + interpolation | A 3–6 px target is sub-pixel on the 1/8 grid, where shape supervision degenerates to noise |

### 8.7 Retired symbols that still exist

| Name | Status |
|---|---|
| `WCH` class | Defined, never instantiated by `DAWUNet` (see §8.3(13)) |
| `WTConv2d` / `WTBlock` | Defined, unused by the network; `In_bench.py` benchmarks it as a reference, `In_model_daw.py --test` still self-tests its shapes and parameter count |
| `DAWUNet(wtconv=…, wt_level=…)` | Accepted and stored, but **affects no layer** |
| `DAWUNet(wch=…, wch_gate=…, wch_iso=…, wch_cross=…)` | Same; `ABLATIONS` no longer contains these keys |
| `DAWUNet(dsra=…, csfa=…)` | Backward-compatible aliases: `dsra→spa`, `csfa→xattn` |
| `DAWUNet(learn_lambda=…, token_cap=…)` | Accepted and ignored |
| `loss(w_prior=…)` | The model emits no `prior`, so the term never fires |
| `loss(w_deep=…)` | Total deep supervision is set by `ms_w`; this term is not computed |

---

## 9. Loss (`In_loss.py`)

Total loss:

    L = 1.0 · Tversky(main)  +  1.0 · Focal(main)
      + Σ_i  w_i · s · L_i                       # i ∈ {1/8, 1/4, 1/2}
      + 0.1 · mean_g [ BCE + Dice ](two gate maps)

`w = (0.25, 0.50, 0.75)` (the fourth entry of `ms_w`, 0, belongs to 1/1 and is covered by the main head), and `s` is the
deep-supervision annealing factor (always 1 with `--ms_anneal none`).
The 1/8 term `L_i` is focal only (with a presence target as GT); 1/4 and 1/2 use `Tversky + Focal`.
All three **interpolate that level's probability back to input size and convert to logits** before comparing with GT, so
gradients flow back through the interpolation and low-resolution levels never fight the coarse GT grid (probabilities are
clamped to `[1e-4, 1−1e-4]` for the conversion).

**Why not BCE + pos_weight**: positives are 0.03% of pixels and `pos_weight` is a single global scalar — 20 collapses to
all-negative, 2000 explodes false positives. What is needed is rebalancing *within each image*, which is why Tversky is
computed per image.

**Tversky (per image, α=0.6 against FP, β=0.4 to protect FN, γ=0.75)**

    tv = (tp + ε) / (tp + 0.6·fp + 0.4·fn + ε)
    loss = mean( ( (1 − tv).clamp_min(1e-3) )^0.75 − 1e-3^0.75 )

The clamp exists to cut the `inf × 0 = NaN` path; the images it clips are already correct (tv ≥ 0.999), so the optimum is
unaffected.

**Focal (class-normalised, γ=2, w_neg=0.5)**

    loss_pos = Σ[ −(1−p1)^γ · log p1 · pos ] / N_pos
    loss_neg = Σ[ −exp(γ·log p0) · log p0 · neg ] / N_neg
    loss = loss_pos + 0.5 · loss_neg

Both terms are normalised by their own pixel counts, so an image with 9 target pixels weighs the same as one with 500.
The negative term is mandatory: learning only "where the target is" and not "where it is not" turns every clutter patch
into a false positive. Writing the negative term as `exp(γ·log p0)` avoids `p^γ` overflowing in the subnormal range and
then being multiplied by 0 into NaN.

**Gate supervision**: `am3` and `am2` are the cross-attention mass maps (1 channel); `gate_head3/2` each apply a 1×1 conv
+ sigmoid. The loss is `BCE + Dice` against an `adaptive_max_pool`-downsampled GT, averaged over the two maps, weight 0.1.
Dice is there because gate maps are very sparse and pure BCE degenerates to all zeros.

**Presence GT**: `presence_target(mask, 8)` pads to a multiple of 8, applies `max_pool2d(8)` and a fixed 3×3 Gaussian (no
gradients), then bilinearly interpolates back to input size.

---

## 10. Metric definitions (`In_utils.SegEvaluator`)

| Metric | Definition | Note |
|---|---|---|
| IoU | Per image `tp/(tp+fp+fn)`, then averaged over images; an image with zero denominator (no GT and no prediction) counts as 1.0 | Inherently low for small targets; 0.3 is already usable |
| nIoU | For each GT component, the maximum IoU against any predicted component, averaged over targets (misses count 0) | Measures individual targets rather than the whole image |
| Pd | A GT component counts as detected if it overlaps any predicted component; Pd = detected / total | Component-based, not a pixel ratio |
| Fa | Global false-positive pixels / global background pixels, in ppm | Not averaged per image, so small images cannot dominate |
| **Fa@Pd0.9** | Over the sweep (0.05–0.95 step 0.05, plus 0.96–0.99), the smallest Fa among thresholds with Pd ≥ 0.9 | **Primary metric**; returns N/A when no threshold reaches Pd ≥ 0.9 rather than hard-coding a value |

`precision`/`recall` in `update()` are global pixel-level values and are also logged to `log.csv`. All statistics are
restricted to `valid=1`; probabilities containing nan/inf are passed through `nan_to_num` before the uint8 conversion,
with a one-line warning.

Pixel-level AUC is not used for decisions: with 0.03% positives, pixel AUC is always >0.99 and carries no signal.

---

## 11. Ablation levels (`--ablate`)

| Level | msblock | dsconv | ca | spa | xattn | up_mode | Description |
|---|---|---|---|---|---|---|---|
| A1 | ✗ | ✗ | ✗ | ✗ | ✗ | bilinear | Plain U-shaped reference |
| A2/A3 | ✗ | ✗ | ✗ | ✗ | ✗ | bilinear | Identical to A1 (keys kept only for old commands) |
| A4 | ✓ | ✗ | ✗ | ✗ | ✗ | bilinear | Multi-radius MSBlock in shallow layers |
| A5 | ✓ | ✓ | ✗ | ✗ | ✗ | bilinear | Stride-2 depthwise downsampling |
| A6 | ✓ | ✓ | ✗ | ✗ | ✗ | bilinear | Identical to A5 |
| A7 | ✓ | ✓ | ✓ | ✗ | ✗ | bilinear | Adds the 9 channel-attention blocks |
| A8 | ✓ | ✓ | ✓ | ✓ | ✗ | bilinear | Encoder emits memory; decoder still "concat + 1×1" |
| A9 | ✓ | ✓ | ✓ | ✓ | ✓ | bilinear | Adds cross-attention |
| A10 | ✓ | ✓ | ✓ | ✓ | ✓ | haar | Full model (default) |

`--up_mode deconv` additionally switches upsampling to transposed convolution; `--xa_v query` moves the cross-attention
values to the decoder side. The paper's ablation table runs A1→A4→A5→A7→A8→A9→A10; A2/A3/A6 are equivalent to their
neighbours and would only show seed variance.

`--no_deep` removes deep and gate supervision together (`gates` comes back empty), leaving the main-head loss only.

---

## 12. Module-contribution probes (`In_probe.py`)

Three independent lines of evidence for "how much does each module actually contribute":

```bash
python In_probe.py --ckpt runs/irstd_aligned/last.pt --datasets IRSTD-1k --mode all
python In_probe.py --ckpt runs/xxx/last.pt --datasets NUDT-SIRST --probes ca_off,ssa_off --n 3
```

| Mode | What it does | How to read it |
|---|---|---|
| `drop` | Temporarily replaces a module with identity / single branch, recomputes IoU/nIoU/Pd/Fa on the test set, subtracts the baseline | More negative ΔIoU = more important; ≈0 means the module is dormant at these weights |
| `grad` | One backward of `logits.mean()*0` on a batch, then the share of squared gradient per top-level module | High share = actively pushed during training |
| `stat` | Forward hooks record output magnitude and `‖out−in‖/‖in‖` | ≈0 means near-identity transport; saturated magnitude means constant output |

- `--n` is a **sampling stride**: `--n 3` takes every third image, `0` (default) uses all.
- Eight probes: `ca_off`, `aspp_off` (only the 1/8 ASPPLite), `down_wave_off`, `down_conv_off`, `up_wave_off`,
  `up_conv_off`, `ssa_off`, `xattn_att0` (zeroes cross-attention output, leaving e+up).
- Artefacts: `vis_probe/probe_<dataset>_<epoch>.csv` plus two bar charts in the same-named `.png`.
- **Read the three numbers together**: how much a loss drops is confounded by scale (the 1/8 level carries only weight
  0.25 in the final objective yet its Tversky sits near 0.94).

---

## 13. Visualisation scripts

| Script | Command | Output |
|---|---|---|
| `In_vis_ms.py` | `python In_vis_ms.py --ckpt runs/xxx/last.pt --datasets IRSTD-1k --n 6 --has_target --sheet ms.png` | Per image a 2×4 grid: input / 1/8 / 1/4 / 1/2 / 1/1 / final / GT mask, plus a contact sheet (default dir `vis_ms/`) |
| `In_vis_compare.py` | `python In_vis_compare.py --ckpt runs/xxx/last.pt --datasets IRSTD-1k --n 8 --mid prob --has_target` | Four panels (input / intermediate / prediction / GT), default dir `vis_compare/` |
| same | `--mid prior` / `attn` / `gate` / `energy` / `rarity` | Panel 2 becomes the prior map, the 1/8 cross-attention map, the gate map, or the 1/2-level Haar high-frequency energy; **`rarity` is currently the same image as `attn`** (compatibility name) |
| `In_vis_arch.py` | `python In_vis_arch.py` (both figures, 200 dpi) | `vis_arch/架构图1_前向数据流.png`, `vis_arch/架构图2_模块内部.png` |
| same | `--which flow` / `--which modules`, `--out` (figure 1 path), `--modules` (figure 2 path), `--dpi` | Draw one figure, or change output paths / resolution |

`In_vis_compare.py --mid` details: `prob` takes the foreground channel of `out["logits"]` and draws the threshold as a
white contour; `prior` and `energy` are computed from the input on the fly (`local_contrast_prior()` and `HaarWT`) and
need no model output; `attn` and `gate` require `xattn` to be on (A9/A10), otherwise a `KeyError` is raised.

`In_vis_wch.py` / `In_vis_prior.py` / `In_vis_arch_hf.py` are not part of the current workflow; use them only to explain
historical designs.

### 13.1 Benchmark script: `In_bench.py`

```bash
python In_bench.py --only module --ch 128     # four downsamplers + three upsample modes + WTConv/Haar reference
python In_bench.py --only model --width aligned --batch 4 --sizes 512,384,256
python In_bench.py                            # both sections
```

- Downsampling section: input 4×ch×256×256 (`--ch` defaults to 128); compares `WaveletDown` (dual branch), `DSConv k=4`,
  `DSConv k=3` and `maxpool+1×1`, printing parameters, forward, and forward+backward.
- Upsampling section: input 4×(2·ch)×32×32; compares `UpDual` in `haar` / `deconv` / `bilinear` modes.
- The WTConv section is a historical reference only (the block is not in the network) and also times a single Haar WT/IWT.
- Whole-model section: `--sizes` defaults to `512,384,256`; prints forward-only, one step (fwd+bwd+AdamW) and img/s, plus
  current allocation and the recommended limit under MPS.

Measured here (M5 Pro / MPS, aligned 5.19 M, batch 4): 512 forward 389 ms, step 1196 ms; 384 197/689 ms; 256 95/316 ms;
85 MB allocated at batch 4 / 512.

---

## 14. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Loss stuck near 0.69 | Zero target pixels, or everything padded away | `python In_dataset.py --dataset IRSTD-1k --n 3` to check pixel counts; confirm `resolve_mask` matches the mask naming |
| Pd pinned at 1.0 with Fa in the millions of ppm | Output is all-positive (untrained, or lr too high) | Look at the 0.05 row of `sweep_last.json`; check `--lr` was not raised |
| `Fa@Pd0.9 = N/A` | No threshold reaches Pd ≥ 0.9 | Check the `pd` column of `log.csv`; usually not converged or a bad checkpoint |
| `ValueError: input H,W must be multiples of 16` | Feeding an arbitrary-size image straight to the model | Go through `TinyObjDataset.pad_to_multiple(..., 32)` or `PadCollate` |
| Loss becomes nan and all weights are nan | Tversky's `(1−tv)^0.75` backpropagates inf×0 at tv=1 | Confirm the `TV_FLOOR` clamp still exists; the trainer already has gradient guard rails and `last.pt` protection |
| `invalid value encountered in cast` | nan in probabilities, `astype(uint8)` fails | `SegEvaluator` currently applies `nan_to_num` and warns; if it still happens, check whether that code was edited |
| MPS reports an op is not implemented | Missing MPS kernel | `PYTORCH_ENABLE_MPS_FALLBACK=1` (falls back to CPU, slower) |
| Training is slow | 512 native + batch 8 + aligned | Run `python In_bench.py --only model` for the real step time; then consider `--crop 384` or `--width lite` |
| Out of memory | Usually not a memory issue | batch 4 @ 512 allocates only 85 MB; if truly short, lower batch or crop |
| Test numbers look too good | Used `best_test_iou.pt` | Report from `last.pt` |
| `KeyError: 'attn3'` | `--mid attn/gate` with a checkpoint whose `xattn` is off (A1–A8) | Use an A9/A10 checkpoint, or `--mid prob/prior/energy` |
| `ModuleNotFoundError: matplotlib` | Plotting dependency missing | `pip install -r requirements.txt` |

---

## 15. Reproduction checklist (for the paper)

```bash
# 0) environment
source .venv/bin/activate

# 1) splits (identical to SCTransNet, image by image)
python make_splits_std.py

# 2) train once per dataset, take last.pt at a fixed epoch count
python In_train_daw.py --datasets IRSTD-1k   --width aligned --batch 8 --epochs 200 --tag final_IRSTD
python In_train_daw.py --datasets NUAA-SIRST --width aligned --batch 8 --epochs 200 --tag final_NUAA
python In_train_daw.py --datasets NUDT-SIRST --width aligned --batch 8 --epochs 200 --tag final_NUDT

# 3) report (last.pt only)
python In_test_daw.py --ckpt runs/final_IRSTD/last.pt --datasets IRSTD-1k

# 4) ablations (A1/A4/A5/A7/A8/A9/A10), same seed, same epoch count
for a in A1 A4 A5 A7 A8 A9 A10; do
  python In_train_daw.py --datasets IRSTD-1k --ablate $a --epochs 100 --tag abl_$a
done

# 5) figures
python In_vis_arch.py
python In_vis_ms.py --ckpt runs/final_IRSTD/last.pt --datasets IRSTD-1k --n 6 --has_target --sheet ms.png
python In_vis_compare.py --ckpt runs/final_IRSTD/last.pt --datasets IRSTD-1k --n 8 --has_target --mid prob
python In_probe.py --ckpt runs/final_IRSTD/last.pt --datasets IRSTD-1k --mode all
```

`IRSTD-1k` at 512 native, batch 8, runs about 240–250 s/epoch, so 200 epochs is roughly 13 hours; `NUDT-SIRST` at 256
takes about a quarter of that. When scheduling a single card, run IRSTD and NUDT first — NUAA is the smallest and can go
last.

---

## 16. Checklist when changing the code

1. New blocks must have an **exact identity initial value** (zero init or centring), otherwise the first 10 epochs are
   drowned by background.
2. Do not add pooling, low-frequency weighting or large dilation at 1/1 or 1/2 (hard constraint r ≤ d_s/2).
3. Do not replace a skip with an attention-weighted average; additive residual only.
4. After editing, run `python In_model_daw.py --test`: Haar error < 1e-4, parameter counts, `logits` shape and
   `ms_final == "1/1"` are all checked.
5. After changing the loss, run a 20-step miniature training and confirm `main`, `ms_*` and `gate` in `parts` are all
   non-zero.
6. Run `python In_bench.py --only module` afterwards: `WaveletDown` / `UpDual` timings should not be an order of
   magnitude off the numbers recorded here.
