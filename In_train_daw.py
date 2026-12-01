"""训练 DAW-UNet。

配合 In_model_daw.py（结构）与 In_loss.py（逐图 Tversky + 类别归一化 focal）。
命令行完整用法见 README.md，这里只强调三件事：

1) 分辨率不要 resize。红外 5 px 目标 resize 到 256 会直接消失，所以默认原图直送，
   只 pad 到 32 的倍数；显存/速度不够时用 --crop 384 随机裁，而不是缩放。
2) 选模型不要只看 loss。没有 val：每轮直接在**测试集**上算 IoU / nIoU / Pd / Fa，并做阈值扫描
   拿 Fa@Pd0.9（主指标）。这些数字只能用来看收敛，不能拿来早停或挑权重——那就是在测试集上调参。
   论文数字请用固定轮次的 last.pt（SCTransNet 的口径就是跑满固定 epoch 取末轮）。
3) MPS 上 amp 基本没收益（省不了显存带宽），默认关。

典型：
    python In_train_daw.py --datasets NUDT-SIRST --epochs 150 --batch 4
    python In_train_daw.py --datasets IRSTD-1k --epochs 150 --batch 4 --crop 384
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from In_dataset import PadCollate, SizeBucketBatchSampler, build_dataset
from In_loss import DAWUNetLoss
from In_model_daw import DAWUNet, build_model
from In_utils import (SegEvaluator, count_params, fa_at_pd, fmt_metrics, get_device,
                      human_num, save_json, set_seed, sync_device, sweep_thresholds)

# ---------------------------------------------------------------------------
# 消融档位：与设计文档 §08 的 A1–A10 一一对应，逐级叠加
# ---------------------------------------------------------------------------
ABLATIONS: Dict[str, Dict] = {
    # ⚠ 2026-11-23：WCH（网络外先验）与 WTConv/WTBlock 已从网络里物理删除，
    # 因此旧档位里的 wch / wch_gate / wch_iso / wch_cross / wtconv 五个键全部剔除。
    # 旧命令行的 A2 / A3 / A6 现在与相邻活档等价（名字保留，只为不破坏历史脚本），
    # 真正的消融轴只剩 6 根：msblock / dsconv / ca / spa / xattn / up_mode。
    #
    # 阶梯设计：A1 是「最朴素 U 形」参照，逐档只加一个模块，A10 = 完整模型。
    "A1": dict(msblock=False, dsconv=False, ca=False, spa=False, xattn=False,
               up_mode="bilinear"),
    "A2": dict(msblock=False, dsconv=False, ca=False, spa=False, xattn=False,
               up_mode="bilinear"),          # = A1（旧 A2 只差 WCH 门，已无意义）
    "A3": dict(msblock=False, dsconv=False, ca=False, spa=False, xattn=False,
               up_mode="bilinear"),          # = A1（旧 A3 是三道门，已无意义）
    # A4：浅层换多半径 MSBlock
    "A4": dict(msblock=True, dsconv=False, ca=False, spa=False, xattn=False,
               up_mode="bilinear"),
    # A5：下采样换 stride-2 depthwise（替代 maxpool，保峰值）
    "A5": dict(msblock=True, dsconv=True, ca=False, spa=False, xattn=False,
               up_mode="bilinear"),
    "A6": dict(msblock=True, dsconv=True, ca=False, spa=False, xattn=False,
               up_mode="bilinear"),          # = A5（旧 A6 是 WTConv，已删除）
    # A7：加 9 处通道注意力
    "A7": dict(msblock=True, dsconv=True, ca=True, spa=False, xattn=False,
               up_mode="bilinear"),
    # A8：编码器 SSA 出 memory（解码器仍用「拼接 + 1×1」，无交叉注意力）
    "A8": dict(msblock=True, dsconv=True, ca=True, spa=True, xattn=False,
               up_mode="bilinear"),
    # A9：解码器交叉注意力（标准 QKV：Q←解码侧 SSA，K/V←同尺度 memory），仍用双线性上采样
    "A9": dict(msblock=True, dsconv=True, ca=True, spa=True, xattn=True,
               up_mode="bilinear"),
    # A10：上采样换成「逆小波 + 双线性」双分支（= 完整模型）
    "A10": dict(msblock=True, dsconv=True, ca=True, spa=True, xattn=True,
                up_mode="haar"),
}
FULL = ABLATIONS["A10"]
MODEL_KEYS = list(FULL.keys())


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="训练 DAW-UNet（红外小目标分割）",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    # 数据
    p.add_argument("--data_root", default="datasets", help="数据集根目录（内含 <ds>/images 与 masks）")
    p.add_argument("--splits_dir", default="splits_std", help="划分目录（make_splits_std.py 生成）")
    p.add_argument("--datasets", default="IRSTD-1k",
                   help="逗号分隔，可多数据集拼接训练，如 IRSTD-1k,NUDT-SIRST")
    p.add_argument("--crop", type=int, default=0,
                   help="训练随机裁剪边长。默认 0 = 原图直送（不改尺寸，三个数据集都按原始分辨率进网络）")
    p.add_argument("--bucket", dest="bucket", action="store_true", default=True,
                   help="按原图尺寸分桶拼 batch：不改图，只把尺寸接近的图放一起，减少 padding 浪费")
    p.add_argument("--no_bucket", dest="bucket", action="store_false",
                   help="关掉分桶（完全随机拼批，尺寸差异大时 padding 会翻倍）")
    p.add_argument("--workers", type=int, default=0, help="DataLoader 进程数（macOS 上 0 最省事）")
    # 模型
    p.add_argument("--arch", default="daw", choices=["daw"], help="目前只有 daw")
    p.add_argument("--width", default="aligned", choices=["lite", "aligned", "wide"],
                   help="宽度预设：lite 2.5M / aligned 5.2M / wide 约 9M（v2 默认 aligned）")
    p.add_argument("--width_list", default="", help="直接指定 5 段通道数，如 32,64,128,256,512（优先于 --width）")
    p.add_argument("--ablate", default="A10", choices=sorted(ABLATIONS.keys()),
                   help="按使用说明 §11 的档位一键切换结构（A10=完整模型）")
    p.add_argument("--attn_budget", type=int, default=1024,
                   help="空间注意力的全局预算：token 数 ≤ 它就走整图注意力，否则按窗口切")
    p.add_argument("--attn_dim", type=int, default=64, help="注意力的投影维度 d")
    p.add_argument("--attn_heads", type=int, default=4, help="注意力头数")
    p.add_argument("--win", type=int, default=8, help="窗口边长（token），越小越省显存")
    p.add_argument("--wt_level", type=int, default=2,
                   help="空转：WTConv 已移出网络，仅为兼容旧命令行")
    p.add_argument("--no_deep", action="store_true",
                   help="关掉深监督与门监督（只留主头损失；预测图照常出）")
    p.add_argument("--up_mode", default="auto", choices=["auto", "haar", "deconv", "bilinear"],
                   help="覆盖 --ablate 里的上采样档（auto=按档位）")
    # 训练
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪范数，0=不裁")
    p.add_argument("--amp", action="store_true", help="混合精度（MPS 上收益很小，默认关）")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--test_every", type=int, default=50,
                   help="每 N 轮用当前权重在测试集上评一次并更新最佳权重（最后一轮必评）")
    p.add_argument("--max_steps", type=int, default=0, help="每轮最多走 N 步（0=全量，调试用）")
    # 损失
    p.add_argument("--w_tversky", type=float, default=1.0)
    p.add_argument("--w_focal", type=float, default=1.0)
    p.add_argument("--w_deep", type=float, default=0.1, help="空转：深监督总量由 --ms_w 决定")
    p.add_argument("--xa_v", default="memory", choices=["query", "memory"],
                   help="交叉注意力的 V 从哪来：memory=标准式（Q 解码侧，K/V 来自 memory，默认）")
    p.add_argument("--ms_fuse", action="store_true",
                   help="消融：四档（1/8/1/4/1/2/1/1）在对数几率域融合成最终图（默认关，最终图=1/1头）")
    p.add_argument("--ms_w", default="0.25,0.5,0.75,0.0",
                   help="四档预测图（1/8,1/4,1/2,1/1）各自的损失权重，逗号分隔")
    p.add_argument("--ms_anneal", default="none", choices=["none", "cos", "linear"],
                   help="深监督权重退火：none=固定（旧行为，可复现历史结果）；"
                        "cos=½(1+cosπp) 前段温和、末段归零；linear=(1-p)")
    p.add_argument("--ms_anneal_pow", type=float, default=1.0,
                   help="退火曲线的幂次，>1 提前压低（例如 2.0 = 前 1/3 就降到 0.44）")
    p.add_argument("--w_prior", type=float, default=0.1,
                   help="空转：模型不输出 prior，该项永不触发")
    p.add_argument("--w_gate", type=float, default=0.1)
    p.add_argument("--neg_weight", type=float, default=0.5, help="focal 负类权重 w_neg")
    # 设备与产物
    p.add_argument("--device", default="auto", help="auto/cpu/mps/cuda")
    p.add_argument("--out", default="runs", help="产物根目录")
    p.add_argument("--tag", default="", help="运行标签（默认自动生成）")
    p.add_argument("--resume", default="", help="从 checkpoint 继续")
    return p.parse_args()


def model_kwargs(a: argparse.Namespace) -> Dict:
    cfg = dict(ABLATIONS[a.ablate])
    cfg["deep"] = not a.no_deep
    cfg["ms_fuse_on"] = bool(a.ms_fuse)
    cfg["xa_v"] = a.xa_v
    if a.up_mode != "auto":
        cfg["up_mode"] = a.up_mode
    cfg["attn_budget"] = a.attn_budget
    cfg["attn_dim"] = a.attn_dim
    cfg["attn_heads"] = a.attn_heads
    cfg["win"] = a.win
    cfg["wt_level"] = a.wt_level
    if a.width_list:
        cfg["width"] = [int(x) for x in a.width_list.split(",")]
        cfg["arch_width"] = "custom"
    else:
        cfg["width"] = a.width
        cfg["arch_width"] = a.width
    return cfg


def build_from_cfg(cfg: Dict) -> DAWUNet:
    kw = {k: cfg[k] for k in MODEL_KEYS if k in cfg}
    kw.update(deep=cfg.get("deep", True), attn_budget=cfg.get("attn_budget", 1024),
              attn_dim=cfg.get("attn_dim", 64), attn_heads=cfg.get("attn_heads", 4),
              win=cfg.get("win", 8), wt_level=cfg.get("wt_level", 2),
              ms_fuse_on=cfg.get("ms_fuse_on", False),
              xa_v=cfg.get("xa_v", "memory"))
    width = cfg.get("width", "lite")
    if isinstance(width, (list, tuple)):
        return build_model("lite", width=width, **kw)
    return build_model(width, **kw)


@torch.no_grad()
def evaluate(model: DAWUNet, loader: DataLoader, device: torch.device,
             loss_fn: Optional[DAWUNetLoss] = None, keep_raw: bool = True):
    model.eval()
    ev = SegEvaluator(thr=0.5, keep_raw=keep_raw)
    tot_loss = 0.0
    n = 0
    for batch in loader:
        img = batch["image"].to(device, non_blocking=True)
        msk = batch["mask"].to(device, non_blocking=True)
        val = batch["valid"].to(device, non_blocking=True)
        out = model(img)
        if loss_fn is not None:
            l = loss_fn(out, msk, val)["loss"]
            tot_loss += float(l)
            n += 1
        prob = torch.softmax(out["logits"], dim=1)[:, 1:2]
        for i in range(img.shape[0]):
            ev.update(prob[i, 0].float().cpu().numpy(),
                      msk[i, 0].cpu().numpy(),
                      val[i, 0].cpu().numpy(), thr=0.5)
    s = ev.summary()
    if loss_fn is not None:
        s["loss"] = tot_loss / max(n, 1)
    return s, ev.raw


def grad_total_norm(params) -> torch.Tensor:
    """所有梯度的 L2 范数。用 foreach 把 283 个张量的 norm 合成一次 kernel 发射。"""
    gs = [p.grad for p in params if p.grad is not None]
    if not gs:
        return torch.zeros(())
    try:
        return torch.stack([n.float() for n in torch._foreach_norm(gs)]).pow(2).sum().sqrt()
    except Exception:
        return torch.stack([g.detach().float().pow(2).sum() for g in gs]).sum().sqrt()


def params_finite(model: DAWUNet) -> bool:
    """整网权重是否全部有限（每轮存盘前查一次，避免把 nan 权重写成 last.pt）。"""
    try:
        n = torch.stack([t.float().norm() for t in torch._foreach_norm(
            [p.detach() for p in model.parameters()])]).sum()
    except Exception:
        n = torch.stack([p.detach().float().pow(2).sum()
                         for p in model.parameters()]).sum()
    return bool(torch.isfinite(n).item())


def train_one_epoch(model, loader, loss_fn, opt, scaler, device, epoch, epochs,
                    grad_clip=1.0, amp=False, max_steps=0) -> Dict[str, float]:
    """一个 epoch。

    ★ 数值护栏（epoch 30 整网塌成 nan 后补的）：
      一个 batch 的梯度只要出一次 NaN，clip_grad_norm_ 会先把 nan 当成 total_norm，
      coef = clip/nan = nan，于是 283 个参数一次性全被乘成 nan，之前 30 轮白跑。
      所以这里在 backward 之后先算梯度范数：非有限就丢掉这个 batch 的梯度、不 step。
      配合 In_loss.py 里 Tversky 的下限夹取，正常数据下这个护栏不会触发。
    """
    model.train()
    tot, tot_main, tot_deep = 0.0, 0.0, 0.0
    n, skipped = 0, 0
    ev = SegEvaluator(thr=0.5, keep_raw=False)   # 训练批上的即时 IoU / nIoU（只做监控）
    t0 = time.time()
    pbar = tqdm(loader, desc=f"epoch {epoch}/{epochs}", ncols=88, leave=False)
    for i, batch in enumerate(pbar):
        img = batch["image"].to(device, non_blocking=True)
        msk = batch["mask"].to(device, non_blocking=True)
        val = batch["valid"].to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        clip = grad_clip if grad_clip > 0 else 1e9        # 为了照样拿到 total_norm
        if amp:
            with torch.autocast(device_type=device.type, dtype=torch.float16):
                out = model(img)
                res = loss_fn(out, msk, val)
                loss = res["loss"]
            if not torch.isfinite(loss):
                skipped += 1
                pbar.set_postfix(loss="nan-skip", skip=skipped)
                continue
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                total = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                if not torch.isfinite(total):
                    skipped += 1
                    opt.zero_grad(set_to_none=True)
                    pbar.set_postfix(loss="nan-skip", skip=skipped)
                    continue
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                total = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                if not torch.isfinite(total):
                    skipped += 1
                    opt.zero_grad(set_to_none=True)
                    pbar.set_postfix(loss="nan-skip", skip=skipped)
                    continue
                opt.step()
        else:
            out = model(img)
            res = loss_fn(out, msk, val)
            loss = res["loss"]
            if not torch.isfinite(loss):
                skipped += 1
                pbar.set_postfix(loss="nan-skip", skip=skipped)
                continue
            loss.backward()
            # clip_grad_norm_ 顺手把 total_norm 返回给我们：复用这一次归约，
            # 不额外多花一次 283 个张量的 foreach norm（实测那一步要 0.12 s/step）
            total = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            if not torch.isfinite(total):
                skipped += 1
                opt.zero_grad(set_to_none=True)
                pbar.set_postfix(loss="nan-skip", skip=skipped)
                continue
            opt.step()

        tot += float(loss.detach())
        tot_main += float(res["parts"]["main"])
        tot_deep += float(res["parts"].get("deep", torch.zeros(())))
        n += 1
        # 训练批上的即时 IoU / nIoU：直接复用这一次前向的 logits，不额外跑一遍网络。
        # 注意这是「train() 模式 + 已增广」的数字，和测试集口径不同，只用于看训练是否在学。
        with torch.no_grad():
            prob = torch.softmax(out["logits"].detach().float(), dim=1)[:, 1:2]
            for j in range(img.shape[0]):
                ev.update(prob[j, 0].cpu().numpy(), msk[j, 0].cpu().numpy(),
                          val[j, 0].cpu().numpy(), thr=0.5)
        pbar.set_postfix(loss=f"{tot / n:.4f}")
        if max_steps and i + 1 >= max_steps:
            break
    sync_device(device)
    if skipped:
        print(f"  ⚠ epoch {epoch} 丢掉了 {skipped} 个非有限（nan/inf）batch，权重未被污染")
    s = ev.summary()
    return {"loss": tot / max(n, 1), "main": tot_main / max(n, 1),
            "deep": tot_deep / max(n, 1), "iou": s["iou"], "niou": s["niou"],
            "sec": time.time() - t0, "skipped": skipped}


def main() -> None:
    a = parse_args()
    set_seed(a.seed)
    device = get_device(a.device)
    datasets = [s.strip() for s in a.datasets.split(",") if s.strip()]
    tag = a.tag or f"{a.ablate}_{a.width}_{datasets[0]}_c{a.crop or 'full'}_b{a.batch}_s{a.seed}"
    out_dir = os.path.join(a.out, tag)
    os.makedirs(out_dir, exist_ok=True)

    # ---- 数据：只有 train / test，没有 val
    train_ds = build_dataset(a.data_root, a.splits_dir, datasets, "train",
                             crop=a.crop, augment=True)
    test_ds = build_dataset(a.data_root, a.splits_dir, datasets, "test", crop=0, augment=False)
    collate = PadCollate()
    pin = (device.type == "cuda")
    if a.crop == 0 and a.bucket:
        # 原图直送 + 分桶：批内尺寸接近，padding 从 2–3 倍降到 10% 以内
        batch_sampler = SizeBucketBatchSampler(train_ds, a.batch, shuffle=True,
                                              drop_last=len(train_ds) > a.batch,
                                              seed=a.seed)
        train_loader = DataLoader(train_ds, batch_sampler=batch_sampler, num_workers=a.workers,
                                  collate_fn=collate, pin_memory=pin)
    else:
        train_loader = DataLoader(train_ds, batch_size=a.batch, shuffle=True, num_workers=a.workers,
                                  collate_fn=collate, drop_last=len(train_ds) > a.batch,
                                  pin_memory=pin)
    # 测试集也用分桶拼批（不打乱），评估一次要 664 次前向，batch=1 太慢；
    # pad 区由 valid 掩膜标出，拼批不影响任何指标
    test_sampler = SizeBucketBatchSampler(test_ds, a.batch, shuffle=False,
                                          drop_last=False, seed=a.seed)
    test_loader = DataLoader(test_ds, batch_sampler=test_sampler, num_workers=a.workers,
                             collate_fn=collate, pin_memory=pin)

    # ---- 模型
    cfg = model_kwargs(a)
    model = build_from_cfg(cfg).to(device)
    n_par = count_params(model)
    print(f"device={device} | 消融档 {a.ablate} | 宽度 {cfg['width']} | "
          f"参数 {human_num(n_par)} ({n_par/1e6:.2f} M)")
    print(f"训练 {len(train_ds)} 张 / 测试 {len(test_ds)} 张（无 val，每 {a.test_every} 轮在测试集上评一次）| "
          f"输入={'原图直送' if a.crop == 0 else f'裁 {a.crop}'} | "
          f"分桶={'开' if (a.crop == 0 and a.bucket) else '关'} | "
          f"每轮 {len(train_loader)} 批, batch={a.batch}, epochs={a.epochs}")

    ms_w = [float(x) for x in a.ms_w.split(",") if x.strip()]
    loss_fn = DAWUNetLoss(w_tversky=a.w_tversky, w_focal=a.w_focal, w_deep=a.w_deep,
                          w_prior=a.w_prior, w_gate=a.w_gate, w_neg=a.neg_weight,
                          use_deep=not a.no_deep, ms_weights=ms_w,
                          ms_anneal=a.ms_anneal, ms_anneal_pow=a.ms_anneal_pow).to(device)
    if a.ms_anneal != "none":
        print(f"深监督退火 {a.ms_anneal}（pow={a.ms_anneal_pow}）："
              f"w 从 {ms_w} 衰减到 0，末轮只剩主头")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(a.epochs, 1))
    scaler = torch.amp.GradScaler(device.type, enabled=False) if a.amp else None

    start_epoch, best_iou, best_ep = 0, -1.0, 0
    if a.resume:
        ck = torch.load(a.resume, map_location=device)
        r = model.load_state_dict(ck["model"], strict=False)
        if r.unexpected_keys:
            print(f"[resume] 忽略 {len(r.unexpected_keys)} 个已删除模块的键")
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        start_epoch = ck.get("epoch", 0)
        if "sched" in ck:
            sched.load_state_dict(ck["sched"])
            # 续训到更多轮时，旧 ckpt 的 T_max 会把 lr 卡在 0（余弦已在旧总轮数处归零）。
            # 总轮数变了就重建调度器，把 base_lr 拉回 --lr，last_epoch 对齐到 start_epoch。
            if int(ck["sched"].get("T_max", a.epochs)) != int(a.epochs):
                for g in opt.param_groups:
                    g["lr"] = a.lr
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
                for _ in range(start_epoch):      # 把余弦曲线推到续训点（150 步，瞬时）
                    sched.step()
                print(f"[resume] 总轮数 {ck['sched'].get('T_max')} → {a.epochs}，"
                      f"lr 调度重建并从 ep{start_epoch} 接续（lr {sched.get_last_lr()[0]:.2e}）")
        best_iou = ck.get("best_iou", -1.0)
        best_ep = ck.get("epoch", 0)
        print(f"已恢复 {a.resume}（epoch {start_epoch}）")

    save_json(os.path.join(out_dir, "config.json"),
              {**vars(a), "model_cfg": cfg, "params": n_par,
           "device": str(device), "n_train": len(train_ds), "n_test": len(test_ds)})

    csv_path = os.path.join(out_dir, "log.csv")
    csv_f = open(csv_path, "w", newline="", encoding="utf-8")
    writer = csv.writer(csv_f)
    cols = ("epoch", "lr", "ms_scale", "train_loss", "train_main", "train_deep",
            "train_iou", "train_niou", "test_loss",
            "test_iou", "test_niou", "pd", "fa_ppm", "precision", "recall",
            "fapd_thr", "fapd_ppm", "sec")
    writer.writerow(cols)
    history: List[Dict] = []

    for epoch in range(start_epoch + 1, a.epochs + 1):
        # 深监督退火：按本轮在训练总进度上的位置设缩放（none 时恒为 1.0）
        ms_scale = loss_fn.set_progress((epoch - 1) / max(a.epochs - 1, 1))
        tr = train_one_epoch(model, train_loader, loss_fn, opt, scaler, device,
                             epoch, a.epochs, a.grad_clip, a.amp, a.max_steps)
        sched.step()
        lr = opt.param_groups[0]["lr"]
        row = dict(epoch=epoch, lr=lr, ms_scale=round(ms_scale, 5),
                   train_loss=tr["loss"], train_main=tr["main"],
                   train_deep=tr["deep"], train_iou=tr["iou"], train_niou=tr["niou"],
                   sec=tr["sec"])

        # 训练轮只打训练指标，不碰测试集。每 --test_every 轮（默认 50）以及最后一轮，
        # 才用当前权重在测试集上评一次；IoU 创新高就存成 best_test_iou.pt。
        # 提醒：这个"最佳"是拿测试集挑的，只能当回滚点，论文数字仍用固定轮次的 last.pt。
        do_test = (a.test_every > 0 and epoch % a.test_every == 0) or (epoch == a.epochs)
        if do_test and len(test_ds) > 0:
            s, raw = evaluate(model, test_loader, device, loss_fn, keep_raw=True)
            # 阈值扫描：主指标 Fa@Pd0.9，扫 0.05–0.95
            thrs = [round(x, 2) for x in np.arange(0.05, 0.96, 0.05)] + [0.96, 0.97, 0.98, 0.99]
            sweep = sweep_thresholds(raw, thrs)
            fapd = next((r for r in sweep if r.get("is_fa_pd09")), None)
            row.update(test_loss=s["loss"], test_iou=s["iou"], test_niou=s["niou"], pd=s["pd"],
                       fa_ppm=s["fa_ppm"], precision=s["precision"], recall=s["recall"],
                       fapd_thr=fapd["thr"] if fapd else float("nan"),
                       fapd_ppm=fapd["fa_ppm"] if fapd else float("nan"))

            improved = s["iou"] > best_iou
            if improved:
                best_iou, best_ep = s["iou"], epoch
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                            "sched": sched.state_dict(), "epoch": epoch,
                            "best_iou": best_iou, "cfg": cfg, "args": vars(a),
                            "test": {k: float(v) for k, v in s.items()}},
                           os.path.join(out_dir, "best_test_iou.pt"))
            save_json(os.path.join(out_dir, "sweep_last.json"), sweep)
            print(f"[{epoch:3d}] train {tr['loss']:.4f} | IoU {tr['iou']:.3f} | "
                  f"nIoU {tr['niou']:.3f} | TEST {fmt_metrics(s)}"
                  + (f" | Fa@Pd0.9 {fapd['fa_ppm']:.1f} ppm @thr={fapd['thr']:.2f}" if fapd else "")
                  + f" | 历史最佳 IoU {best_iou:.4f} @ep{best_ep}"
                  + ("  ← 已存 best_test_iou.pt" if improved else "")
                  + f" | {tr['sec']:.0f}s")
        else:
            print(f"[{epoch:3d}] train {tr['loss']:.4f} | main {tr['main']:.4f} | "
                  f"deep {tr['deep']:.4f} | IoU {tr['iou']:.3f} | nIoU {tr['niou']:.3f} | "
                  f"lr {lr:.1e} | {tr['sec']:.0f}s")

        writer.writerow([row.get(k, "") for k in cols])
        csv_f.flush()
        history.append({k: (float(v) if isinstance(v, (int, float)) else v) for k, v in row.items()})
        save_json(os.path.join(out_dir, "history.json"), history)

        ok = params_finite(model)
        if ok:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "epoch": epoch,
                        "best_iou": best_iou, "cfg": cfg, "args": vars(a)},
                       os.path.join(out_dir, "last.pt"))
        else:
            # 权重已含 nan：宁可让 last.pt 停在上一轮，也不要把它覆盖成不可恢复的状态
            print(f"  ⚠ epoch {epoch} 权重含 nan/inf，last.pt 保持上一轮，训练终止。"
                  f"回退用 --resume {os.path.join(out_dir, 'best_test_iou.pt')}")
            break
        if epoch == start_epoch + 1 and a.max_steps:
            print("（--max_steps 试跑：只跑 1 轮）")
            break

    csv_f.close()
    print(f"完成。产物在 {out_dir}/  : last.pt / best_test_iou.pt / log.csv / history.json / sweep_last.json")
    print("⚠ 报数请用 last.pt（或固定轮次的产物）。best_test_iou.pt 是拿测试集挑出来的，"
          "存在选择偏差，只能当回滚点，不能作为论文数字。")


if __name__ == "__main__":
    main()
