"""模块级基准：先测耗时再谈结构。

用来回答三个和当前代码直接相关的问题：

1. **下采样到底贵多少**：`WaveletDown`（DSConv k=4 + Haar 双分支 + ChanFuse2）vs
   单纯的 stride-2 depthwise（k=3 / k=4）vs maxpool+1×1。双分支融合是 v2 的主体开销。
2. **上采样三档**：`UpDual(mode="haar" / "deconv" / "bilinear")`，对应 A10 与消融档。
3. **WTConv 的历史包袱**：`WTConv2d` 已不在网络里（2026-11-23 删除），这里保留对照，
   因为当时删它的理由就是「FLOPs 只有 1/10、MPS 上反而慢 3–4 倍」，这张表是那条结论的证据。

用法：
    python In_bench.py                        # 默认：模块对比 + 整网 512/384/256
    python In_bench.py --device cpu           # 和 CPU 对比
    python In_bench.py --only model           # 只测整网
    python In_bench.py --only module --width aligned
"""

from __future__ import annotations

import argparse
import time
from typing import List

import torch
import torch.nn as nn

from In_model_daw import (HaarIWT, HaarWT, UpDual, WaveletDown, WTConv2d,
                          build_model)
from In_utils import count_params, get_device, human_num, sync_device


def timed(fn, warmup=3, iters=10, device=None) -> float:
    for _ in range(warmup):
        fn()
    sync_device(device)
    t0 = time.time()
    for _ in range(iters):
        fn()
    sync_device(device)
    return (time.time() - t0) / iters * 1000.0     # ms


def _bwd(m, x, device):
    """返回一个「前向 + 反向 + 清梯度」的闭包；每次新建计算图。"""
    def run():
        y = m(x).sum()
        y.backward()
        m.zero_grad(set_to_none=True)
    return run


def bench_down(device: torch.device, ch: int = 128) -> None:
    """下采样：WaveletDown vs 单分支深度可分离 vs maxpool。输入 256×256（=512 输入的 1/2）。"""
    print(f"\n[下采样] 256×256 → 128×128, {ch}→{2 * ch}  ch")
    print(f"{'module':34s} {'params':>9s} {'fwd ms':>8s} {'fwd+bwd ms':>11s}")
    x = torch.randn(4, ch, 256, 256, device=device)

    cases = [
        ("WaveletDown 双分支(k=4)", WaveletDown(ch, 2 * ch)),
        ("DSConv k=4（v2 卷积分支）", nn.Sequential(
            nn.Conv2d(ch, ch, 4, 2, 1, groups=ch, bias=False),
            nn.Conv2d(ch, 2 * ch, 1, bias=False),
            nn.BatchNorm2d(2 * ch), nn.GELU())),
        ("DSConv k=3（v1 卷积分支）", nn.Sequential(
            nn.Conv2d(ch, ch, 3, 2, 1, groups=ch, bias=False),
            nn.Conv2d(ch, 2 * ch, 1, bias=False),
            nn.BatchNorm2d(2 * ch), nn.GELU())),
        ("maxpool2 + 1×1", nn.Sequential(
            nn.MaxPool2d(2), nn.Conv2d(ch, 2 * ch, 1, bias=False),
            nn.BatchNorm2d(2 * ch), nn.GELU())),
    ]
    for name, m in cases:
        m = m.to(device)
        with torch.no_grad():
            t_f = timed(lambda: m(x), device=device)
        t_b = timed(_bwd(m, x, device), warmup=2, iters=6, device=device)
        print(f"{name:34s} {human_num(count_params(m)):>9s} {t_f:8.2f} {t_b:11.2f}")


def bench_up(device: torch.device, ch: int = 256) -> None:
    """上采样：UpDual 三档，1/16→1/8（32×32 → 64×64）。"""
    print(f"\n[上采样] 32×32 → 64×64, {ch}→{ch // 2}  ch")
    x = torch.randn(4, ch, 32, 32, device=device)
    print(f"{'mode':12s} {'params':>9s} {'fwd ms':>8s} {'fwd+bwd ms':>11s}")
    for mode in ("haar", "deconv", "bilinear"):
        up = UpDual(ch, ch // 2, mode=mode).to(device)
        with torch.no_grad():
            t_f = timed(lambda: up(x), device=device)
        t_b = timed(_bwd(up, x, device), warmup=2, iters=6, device=device)
        print(f"{mode:12s} {human_num(count_params(up)):>9s} {t_f:8.2f} {t_b:11.2f}")


def bench_wtconv(device: torch.device, ch: int = 256) -> None:
    """WTConv vs 同通道 depthwise 7×7（WTConv 已不在网络，仅作历史对照）。"""
    print(f"\n[WTConv 对照·已不在网络] ch={ch}")
    print(f"{'module':28s} {'res':>7s} {'params':>9s} {'fwd ms':>8s} {'bwd ms':>8s}")
    for hw, name in ((64, "1/8 (512 输入)"), (32, "1/16 (512 输入)")):
        x = torch.randn(4, ch, hw, hw, device=device)
        wtc = WTConv2d(ch, 3, 2).to(device)
        dw7 = nn.Conv2d(ch, ch, 7, padding=3, groups=ch).to(device)
        f1, f2 = timed(lambda: wtc(x), device=device), timed(lambda: dw7(x), device=device)
        b1 = timed(_bwd(wtc, x, device), warmup=2, iters=6, device=device)
        b2 = timed(_bwd(dw7, x, device), warmup=2, iters=6, device=device)
        print(f"{'WTConv ℓ=2 k=3':28s} {name:>7s} {human_num(count_params(wtc)):>9s} {f1:8.2f} {b1:8.2f}")
        print(f"{'depthwise 7×7':28s} {name:>7s} {human_num(count_params(dw7)):>9s} {f2:8.2f} {b2:8.2f}")
        print(f"{'→ 倍率 (WT/dw)':28s} {name:>7s} {'':>9s} {f1 / f2:8.2f} {b1 / b2:8.2f}")

    print("\n[Haar 单次变换] 4×256×64×64")
    x = torch.randn(4, ch, 64, 64, device=device)
    wt, iwt = HaarWT(ch).to(device), HaarIWT(ch).to(device)
    t_wt = timed(lambda: wt(x), device=device)
    ll, h = HaarWT.split(wt(x))
    t_iwt = timed(lambda: iwt(ll, h), device=device)
    print(f"  WT {t_wt:.2f} ms  IWT {t_iwt:.2f} ms")


def bench_model(device: torch.device, sizes: List[int], batch: int, width: str) -> None:
    print(f"\n[整网] device={device} width={width} batch={batch}")
    model = build_model(width).to(device)
    n = count_params(model)
    print(f"参数 {human_num(n)} ({n / 1e6:.2f} M)")
    print(f"{'size':>6s} {'fwd ms':>8s} {'fwd+bwd+opt ms':>15s} {'img/s':>7s}")
    for s in sizes:
        x = torch.randn(batch, 1, s, s, device=device)
        model.eval()
        with torch.no_grad():
            t_fwd = timed(lambda: model(x), device=device)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        y = (torch.rand(batch, 1, s, s, device=device) > 0.999).long().squeeze(1)
        crit = nn.CrossEntropyLoss()

        def step():
            out = model(x)["logits"]
            loss = crit(out, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        t_step = timed(step, warmup=2, iters=5, device=device)
        print(f"{s:6d} {t_fwd:8.1f} {t_step:15.1f} {batch * 1000 / t_step:7.2f}")
    if device.type == "mps":
        print(f"MPS 当前分配 {torch.mps.current_allocated_memory() / 2 ** 20:.0f} MB / "
              f"建议上限 {torch.mps.recommended_max_memory() / 2 ** 20:.0f} MB")


def main() -> None:
    ap = argparse.ArgumentParser(description="DAW-UNet 模块与整网基准")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--only", default="all", choices=["all", "module", "model"])
    ap.add_argument("--width", default="aligned", help="整网宽度档 lite/aligned/wide")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--sizes", default="512,384,256")
    ap.add_argument("--ch", type=int, default=128, help="模块基准的通道数")
    a = ap.parse_args()
    dev = get_device(a.device)
    if a.only in ("all", "module"):
        bench_down(dev, a.ch)
        bench_up(dev, a.ch * 2)
        bench_wtconv(dev, a.ch * 2)
    if a.only in ("all", "model"):
        bench_model(dev, [int(s) for s in a.sizes.split(",")], a.batch, a.width)


if __name__ == "__main__":
    main()
