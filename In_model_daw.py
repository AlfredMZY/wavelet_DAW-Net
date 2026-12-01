"""DAW-UNet：面向红外小目标检测的小波—双注意力 U 型网络。

设计文档见 DAW-UNet网络设计.html（同目录）。本文件逐模块对应文档章节：

    §03  WCH          小波条件高通，产生 1 通道先验 P（三道门 + noisy-OR）
    §04  MSBlock      浅层并联多半径 depthwise，dilation 受「采样间距 ≤ 目标半径」硬约束
         WTConv       ECCV 2024 小波卷积，只放 1/8、1/16，只当上下文
         ASPPLite     深层膨胀金字塔（含 r=1 与全局池化，避免 gridding）
    §05  SSA          编码器每级空间自注意力（窗口化多头）；产出的 memory 送到解码器同尺度
         XATTN        解码器交叉注意力：上采样特征当 Q，编码器 memory 当 K/V
    §06  WaveletUp    k=s=2 转置卷积 + Haar 合成核，结构性无棋盘；可回注编码器细节子带
    §07  ChannelAttention  9 处 SE-lite，初值恒等
         MultiScaleHead  1/16、1/8、1/4、1/2、1/1 各出一张预测图，插到原分辨率后 1×1 融合
                         （仿 SCTransNet 的 M1..M5 + MΣ；融合结果是唯一的最终预测）

三条硬不变量（改代码时不要破坏）：
    1) 前两层（1/1、1/2）只做保峰值操作：小核、小 dilation、无池化、无低频加权；
    2) WTConv 只在 1/8、1/16；WaveletUp 的细节回注只在 1/2、1/4；
    3) 1/1 不做空间注意力（不做下采样，也不产生 skip）；1/2 起可以有，但**原始 skip
       永远是载体**，注意力只以加法残差的形式进去，绝不用加权平均去替换 skip。

v2（针对「小目标两次下采样就消失」）六处改动，全部零初始化开局等价于 v1：
    ① WaveletDown 高通回注：y_wave = W_l(LL⊙(1+tanhβ·E)) + W_h[LH;HL;HH]，W_h 零初始化
    ② DSConv 卷积核 3→4（k=4,s=2 每个输出覆盖全部 4 个相位，2 px 目标不跨窗被切）
    ③ bottleneck 加全局 SSA（spa4，N=1024 时走全局分支）
    ④ 解码器粗门控细 skip：e_i ← e_i ⊙ (1+tanh γ_i · ↑σ(Conv(d_{i+1})))，γ 零初始化
    ⑤ 全分辨率先验调制（只在 1/1、1/2）：P = max_j σ((x−blur_j)/(blur_j+ε))，
       s0 ← s0⊙(1+tanhδ₀·P)，e1 ← e1⊙(1+tanhδ₁·↓P)，δ 零初始化
    ⑥ 配套 In_loss：1/8 档 GT 改为 MaxPool8 + 3×3 高斯（只学存在性）

自检：python In_model_daw.py --test
"""

from __future__ import annotations

import argparse
import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Haar 小波基（正交，Wᵀ = W⁻¹；用 0.5 归一化，2×2 上正好正交）
#   LL = ½[[1, 1], [1, 1]]    LH = ½[[1,−1], [1,−1]]
#   HL = ½[[1, 1], [−1,−1]]   HH = ½[[1,−1], [−1, 1]]
# ---------------------------------------------------------------------------
_HAAR = torch.tensor([
    [[1.0, 1.0], [1.0, 1.0]],      # LL
    [[1.0, -1.0], [1.0, -1.0]],    # LH：竖向差分
    [[1.0, 1.0], [-1.0, -1.0]],    # HL：横向差分
    [[1.0, -1.0], [-1.0, 1.0]],    # HH：对角差分
]) * 0.5


def haar_weight(ch: int, dtype=torch.float32) -> torch.Tensor:
    """groups=ch 的 2×2 卷积核：输出通道按 [LL¹,LH¹,HL¹,HH¹, LL²,…] 逐通道交错。"""
    return _HAAR.to(dtype).view(4, 1, 2, 2).repeat(ch, 1, 1, 1).contiguous()


class HaarWT(nn.Module):
    """2×2 stride-2 正交 Haar 分析。输出 (B, 4C, H/2, W/2)，逐通道交错。"""

    def __init__(self, ch: int):
        super().__init__()
        self.ch = ch
        self.register_buffer("w", haar_weight(ch), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2] % 2 or x.shape[-1] % 2:
            x = F.pad(x, (0, x.shape[-1] % 2, 0, x.shape[-2] % 2), mode="replicate")
        return F.conv2d(x, self.w, stride=2, groups=self.ch)

    @staticmethod
    def split(y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """(LL, 高子带[LH,HL,HH])，高子带三通道拼接。"""
        ll = y[:, 0::4]
        h = torch.cat([y[:, 1::4], y[:, 2::4], y[:, 3::4]], dim=1)
        return ll, h


class HaarIWT(nn.Module):
    """Haar 综合：转置卷积（k=s=2）+ 同一个正交核，逐通道 groups，可完美重构。"""

    def __init__(self, ch: int):
        super().__init__()
        self.ch = ch
        self.conv = nn.ConvTranspose2d(4 * ch, ch, 2, stride=2, groups=ch, bias=False)
        with torch.no_grad():
            self.conv.weight.copy_(haar_weight(ch, self.conv.weight.dtype))
        self.conv.weight.requires_grad_(False)

    def forward(self, ll: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        b, c, hh, ww = ll.shape
        y = ll.new_zeros((b, 4 * c, hh, ww))
        y[:, 0::4] = ll
        y[:, 1::4] = h[:, :c]
        y[:, 2::4] = h[:, c:2 * c]
        y[:, 3::4] = h[:, 2 * c:]
        return self.conv(y)


# ---------------------------------------------------------------------------
# §04.2 WTConv（Finder et al., ECCV 2024）
# ---------------------------------------------------------------------------
class WTConv2d(nn.Module):
    """Y = IWT(Conv(W, WT(X)))，级联 ℓ 级：每级只把 LL 再分解，粗级输出加回本级 LL 槽位。

    参数：ℓ · 4ck²；感受野 2^ℓ·k。
    归一化只做 channel-wise scaling（论文明确说不能对各子带分别做 BN，那会破坏与原域
    归一化的对应关系）。
    """

    def __init__(self, ch: int, kernel_size: int = 3, level: int = 2):
        super().__init__()
        self.level = level
        self.ch = ch
        self.wt = HaarWT(ch)
        self.iwt = HaarIWT(ch)
        self.dw = nn.ModuleList([
            nn.Conv2d(3 * ch, 3 * ch, kernel_size, padding=kernel_size // 2, groups=3 * ch)
            for _ in range(level)
        ])
        self.scale = nn.ParameterList([nn.Parameter(torch.ones(3 * ch)) for _ in range(level)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._recurse(x, 0)

    def _recurse(self, x: torch.Tensor, i: int) -> torch.Tensor:
        ll, h = self.wt.split(self.wt(x))
        h = self.dw[i](h) * self.scale[i].view(1, -1, 1, 1)
        if i + 1 < self.level:
            # 奇数尺寸时 HaarWT 内部补了一行/一列（输出 ceil(H/2)），粗级结果要裁回 ll 的尺寸，
            # 否则 ll + z 会对不齐（原始尺寸如 224×320 在 1/8 上就是 28×40 → 14×20 → 7×10）。
            z = self._recurse(ll, i + 1)
            ll = ll + z[..., :ll.shape[-2], :ll.shape[-1]]
        return self.iwt(ll, h)


class WTBlock(nn.Module):
    """WTConv → 1×1 → BN → GELU，残差。"""

    def __init__(self, ch: int, kernel_size: int = 3, level: int = 2):
        super().__init__()
        self.wtc = WTConv2d(ch, kernel_size, level)
        self.proj = nn.Sequential(
            nn.Conv2d(ch, ch, 1, bias=False),
            nn.BatchNorm2d(ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.proj(self.wtc(x))
        # 同上：奇数尺寸时逆变换可能多出 1 px，裁回原尺寸再做残差
        return x + y[..., :x.shape[-2], :x.shape[-1]]


# ---------------------------------------------------------------------------
# §07 通道注意力（SE-lite），9 处，初值恒等
# ---------------------------------------------------------------------------
class ChannelAttention(nn.Module):
    """GAP → C/8 → GELU → C → 2σ(·)，残差乘。

    用 2σ(·) 而不是 σ(·)：fc2 零初始化时 gate = 2σ(0) = 1，乘上去是恒等变换，
    每个阶段开局等价于没有 CA（和 γ 零初始化是同一个思路）。
    """

    def __init__(self, ch: int, reduction: int = 8):
        super().__init__()
        hid = max(ch // reduction, 4)
        self.fc1 = nn.Conv2d(ch, hid, 1, bias=True)
        self.fc2 = nn.Conv2d(hid, ch, 1, bias=True)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.mean(dim=(2, 3), keepdim=True)
        s = torch.sigmoid(self.fc2(F.gelu(self.fc1(s))))
        return x * (2.0 * s)


def maybe_ca(use: bool, ch: int) -> nn.Module:
    return ChannelAttention(ch) if use else nn.Identity()


# ---------------------------------------------------------------------------
# §04.1 MSBlock：并联多半径，各分支 1×1 后相加（不 concat）
# ---------------------------------------------------------------------------
class MSBlock(nn.Module):
    """dilation 有硬上限 r ≤ d_s/2：1/1 允许 r≤3，1/2 允许 r≤2，1/4 只能 r=1。

    branches 默认 ((3,1),(3,2),(5,1))。每个分支 depthwise + 1×1，参数 9C+5C 量级，
    比三个普通 3×3 便宜一个数量级，MPS 上也是单个 op。
    """

    def __init__(self, ch: int, branches: Sequence[Tuple[int, int]] = ((3, 1), (3, 2), (5, 1))):
        super().__init__()
        self.branches = nn.ModuleList()
        for k, r in branches:
            self.branches.append(nn.Sequential(
                nn.Conv2d(ch, ch, k, padding=r * (k // 2), dilation=r, groups=ch, bias=False),
                nn.Conv2d(ch, ch, 1, bias=False),
            ))
        self.norm = nn.BatchNorm2d(ch)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x
        for b in self.branches:
            y = y + b(x)
        return self.act(self.norm(y))


# ---------------------------------------------------------------------------
# §04.1 深层 ASPP-lite
# ---------------------------------------------------------------------------
class ASPPLite(nn.Module):
    """{r=1,2,4(,8)} 膨胀 depthwise + 全局池化，concat 后 1×1 融合。

    必须带 r=1 与全局分支，否则 1/16 上 dilated conv 会 gridding（采样点落在网格外，
    中间永远采不到）。全局池化给的是「这片背景整体多亮」，正好是深层需要的信息。
    """

    def __init__(self, ch: int, dilations: Sequence[int] = (1, 2, 4), hidden: Optional[int] = None):
        super().__init__()
        hid = hidden or max(ch // 4, 16)
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(ch, ch, 3, padding=d, dilation=d, groups=ch, bias=False),
                nn.Conv2d(ch, hid, 1, bias=False),
            ) for d in dilations
        ])
        self.pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, hid, 1, bias=False),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(hid * (len(dilations) + 1), ch, 1, bias=False),
            nn.BatchNorm2d(ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        outs = [b(x) for b in self.branches]
        g = self.pool(x).expand(-1, -1, h, w)
        return x + self.fuse(torch.cat(outs + [g], dim=1))


# ---------------------------------------------------------------------------
# §05 通用工具（_avg_pool_to / _robust_scale 保留给可视化与外部脚本复用）
# ---------------------------------------------------------------------------
def _avg_pool_to(x: torch.Tensor, grid: Tuple[int, int]) -> torch.Tensor:
    """把特征池化到指定 token 网格。

    不用 adaptive_avg_pool2d：MPS 要求 input/output 尺寸整除，224×320 这类原始尺寸会直接报
    RuntimeError（PyTorch issue #96056）。也不能用 interpolate(mode="area")——它内部就是
    adaptive_avg_pool2d。这里先 replicate 补到整数倍、再做整数倍 avg_pool2d，最后看情况收尾。
    """
    if x.shape[-2:] == tuple(grid):
        return x
    h, w = x.shape[-2:]
    gh, gw = int(grid[0]), int(grid[1])
    if gh <= 0 or gw <= 0:
        return F.interpolate(x, size=(max(gh, 1), max(gw, 1), ), mode="bilinear", align_corners=False)
    fh, fw = int(math.ceil(h / gh)), int(math.ceil(w / gw))
    ph, pw = fh * gh - h, fw * gw - w
    if ph > 0 or pw > 0:
        x = F.pad(x, (0, pw, 0, ph), mode="replicate")
    if fh > 1 or fw > 1:
        x = F.avg_pool2d(x, kernel_size=(fh, fw), stride=(fh, fw))
    if x.shape[-2:] != (gh, gw):
        x = F.interpolate(x, size=(gh, gw), mode="bilinear", align_corners=False)
    return x


def _robust_scale(x: torch.Tensor, q: float = 0.99, eps: float = 1e-6) -> torch.Tensor:
    """逐图、逐通道的 p99 尺度（不参与梯度），避免不同图的辐射动态范围漂移。

    实现用 topk 取第 k 大的值（k = 1% 的像素数），比 torch.quantile 在 MPS 上稳。
    """
    b, c, h, w = x.shape
    n = h * w
    k = max(1, int(round((1.0 - q) * n)))
    with torch.no_grad():
        v, _ = torch.topk(x.detach().flatten(2).float(), k, dim=2, largest=True)
        s = v[..., -1].view(b, c, 1, 1).to(x.dtype)
    return s.clamp_min(eps)


# ---------------------------------------------------------------------------
# §05.1 SSA：编码器每级空间自注意力（窗口化多头）
# ---------------------------------------------------------------------------
def _pad_to(x: torch.Tensor, m: int) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """把 H,W 补到 m 的倍数（replicate）。返回 (补后张量, 原尺寸)。"""
    h, w = x.shape[-2:]
    ph, pw = (m - h % m) % m, (m - w % m) % m
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="replicate")
    return x, (h, w)


def _to_windows(x: torch.Tensor, wh: int, ww: int):
    """(B,C,H,W) → (B·nh·nw, C, wh, ww)；meta 记下原始形状，用于还原。"""
    b, c, h, w = x.shape
    nh, nw = h // wh, w // ww
    xw = x.view(b, c, nh, wh, nw, ww).permute(0, 2, 4, 1, 3, 5).contiguous()
    meta = (b, h, w, nh, nw, wh, ww)
    return xw.view(b * nh * nw, c, wh, ww), meta


def _from_windows(xw: torch.Tensor, meta, c: int) -> torch.Tensor:
    b, h, w, nh, nw, wh, ww = meta
    return (xw.view(b, nh, nw, c, wh, ww)
            .permute(0, 3, 1, 4, 2, 5).contiguous().view(b, c, h, w))


def _attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, heads: int, scale: float):
    """(M,T,d)×(M,S,d)→(M,T,d)，并返回注意力张量 (M,heads,T,S)。

    显式算 A 而不是用 SDPA：一是要拿 A 做注意力质量图（门监督/可视化），
    二是窗口化后 T=S=win² ≤ 4096，显存和速度都不是瓶颈。
    """
    m, t, d = q.shape
    s = k.shape[1]
    hd = d // heads
    q = q.view(m, t, heads, hd).transpose(1, 2)      # M,h,T,hd
    k = k.view(m, s, heads, hd).transpose(1, 2)
    v = v.view(m, s, heads, hd).transpose(1, 2)
    a = torch.softmax((q @ k.transpose(-1, -2)) * scale, dim=-1)
    o = (a @ v).transpose(1, 2).reshape(m, t, d)
    return o, a


def _fit(t: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """把 t 对齐到 ref 的空间尺寸。变尺寸/奇数边时上采样可能差 1–4 px，这里兜底。"""
    if t.shape[-2:] != ref.shape[-2:]:
        t = F.interpolate(t, size=ref.shape[-2:], mode="bilinear", align_corners=False)
    return t


class SpatialSelfAttn(nn.Module):
    """单层空间自注意力（Transformer 编码块的注意力部分）。

        x̂     = GN(x)                                   # 通道归一化，压住 |Q|/|K| 的量级
        q,k,v = 1×1(x̂).chunk(3)
        q,k   = LayerNorm(dim)(q), LayerNorm(dim)(k)     # **per-token LN**：SCTransNet 的关键一招
        A     = softmax(q kᵀ / √head_dim)                # 窗口内全注意力
        x'    = x + proj(A v)

    为什么要窗口：512 输入时 1/2 层是 65536 个 token，全注意力 A 是 4.3 G 个元素，MPS 直接爆。
    窗口 w 时代价 O(N·w²)；w=8 表示每个 token 只看同窗口 8×8 个 token，在原始分辨率上
    相当于 1/2 层看 16 px、1/8 层看 64 px —— 对 5–6 px 的目标足够，剩下的全局信息由
    1/16 的全局注意力（v2③ spa4，N≤budget 时走全局分支）+ 解码器路径带上来。
    """

    def __init__(self, ch: int, dim: int = 64, heads: int = 4, win: int = 8,
                 budget: int = 1024):
        super().__init__()
        self.dim, self.heads, self.win, self.budget = dim, heads, win, budget
        self.scale = (dim // heads) ** -0.5
        self.gn_in = nn.GroupNorm(1, ch)
        self.qkv = nn.Conv2d(ch, 3 * dim, 1, bias=False)
        self.ln_q = nn.LayerNorm(dim)
        self.ln_k = nn.LayerNorm(dim)
        self.proj = nn.Conv2d(dim, ch, 1, bias=False)

    def forward(self, x: torch.Tensor, return_map: bool = False):
        b, c, h, w = x.shape
        # token 少（1/16 且图不大）就做全局；多就窗口化
        if h * w <= self.budget:
            xp, hw0 = x, (h, w)
            wh, ww = h, w
        else:
            xp, hw0 = _pad_to(x, self.win)
            wh = ww = self.win

        qkv = self.qkv(self.gn_in(xp))
        qs, ks, vs = qkv.chunk(3, dim=1)
        qw, meta = _to_windows(qs, wh, ww)
        kw, _ = _to_windows(ks, wh, ww)
        vw, _ = _to_windows(vs, wh, ww)

        q = self.ln_q(qw.flatten(2).transpose(1, 2))     # M,T,d
        k = self.ln_k(kw.flatten(2).transpose(1, 2))
        v = vw.flatten(2).transpose(1, 2)

        o, a = _attn(q, k, v, self.heads, self.scale)    # o: M,T,d
        o = _from_windows(o.transpose(1, 2).contiguous(), meta, self.dim)

        out = xp + self.proj(o)
        if return_map:
            # 每个 token 被多少 query 关注：均值即「谁在提供上下文」
            m = a.mean(dim=(1, 2))                       # M,S
            m = _from_windows(m[:, None], meta, 1)
            m = m / m.amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)
            m = m[..., :hw0[0], :hw0[1]]
            return out[..., :hw0[0], :hw0[1]], m.detach()
        return out[..., :hw0[0], :hw0[1]]


# ---------------------------------------------------------------------------
# §05.2 XATTN：解码器交叉注意力（上采样特征当 Q，编码器 memory 当 K/V）
# ---------------------------------------------------------------------------
class CrossAttnFuse(nn.Module):
    """解码器一级的空间注意力：**先自注意力，再做跨尺度交叉注意力。**

        y    = SSA(up)                 # 自注意力（和编码器同一个窗口化实现）
        Q,V  = 1×1(y)                  # Q、V 都来自解码侧
        K    = 1×1(mem)                # memory 只提供 K
        A    = softmax(QKᵀ/√head_dim)
        out  = proj(A V)               # 加法残差；原始 skip 仍是载体

    **标准式（默认 v_from="memory"）**：Q 来自解码侧自注意力，K、V 都来自同尺度 memory，
    这是"能把编码器内容真正搬过来"的版本。
    v_from="query" 是另一种：V 也取自解码侧，交叉注意力退化成"用编码器相似度做加权的解码
    特征重排"（局部加权平均，峰值保真度差，但不会引入编码器的糊涂内容），仅作消融对照。
    """

    def __init__(self, ch: int, dim: int = 64, heads: int = 4, win: int = 8,
                 budget: int = 1024, v_from: str = "memory"):
        super().__init__()
        assert v_from in ("query", "memory"), v_from
        self.v_from = v_from
        self.dim, self.heads, self.win, self.budget = dim, heads, win, budget
        self.scale = (dim // heads) ** -0.5
        self.ssa = SpatialSelfAttn(ch, dim=dim, heads=heads, win=win, budget=budget)
        self.gn_q = nn.GroupNorm(1, ch)
        self.gn_kv = nn.GroupNorm(1, ch)
        self.q = nn.Conv2d(ch, dim, 1, bias=False)          # Q ← 解码侧（自注意力输出）
        self.k = nn.Conv2d(ch, dim, 1, bias=False)          # K ← memory
        # V ← memory（标准式）；v_from="query" 时 V ← 解码侧，这个模块就不建
        self.vm = nn.Conv2d(ch, dim, 1, bias=False) if v_from == "memory" else None
        self.vq = nn.Conv2d(ch, dim, 1, bias=False) if v_from == "query" else None
        self.ln_q = nn.LayerNorm(dim)
        self.ln_k = nn.LayerNorm(dim)
        self.proj = nn.Conv2d(dim, ch, 1, bias=False)

    def forward(self, up: torch.Tensor, mem: torch.Tensor):
        if mem.shape[-2:] != up.shape[-2:]:
            mem = F.interpolate(mem, size=up.shape[-2:], mode="bilinear", align_corners=False)
        b, _, h, w = up.shape

        y = self.ssa(up)                     # 先自注意力：既压掉孤立噪声，也给出 Q/V 的源
        if h * w <= self.budget:
            yp, mp, hw0 = y, mem, (h, w)
            wh = ww = h
        else:
            yp, hw0 = _pad_to(y, self.win)
            mp, _ = _pad_to(mem, self.win)
            wh = ww = self.win

        qw, meta = _to_windows(self.q(self.gn_q(yp)), wh, ww)            # Q：解码侧
        kw, _ = _to_windows(self.k(self.gn_kv(mp)), wh, ww)              # K：memory
        if self.vm is not None:
            vv = self.vm(self.gn_kv(mp))                                 # V：memory（标准）
        else:
            vv = self.vq(self.gn_q(yp))                                  # V：解码侧（消融）
        vw, _ = _to_windows(vv, wh, ww)

        q = self.ln_q(qw.flatten(2).transpose(1, 2))
        k = self.ln_k(kw.flatten(2).transpose(1, 2))
        v = vw.flatten(2).transpose(1, 2)

        o, a = _attn(q, k, v, self.heads, self.scale)
        o = _from_windows(o.transpose(1, 2).contiguous(), meta, self.dim)
        out = self.proj(o)

        m = a.mean(dim=(1, 2))                           # M,S
        m = _from_windows(m[:, None], meta, 1)
        m = (m / m.amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)).detach()
        if h * w > self.budget:
            out, m = out[..., :h, :w], m[..., :h, :w]
        return out, m


# §06 WaveletUp：k=s=2 + Haar 合成核
# ---------------------------------------------------------------------------
class ChanFuse2(nn.Module):
    """两路特征的**通道注意力融合**：GAP 拼接 → MLP → 每通道 2 路 softmax → 加权和。

        s   = [GAP(a); GAP(b)]                 # (B, 2C)
        w   = softmax_2(x)( fc2(GELU(fc1(s))) + prior )   # 每通道一组 (w_a, w_b)
        out = w_a ⊙ a + w_b ⊙ b

    fc2 零初始化 → 开局 w 完全由 prior 决定；prior=(1.0, −1.0) 即 0.88 / 0.12，
    融合后的行为不会在第一步就偏离"以哪一路为主"的设定。
    """

    def __init__(self, ch: int, reduction: int = 8, prior=(1.0, -1.0)):
        super().__init__()
        hid = max(ch // reduction, 4)
        self.fc1 = nn.Conv1d(2 * ch, hid, 1, bias=True)
        self.fc2 = nn.Conv1d(hid, 2 * ch, 1, bias=True)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        self.prior = nn.Parameter(torch.tensor(prior, dtype=torch.float32))

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        s = torch.cat([a.mean((2, 3)), b.mean((2, 3))], dim=1)[..., None]   # B,2C,1
        w = self.fc2(F.gelu(self.fc1(s))).view(a.shape[0], 2, -1, 1, 1)
        w = torch.softmax(w + self.prior.view(1, 2, 1, 1, 1), dim=1)
        return a * w[:, 0] + b * w[:, 1]


class WaveletDown(nn.Module):
    """双分支下采样：① 普通卷积下采样（DSConv，保峰值） ② Haar 小波下采样。

        y_conv = DSConv(x)                                  # stride-2 depthwise + 1×1
        LL,H   = HaarWT(x)                                  # 正交、零相位：无 aliasing
        E      = √(LH²+HL²+HH²)                             # 逐通道方向能量（0 参数）
        y_wave = 1×1( LL ⊙ (1 + tanh(β)·E) )                # 细节回注：小目标在高频里更亮
        out    = ChanFuse2(y_conv, y_wave)                  # 通道注意力融合，初值偏向卷积

    为什么 LL 不会毁掉 5 px 目标：LL 是 2×2 均值，相对对比度按 k/4 衰减（k=窗内目标像素数）。
    5 px 目标每窗约 4–5 个目标像素 → 基本不掉；2–3 px 的会掉到 20–45%，那一档交给卷积分支。

    v2① 高通回注：LL 里目标/背景比是 O(k/4)，而 LH/HL/HH 的背景响应≈0、目标响应是
    O(Δ)，所以 2 px 目标在 1/4 层的边缘能量是满幅的——以前 h 只被压成标量 E 然后扔掉，
    现在以加法形式送下去（不参与 softmax 竞争，LL 仍是直流载体）：
        y_wave = W_l(LL ⊙ (1 + tanh(β)·E)) + W_h [LH, HL, HH]，W_h 零初始化
    """

    def __init__(self, c_in: int, c_out: int, use_depthwise: bool = True,
                 prior=(1.0, -1.0)):
        super().__init__()
        self.conv = DSConv(c_in, c_out, use_depthwise=use_depthwise)
        self.wt = HaarWT(c_in)
        self.wproj = nn.Conv2d(c_in, c_out, 1, bias=False)
        self.hproj = nn.Conv2d(3 * c_in, c_out, 1, bias=False)      # v2① 高通支路
        nn.init.zeros_(self.hproj.weight)                             # 开局 ≡ v1
        self.beta = nn.Parameter(torch.tensor(0.5))          # tanh(0.5)=0.46，开局就带一点细节
        self.fuse = ChanFuse2(c_out, prior=prior)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        yc = self.conv(x)
        y = self.wt(x)
        ll, h = HaarWT.split(y)
        c = ll.shape[1]
        e = (h[:, :c].pow(2) + h[:, c:2 * c].pow(2) + h[:, 2 * c:].pow(2) + 1e-8).sqrt()
        yw = self.wproj(ll * (1.0 + torch.tanh(self.beta) * e)) + self.hproj(h)
        if yw.shape[-2:] != yc.shape[-2:]:
            yw = F.interpolate(yw, size=yc.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(yc, yw)


class UpDual(nn.Module):
    """双分支上采样：① 逆小波合成 ② 传统双线性，通道注意力融合。

        wave: 1×1 → 4·hid → HaarIWT（固定正交合成核，×2，结构性无棋盘）→ 1×1 + BN + GELU
        conv: 双线性 ×2 → 1×1 + BN + GELU                                  （最稳、最锐）
        out : ChanFuse2(wave, conv)，初值 0.88/0.12 偏向逆小波分支

    mode="deconv"/"bilinear" 时退化成单分支，仅用于消融。
    """

    def __init__(self, c_in: int, c_out: int, mode: str = "haar"):
        super().__init__()
        self.mode = mode
        if mode == "haar":
            self.hid = max(c_out // 2, 16)
            self.proj = nn.Conv2d(c_in, 4 * self.hid, 1, bias=False)
            self.iwt = HaarIWT(self.hid)
            self.outw = nn.Sequential(nn.Conv2d(self.hid, c_out, 1, bias=False),
                                      nn.BatchNorm2d(c_out), nn.GELU())
            self.outc = nn.Sequential(nn.Conv2d(c_in, c_out, 1, bias=False),
                                      nn.BatchNorm2d(c_out), nn.GELU())
            self.fuse = ChanFuse2(c_out, prior=(1.0, -1.0))
        elif mode == "deconv":
            self.deconv = nn.Sequential(
                nn.ConvTranspose2d(c_in, c_out, 4, stride=2, padding=1),
                nn.BatchNorm2d(c_out), nn.GELU())
        elif mode == "bilinear":
            self.lin = nn.Sequential(
                nn.Conv2d(c_in, c_out, 1, bias=False), nn.BatchNorm2d(c_out), nn.GELU())
        else:
            raise ValueError(f"未知的 up mode: {mode}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        target = (x.shape[-2] * 2, x.shape[-1] * 2)
        if self.mode == "haar":
            ll, h = HaarWT.split(self.proj(x))
            yw = self.outw(self.iwt(ll, h))
            if yw.shape[-2:] != target:
                yw = F.interpolate(yw, size=target, mode="bilinear", align_corners=False)
            yc = self.outc(F.interpolate(x, size=target, mode="bilinear", align_corners=False))
            return self.fuse(yw, yc)
        if self.mode == "deconv":
            return self.deconv(x)
        return self.lin(F.interpolate(x, size=target, mode="bilinear", align_corners=False))


# ---------------------------------------------------------------------------
# §03 WCH：小波条件高通，产生先验 P
# ---------------------------------------------------------------------------
class WCH(nn.Module):
    """把「前景抑制背景」从「再调一个预处理算子」变成「这片背景允不允许高频存在」。

    上支路（候选）：目标尺度的细节能量 E_j = ‖LH,HL,HH‖₂，j_d = 1,2
    下支路（门）：
        结构门 g    S_b = |LH₃|+|HL₃| → 5×5 blur → g = τ²/(τ²+S_b²)，夹到 [g_min,1]
        各向同性 ρ  ρ = 2|LH||HL| / (LH²+HL²)     一维细线 → ρ→0
        跨尺度 c   c = min(E₁,E₂) / max(E₁,E₂)     1 px 坏点只在小尺度亮 → c→0
    融合：noisy-OR  P = 1 − ∏(1 − p_j)

    门为什么用「大尺度高频」而不是「低频亮度」：5 px 目标在 j=2 上占 1.2–1.5 个单元，
    它的能量会进背景估计，减完只剩甜甜圈（top-hat 的老问题）；在 j=3 上只占 0.6–0.8 个
    单元，贡献不到单格的 1/64，几乎不影响背景，也不会产生大尺度边缘。所以 S_b 在目标处
    接近 0（门开），在云边地形处很大（门关）。
    """

    def __init__(self, use_gate: bool = True, use_iso: bool = True, use_cross: bool = True,
                 g_min: float = 0.3, blur_k: int = 5):
        super().__init__()
        self.use_gate = use_gate
        self.use_iso = use_iso
        self.use_cross = use_cross
        self.g_min = g_min
        self.wt = HaarWT(1)
        self.tau = nn.Parameter(torch.tensor(0.6))       # 结构门阈值（归一化域）
        self.tau_p = nn.Parameter(torch.tensor(0.5))     # 软归一化阈值
        self.blur_k = blur_k

    def _energy(self, h: torch.Tensor) -> torch.Tensor:
        return (h.pow(2).sum(dim=1, keepdim=True) + 1e-8).sqrt()

    def _iso(self, h: torch.Tensor) -> torch.Tensor:
        lh, hl = h[:, 0:1].abs(), h[:, 1:2].abs()
        return 2 * lh * hl / (lh.pow(2) + hl.pow(2) + 1e-8)

    def forward(self, img: torch.Tensor, return_parts: bool = False):
        b, _, h, w = img.shape
        y1 = self.wt(img)
        ll1, h1 = HaarWT.split(y1)
        ll2, h2 = HaarWT.split(self.wt(ll1))
        _, h3 = HaarWT.split(self.wt(ll2))

        e1 = self._energy(h1)                     # B,1,H/2,W/2
        e2 = self._energy(h2)                     # B,1,H/4,W/4
        e1n = e1 / _robust_scale(e1)
        e2n = e2 / _robust_scale(e2)

        # 跨尺度一致性：真目标在两个尺度都亮，1 px 坏点只在小尺度亮
        e2_up = F.interpolate(e2n, size=e1n.shape[-2:], mode="bilinear", align_corners=False)
        if self.use_cross:
            c = torch.minimum(e1n, e2_up) / (torch.maximum(e1n, e2_up) + 1e-6)
        else:
            c = torch.ones_like(e1n)

        # 结构门：大尺度高频（背景结构边缘）
        g = torch.ones_like(e1n)
        if self.use_gate:
            sb = (h3[:, 0:1].abs() + h3[:, 1:2].abs())
            sb = sb / _robust_scale(sb)
            if self.blur_k > 1:
                sb = F.avg_pool2d(sb, self.blur_k, stride=1, padding=self.blur_k // 2)
            tau2 = F.softplus(self.tau).pow(2)
            g_raw = tau2 / (tau2 + sb.pow(2) + 1e-8)
            g = self.g_min + (1 - self.g_min) * g_raw
            g = F.interpolate(g, size=e1n.shape[-2:], mode="bilinear", align_corners=False)

        p1 = e1n * g * c
        if self.use_iso:
            p1 = p1 * self._iso(h1)

        c2 = F.interpolate(c, size=e2n.shape[-2:], mode="bilinear", align_corners=False)
        g2 = F.interpolate(g, size=e2n.shape[-2:], mode="bilinear", align_corners=False)
        p2 = e2n * g2 * c2
        if self.use_iso:
            p2 = p2 * self._iso(h2)

        soft = F.softplus(self.tau_p).clamp_min(1e-3)
        p1 = (p1 / (p1 + soft)).clamp(0, 1)
        p2 = (p2 / (p2 + soft)).clamp(0, 1)

        p1u = F.interpolate(p1, size=(h, w), mode="bilinear", align_corners=False)
        p2u = F.interpolate(p2, size=(h, w), mode="bilinear", align_corners=False)
        prior = 1 - (1 - p1u) * (1 - p2u)          # noisy-OR：任一尺度判为前景就保留

        if return_parts:
            f = lambda t: F.interpolate(t, size=(h, w), mode="bilinear", align_corners=False)
            return prior, {"p1": p1u, "p2": p2u, "gate": f(g), "consistency": f(c),
                           "energy1": f(e1n), "energy2": f(e2n)}
        return prior


# ---------------------------------------------------------------------------
# 下采样：stride-2 depthwise + 1×1（保峰值，不用 maxpool 也不用 stride-2 普通卷积）
# ---------------------------------------------------------------------------
class DSConv(nn.Module):
    """stride-2 depthwise + 1×1：不做 maxpool，峰值不会被邻域平均掉。

    v2② 卷积核 3→4：k=3,s=2 的每个输出只覆盖 2×2 个相位，2 px 目标可能骑在两个输出的
    交界被各切一半；k=4,s=2 让每个输出看到全部 4 个相位，目标至少完整落在一个输出里。
    参数 9c→16c，输出尺寸公式不变。
    """

    def __init__(self, c_in: int, c_out: int, use_depthwise: bool = True):
        super().__init__()
        if use_depthwise:
            self.block = nn.Sequential(
                nn.Conv2d(c_in, c_in, 4, stride=2, padding=1, groups=c_in, bias=False),
                nn.Conv2d(c_in, c_out, 1, bias=False),
                nn.BatchNorm2d(c_out),
                nn.GELU(),
            )
        else:
            # A5 的对照组：传统 maxpool 下采样（位置精度量化到 2 px）
            self.block = nn.Sequential(
                nn.MaxPool2d(2),
                nn.Conv2d(c_in, c_out, 1, bias=False),
                nn.BatchNorm2d(c_out),
                nn.GELU(),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class PlainBlock(nn.Module):
    """A4 的对照组：单个 depthwise 3×3 + 1×1 + BN + GELU 残差，参数量与 MSBlock 同量级。"""

    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1, groups=ch, bias=False)
        self.proj = nn.Conv2d(ch, ch, 1, bias=False)
        self.norm = nn.BatchNorm2d(ch)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(x + self.proj(self.conv(x))))


# ---------------------------------------------------------------------------
# 主网络
# ---------------------------------------------------------------------------
MS_ORDER = ("1/8", "1/4", "1/2", "1/1")

# v2⑤ 全分辨率局部对比先验（零参数）：只看「比周围亮多少」，不看绝对亮度。
#   P = max_{j∈{3,5,7}} σ( (x − blur_j(x)) / (blur_j(x) + ε) )
# 红外图像 ∈[0,1]（In_dataset.read_gray），blur_j 是 j×j 均值；平滑背景 → 比值≈0，
# 小亮斑 → 比值≈Δ/背景 → 接近 1。三个尺度取 max 兼顾 1 px 与 5 px。
_PRIOR_KERNELS = (3, 5, 7)
_PRIOR_EPS = 1e-3


def local_contrast_prior(img: torch.Tensor) -> torch.Tensor:
    """img: (B,1,H,W) ∈[0,1] → P: (B,1,H,W) ∈(0,1)。"""
    best = None
    for k in _PRIOR_KERNELS:
        blur = F.avg_pool2d(img, k, stride=1, padding=k // 2, count_include_pad=False)
        r = (img - blur) / blur.clamp_min(_PRIOR_EPS)
        s = torch.sigmoid(r)
        best = s if best is None else torch.maximum(best, s)
    return best


class DAWUNet(nn.Module):
    """U 形：4 次下采样到 1/16，对称回到 1/1，四级跳跃。

    参数：
        width       (32,64,128,256,512) 轻量版 / (48,96,192,384,768) 容量对齐版
        ca          9 处通道注意力（Stem/E1/E2/E3/B/D3/D2/D1/D0）
        spa         编码器每级空间自注意力（1/2、1/4、1/8、1/16）
        xattn       解码器交叉注意力（1/8、1/4、1/2 三层，Q=上采样，K/V=编码 memory）
        up_mode     haar / deconv / bilinear（A10 与消融档位的差异之一）
        wch / wch_gate / wch_iso / wch_cross   空转：WCH 已移出网络（类仍在文件里，仅历史对照）
        deep        多尺度分支损失开关（预测图无论开关都会输出；见 §8.3(12) MultiScaleHead）
        win / attn_heads / attn_dim / attn_budget   注意力窗口、头数、投影维度、全局预算

    注：DSRA 与 CSFA 已删除（实测分别塌缩与休眠），旧参数名 dsra/csfa/learn_lambda/token_cap
    仍被接受但只做向后兼容映射：dsra→spa、csfa→xattn。
    """

    def __init__(self, width: Sequence[int] = (48, 96, 192, 384, 768),
                 ca: bool = True, spa: bool = True, xattn: bool = True,
                 up_mode: str = "haar", wch: bool = True,
                 wch_gate: bool = True, wch_iso: bool = True, wch_cross: bool = True,
                 deep: bool = True,
                 msblock: bool = True, dsconv: bool = True, wtconv: bool = True,
                 wt_level: int = 2, attn_dim: int = 64, attn_heads: int = 4,
                 win: int = 8, attn_budget: int = 1024,
                 ms_fuse_on: bool = False, xa_v: str = "memory",
                 # ---- 已废弃，仅向后兼容 ----
                 dsra: Optional[bool] = None, csfa: Optional[bool] = None,
                 learn_lambda: Optional[bool] = None, token_cap: Optional[int] = None):
        super().__init__()
        c0, c1, c2, c3, c4 = width
        self.width = tuple(width)
        if dsra is not None:
            spa = bool(dsra)
        if csfa is not None:
            xattn = bool(csfa)
        self.use_ca, self.use_spa, self.use_xattn = ca, spa, xattn
        self.use_ms, self.use_wtconv = msblock, wtconv
        # False（默认）：四档（1/8/1/4/1/2/1/1）只做「各自上采样到原图 → 各自算损失」，最终预测图 = 1/1 头
        # True（旧行为/消融用）：四档在对数几率域融合成一张图当最终预测
        self.ms_fuse_on = ms_fuse_on
        self.deep = deep
        self.xa_v = xa_v
        self.up_mode = up_mode
        self.attn_kw = dict(dim=attn_dim, heads=attn_heads, win=win, budget=attn_budget)

        # v2⑤ 先验调制系数（零初始化 → 开局恒等）。只在 1/1（s0）和 1/2（e1）上用，
        # 对应硬不变量 2 允许细节回注的两层。
        self.delta0 = nn.Parameter(torch.zeros(()))
        self.delta1 = nn.Parameter(torch.zeros(()))

        # §03 前端：只吃灰度图。WCH（网络外的小波先验 P）已整段删除
        self.stem_gray = nn.Conv2d(1, c0, 3, padding=1, bias=False)
        self.stem_ca = maybe_ca(ca, c0)
        # 1/1：目标 6.3 px，允许 r≤3 → {3×3 r=1, 3×3 r=2, 5×5 r=1}
        mkb = (lambda c, br: MSBlock(c, br)) if msblock else (lambda c, br: PlainBlock(c))
        self.stem_ms = nn.Sequential(mkb(c0, ((3, 1), (3, 2), (5, 1))), mkb(c0, ((3, 1), (3, 2), (5, 1))))
        self.stem_out_ca = maybe_ca(ca, c0)

        # 编码器：每级下采样 = 「普通卷积 + 小波」双分支 + 通道注意力融合
        # 1/2 层融合初值压得更偏卷积（LL 对 2–3 px 目标会掉对比度）
        self.down1 = WaveletDown(c0, c1, use_depthwise=dsconv, prior=(1.8, -1.8))
        # 1/2：目标 3.2 px，允许 r≤2
        self.e1_ms = nn.Sequential(mkb(c1, ((3, 1), (3, 2))), mkb(c1, ((3, 1), (3, 2))))
        self.e1_ca = maybe_ca(ca, c1)

        self.down2 = WaveletDown(c1, c2, use_depthwise=dsconv, prior=(0.8, -0.8))
        # 1/4：目标 1.6 px，任何 dilation 都采样不到 → 只并联 r=1 的 3×3 与 5×5
        if msblock:
            self.e2_blk = nn.Sequential(
                nn.Conv2d(c2, c2, 3, padding=1, groups=c2, bias=False),
                nn.Conv2d(c2, c2, 5, padding=2, groups=c2, bias=False),
                nn.Conv2d(c2, c2, 1, bias=False), nn.BatchNorm2d(c2), nn.GELU())
        else:
            self.e2_blk = nn.Sequential(
                nn.Conv2d(c2, c2, 3, padding=1, groups=c2, bias=False),
                nn.Conv2d(c2, c2, 1, bias=False), nn.BatchNorm2d(c2), nn.GELU())
        self.e2_ca = maybe_ca(ca, c2)

        self.down3 = WaveletDown(c2, c3, use_depthwise=dsconv, prior=(0.0, 0.0))
        self.e3_aspp = ASPPLite(c3, (1, 2, 4))
        self.e3_ca = maybe_ca(ca, c3)

        self.down4 = WaveletDown(c3, c4, use_depthwise=dsconv, prior=(-0.5, 0.5))
        # 1/16 不再挂 ASPP/SE：实测 b_aspp 输出恒等于输入（‖out−in‖/‖in‖=0.000，
        # drop 探针 ΔIoU=0.0000），b_ca 是逐通道常数缩放、被后续 BN 完全吸收。
        # 二者合计 674.8k + ~33k 参数，零贡献，已删（2.57M → 1.89M）。

        # §05.1 编码器空间自注意力：1/2、1/4、1/8 三级各出一份 memory 送解码器。
        #   v2③ 1/16 bottleneck 也挂一个 SSA：该级没有配对解码层、不出 memory，输出只作为
        #   up3 的输入。512 输入下 1/16 是 32×32=1024 ≤ budget → 走全局分支，代价
        #   2·N²·d ≈ 0.13 GFLOP。v1 的 SpatialSelfAttn 注释里承诺的「1/16 全局注意力」
        #   直到 v2 才真正存在；1/2–1/8 的窗口注意力看不到的结构化背景（云边、海岸线）
        #   由这里补。
        spa_mk = (lambda ch: SpatialSelfAttn(ch, **self.attn_kw)) if spa else (lambda ch: nn.Identity())
        self.spa1 = spa_mk(c1)
        self.spa2 = spa_mk(c2)
        self.spa3 = spa_mk(c3)
        self.spa4 = spa_mk(c4)

        # v2④ 粗门控细 skip：粗一级的解码结果 d_{i+1} 出一张单通道概率图，上采样后
        #   对细 skip 做乘性放大：e_i ← e_i ⊙ (1 + tanh γ_i · ↑p_{i+1})。
        #   粗层给 ROI，细 skip 在 ROI 内被放大（≥1 倍），其余位置不变；载体仍是 e_i。
        #   γ 零初始化 → 开局恒等。1/2、1/4 两级各一组（1/8 没有更粗的解码层可问）。
        self.guide3 = nn.Conv2d(c3, 1, 1)
        self.guide2 = nn.Conv2d(c2, 1, 1)
        for g in (self.guide3, self.guide2):          # 零初始化 → σ(0)=0.5 → 中心化门在开局精确恒等
            nn.init.zeros_(g.weight); nn.init.zeros_(g.bias)
        # γ 不能取 0：门 = 1+tanh(γ)(2σ(g)−1)，γ=0 会把 W_guide 的梯度整体乘没（两段式启动）。γ0=0.5 → 开局仍恒等，W_guide 第一步就有梯度。
        self.gam3 = nn.Parameter(torch.full((), 0.5))
        self.gam2 = nn.Parameter(torch.full((), 0.5))

        # §05.2 解码器交叉注意力（1/8、1/4、1/2 三层；关掉时退回「拼接 + 1×1」）
        xa_mk = (lambda ch: CrossAttnFuse(ch, v_from=xa_v, **self.attn_kw)) if xattn else (lambda ch: None)
        self.xa3, self.xa2, self.xa1 = xa_mk(c3), xa_mk(c2), xa_mk(c1)
        fuse_mk = lambda cin, cout: nn.Sequential(
            nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.GELU())
        self.d3_fuse = nn.Identity() if xattn else fuse_mk(2 * c3, c3)
        self.d2_fuse = nn.Identity() if xattn else fuse_mk(2 * c2, c2)
        self.d1_fuse = nn.Identity() if xattn else fuse_mk(2 * c1, c1)

        # 解码器：上采样 = 逆小波 + 传统双线性，通道注意力融合
        self.up3 = UpDual(c4, c3, mode=up_mode)
        self.d3_conv = nn.Sequential(nn.Conv2d(c3, c3, 3, padding=1, groups=c3, bias=False),
                                     nn.Conv2d(c3, c3, 1, bias=False), nn.BatchNorm2d(c3), nn.GELU())
        self.d3_ca = maybe_ca(ca, c3)

        self.up2 = UpDual(c3, c2, mode=up_mode)
        self.d2_conv = nn.Sequential(nn.Conv2d(c2, c2, 3, padding=1, groups=c2, bias=False),
                                     nn.Conv2d(c2, c2, 1, bias=False), nn.BatchNorm2d(c2), nn.GELU())
        self.d2_ca = maybe_ca(ca, c2)

        self.up1 = UpDual(c2, c1, mode=up_mode)
        self.d1_conv = nn.Sequential(nn.Conv2d(c1, c1, 3, padding=1, groups=c1, bias=False),
                                     nn.Conv2d(c1, c1, 1, bias=False), nn.BatchNorm2d(c1), nn.GELU())
        self.d1_ca = maybe_ca(ca, c1)

        self.up0 = UpDual(c1, c0, mode=up_mode)
        self.d0_fuse = nn.Sequential(nn.Conv2d(2 * c0, c0, 1, bias=False),
                                    nn.BatchNorm2d(c0), nn.GELU())
        self.d0_conv = nn.Sequential(nn.Conv2d(c0, c0, 3, padding=1, groups=c0, bias=False),
                                     nn.Conv2d(c0, c0, 1, bias=False), nn.BatchNorm2d(c0), nn.GELU())
        self.d0_ca = maybe_ca(ca, c0)

        # §07.2 多尺度预测头（仿 SCTransNet）：每级各出一个预测图，插值回原分辨率后单独算损失
        #   顺序固定为 粗→细：1/8、1/4、1/2、1/1；最后一个就是主头 head
        #   1/16 档已删：它在原尺寸上只是一团 32 倍插值出来的模糊斑，位置信息与 1/8 高度冗余。
        self.head = nn.Conv2d(c0, 2, 1)
        self.ms_head = nn.ModuleDict({
            "1/8": nn.Conv2d(c3, 2, 1),
            "1/4": nn.Conv2d(c2, 2, 1),
            "1/2": nn.Conv2d(c1, 2, 1),
        })
        # 融合：4 张前景概率图（都插到原分辨率）→ 1×1 → 2 通道；4 个输入是软拼接，权重可学
        self.ms_fuse = nn.Conv2d(len(MS_ORDER), 2, 1)
        self.ms_order = MS_ORDER
        if deep:
            self.gate_head3 = nn.Conv2d(1, 1, 1)
            self.gate_head2 = nn.Conv2d(1, 1, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d) and m.bias is not None:
                nn.init.zeros_(m.bias)
        # 头初值：让初始前景概率≈0.01 而不是 0.5。
        # 正像素只占 0.03%，若开局 p1=0.5，tversky 的 fp 项会被 25 万背景像素淹掉，
        # tv 与梯度双双趋零，模型会卡在"全正"不动（bias 差 4.6 → p1≈1%）。
        with torch.no_grad():
            for hd in [self.head, *self.ms_head.values()]:
                hd.bias[0] = 2.3
                hd.bias[1] = -2.3
            # 对称初始化 ±0.1：两侧各取「四档 logit 均值的一半」，差值正好=各档 logit 均值，
            # 开局融合 p1 = 各档的 1%，与单头版本完全一致（softmax 只认两侧差值）。
            with torch.no_grad():
                self.ms_fuse.weight.fill_(0.1)
                self.ms_fuse.weight[0].mul_(-1.0)
                self.ms_fuse.bias.zero_()

    # ---- 前向 ---------------------------------------------------------
    def forward(self, img: torch.Tensor, return_parts: bool = False) -> Dict:
        if img.shape[-2] % 16 or img.shape[-1] % 16:
            raise ValueError(f"输入 H,W 必须是 16 的倍数，收到 {tuple(img.shape[-2:])}；"
                             f"数据层的 pad_collate 会把尺寸补到 32 的倍数")

        parts: Dict[str, torch.Tensor] = {}

        # v2⑤ 全分辨率先验 P：在任何下采样之前算，1 px 目标在这里是满幅的。
        prior = local_contrast_prior(img).to(self.stem_gray.weight.dtype)

        # §03 Stem：只吃灰度（WCH 先验 P 已删除）
        x0 = self.stem_ca(self.stem_gray(img))
        s0 = self.stem_out_ca(self.stem_ms(x0))                  # 1/1, c0
        s0 = s0 * (1.0 + torch.tanh(self.delta0) * (2.0 * prior - 1.0))   # v2⑤ 中心化：无对比度 → 乘 1；δ0=0 → 恒等

        e1 = self.e1_ca(self.e1_ms(self.down1(s0)))              # 1/2, c1
        e1 = e1 * (1.0 + torch.tanh(self.delta1) * F.avg_pool2d(2.0 * prior - 1.0, 2))   # v2⑤
        e2 = self.e2_ca(self.e2_blk(self.down2(e1)))             # 1/4, c2
        e3 = self.e3_ca(self.e3_aspp(self.down3(e2)))            # 1/8, c3
        b = self.spa4(self.down4(e3))                            # 1/16, c4（v2③ 全局注意力）

        # §05.1 每级空间自注意力：产出 memory 送解码器；e_i 本身仍作为原始 skip
        m1, m2, m3 = self.spa1(e1), self.spa2(e2), self.spa3(e3)

        # D3（1/8）：UpDual(b，1/16 的 bottleneck 本身就当上采样输入) → 交叉注意力(up3 ↔ m3) → + e3 → 3×3 → CA
        up3 = self.up3(b)
        if self.xa3 is not None:
            att3, am3 = self.xa3(up3, m3)
            d3 = e3 + _fit(up3, e3) + _fit(att3, e3)
            if return_parts:
                parts["attn3"] = am3
            if self.deep:
                parts["gate_logit3"] = torch.sigmoid(self.gate_head3(am3))
        else:
            d3 = self.d3_fuse(torch.cat([_fit(up3, e3), e3], dim=1))
        d3 = self.d3_ca(self.d3_conv(d3))

        # D2（1/4）：UpDual → [v2④ 用 d3 门控 e2] → 交叉注意力(up2 ↔ m2) → + e2 → 3×3 → CA
        up2 = self.up2(d3)
        p3 = torch.sigmoid(self.guide3(d3))                                  # v2④
        e2 = e2 * (1.0 + torch.tanh(self.gam3) * _fit(2.0 * p3 - 1.0, e2))  # v2④ 中心化门，g=0 → 恒等
        if self.xa2 is not None:
            att2, am2 = self.xa2(up2, m2)
            d2 = e2 + _fit(up2, e2) + _fit(att2, e2)
            if return_parts:
                parts["attn2"] = am2
            if self.deep:
                parts["gate_logit2"] = torch.sigmoid(self.gate_head2(am2))
        else:
            d2 = self.d2_fuse(torch.cat([_fit(up2, e2), e2], dim=1))
        d2 = self.d2_ca(self.d2_conv(d2))

        # D1（1/2）：UpDual → [v2④ 用 d2 门控 e1] → 交叉注意力(up1 ↔ m1) → + e1 → 3×3 → CA
        up1 = self.up1(d2)
        p2 = torch.sigmoid(self.guide2(d2))                                  # v2④
        e1 = e1 * (1.0 + torch.tanh(self.gam2) * _fit(2.0 * p2 - 1.0, e1))  # v2④ 中心化门，g=0 → 恒等
        if self.xa1 is not None:
            att1, _ = self.xa1(up1, m1)
            d1 = e1 + _fit(up1, e1) + _fit(att1, e1)
        else:
            d1 = self.d1_fuse(torch.cat([_fit(up1, e1), e1], dim=1))
        d1 = self.d1_ca(self.d1_conv(d1))

        # D0（1/1）：UpDual → 拼接（s0，1/1 不做空间注意力）→ 3×3 → CA
        up0 = self.up0(d1)
        d0 = self.d0_fuse(torch.cat([up0, s0], dim=1))
        d0 = self.d0_ca(self.d0_conv(d0))

        # §07.2 多尺度预测 → 插值 → 融合（仿 SCTransNet 的 M1..M5 + MΣ）
        hw = img.shape[-2:]
        ms_logits = {
            "1/8": self.ms_head["1/8"](d3),
            "1/4": self.ms_head["1/4"](d2),
            "1/2": self.ms_head["1/2"](d1),
            "1/1": self.head(d0),
        }
        ms_prob = {}
        for k in self.ms_order:
            p = torch.softmax(ms_logits[k], dim=1)[:, 1:2]
            if p.shape[-2:] != hw:
                p = F.interpolate(p, size=hw, mode="bilinear", align_corners=False)
            ms_prob[k] = p
        if self.ms_fuse_on:
            # 旧行为（消融用）：对数几率域融合成一张图。
            # 先插值概率（有界、不会被饱和 logit 的 ±∞ 拖坏）再取 logit；
            # ±0.1 对称初始化使开局融合 p1≈1%（与单头版一致）。
            lg_in = torch.cat([
                torch.log(pc / (1.0 - pc))
                for pc in (p.clamp(1e-4, 1 - 1e-4) for p in ms_prob.values())
            ], dim=1)
            logits = self.ms_fuse(lg_in)
        else:
            # 默认：不做融合。最终预测图只取 1/1 头（d0，原分辨率那一档），
            # 其余三档（1/8…1/2）各自插值回原尺寸后单独和 GT 算损失，梯度直接回到该层。
            logits = ms_logits["1/1"]

        out: Dict = {"logits": logits,
                     "ms": {"logits": ms_logits, "prob": ms_prob},
                     "ms_final": None if self.ms_fuse_on else "1/1",   # None=融合图即最终
                     "ms_fused": bool(self.ms_fuse_on)}
        if return_parts:
            for k in self.ms_order:
                parts[f"pred_{k.replace('/', '_')}"] = ms_prob[k]
        # 兼容旧调用方：aux 只保留原三档（1/2、1/4、1/8）
        out["aux"] = {"1/2": ms_logits["1/2"], "1/4": ms_logits["1/4"], "1/8": ms_logits["1/8"]}
        if self.deep:
            out["gates"] = [p for k, p in parts.items() if k in ("gate_logit3", "gate_logit2")]
        else:
            out["gates"] = []
        if return_parts:
            out.update(parts)
        return out

    @torch.no_grad()
    def predict(self, img: torch.Tensor) -> torch.Tensor:
        """推理用：返回前景概率 (B,1,H,W)。注意 head 输出是 logits，必须自己 softmax。"""
        return torch.softmax(self.forward(img)["logits"], dim=1)[:, 1:2]


def build_model(name: str = "aligned", width: Optional[Sequence[int]] = None, **kw) -> DAWUNet:
    """name ∈ {lite, aligned, wide}；也可以用 width 直接给 (c0,c1,c2,c3,c4)。

    v2 默认改为 aligned (48,96,192,384,768)：lite（2.48M）在 IRSTD-1k 上偏小。
    实测参数量见 `python In_model_daw.py --params`。
    """
    presets = {
        "lite": (32, 64, 128, 256, 512),
        "aligned": (48, 96, 192, 384, 768),
        "wide": (64, 128, 256, 512, 1024),
    }
    if width is not None:
        assert len(width) == 5, f"width 必须是 5 个数，收到 {width}"
        w = tuple(int(x) for x in width)
    else:
        w = presets.get(name, presets["lite"])
    return DAWUNet(width=w, **kw)


# ---------------------------------------------------------------------------
# 自检
# ---------------------------------------------------------------------------
def _self_test(device: str = "auto") -> None:
    from In_utils import count_params, get_device, human_num, sync_device

    dev = get_device(device)
    print(f"device = {dev}")

    # 1) Haar 完美重构
    x = torch.randn(2, 3, 32, 32, device=dev)
    wt, iwt = HaarWT(3).to(dev), HaarIWT(3).to(dev)
    y = wt(x)
    ll, h = HaarWT.split(y)
    rec = iwt(ll, h)
    err = (rec - x).abs().max().item()
    print(f"[1] Haar 往返重构最大误差 = {err:.3e}（应 ~1e-6，正交变换）")
    assert err < 1e-4, "Haar 正规化错了，检查 0.5 系数"

    # 2) WTConv 的形状与参数量
    wc = WTConv2d(64, 3, 2).to(dev)
    y = wc(torch.randn(1, 64, 32, 32, device=dev))
    print(f"[2] WTConv ℓ=2,k=3,C=64: out {tuple(y.shape)}, "
          f"params {human_num(count_params(wc))}（理论 ℓ·4ck²=2·4·64·9=4608）")

    # 3) 三种尺寸的前向/反向
    for preset in ("lite", "aligned"):
        m = build_model(preset).to(dev)
        n = count_params(m)
        print(f"[3] {preset:7s} 参数量 {human_num(n)} ({n/1e6:.2f} M)")
        for hw in (512, 384):
            t = torch.randn(1, 1, hw, hw, device=dev)
            sync_device(dev)
            with torch.no_grad():
                out = m(t, return_parts=True)
            print(f"    input {hw}x{hw}: logits {tuple(out['logits'].shape)}, "
                  f"aux {list(out['aux'].keys())}, "
                  f"gates {len(out['gates'])}, attn3 {tuple(out.get('attn3', torch.empty(0)).shape)}")
            assert out["logits"].shape == (1, 2, hw, hw)
            assert out["ms_final"] == "1/1"

    # 4) 反向 + 显存/耗时粗测（batch=2, 512）
    m = build_model("lite").to(dev).train()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    t = torch.randn(2, 1, 512, 512, device=dev)
    msk = (torch.rand(2, 1, 512, 512, device=dev) > 0.999).float()
    sync_device(dev)
    import time
    t0 = time.time()
    out = m(t)
    loss = F.cross_entropy(out["logits"], msk.squeeze(1).long())
    opt.zero_grad(); loss.backward(); opt.step()
    sync_device(dev)
    dt = time.time() - t0
    print(f"[4] batch=2 @512 一步（前向+反向+AdamW）{dt*1000:.0f} ms")
    if dev.type == "mps":
        print(f"    MPS 已分配 {torch.mps.current_allocated_memory()/2**20:.0f} MB, "
              f"驱动上限 {torch.mps.recommended_max_memory()/2**20:.0f} MB")

    # 5) 三种 up_mode
    for mode in ("haar", "deconv", "bilinear"):
        m = build_model("lite", up_mode=mode).to(dev)
        with torch.no_grad():
            o = m(torch.randn(1, 1, 128, 128, device=dev))["logits"]
        print(f"[5] up_mode={mode:8s} 128x128 → {tuple(o.shape)}")

    print("自检通过。")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="DAW-UNet 模型自检")
    ap.add_argument("--test", action="store_true", help="跑自检（Haar 重构/形状/参数/耗时）")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--params", action="store_true", help="只打印参数量")
    a = ap.parse_args()
    if a.params:
        from In_utils import count_params

        for p in ("lite", "aligned"):
            m = build_model(p)
            print(f"{p}: {count_params(m)/1e6:.2f} M")
    elif a.test:
        _self_test(a.device)
    else:
        ap.print_help()
