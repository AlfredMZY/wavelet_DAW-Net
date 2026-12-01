"""损失函数：逐图 Tversky + 类别归一化 focal（2 类 softmax）。

为什么不用 BCE + pos_weight
    正像素占比只有 0.029%–0.066%，pos_weight 是个全局标量：调到 20 会塌成全阴性，
    调到 2000 假阳性爆炸（旧版实测）。真正的需求是「每张图内部重新配平」，
    所以 Tversky 逐图算（α=0.6 压 FP、β=0.4 保 FN），focal 按类别像素数归一化。

旧版有个致命 bug（诊断文档 1.2）：`focal * target` 让负样本梯度恒为 0，
网络只能学「哪里是目标」学不会「哪里不是目标」——背景杂波因此全变成假阳性。
这里的 focal 正负两项都在，负项按背景像素数归一化，w_neg=0.5 只是削弱不删除。
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn.functional as F


def _flatten_valid(x: torch.Tensor, valid: Optional[torch.Tensor]) -> torch.Tensor:
    if valid is None:
        return x.reshape(-1)
    return x[valid.expand_as(x) > 0.5]


TV_FLOOR = 1e-3          # (1 - tv) 的下限，见下面的注释


def tversky_loss(logits: torch.Tensor, target: torch.Tensor,
                 valid: Optional[torch.Tensor] = None,
                 alpha: float = 0.6, beta: float = 0.4, gamma: float = 0.75,
                 smooth: float = 1e-6) -> torch.Tensor:
    """逐图 Tversky：先每张图单独算，再取 batch 平均。

    logits: (B,2,H,W)，target: (B,1,H,W) ∈{0,1}，valid: (B,1,H,W)
    """
    p = torch.softmax(logits, dim=1)[:, 1:2]
    if valid is not None:
        v = (valid > 0.5).float()
        p = p * v
        t = target * v
    else:
        t = target
    # 逐图统计（B 维保留），避免大图主导整个 batch
    axes = (2, 3)
    tp = (p * t).sum(dim=axes)
    fp = (p * (1 - t)).sum(dim=axes)
    fn = ((1 - p) * t).sum(dim=axes)
    tv = (tp + smooth) / (tp + alpha * fp + beta * fn + smooth)
    # ★ NaN 来源（本网络实测踩到过，epoch 30 整网塌成 nan）：
    #   γ=0.75 < 1，当某张图没有目标、而网络又已经足够自信地给全图 p≈1e-16 时，
    #   fp 被 smooth=1e-6 淹没，tv 在 fp32 里=1.0，于是 (1-tv)=0，
    #   反传是 γ·0^(γ-1)=inf，再乘上 dtv≈0 就是 inf*0=NaN。
    #   损失值是有限（0）而梯度是 NaN，所以日志只看到「loss nan」看不到任何征兆。
    #   夹下限后：tv≥0.999 的图损失恒为 0、梯度也恒为 0（clamp 自动断梯度），
    #   对最优点没有影响（被 clamp 掉的图本来就已经预测对了）。
    base = (1.0 - tv).clamp_min(TV_FLOOR)
    return (base.pow(gamma) - TV_FLOOR ** gamma).mean()


def focal_loss(logits: torch.Tensor, target: torch.Tensor,
               valid: Optional[torch.Tensor] = None,
               gamma: float = 2.0, w_neg: float = 0.5,
               smooth: float = 1e-6) -> torch.Tensor:
    """类别归一化 focal（2 类）。

    正类项按正像素数归一化、负类项按负像素数归一化，各自变成「平均每像素损失」，
    再乘 w_neg 加权。这样一张只有 9 个目标像素的图和一张 500 个目标像素的图权重相同。
    """
    logp = torch.log_softmax(logits, dim=1)
    # v2⑥：允许软标签（粗档的「存在性」GT 是高斯）。二值 GT 下与原实现逐位一致。
    t = target.float()
    if valid is not None:
        v = (valid > 0.5).float()
    else:
        v = torch.ones_like(t)
    t = t.squeeze(1)
    v = v.squeeze(1)

    logp1 = logp[:, 1]
    logp0 = logp[:, 0]
    p1 = logp1.exp()

    pos = t * v
    neg = (1.0 - t) * v
    n_pos = pos.sum().clamp(min=1)
    n_neg = neg.sum().clamp(min=1)

    # 同样防 subnormal：(p0)^γ 直接写成 exp(γ·logp0)，不要先 exp 再 pow——
    # 后者在 p0 落到 subnormal 时 d(p^γ)/dp = γ·p^(γ-1) 会先溢出成 inf，再被 0 乘成 NaN。
    loss_pos = (-(1 - p1).clamp_min(0).pow(gamma) * logp1 * pos).sum() / n_pos
    loss_neg = (-torch.exp(gamma * logp0) * logp0 * neg).sum() / n_neg
    return loss_pos + w_neg * loss_neg


def bce_prob(prob: torch.Tensor, target: torch.Tensor,
             valid: Optional[torch.Tensor] = None, eps: float = 1e-6) -> torch.Tensor:
    """给 WCH 的 P 图和 CSFA 的门用的加权 BCE（输入是概率，不是 logit）。"""
    if valid is not None:
        v = (valid > 0.5).float()
        prob = prob * v
        target = target * v
    p = prob.clamp(eps, 1 - eps)
    return F.binary_cross_entropy(p, target.clamp(0, 1))


def dice_soft(prob: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """只在门监督里做一点平衡用（门图很稀疏，纯 BCE 会退化成全 0）。"""
    axes = (2, 3)
    inter = (prob * target).sum(dim=axes)
    union = prob.sum(dim=axes) + target.sum(dim=axes)
    return (1 - (2 * inter + 1e-6) / (union + 1e-6)).mean()


def _downsample_mask(mask: torch.Tensor, size) -> torch.Tensor:
    """GT 用 max_pool 降采样：平均池化会让 5 px 目标在新分辨率上变成 0.05 的灰。"""
    h, w = size
    return F.adaptive_max_pool2d(mask, (h, w))


# 多尺度预测的顺序（与 In_model_daw.MS_ORDER 一致），粗 → 细
MS_ORDER = ("1/8", "1/4", "1/2", "1/1")
# 这一档只给像素级项：1/8 上 6.3 px 目标面积只剩 1.6 px，
# Tversky 的分母（fp/fn 逐图统计）会退化成「有没有命中那一个格子」，
# 强重叠项在这么粗的网格上不再是形状约束，只会把概率抹成一片。
PIXEL_ONLY = ("1/8",)

# v2⑥ 粗档 GT：MaxPool_s 下采样后 3×3 高斯模糊。1/8 档的 GT 原本是「把 3–6 px 目标
#   画在 1/8 网格上」，亚像素目标根本画不出来，监督退化成噪声；改成只要求该档回答
#   「这一格附近有没有目标」。kernel 固定，不参与梯度。
_GAUSS3 = torch.tensor([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]]) / 16.0


def presence_target(mask: torch.Tensor, scale: int) -> torch.Tensor:
    """mask (B,1,H,W) → (B,1,H,W)：MaxPool_s → 3×3 高斯 → 双线性回原尺寸。"""
    h, w = mask.shape[-2:]
    ph, pw = (scale - h % scale) % scale, (scale - w % scale) % scale
    m = F.pad(mask, (0, pw, 0, ph)) if (ph or pw) else mask
    m = F.max_pool2d(m, scale)
    k = _GAUSS3.to(device=m.device, dtype=m.dtype).view(1, 1, 3, 3)
    m = F.conv2d(F.pad(m, (1, 1, 1, 1), mode="replicate"), k)
    if m.shape[-2:] != (h, w):
        m = F.interpolate(m, size=(h, w), mode="bilinear", align_corners=False)
    return m


def _prob_to_logits(p: torch.Tensor) -> torch.Tensor:
    """把前景概率 p 还原成 2 类 logits（等价变换：σ(d)=p，所以只要求出 d=logit(p)）。

    用来「在上采样层算损失」：某档输出的是低分辨率 logits，先 softmax 成概率、双线性
    插值到原图尺寸（有界、不会被饱和 logit 的 ±∞ 拖坏），再换回 logits 交给
    tversky/focal。梯度会顺着插值回到那一档。
    """
    p = p.clamp(1e-4, 1 - 1e-4)
    d = torch.log(p) - torch.log1p(-p)
    return torch.cat([torch.zeros_like(d), d], dim=1)


class DAWUNetLoss(torch.nn.Module):
    """总损失 = 主头（=1/1 档）+ 其余三档各自插值回原尺寸后单独算 + P 辅助 + 门辅助。

    权重全部来自设计文档 §06/§08：
        w_tv=1.0, w_focal=1.0（两项同权，都不按参数量调）
        多尺度每档 w_i 递减（粗档不给全权重，见 ms_weights）；**全部在原图分辨率上算**，
        每档的梯度只回到该档，不会互相借道；1/1 档由 main 承担，权重给 0 避免重复计
        P 辅助 0.1（让 WCH 可被监督，否则它只是个固定算子）
        门辅助 0.1（让「抑制背景」被显式监督，而不是指望它自己长出来）
    """

    def __init__(self, w_tversky: float = 1.0, w_focal: float = 1.0,
                 w_deep: float = 0.1, w_prior: float = 0.1, w_gate: float = 0.1,
                 alpha: float = 0.6, beta: float = 0.4, gamma_tv: float = 0.75,
                 focal_gamma: float = 2.0, w_neg: float = 0.5, use_deep: bool = True,
                 ms_weights=None, ms_anneal: str = "none", ms_anneal_pow: float = 1.0):
        super().__init__()
        self.w_tv = w_tversky
        self.w_focal = w_focal
        self.w_deep = w_deep
        self.w_prior = w_prior
        self.w_gate = w_gate
        self.tv_kw = dict(alpha=alpha, beta=beta, gamma=gamma_tv)
        self.focal_kw = dict(gamma=focal_gamma, w_neg=w_neg)
        self.use_deep = use_deep
        # 4 档：1/8、1/4、1/2、1/1。SCTransNet 是全 1.0；
        # 这里给粗档降权：粗档插回原尺寸后是一团模糊斑，同样权重会把边界也一起抹开。
        # 最后一档（1/1）由 main 负责，权重固定 0，不参与这里的循环。
        # 删 1/16 档后深监督总权重从 1.65 → 1.50（各档相对比例不变）；
        # 若要复原总量，可传 (0.275, 0.55, 0.825, 0.0)。
        self.ms_weights = tuple(ms_weights) if ms_weights is not None else (0.25, 0.5, 0.75, 0.0)
        assert len(self.ms_weights) == len(MS_ORDER), \
            f"ms_weights 需要 {len(MS_ORDER)} 个数（1/8..1/1），收到 {len(self.ms_weights)}"
        # ---- 深监督退火（curriculum）----
        # 粗档的职责是"把峰摆到正确位置"，这件事在前 1/3 训练就学会了；之后它的 Tversky
        # 项因为分辨率天花板而降不下去（1/8 档实测 raw 卡在 0.94，占深监督 90%），
        # 继续按固定权重推只会把梯度预算耗在一个无法优化的目标上。
        # 退火让 w_i 随时间衰减到 0，把后期预算全部让给 1/1 主头去修边界。
        #   none   : 不动（默认，行为与旧版完全一致，保证历史结果可复现）
        #   cos    : w_i · [½(1+cos πp)]^pow     前段温和、末段干净归零
        #   linear : w_i · (1-p)^pow
        assert ms_anneal in ("none", "cos", "linear"), ms_anneal
        self.ms_anneal = ms_anneal
        self.ms_anneal_pow = float(ms_anneal_pow)
        self.ms_scale = 0.0 if ms_anneal != "none" else 0.0   # 由 set_progress 写入
        self.set_progress(0.0)

    def set_progress(self, p: float) -> float:
        """p ∈ [0,1] 训练进度；返回当前深监督缩放系数（1.0 = 全额）。"""
        p = min(max(float(p), 0.0), 1.0)
        if self.ms_anneal == "none":
            s = 1.0
        elif self.ms_anneal == "cos":
            s = 0.5 * (1.0 + math.cos(math.pi * p))
        else:
            s = 1.0 - p
        s = s ** self.ms_anneal_pow
        self.ms_scale = s
        return s

    def forward(self, outputs: Dict, mask: torch.Tensor,
                valid: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        logits = outputs["logits"]
        main = self.w_tv * tversky_loss(logits, mask, valid, **self.tv_kw) \
               + self.w_focal * focal_loss(logits, mask, valid, **self.focal_kw)
        loss = main
        parts = {"main": main.detach()}

        if self.use_deep and "ms" in outputs:
            # 每档都插值回**原图尺寸**再和 GT 算，而不是把 GT 降采样到该档。
            # 这样 1/8 档拿到的梯度是"把峰值摆到正确位置"，1/4、1/2 拿到的是
            # "把轮廓收到正确位置"，各自只修自己那一档，不会像原来那样在低分辨率上
            # 被 4 像素粗格子的重叠项带偏。
            final = outputs.get("ms_final")
            probs = outputs["ms"].get("prob", {})
            lg_map = outputs["ms"].get("logits", {})
            deep = logits.new_zeros(())
            for name, w_i in zip(MS_ORDER, self.ms_weights):
                w_i = w_i * self.ms_scale          # 退火后的有效权重
                if w_i == 0 or name == final:      # 1/1 已由 main 监督，跳过
                    continue
                p = probs.get(name)
                if p is None:                      # 没有预插值时自己算一遍
                    lg = lg_map.get(name)
                    if lg is None:
                        continue
                    p = torch.softmax(lg, dim=1)[:, 1:2]
                if p.shape[-2:] != mask.shape[-2:]:
                    p = F.interpolate(p, size=mask.shape[-2:], mode="bilinear",
                                      align_corners=False)
                lg2 = _prob_to_logits(p)
                if name in PIXEL_ONLY:
                    # 粗档只给像素级项：1/8 上 5–6 px 目标只剩约 1.6 个格子，
                    # Tversky 的分母（逐图 fp/fn）退化成「有没有命中那一格」，
                    # 它的梯度方向不是"把轮廓收准"，而是"把整块概率抹开"，实测 raw 值
                    # 一直卡在 0.9 上下降不下去（占了深监督 90% 的量）。
                    # v2⑥：GT 也换成「存在性」目标（MaxPool8 + 高斯），见 presence_target。
                    scale = int(name.split("/")[1])
                    tgt_i = presence_target(mask, scale) if valid is None else \
                        presence_target(mask, scale) * valid
                    l_i = focal_loss(lg2, tgt_i, valid, **self.focal_kw)
                else:
                    l_i = tversky_loss(lg2, mask, valid, **self.tv_kw) \
                        + focal_loss(lg2, mask, valid, **self.focal_kw)
                deep = deep + w_i * l_i
                parts[f"ms_{name}"] = (w_i * l_i).detach()
            loss = loss + deep
            parts["deep"] = deep.detach()

        if "prior" in outputs and outputs["prior"] is not None:
            prior = outputs["prior"]
            gt_p = _downsample_mask(mask, prior.shape[-2:])
            # P 是「候选位置」，允许它比 GT 宽一点：用 GT 膨胀后的版本当参考更合适，
            # 但这里不引入形态学，直接用 GT 本身 + 小权重，避免 P 提前过拟合到中心。
            loss_p = bce_prob(prior, gt_p, valid)
            loss = loss + self.w_prior * loss_p
            parts["prior"] = (self.w_prior * loss_p).detach()

        if "gates" in outputs and outputs["gates"]:
            g_loss = logits.new_zeros(())
            for g in outputs["gates"]:
                gt_g = _downsample_mask(mask, g.shape[-2:])
                va_g = None if valid is None else F.adaptive_max_pool2d(valid, g.shape[-2:])
                g_loss = g_loss + bce_prob(g, gt_g, va_g) + dice_soft(g, gt_g)
            g_loss = g_loss / max(len(outputs["gates"]), 1)
            loss = loss + self.w_gate * g_loss
            parts["gate"] = (self.w_gate * g_loss).detach()

        parts["total"] = loss.detach()
        return {"loss": loss, "parts": parts}
