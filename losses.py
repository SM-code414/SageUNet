"""Segmentation and boundary losses.

Notation (per foreground class c in {1,2,3}, sums over all voxels of the batch):
    TP_c = sum p_c g_c      FP_c = sum p_c (1 - g_c)      FN_c = sum (1 - p_c) g_c
    TI_c = (TP_c + s) / (TP_c + a FP_c + b FN_c + s)                        (Tversky index, s = 1e-5)
    Dice loss           : a = b = 0.5,  exponent 1
    Tversky loss        : a = 0.3, b = 0.7 (FN weighted more),  exponent 1
    Focal Tversky loss  : L_c = (1 - TI_c)^g ,  g = 4/3 applied directly as the exponent
    L_seg = sum_{c present} w_c L_c / sum_{c present} w_c
Background (class 0) is excluded from the Dice-type terms.  A class that is ABSENT from the batch ground truth is
skipped (absent='skip'); if all foreground classes are absent, the loss is the mean foreground probability
(a pure false-positive penalty).  Class imbalance is handled by (i) tumour-centred, class-balanced patch sampling
(data/dataset.py), (ii) the a < b asymmetry, and (iii) optional class weights w_c computed on the TRAINING labels only.

Edge loss  : L_edge = BCE(e, E) + (1/K) sum_k [1 - Dice(sigmoid(e_k), E_k)]   (K = 1 or 3 boundary channels)
Total      : L = L_seg + lambda_edge * L_edge
All losses are computed in float32 even when the network runs under autocast.
"""
import torch
import torch.nn.functional as F


def _onehot(target, num_classes):
    return F.one_hot(target, num_classes).permute(0, 4, 1, 2, 3).float()


def tversky_family_loss(logits, target, alpha=0.3, beta=0.7, gamma=1.0, class_weights=None,
                        absent="skip", smooth=1e-5, reduction="batch"):
    """reduction='batch' (default): TP/FP/FN are summed over the whole batch, then one index per class.
    reduction='per_sample': one index per (sample, class); averaged over the pairs where the class is present, so a
    small tumour is not swamped by a large tumour in the same batch."""
    if target.dim() == 5:
        target = target.squeeze(1)
    probs = torch.softmax(logits.float(), dim=1)
    oh = _onehot(target, probs.shape[1])
    if reduction == "per_sample":
        d = (2, 3, 4)
        tp = (probs * oh).sum(d)[:, 1:]
        fp = (probs * (1 - oh)).sum(d)[:, 1:]
        fn = ((1 - probs) * oh).sum(d)[:, 1:]
        present = oh.sum(d)[:, 1:] > 0
        l = (1 - (tp + smooth) / (tp + alpha * fp + beta * fn + smooth)).clamp(min=0) ** gamma
        w = torch.ones(l.shape[1], device=l.device) if class_weights is None else class_weights.to(l.device).float()
        w = w.unsqueeze(0).expand_as(l)
        if absent == "skip":
            if present.any():
                return (l[present] * w[present]).sum() / w[present].sum()
            return probs[:, 1:].mean()
        return (l * w).sum() / w.sum()
    if reduction != "batch":
        raise ValueError(reduction)
    dims = (0, 2, 3, 4)
    tp = (probs * oh).sum(dims)[1:]
    fp = (probs * (1 - oh)).sum(dims)[1:]
    fn = ((1 - probs) * oh).sum(dims)[1:]
    present = oh.sum(dims)[1:] > 0
    ti = (tp + smooth) / (tp + alpha * fp + beta * fn + smooth)
    l_c = (1 - ti).clamp(min=0) ** gamma
    w = torch.ones_like(l_c) if class_weights is None else class_weights.to(l_c.device).float()
    if absent == "skip":
        if present.any():
            return (l_c[present] * w[present]).sum() / w[present].sum()
        return probs[:, 1:].mean()
    return (l_c * w).sum() / w.sum()


def dice_loss(logits, target, **kw):
    return tversky_family_loss(logits, target, alpha=0.5, beta=0.5, gamma=1.0, **kw)


def tversky_loss(logits, target, alpha=0.3, beta=0.7, **kw):
    return tversky_family_loss(logits, target, alpha, beta, gamma=1.0, **kw)


def focal_tversky_loss(logits, target, alpha=0.3, beta=0.7, gamma=4.0 / 3.0, **kw):
    return tversky_family_loss(logits, target, alpha, beta, gamma, **kw)


def ce_loss(logits, target, weight=None):
    if target.dim() == 5:
        target = target.squeeze(1)
    return F.cross_entropy(logits.float(), target, weight=None if weight is None else weight.to(logits.device).float())


class SegLoss:
    """name in {'ce','wce','dice','dice_ce','dice_wce','tversky','focal_tversky'}"""

    def __init__(self, name="focal_tversky", alpha=0.3, beta=0.7, gamma=4.0 / 3.0, class_weights=None,
                 use_class_weights_in_tversky=True, absent="skip", reduction="batch"):
        self.name, self.alpha, self.beta, self.gamma, self.absent = name, alpha, beta, gamma, absent
        self.reduction = reduction
        self.cw = class_weights                                    # tensor (4,) incl. background
        self.cw_fg = class_weights[1:] / class_weights[1:].sum() if (class_weights is not None and use_class_weights_in_tversky) else None
        if name in ("wce", "dice_wce") and class_weights is None:
            raise ValueError("class_weights required for weighted CE")

    def __call__(self, logits, target):
        n = self.name
        if n == "ce":
            l = ce_loss(logits, target)
        elif n == "wce":
            l = ce_loss(logits, target, self.cw)
        elif n == "dice":
            l = dice_loss(logits, target, class_weights=self.cw_fg, absent=self.absent, reduction=self.reduction)
        elif n == "dice_ce":
            l = 0.5 * dice_loss(logits, target, class_weights=self.cw_fg, absent=self.absent, reduction=self.reduction) + 0.5 * ce_loss(logits, target)
        elif n == "dice_wce":
            l = 0.5 * dice_loss(logits, target, class_weights=self.cw_fg, absent=self.absent, reduction=self.reduction) + 0.5 * ce_loss(logits, target, self.cw)
        elif n == "tversky":
            l = tversky_loss(logits, target, self.alpha, self.beta, class_weights=self.cw_fg, absent=self.absent, reduction=self.reduction)
        elif n == "focal_tversky":
            l = focal_tversky_loss(logits, target, self.alpha, self.beta, self.gamma, class_weights=self.cw_fg, absent=self.absent, reduction=self.reduction)
        else:
            raise ValueError(n)
        return l


def edge_loss(edge_logits, edge_target, smooth=1e-5):
    edge_logits = edge_logits.float()
    bce = F.binary_cross_entropy_with_logits(edge_logits, edge_target)
    p = torch.sigmoid(edge_logits)
    dims = (0, 2, 3, 4)
    inter = (p * edge_target).sum(dims)
    dice = (2 * inter + smooth) / (p.sum(dims) + edge_target.sum(dims) + smooth)
    return bce + (1 - dice).mean()
