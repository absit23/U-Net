"""Edge (boundary) loss for models that return (mask_logits, edge_logit) in training mode.

Edge ground truth is computed online from the class mask, class-agnostic: a pixel is an edge
if its 3x3 neighbourhood contains a different class (dilate != erode), giving a ~2 px band
across every class boundary (BACS uses 2 px; BSA-Net uses dilate - erode).
Loss = segmentation loss + weight * BCE(edge), 1:1 by default as in BACS and BSA-Net.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def edge_target(masks):
    m = masks.float().unsqueeze(1)
    hi = F.max_pool2d(m, 3, 1, 1)
    lo = -F.max_pool2d(-m, 3, 1, 1)
    return (hi != lo).float()


def class_edge_target(masks, n_classes):
    """Class-aware edge ground truth [B, K, H, W] for classes 1..K (background excluded).
    Same band as edge_target, per class: a pixel is an edge of class k if its 3x3 neighbourhood
    mixes k and not-k. Pixels on a boundary between two classes are edges of both (multi-label,
    as in CASENet / DFF)."""
    m = torch.stack([(masks == k) for k in range(1, n_classes + 1)], dim=1).float()
    hi = F.max_pool2d(m, 3, 1, 1)
    lo = -F.max_pool2d(-m, 3, 1, 1)
    return (hi != lo).float()


def reweighted_bce(logits, target):
    """Class-balanced multi-label BCE (CASENet / DFF reweighting): per image, edge pixels get
    weight beta = |Y-|/|Y| and non-edge pixels 1 - beta. The weights are then rescaled so their
    mean over the image is 1, which keeps the loss on the scale of a plain BCE (the balance
    ratio beta / (1 - beta) is unchanged)."""
    n = target[0].numel()
    pos = target.flatten(1).sum(1)
    beta = torch.where(pos > 0, 1.0 - pos / n, torch.full_like(pos, 0.5))
    mean_w = (beta * pos + (1.0 - beta) * (n - pos)) / n
    w_pos = (beta / mean_w).view(-1, 1, 1, 1)
    w_neg = ((1.0 - beta) / mean_w).view(-1, 1, 1, 1)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return torch.where(target > 0, w_pos * bce, w_neg * bce).mean()


class EdgeAwareLoss(nn.Module):
    def __init__(self, base, weight=1.0, pos_weight=1.0, reweight=True):
        super().__init__()
        self.base = base
        self.weight = weight
        self.reweight = reweight          # class-aware edges only: CASENet/DFF reweighting on/off
        self.register_buffer("pos_weight", torch.tensor([float(pos_weight)]))

    def forward(self, outputs, masks):
        if not isinstance(outputs, (tuple, list)):
            return self.base(outputs, masks)          # evaluation: mask only, same as baseline
        logits, edge = outputs
        seg = self.base(logits, masks)
        if isinstance(edge, (tuple, list)):               # class-aware: (fused, side), deep supervision
            fused, side = edge
            t = class_edge_target(masks, fused.shape[1])
            if self.reweight:
                edge_l = reweighted_bce(fused, t) + reweighted_bce(side, t)
            else:                          # plain multi-label BCE, as in the class-agnostic model
                edge_l = (F.binary_cross_entropy_with_logits(fused, t, pos_weight=self.pos_weight)
                          + F.binary_cross_entropy_with_logits(side, t, pos_weight=self.pos_weight))
            return seg + self.weight * edge_l
        bce = F.binary_cross_entropy_with_logits(edge, edge_target(masks), pos_weight=self.pos_weight)
        return seg + self.weight * bce
