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


class EdgeAwareLoss(nn.Module):
    def __init__(self, base, weight=1.0, pos_weight=1.0):
        super().__init__()
        self.base = base
        self.weight = weight
        self.register_buffer("pos_weight", torch.tensor([float(pos_weight)]))

    def forward(self, outputs, masks):
        if not isinstance(outputs, (tuple, list)):
            return self.base(outputs, masks)          # evaluation: mask only, same as baseline
        logits, edge = outputs
        seg = self.base(logits, masks)
        bce = F.binary_cross_entropy_with_logits(edge, edge_target(masks), pos_weight=self.pos_weight)
        return seg + self.weight * bce
