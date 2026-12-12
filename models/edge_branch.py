"""Boundary stream for the MobileNetV3 U-Net, adapted from BACS
(Liu et al., "Two-Stream Boundary-Aware Neural Network for Concrete Crack Segmentation
and Quantification", 2023).

Taken from the paper:
  - edge input = RGB + Sobel gradient magnitude, full resolution
      (per-channel sqrt(Gx^2 + Gy^2), combined sqrt(G_R^2 + G_G^2 + G_B^2), normalised to [0, 1])
  - Basic block = conv3x3-BN-ReLU-conv3x3-BN + residual, ReLU
  - chain of 4 Basic blocks, each receiving a tap from the segmentation branch
  - Norm block = conv1x1-BN to 1 channel, one per Basic block
  - DFF: weights learned from the 4th edge level (conv1x1-BN-ReLU-conv1x1-BN),
         edge = sum_k w_k * F_ek
  - final mask from concat(segmentation features, edge map) -> Basic block
Our adaptations (not in the paper):
  - taps are the four U-Net decoder outputs (up1..up4), reduced to C_e channels by a 1x1 conv
    at their own resolution, then bilinearly upsampled to full resolution
  - each tap joins the chain by concat + 1x1 conv to C_e channels
  - edge width C_e = 8 (paper does not report it; chosen for compute)
  - 7-class head at full resolution after the fusion Basic block
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
            nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(x + self.body(x))


def conv1x1_bn(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout))


class Sobel(nn.Module):
    """Gradient magnitude of the (de-normalised) RGB image, one channel in [0, 1]."""

    def __init__(self, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        super().__init__()
        gx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])
        k = torch.stack([gx, gx.t()]).unsqueeze(1).repeat(3, 1, 1, 1)   # [6,1,3,3]: (Gx,Gy) per RGB channel
        self.register_buffer("k", k)
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        rgb = x * self.std + self.mean                                  # back to [0, 1] pixel scale
        g = F.conv2d(F.pad(rgb, (1, 1, 1, 1), mode="replicate"), self.k, groups=3)
        g = g.pow(2).sum(dim=1, keepdim=True).sqrt()                    # sqrt(sum_c Gx^2 + Gy^2)
        return g / (g.amax(dim=(2, 3), keepdim=True) + 1e-6)


class EdgeBranch(nn.Module):
    """Edge chain + Norm blocks + DFF. Returns (edge_logit [B,1,H,W], last edge features)."""

    def __init__(self, tap_channels, c=8):
        super().__init__()
        self.sobel = Sobel()
        self.tap_proj = nn.ModuleList(conv1x1_bn(t, c) for t in tap_channels)
        self.entry = nn.ModuleList(
            conv1x1_bn((4 if i == 0 else c) + c, c) for i in range(len(tap_channels)))
        self.blocks = nn.ModuleList(BasicBlock(c) for _ in tap_channels)
        self.norm = nn.ModuleList(conv1x1_bn(c, 1) for _ in tap_channels)
        n = len(tap_channels)
        self.dff_w = nn.Sequential(nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                                   nn.Conv2d(c, n, 1, bias=False), nn.BatchNorm2d(n))

    def forward(self, image, taps):
        size = image.shape[-2:]
        e = torch.cat([image, self.sobel(image)], dim=1)                # 4 channels
        levels = []
        for proj, entry, block, norm, t in zip(self.tap_proj, self.entry, self.blocks, self.norm, taps):
            t = F.interpolate(proj(t), size=size, mode="bilinear", align_corners=False)
            e = block(entry(torch.cat([e, t], dim=1)))
            levels.append(norm(e))                                       # F_ek, 1 channel
        w = self.dff_w(e)                                                # weights from the 4th level
        edge = (torch.cat(levels, dim=1) * w).sum(dim=1, keepdim=True)
        return edge


class EdgeFusion(nn.Module):
    """concat(segmentation features at full res, edge map) -> 1x1 -> Basic block."""

    def __init__(self, c_seg, c=8):
        super().__init__()
        self.entry = nn.Sequential(nn.Conv2d(c_seg + 1, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True))
        self.block = BasicBlock(c)

    def forward(self, seg_feat, edge):
        return self.block(self.entry(torch.cat([seg_feat, edge], dim=1)))
