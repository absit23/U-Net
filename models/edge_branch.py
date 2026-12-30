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

from .pdc import Conv2d as PDCConv2d, cd_conv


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

    def __init__(self, tap_channels, c=8, edge_input="sobel", pdc_channels=8,
                 n_edge_classes=1, c_seg=16):
        super().__init__()
        # edge_input = "sobel": RGB + fixed Sobel magnitude (BACS, 4 ch).
        # edge_input = "pdc":   RGB + learnable central pixel difference conv (PiDiNet's first
        #                       layer, init_block = Conv2d(cd, 3, C, 3, padding=1)), 3 + pdc_channels ch.
        self.edge_input = edge_input
        if edge_input == "sobel":
            self.sobel = Sobel()
            c_in = 4
        elif edge_input == "pdc":
            self.pdc = PDCConv2d(cd_conv, 3, pdc_channels, kernel_size=3, padding=1)
            c_in = 3 + pdc_channels
        else:
            raise ValueError(f"edge_input must be 'sobel' or 'pdc', got {edge_input!r}")
        self.tap_proj = nn.ModuleList(conv1x1_bn(t, c) for t in tap_channels)
        self.entry = nn.ModuleList(
            conv1x1_bn((c_in if i == 0 else c) + c, c) for i in range(len(tap_channels)))
        self.blocks = nn.ModuleList(BasicBlock(c) for _ in tap_channels)
        self.norm = nn.ModuleList(conv1x1_bn(c, 1) for _ in tap_channels)
        n = len(tap_channels)
        self.n_edge_classes = n_edge_classes
        if n_edge_classes == 1:
            # Class-agnostic: one edge map, weights from the 4th edge level.
            self.dff_w = nn.Sequential(nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                                       nn.Conv2d(c, n, 1, bias=False), nn.BatchNorm2d(n))
        else:
            # Class-aware DFF (Hu et al., IJCAI 2019): the n low-level edge levels (1 ch each) are
            # shared by all K classes; a class-specific side output (K ch, their Side5) comes from
            # the full-resolution segmentation features; a location-adaptive weight learner
            # (two 1x1-BN-ReLU blocks, then 1x1-BN; no softmax, as in the paper) gives (n+1)
            # weights per class per pixel; fused_k = sum_j w_kj * A_kj.
            K = n_edge_classes
            self.class_side = conv1x1_bn(c_seg, K)
            self.dff_w_cls = nn.Sequential(
                nn.Conv2d(c_seg, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                nn.Conv2d(c, (n + 1) * K, 1, bias=False), nn.BatchNorm2d((n + 1) * K))

    def forward(self, image, taps, seg_feat=None):
        size = image.shape[-2:]
        edges = self.sobel(image) if self.edge_input == "sobel" else self.pdc(image)
        e = torch.cat([image, edges], dim=1)                            # 4 (Sobel) or 3+C (PDC) channels
        levels = []
        for proj, entry, block, norm, t in zip(self.tap_proj, self.entry, self.blocks, self.norm, taps):
            t = F.interpolate(proj(t), size=size, mode="bilinear", align_corners=False)
            e = block(entry(torch.cat([e, t], dim=1)))
            levels.append(norm(e))                                       # F_ek, 1 channel
        if self.n_edge_classes == 1:
            w = self.dff_w(e)                                            # weights from the 4th level
            edge = (torch.cat(levels, dim=1) * w).sum(dim=1, keepdim=True)
            return edge
        # Class-aware: A_cat = [side_k, level_1..level_n] for every class k ("shared concatenation").
        B, K, n = image.shape[0], self.n_edge_classes, len(levels)
        side = self.class_side(seg_feat)                                 # [B, K, H, W]
        low = torch.cat(levels, dim=1).unsqueeze(1).expand(B, K, n, *size)
        a_cat = torch.cat([side.unsqueeze(2), low], dim=2)               # [B, K, n+1, H, W]
        w = self.dff_w_cls(seg_feat).view(B, K, n + 1, *size)
        fused = (a_cat * w).sum(dim=2)                                   # [B, K, H, W]
        return fused, side


class EdgeFusion(nn.Module):
    """concat(segmentation features at full res, edge map) -> 1x1 -> Basic block."""

    def __init__(self, c_seg, c=8, n_edge=1):
        super().__init__()
        self.entry = nn.Sequential(nn.Conv2d(c_seg + n_edge, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True))
        self.block = BasicBlock(c)

    def forward(self, seg_feat, edge):
        return self.block(self.entry(torch.cat([seg_feat, edge], dim=1)))


# ---------------------------------------------------------------------------------------------
# CDBA-Net edge stream (final design). Separate classes, so the models above stay unchanged.
#   - PDC prior stage: RGB + learnable central pixel difference conv (PiDiNet, Su et al. 2021)
#     forms its own level 0, so DFF sees the pixel-difference prior directly.
#   - Refinement stages: depthwise-separable residual blocks (MobileNet, Howard et al. 2017),
#     each refining the previous state with one decoder tap (up1..up4).
#   - Fusion of the 5 levels: Dynamic Feature Fusion (DFF, Hu et al., IJCAI 2019), location-adaptive
#     weights, no softmax; use_dff=False gives fixed equal weights (ablation).
# ---------------------------------------------------------------------------------------------
def conv1x1_bn_relu(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class DWSepBlock(nn.Module):
    """Depthwise 3x3 -> BN -> ReLU -> pointwise 1x1 -> BN, residual, ReLU."""

    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
            nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(x + self.body(x))


class CDBAEdgeStream(nn.Module):
    """PDC prior (level 0) + 4 DWSep refinement stages fed by decoder taps (levels 1-4),
    a Norm block per level (1x1 + BN -> 1 ch), DFF over the 5 levels -> edge logit [B,1,H,W]."""

    def __init__(self, tap_channels, c=16, edge_input="pdc", pdc_channels=8, use_dff=True):
        super().__init__()
        self.edge_input, self.use_dff = edge_input, use_dff
        if edge_input == "pdc":
            self.pdc = PDCConv2d(cd_conv, 3, pdc_channels, kernel_size=3, padding=1)
            c_in = 3 + pdc_channels
        elif edge_input == "rgb":                                   # ablation: no PDC prior
            c_in = 3
        else:
            raise ValueError(f"edge_input must be 'pdc' or 'rgb', got {edge_input!r}")
        self.prior = nn.Sequential(conv1x1_bn_relu(c_in, c), DWSepBlock(c))
        self.tap_proj = nn.ModuleList(conv1x1_bn(t, c) for t in tap_channels)
        self.entry = nn.ModuleList(conv1x1_bn_relu(2 * c, c) for _ in tap_channels)
        self.blocks = nn.ModuleList(DWSepBlock(c) for _ in tap_channels)
        n = len(tap_channels) + 1
        self.norm = nn.ModuleList(conv1x1_bn(c, 1) for _ in range(n))
        if use_dff:
            self.dff_w = nn.Sequential(nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                                       nn.Conv2d(c, n, 1, bias=False), nn.BatchNorm2d(n))

    def forward(self, image, taps):
        size = image.shape[-2:]
        x = torch.cat([image, self.pdc(image)], dim=1) if self.edge_input == "pdc" else image
        e = self.prior(x)
        levels = [self.norm[0](e)]                                  # level 0: pixel-difference prior
        for i, (proj, entry, block, t) in enumerate(zip(self.tap_proj, self.entry, self.blocks, taps)):
            t = F.interpolate(proj(t), size=size, mode="bilinear", align_corners=False)
            e = block(entry(torch.cat([e, t], dim=1)))
            levels.append(self.norm[i + 1](e))
        lv = torch.cat(levels, dim=1)                               # [B, 5, H, W]
        if self.use_dff:
            return (lv * self.dff_w(e)).sum(dim=1, keepdim=True)    # weights from the last stage
        return lv.mean(dim=1, keepdim=True)                         # ablation: fixed equal weights


class CDBAFusion(nn.Module):
    """concat(segmentation features at full res, edge logit) -> 1x1-BN-ReLU -> DWSep block."""

    def __init__(self, c_seg, c=16):
        super().__init__()
        self.entry = conv1x1_bn_relu(c_seg + 1, c)
        self.block = DWSepBlock(c)

    def forward(self, seg_feat, edge):
        return self.block(self.entry(torch.cat([seg_feat, edge], dim=1)))
