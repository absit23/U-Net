"""Cascaded Boundary Stream with gated PDC, sequential refinement, and DFF.

Design choices:
- Edge prior: learnable central-difference PDC (PiDiNet, Su et al., ICCV 2021) + lightweight channel gate
- Aggregation: sequential (cascaded) multi-scale refinement using DWSepConvBlocks
- Fusion: Dynamic Feature Fusion (DFF, Hu et al., IJCAI 2019) or simple concat (for ablation)
- Guidance: residual spatial gating (seg + alpha * seg * sigmoid(edge)) with 1x1 projection
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .pdc import Conv2d as PDCConv2d, cd_conv


class ConvBNReLU(nn.Module):
    def __init__(self, cin, cout, k=3, p=1, groups=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, k, padding=p, groups=groups, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class DWSepConvBlock(nn.Module):
    """Lightweight depthwise-separable refinement block with residual."""
    def __init__(self, c):
        super().__init__()
        self.dw = ConvBNReLU(c, c, k=3, p=1, groups=c)
        self.pw = nn.Sequential(
            nn.Conv2d(c, c, 1, bias=False),
            nn.BatchNorm2d(c),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(x + self.pw(self.dw(x)))


class ChannelGate(nn.Module):
    """Lightweight SE-style gate to suppress noisy/shadow edge channels."""
    def __init__(self, c, r=2):
        super().__init__()
        mid = max(c // r, 2)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c, mid, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, c, 1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.gate(x)


class EdgeBranch(nn.Module):
    """Cascaded multi-scale boundary branch with gated PDC and DFF."""
    def __init__(self, tap_channels, c=16, edge_input="pdc", pdc_channels=8, use_dff=True):
        super().__init__()
        self.edge_input = edge_input
        self.use_dff = use_dff

        if edge_input == "pdc":
            self.pdc = PDCConv2d(cd_conv, 3, pdc_channels, kernel_size=3, padding=1)
            self.pdc_gate = ChannelGate(pdc_channels)
            c_prior = 3 + pdc_channels
        elif edge_input == "none":
            c_prior = 3
        else:
            raise ValueError(f"edge_input must be 'pdc' or 'none', got {edge_input!r}")

        # Initial prior projection
        self.prior_proj = nn.Sequential(
            ConvBNReLU(c_prior, c, k=1, p=0),
            DWSepConvBlock(c),
        )

        # Sequential (cascaded) fusion: each stage refines the previous state + new decoder tap
        self.tap_projs = nn.ModuleList(
            ConvBNReLU(tc, c, k=1, p=0) for tc in tap_channels
        )
        self.cascade_blocks = nn.ModuleList(
            nn.Sequential(
                ConvBNReLU(c * 2, c, k=1, p=0),
                DWSepConvBlock(c),
            )
            for _ in tap_channels
        )

        # Feature normalization before DFF fusion
        n_branches = len(tap_channels) + 1
        self.norms = nn.ModuleList(nn.BatchNorm2d(c) for _ in range(n_branches))

        if self.use_dff:
            self.branch_logits = nn.ModuleList(
                nn.Conv2d(c, 1, kernel_size=1) for _ in range(n_branches)
            )
            self.dff_weights = nn.Sequential(
                ConvBNReLU(c * n_branches, c, k=1, p=0),
                DWSepConvBlock(c),
                nn.Conv2d(c, n_branches, kernel_size=1),
                nn.Softmax(dim=1),
            )
        else:
            self.simple_fuse = nn.Sequential(
                ConvBNReLU(c * n_branches, c, k=1, p=0),
                DWSepConvBlock(c),
                nn.Conv2d(c, 1, kernel_size=1),
            )

    def forward(self, image, taps):
        size = image.shape[-2:]
        if self.edge_input == "pdc":
            pdc_feat = self.pdc_gate(self.pdc(image))
            prior_in = torch.cat([image, pdc_feat], dim=1)
        else:
            prior_in = image

        # Step 0: prior feature
        state = self.prior_proj(prior_in)
        feats = [self.norms[0](state)]

        # Steps 1..N: cascaded refinement across decoder taps
        for i, (proj, block, t) in enumerate(zip(self.tap_projs, self.cascade_blocks, taps)):
            t_up = F.interpolate(proj(t), size=size, mode="bilinear", align_corners=False)
            state = block(torch.cat([state, t_up], dim=1))
            feats.append(self.norms[i + 1](state))

        cat_feats = torch.cat(feats, dim=1)

        if self.use_dff:
            edge_maps = torch.cat([head(f) for head, f in zip(self.branch_logits, feats)], dim=1)
            weights = self.dff_weights(cat_feats)
            return (edge_maps * weights).sum(dim=1, keepdim=True)
        return self.simple_fuse(cat_feats)


class EdgeFusion(nn.Module):
    """Residual spatial gating guided by the predicted boundary logit (1x1 to keep boundaries sharp)."""
    def __init__(self, c_seg, c=16):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(0.1))
        self.proj = ConvBNReLU(c_seg, c, k=1, p=0)

    def forward(self, seg_feat, edge_logit):
        gate = torch.sigmoid(edge_logit)
        guided = seg_feat + self.alpha * (seg_feat * gate)
        return self.proj(guided)
