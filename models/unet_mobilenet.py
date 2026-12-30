"""U-Net with an ImageNet-pretrained MobileNetV3-Large encoder (~3.4M params).
Optional PSF (skip fusion) and KSFA (bottleneck, from DAMF-Net). Default: both off (= baseline)."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

from .heads import build_head
from .unet_parts import DoubleConv
from .edge_branch import EdgeBranch, EdgeFusion, CDBAEdgeStream, CDBAFusion
from .pappm import PAPPM


class KSFA(nn.Module):
    """Kernel Selective Fusion Attention, as described in DAMF-Net (Sec. 3, KSFA).
    Paper-specified: cascaded DW3x3 -> DW5x5(d=2); 1x1 to C/2 per branch; S_avg = channel
    mean of F_m (after reduction); GAP -> fc1 -> BN -> ReLU -> fc2 -> softmax over 2 branches;
    U = A1*(a1*S) + A2*(a2*S); G = sigmoid(1x1(U)); out = X * G (no residual).
    Our assumption (not stated in paper): MLP reduction r=4.
    residual=True (our variant): out = X + alpha * (X * G), alpha learnable, init 0.1."""

    def __init__(self, c, r=4, residual=False):
        super().__init__()
        h = c // 2
        self.dw3 = nn.Conv2d(c, c, 3, padding=1, groups=c)
        self.dw5 = nn.Conv2d(c, c, 5, padding=4, dilation=2, groups=c)
        self.red1 = nn.Conv2d(c, h, 1)
        self.red2 = nn.Conv2d(c, h, 1)
        self.fc1 = nn.Conv2d(c, c // r, 1)
        self.bn = nn.BatchNorm2d(c // r)
        self.fc2 = nn.Conv2d(c // r, c, 1)
        self.out = nn.Conv2d(h, c, 1)
        self.h = h
        self.residual = residual
        if residual:
            self.alpha = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        a1 = self.dw3(x)
        a2 = self.dw5(a1)
        t1, t2 = self.red1(a1), self.red2(a2)
        fm = torch.cat([t1, t2], dim=1)                      # B, C, H, W
        s = fm.mean(dim=1, keepdim=True)                     # B, 1, H, W
        z = self.fc2(F.relu(self.bn(self.fc1(F.adaptive_avg_pool2d(fm, 1)))))
        w = torch.softmax(z.view(z.size(0), 2, self.h, 1, 1), dim=1)
        u = t1 * (w[:, 0] * s) + t2 * (w[:, 1] * s)          # B, C/2, H, W
        g = torch.sigmoid(self.out(u))
        if self.residual:
            return x + self.alpha * (x * g)
        return x * g


class EMA(nn.Module):
    """Efficient Multi-Scale Attention (Ouyang et al., ICASSP 2023), copied verbatim from the
    authors' official code: github.com/YOLOonMe/EMA-attention-module.
    Used as in PID-MHENet (MFEDB): applied to the high-resolution detail (skip) features
    at the two highest-resolution decoder stages."""

    def __init__(self, channels, c2=None, factor=32):
        super(EMA, self).__init__()
        self.groups = factor
        assert channels // self.groups > 0
        self.softmax = nn.Softmax(-1)
        self.agp = nn.AdaptiveAvgPool2d((1, 1))
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.gn = nn.GroupNorm(channels // self.groups, channels // self.groups)
        self.conv1x1 = nn.Conv2d(channels // self.groups, channels // self.groups, kernel_size=1, stride=1, padding=0)
        self.conv3x3 = nn.Conv2d(channels // self.groups, channels // self.groups, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        b, c, h, w = x.size()
        group_x = x.reshape(b * self.groups, -1, h, w)  # b*g,c//g,h,w
        x_h = self.pool_h(group_x)
        x_w = self.pool_w(group_x).permute(0, 1, 3, 2)
        hw = self.conv1x1(torch.cat([x_h, x_w], dim=2))
        x_h, x_w = torch.split(hw, [h, w], dim=2)
        x1 = self.gn(group_x * x_h.sigmoid() * x_w.permute(0, 1, 3, 2).sigmoid())
        x2 = self.conv3x3(group_x)
        x11 = self.softmax(self.agp(x1).reshape(b * self.groups, -1, 1).permute(0, 2, 1))
        x12 = x2.reshape(b * self.groups, c // self.groups, -1)  # b*g, c//g, hw
        x21 = self.softmax(self.agp(x2).reshape(b * self.groups, -1, 1).permute(0, 2, 1))
        x22 = x1.reshape(b * self.groups, c // self.groups, -1)  # b*g, c//g, hw
        weights = (torch.matmul(x11, x12) + torch.matmul(x21, x22)).reshape(b * self.groups, 1, h, w)
        return (group_x * weights.sigmoid()).reshape(b, c, h, w)


class PSF(nn.Module):
    """Pixel-wise competitive skip fusion (tested at up4, failed; kept for the record)."""

    def __init__(self, c_skip, c_deep):
        super().__init__()
        c = c_skip + c_deep
        self.gen = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False),
            nn.BatchNorm2d(c), nn.ReLU(inplace=True), nn.Conv2d(c, 2, 1))
        nn.init.zeros_(self.gen[-1].weight)
        nn.init.zeros_(self.gen[-1].bias)
        self.last_w = None

    def forward(self, fs, fd):
        w = torch.softmax(self.gen(torch.cat([fs, fd], dim=1)), dim=1)
        self.last_w = w.detach()
        return torch.cat([2 * w[:, :1] * fs, 2 * w[:, 1:] * fd], dim=1)


class UpBlock(nn.Module):
    """Bilinear upsample, (optionally PSF-weighted) concatenate skip, DoubleConv."""

    def __init__(self, in_channels, out_channels, psf=None):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.conv = DoubleConv(in_channels, out_channels)
        self.psf = psf

    def forward(self, x1, x2):
        x1 = self.up(x1)
        diff_y, diff_x = x2.size(2) - x1.size(2), x2.size(3) - x1.size(3)
        x1 = F.pad(x1, [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2])
        if self.psf is not None:
            return self.conv(self.psf(x2, x1))
        return self.conv(torch.cat([x2, x1], dim=1))


class UNetMobileNetV3(nn.Module):
    def __init__(self, n_channels=3, n_classes=7, pretrained=True, head="flat",
                 class_names=None, psf_stages=(), use_ksfa=False, ksfa_residual=False, ema_stages=(),
                 use_edge=False, edge_c=8, edge_input="sobel", use_pappm=False, pappm_planes=96,
                 n_edge_classes=1, edge_design="v1", use_dff=True):
        super().__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.psf_stages = tuple(psf_stages)

        weights = tvm.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        features = tvm.mobilenet_v3_large(weights=weights).features
        if n_channels != 3:
            features[0][0] = nn.Conv2d(n_channels, 16, kernel_size=3, stride=2, padding=1, bias=False)

        self.inc = features[0:2]      # 16,  H/2
        self.down1 = features[2:4]    # 24,  H/4
        self.down2 = features[4:7]    # 40,  H/8
        self.down3 = features[7:13]   # 112, H/16
        self.down4 = features[13:16]  # 160, H/32 (bottleneck)
        self.ksfa = KSFA(160, residual=ksfa_residual) if use_ksfa else None

        # EMA on skip (detail) features. factor chosen so each group has 8 channels
        # (our assumption; PID-MHENet does not report its factor). up4 skip: 16 ch, up3: 24 ch.
        skip_ch = {1: 112, 2: 40, 3: 24, 4: 16}
        self.ema = nn.ModuleDict({str(s): EMA(skip_ch[s], factor=skip_ch[s] // 8)
                                  for s in ema_stages})

        def psf(stage, c_skip, c_deep):
            return PSF(c_skip, c_deep) if stage in self.psf_stages else None

        self.up1 = UpBlock(160 + 112, 128, psf=psf(1, 112, 160))
        self.up2 = UpBlock(128 + 40, 64, psf=psf(2, 40, 128))
        self.up3 = UpBlock(64 + 24, 32, psf=psf(3, 24, 64))
        self.up4 = UpBlock(32 + 16, 16, psf=psf(4, 16, 32))
        names = class_names or [str(i) for i in range(n_classes)]
        self.use_edge = use_edge
        if use_edge:
            # Boundary stream (BACS-style): taps = decoder outputs up1..up4 (128, 64, 32, 16 ch).
            # n_edge_classes = 1: one class-agnostic edge map; > 1: class-aware edges (one per class).
            self.n_edge_classes = n_edge_classes
            if edge_design == "cdba":        # final CDBA-Net edge stream (PDC prior + DWSep + DFF)
                self.edge = CDBAEdgeStream([128, 64, 32, 16], c=edge_c, edge_input=edge_input, use_dff=use_dff)
                self.edge_fusion = CDBAFusion(16, c=edge_c)
            else:
                self.edge = EdgeBranch([128, 64, 32, 16], c=edge_c, edge_input=edge_input,
                                       n_edge_classes=n_edge_classes, c_seg=16)
                self.edge_fusion = EdgeFusion(16, c=edge_c, n_edge=n_edge_classes)
            self.outc = build_head(head, edge_c, names)
        else:
            self.outc = build_head(head, 16, names)
        # PAPPM context module on the H/32 bottleneck (PIDNet, CVPR 2023); 160 -> 160 ch so the
        # decoder is unchanged. Built last so every other layer starts from the same random
        # initialisation as the model without it (same seed).
        self.pappm = PAPPM(160, pappm_planes, 160) if use_pappm else None

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        if self.ksfa is not None:
            x5 = self.ksfa(x5)
        if self.pappm is not None:
            x5 = self.pappm(x5)

        e = self.ema
        d1 = self.up1(x5, e["1"](x4) if "1" in e else x4)
        d2 = self.up2(d1, e["2"](x3) if "2" in e else x3)
        d3 = self.up3(d2, e["3"](x2) if "3" in e else x2)
        d4 = self.up4(d3, e["4"](x1) if "4" in e else x1)
        seg = F.interpolate(d4, scale_factor=2, mode="bilinear", align_corners=True)
        if not self.use_edge:
            return self.outc(seg)
        if self.n_edge_classes > 1:
            fused, side = self.edge(x, [d1, d2, d3, d4], seg)
            out = self.outc(self.edge_fusion(seg, fused))
            # Training returns both class-aware edge outputs (fused + side, deep supervision as in DFF).
            return (out, (fused, side)) if self.training else out
        edge = self.edge(x, [d1, d2, d3, d4])
        out = self.outc(self.edge_fusion(seg, edge))
        # Training returns the edge logit too, for the edge loss; evaluation returns the mask only.
        return (out, edge) if self.training else out
