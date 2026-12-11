"""U-Net with an ImageNet-pretrained MobileNetV3-Large encoder (~3.4M params).

PSF (pixel-wise competitive skip fusion) is OPT-IN: psf_stages defaults to (),
so this class stays bit-identical to the baseline whose checkpoints already
exist. Pass --psf_stages 4 to enable it; the choice is stored in the checkpoint
so evaluation rebuilds the same architecture without being told again."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

from .heads import build_head
from .unet_parts import DoubleConv


class PSF(nn.Module):
    """Pixel-wise competitive skip fusion: per-pixel softmax between skip and deep."""

    def __init__(self, c_skip, c_deep):
        super().__init__()
        c = c_skip + c_deep
        self.gen = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
            nn.Conv2d(c, 2, 1),
        )
        nn.init.zeros_(self.gen[-1].weight)  # softmax starts at 0.5/0.5 -> identical to baseline
        nn.init.zeros_(self.gen[-1].bias)
        self.last_w = None

    def forward(self, fs, fd):
        w = torch.softmax(self.gen(torch.cat([fs, fd], dim=1)), dim=1)
        self.last_w = w.detach()  # [B,2,H,W]: channel 0 = W_s, channel 1 = W_d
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
                 class_names=None, psf_stages=()):
        super().__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.psf_stages = tuple(psf_stages)

        weights = tvm.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        features = tvm.mobilenet_v3_large(weights=weights).features
        if n_channels != 3:
            features[0][0] = nn.Conv2d(n_channels, 16, kernel_size=3, stride=2, padding=1, bias=False)

        # Encoder stages (channels, resolution)
        self.inc = features[0:2]      # 16,  H/2
        self.down1 = features[2:4]    # 24,  H/4
        self.down2 = features[4:7]    # 40,  H/8
        self.down3 = features[7:13]   # 112, H/16
        self.down4 = features[13:16]  # 160, H/32 (bottleneck)

        def psf(stage, c_skip, c_deep):
            return PSF(c_skip, c_deep) if stage in self.psf_stages else None

        # Decoder (in = upsampled channels + skip channels)
        self.up1 = UpBlock(160 + 112, 128, psf=psf(1, 112, 160))
        self.up2 = UpBlock(128 + 40, 64, psf=psf(2, 40, 128))
        self.up3 = UpBlock(64 + 24, 32, psf=psf(3, 24, 64))
        self.up4 = UpBlock(32 + 16, 16, psf=psf(4, 16, 32))
        self.outc = build_head(head, 16, class_names or [str(i) for i in range(n_classes)])

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=True)
        return self.outc(x)
