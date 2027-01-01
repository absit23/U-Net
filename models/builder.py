"""Model factory. To add a model: create models/<name>.py and add one entry below."""
import torch.nn as nn


def build_model(model_name, n_channels=3, n_classes=7, pretrained=True, head="flat",
                class_names=None, use_bag=True, use_osh=False, n_stages=4):
    name = model_name.lower()
    if head != "flat" and name not in ("unet_mobilenet", "mobilenet_unet", "sob_unet", *MNV3_VARIANTS):
        raise ValueError(f"--head {head} is only implemented for unet_mobilenet.")
    if name in ("sob_unet", "sob"):
        from .sob_unet import SOBUNet
        return SOBUNet(n_channels, n_classes, pretrained, head, class_names,
                       use_bag=use_bag, use_osh=use_osh, n_stages=n_stages)
    if name == "unet":
        from .unet import UNet
        return UNet(n_channels, n_classes)
    if name in ("unet_mobilenet", "mobilenet_unet"):
        from .unet_mobilenet import UNetMobileNetV3
        return UNetMobileNetV3(n_channels, n_classes, pretrained, head, class_names)
    # Novelty variants of the MobileNetV3 U-Net (names are stored in checkpoints,
    # so evaluate.py rebuilds the right variant automatically).
    if name in MNV3_VARIANTS:
        from .unet_mobilenet import UNetMobileNetV3
        return UNetMobileNetV3(n_channels, n_classes, pretrained, head, class_names,
                               **MNV3_VARIANTS[name])
    if name in ("deeplabv3plus", "deeplabv3+"):
        from .deeplabv3plus import DeepLabV3Plus
        return DeepLabV3Plus(n_channels, n_classes, pretrained)
    if name == "unet_resnet34":
        from .unet_resnet34 import UNetResNet34
        return UNetResNet34(n_channels, n_classes, pretrained)
    if name == "segformer":
        from .segformer import SegFormer
        return SegFormer(n_channels, n_classes, pretrained, encoder="mit_b2")
    if name == "segformer_b0":
        from .segformer import SegFormer
        return SegFormer(n_channels, n_classes, pretrained, encoder="mit_b0")
    raise ValueError(f"Unknown model_name '{model_name}'. Available: {AVAILABLE_MODELS}")


MNV3_VARIANTS = {
    "unet_mobilenet_psf4": dict(psf_stages=(4,)),                  # PSF at up4 (tested, failed)
    "unet_mobilenet_ksfa": dict(use_ksfa=True),                    # KSFA as published (tested, no effect)
    "unet_mobilenet_ksfa_res": dict(use_ksfa=True, ksfa_residual=True),  # X + alpha*(X*G) (tested, no effect)
    "unet_mobilenet_ema": dict(ema_stages=(3, 4)),                 # EMA on H/4 and H/2 skips (tested, no effect)
    "unet_mobilenet_bacs": dict(use_edge=True),                    # boundary stream (BACS-style), full-res output
    "unet_mobilenet_bacs_pdc": dict(use_edge=True, edge_input="pdc"),  # same, Sobel -> learnable PDC (cd), PiDiNet
    "unet_mobilenet_bacs_pdc_pappm": dict(use_edge=True, edge_input="pdc", use_pappm=True),  # + PAPPM at H/32 (PIDNet)
    "unet_mobilenet_pdc_ca": dict(use_edge=True, edge_input="pdc", n_edge_classes=6),  # class-aware edges (6 non-bg classes), DFF as in Hu et al.
    # CDBA-Net, final design: PDC prior stage + DWSep refinement (16 ch) + DFF over 5 levels.
    "cdba_final": dict(use_edge=True, edge_design="cdba", edge_c=16, edge_input="pdc", use_dff=True),
    "cdba_final_rgb": dict(use_edge=True, edge_design="cdba", edge_c=16, edge_input="rgb", use_dff=False),   # ablation: + edge stream only
    "cdba_final_nodff": dict(use_edge=True, edge_design="cdba", edge_c=16, edge_input="pdc", use_dff=False), # ablation: + PDC, no DFF
    "cdba_final_dff": dict(use_edge=True, edge_design="cdba", edge_c=16, edge_input="rgb", use_dff=True),    # ablation: + DFF, no PDC
}

AVAILABLE_MODELS = ["unet", "unet_mobilenet", "deeplabv3plus", "unet_resnet34", "segformer",
                    "segformer_b0", "sob_unet"] + list(MNV3_VARIANTS)


def print_model_summary(model, model_name, batch_size, img_size, device):
    print("=" * 70)
    print(f" MODEL: {model_name.upper()}")
    print("=" * 70)
    try:
        from torchinfo import summary
        summary(model, input_size=(batch_size, 3, img_size, img_size), device=device.type)
    except ImportError:
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Total parameters:     {total:,}\nTrainable parameters: {trainable:,}")
    print("=" * 70 + "\n")
