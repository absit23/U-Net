"""Where are the baseline's errors? Boundary vs interior, and small vs large defects.
No training; runs one checkpoint on the S2DS test split.

  py -3.10 error_diagnosis.py <S2DS root> <checkpoint.pth> [band_px]

Definitions (all at 512x512, ground truth = GT):
  band      = GT pixels within `band_px` pixels of a class boundary in the GT (default 3)
  interior  = all other GT pixels of that class
  recall    = fraction of a class's GT pixels predicted as that class
  FP near   = false positives of a class lying inside the boundary band of any GT region
  FP far    = false positives of a class away from every GT boundary (pure hallucinations)
  size bins = connected GT components of each class by area in pixels
"""
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from datasets.s2ds import S2DS_CLASSES, build_s2ds_loader
from models.unet_mobilenet import UNetMobileNetV3
from training.checkpoint import load_checkpoint

SIZE_BINS = [(0, 500, "small (<500 px)"), (500, 5000, "medium (500-5k)"), (5000, 10**9, "large (>5k)")]


def split_batch(batch):
    if isinstance(batch, dict):
        ik = next(k for k in batch if "im" in k.lower())
        mk = next(k for k in batch if k != ik and torch.is_tensor(batch[k]))
        return batch[ik], batch[mk]
    return batch[0], batch[1]


def boundary_band(gt, nc, band):
    """Pixels within `band` px of any class boundary in gt [B,H,W] -> bool [B,H,W]."""
    oh = F.one_hot(gt, nc).permute(0, 3, 1, 2).float()
    k = 2 * band + 1
    dil = F.max_pool2d(oh, k, 1, band)
    ero = -F.max_pool2d(-oh, k, 1, band)
    return (dil != ero).any(dim=1)


def main():
    data_dir, ckpt_path = sys.argv[1], sys.argv[2]
    band = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ck = load_checkpoint(ckpt_path, dev)
    sd = ck["model_state_dict"]
    names = ck.get("class_names") or S2DS_CLASSES
    nc = len(names)
    model = UNetMobileNetV3(3, nc, False, ck.get("head", "flat"), names,
                            psf_stages=tuple(i for i in range(1, 5) if any(k.startswith(f"up{i}.psf.") for k in sd)),
                            use_ksfa=any(k.startswith("ksfa.") for k in sd)).to(dev)
    model.load_state_dict(sd, strict=False)
    model.eval()
    loader = build_s2ds_loader(data_dir, "test", ck.get("img_size", 512), 4, 0, is_train=False, shuffle=False)

    z = lambda: np.zeros(nc)
    gt_band, ok_band, gt_int, ok_int = z(), z(), z(), z()
    fp_near, fp_far = z(), z()
    size_gt = np.zeros((nc, len(SIZE_BINS)))
    size_ok = np.zeros((nc, len(SIZE_BINS)))
    size_n = np.zeros((nc, len(SIZE_BINS)), dtype=int)
    err_total = err_in_band = 0

    with torch.no_grad():
        for batch in loader:
            img, gt = split_batch(batch)
            img, gt = img.to(dev), gt.to(dev).long()
            pred = model(img).argmax(1)
            bnd = boundary_band(gt, nc, band)
            wrong = pred != gt
            err_total += int(wrong.sum())
            err_in_band += int((wrong & bnd).sum())
            for c in range(nc):
                g, p = gt == c, pred == c
                gt_band[c] += int((g & bnd).sum());  ok_band[c] += int((g & bnd & p).sum())
                gt_int[c] += int((g & ~bnd).sum()); ok_int[c] += int((g & ~bnd & p).sum())
                fp = p & ~g
                fp_near[c] += int((fp & bnd).sum()); fp_far[c] += int((fp & ~bnd).sum())

            gt_np, pred_np = gt.cpu().numpy(), pred.cpu().numpy()
            for b in range(gt_np.shape[0]):
                for c in range(1, nc):
                    lab, n = ndimage.label(gt_np[b] == c)
                    if n == 0:
                        continue
                    areas = ndimage.sum(np.ones_like(lab), lab, index=range(1, n + 1))
                    hits = ndimage.sum(pred_np[b] == c, lab, index=range(1, n + 1))
                    for a, h in zip(areas, hits):
                        for j, (lo, hi, _) in enumerate(SIZE_BINS):
                            if lo <= a < hi:
                                size_gt[c, j] += a; size_ok[c, j] += h; size_n[c, j] += 1

    pct = lambda a, b: f"{100 * a / b:5.1f}%" if b else "   - "
    print(f"\nBoundary band = {band} px.  Share of ALL wrong pixels inside the band: "
          f"{pct(err_in_band, err_total)}  ({err_in_band:,} of {err_total:,})")
    print(f"Share of all test pixels inside the band: {pct(int(gt_band.sum()), int(gt_band.sum() + gt_int.sum()))}\n")

    print(f"{'Class':<15}{'recall band':>12}{'recall inner':>14}{'band share':>12}{'FP near':>11}{'FP far':>11}")
    for c in range(nc):
        print(f"{names[c]:<15}{pct(ok_band[c], gt_band[c]):>12}{pct(ok_int[c], gt_int[c]):>14}"
              f"{pct(gt_band[c], gt_band[c] + gt_int[c]):>12}{int(fp_near[c]):>11,}{int(fp_far[c]):>11,}")

    print(f"\nRecall by defect size (count of GT regions in brackets)")
    print(f"{'Class':<15}" + "".join(f"{lab:>22}" for *_, lab in SIZE_BINS))
    for c in range(1, nc):
        print(f"{names[c]:<15}" + "".join(
            f"{pct(size_ok[c, j], size_gt[c, j]) + f' ({size_n[c, j]})':>22}" for j in range(len(SIZE_BINS))))


if __name__ == "__main__":
    main()
