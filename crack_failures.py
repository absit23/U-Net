"""Find and draw the worst Crack failures of a trained model, one figure each.

    python crack_failures.py --checkpoint runs/.../best_unet_mobilenet.pth \
                             --data_dir path/to/s2ds --out_dir crack_failures --top 5

For every test image containing Crack it computes TP / FP / FN against the
ground truth, ranks the images by Crack IoU, and writes a four-panel figure for
the worst ones:

    image | ground truth | prediction | error map

The error map is the panel that answers the question. Three colours:

    green  TP   predicted crack that is crack
    red    FP   predicted crack that is not crack
    blue   FN   crack the model did not predict

and they read as a diagnosis:

    red running parallel to blue    -> the crack is found but offset.
                                       A localisation problem: boundary and
                                       topology losses are the lever.
    blue alone, no red nearby       -> the crack was never detected.
                                       A representation problem: the thin
                                       structure did not survive the encoder.
    red alone, away from any blue   -> hallucination on crack-like texture.
                                       A precision problem: the model fires on
                                       joints, shadows, stains and form marks.

A zoomed crop around the densest error region is drawn beside the full view,
because a 2 px crack is invisible in a 512 px thumbnail.

Measured on the baseline: Crack precision 55%, recall 61%, and 96% of all
error is against background rather than another class.
"""
import argparse
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch

from datasets.s2ds import (LABEL_SUFFIX, S2DS_CLASSES, S2DS_COLOURS, decode_mask,
                           resolve_split_dirs)
from datasets.transforms import MEAN, STD
from models import build_model
from training.checkpoint import load_checkpoint

CRACK = S2DS_CLASSES.index("Crack")


def colourise(mask):
    """Class-index mask -> RGB using the dataset's own palette."""
    out = np.zeros(mask.shape + (3,), np.uint8)
    for i, name in enumerate(S2DS_CLASSES):
        out[mask == i] = S2DS_COLOURS[name]
    return out


def predict(model, image, img_size, device):
    net = cv2.resize(image, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    x = (net.astype(np.float32) / 255.0 - np.array(MEAN)) / np.array(STD)
    x = torch.from_numpy(x.transpose(2, 0, 1)).float().unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
        if logits.shape[1] > len(S2DS_CLASSES):      # SOB-UNet returns extra channels
            logits = logits[:, :len(S2DS_CLASSES)]
        pred = logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
    return cv2.resize(pred, (image.shape[1], image.shape[0]),
                      interpolation=cv2.INTER_NEAREST)


def error_map(gt_crack, pred_crack):
    """RGB: green TP, red FP, blue FN."""
    out = np.zeros(gt_crack.shape + (3,), np.uint8)
    out[gt_crack & pred_crack] = (0, 200, 0)
    out[~gt_crack & pred_crack] = (220, 0, 0)
    out[gt_crack & ~pred_crack] = (0, 80, 255)
    return out


def densest_window(err, size=192):
    """Top-left of the window holding the most error pixels, for the zoom panel."""
    hit = (err.sum(axis=2) > 0).astype(np.float32)
    H, W = hit.shape
    size = min(size, H, W)
    box = cv2.blur(hit, (size, size))
    y, x = np.unravel_index(int(np.argmax(box)), box.shape)
    return (max(0, min(H - size, y - size // 2)),
            max(0, min(W - size, x - size // 2)), size)


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = load_checkpoint(args.checkpoint, device)
    class_names = ckpt.get("class_names") or S2DS_CLASSES
    model_name = ckpt.get("model_name", "unet_mobilenet")
    img_size = args.img_size or ckpt.get("img_size", 512)

    model = build_model(model_name, 3, len(class_names), pretrained=False,
                        head=ckpt.get("head", "flat"), class_names=class_names,
                        use_bag=ckpt.get("use_bag", True),
                        use_osh=ckpt.get("use_osh", False),
                        n_stages=ckpt.get("n_stages", 4),
                        psf_stages=ckpt.get("psf_stages", ())).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    dirs = resolve_split_dirs(args.data_dir, args.split)
    if dirs is None:
        raise SystemExit(f"No '{args.split}' split under '{args.data_dir}'.")
    img_dir, lab_dir = dirs
    flat = os.path.abspath(img_dir) == os.path.abspath(lab_dir)
    names = sorted(f for f in os.listdir(img_dir)
                   if f.lower().endswith((".png", ".jpg", ".jpeg"))
                   and not (flat and LABEL_SUFFIX in os.path.splitext(f)[0].lower()))

    rows = []
    for name in names:
        stem, ext = os.path.splitext(name)
        lab = next((p for p in (os.path.join(lab_dir, stem + LABEL_SUFFIX + e)
                                for e in (ext, ".png", ".jpg"))
                    if os.path.exists(p)), None)
        if lab is None and not flat:
            cand = os.path.join(lab_dir, name)
            lab = cand if os.path.exists(cand) else None
        if lab is None:
            continue
        image = cv2.cvtColor(cv2.imread(os.path.join(img_dir, name), cv2.IMREAD_COLOR),
                             cv2.COLOR_BGR2RGB)
        gt, _ = decode_mask(cv2.imread(lab, cv2.IMREAD_COLOR), strict=False)
        g = gt == CRACK
        if g.sum() < args.min_crack:
            continue
        pred = predict(model, image, img_size, device)
        p = pred == CRACK
        tp, fp, fn = int((g & p).sum()), int((~g & p).sum()), int((g & ~p).sum())
        rows.append({"name": name, "image": image, "gt": gt, "pred": pred,
                     "tp": tp, "fp": fp, "fn": fn,
                     "iou": tp / max(tp + fp + fn, 1),
                     "recall": tp / max(tp + fn, 1),
                     "precision": tp / max(tp + fp, 1)})

    if not rows:
        raise SystemExit("No test image carries enough Crack pixels.")
    rows.sort(key=lambda r: r["iou"])

    print(f"{len(rows)} of {len(names)} test images contain Crack "
          f"(>= {args.min_crack} px). Worst first:\n")
    print(f"{'image':<14}{'GT px':>9}{'TP':>8}{'FP':>8}{'FN':>8}{'IoU':>7}{'P':>7}{'R':>7}   reading")
    print("-" * 94)
    for r in rows[:args.top * 3]:
        if r["tp"] == 0 and r["fp"] == 0:
            note = "never detected"
        elif r["precision"] < 0.3:
            note = "hallucinating on background"
        elif r["recall"] < 0.4:
            note = "mostly missed"
        else:
            note = "found but offset"
        print(f"{r['name']:<14}{r['tp']+r['fn']:>9,}{r['tp']:>8,}{r['fp']:>8,}{r['fn']:>8,}"
              f"{r['iou']:>7.3f}{r['precision']:>7.2f}{r['recall']:>7.2f}   {note}")

    os.makedirs(args.out_dir, exist_ok=True)
    legend = [mpatches.Patch(color="#00c800", label="TP  correct"),
              mpatches.Patch(color="#dc0000", label="FP  false crack"),
              mpatches.Patch(color="#0050ff", label="FN  missed crack")]

    for rank, r in enumerate(rows[:args.top], 1):
        err = error_map(r["gt"] == CRACK, r["pred"] == CRACK)
        y, x, s = densest_window(err)
        panels = [
            (r["image"], "image"),
            (colourise(r["gt"]), "ground truth"),
            (colourise(r["pred"]), "prediction"),
            (err, "error map"),
            (r["image"][y:y + s, x:x + s], f"zoom  ({x},{y})"),
            (err[y:y + s, x:x + s], "zoom  error"),
        ]
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        for ax, (im, title) in zip(axes.ravel(), panels):
            ax.imshow(im)
            ax.set_title(title, fontsize=11)
            ax.axis("off")
        fig.suptitle(
            f"{rank}. {r['name']}   Crack IoU {r['iou']:.3f}   "
            f"P {r['precision']:.2f}  R {r['recall']:.2f}   "
            f"TP {r['tp']:,}  FP {r['fp']:,}  FN {r['fn']:,}", fontsize=13)
        fig.legend(handles=legend, loc="lower center", ncol=3, frameon=False)
        fig.tight_layout(rect=[0, 0.04, 1, 0.96])
        out = os.path.join(args.out_dir, f"{rank:02d}_{os.path.splitext(r['name'])[0]}.png")
        fig.savefig(out, dpi=130)
        plt.close(fig)
        print(f"  wrote {out}")

    worst = rows[:args.top]
    print(f"\nAcross the {len(worst)} worst: "
          f"FP {sum(r['fp'] for r in worst):,} vs FN {sum(r['fn'] for r in worst):,}. "
          f"{'More hallucination than omission.' if sum(r['fp'] for r in worst) > sum(r['fn'] for r in worst) else 'More omission than hallucination.'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--out_dir", default="crack_failures")
    p.add_argument("--split", default="test")
    p.add_argument("--top", type=int, default=5)
    p.add_argument("--img_size", type=int, default=None)
    p.add_argument("--min_crack", type=int, default=200,
                   help="skip images with fewer ground-truth crack pixels than this")
    main(p.parse_args())
