"""Upper bound on per-pixel adaptive scale: what two models could reach together.

    python oracle_bound.py --ckpt_a runs/.../best_unet_mobilenet.pth \
                           --ckpt_b runs/.../best_unet_mobilenet.pth \
                           --data_dir path/to/s2ds

Model A and model B operate at different scales (e.g. 512 resized vs native
1024). For every test pixel the oracle takes whichever model is right. The
resulting per-class IoU is the ceiling for ANY mechanism that selects spatial
treatment per pixel - no module can beat it, because no module has access to
the ground truth.

This is a cheap kill switch. The premise behind geometry-adaptive processing is
that different pixels want different treatment. If the two models fail on the
SAME pixels, that premise is false for this data and there is nothing to win,
whatever mechanism is built. Two minutes of inference says which.

Read the breakdown, not just the ceiling:

    both correct      the easy mass; no mechanism needed
    only A / only B    the recoverable headroom; what adaptation can win
    both wrong         irreducible for this pair; needs a better model, not
                       better scale selection

A class whose headroom is near zero cannot be helped by adaptive scale even if
its IoU is low.
"""
import argparse
import os

import cv2
import numpy as np
import torch

from datasets.s2ds import (LABEL_SUFFIX, S2DS_CLASSES, decode_mask,
                           resolve_split_dirs)
from datasets.transforms import MEAN, STD
from models import build_model
from training.checkpoint import load_checkpoint


def load(ckpt_path, device):
    ckpt = load_checkpoint(ckpt_path, device)
    names = ckpt.get("class_names") or S2DS_CLASSES
    model = build_model(ckpt.get("model_name", "unet_mobilenet"), 3, len(names),
                        pretrained=False, head=ckpt.get("head", "flat"),
                        class_names=names, use_bag=ckpt.get("use_bag", True),
                        use_osh=ckpt.get("use_osh", False),
                        n_stages=ckpt.get("n_stages", 4),
                        psf_stages=ckpt.get("psf_stages", ())).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, int(ckpt.get("img_size", 512)), ckpt.get("model_name", "?"), names


def predict(model, image, size, device, n_classes):
    net = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
    x = (net.astype(np.float32) / 255.0 - np.array(MEAN)) / np.array(STD)
    x = torch.from_numpy(x.transpose(2, 0, 1)).float().unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
        if logits.shape[1] > n_classes:
            logits = logits[:, :n_classes]
        pred = logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
    return cv2.resize(pred, (image.shape[1], image.shape[0]),
                      interpolation=cv2.INTER_NEAREST)


def iou_from_cm(cm):
    tp = np.diag(cm).astype(float)
    return tp / np.maximum(cm.sum(1) + cm.sum(0) - tp, 1)


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_a, size_a, name_a, names = load(args.ckpt_a, device)
    model_b, size_b, name_b, _ = load(args.ckpt_b, device)
    nc = len(names)
    print(f"A: {name_a} @ {size_a}px   ({os.path.basename(os.path.dirname(args.ckpt_a))})")
    print(f"B: {name_b} @ {size_b}px   ({os.path.basename(os.path.dirname(args.ckpt_b))})\n")
    if size_a == size_b and name_a == name_b:
        print("NOTE: both models run at the same size and architecture. The oracle will\n"
              "      mostly measure seed noise, not scale adaptation.\n")

    dirs = resolve_split_dirs(args.data_dir, args.split)
    if dirs is None:
        raise SystemExit(f"No '{args.split}' split under '{args.data_dir}'.")
    img_dir, lab_dir = dirs
    flat = os.path.abspath(img_dir) == os.path.abspath(lab_dir)
    files = sorted(f for f in os.listdir(img_dir)
                   if f.lower().endswith((".png", ".jpg", ".jpeg"))
                   and not (flat and LABEL_SUFFIX in os.path.splitext(f)[0].lower()))

    cm_a = np.zeros((nc, nc), np.int64)
    cm_b = np.zeros((nc, nc), np.int64)
    cm_o = np.zeros((nc, nc), np.int64)
    # per GT class: both right, only A, only B, both wrong
    split4 = np.zeros((nc, 4), np.int64)

    for i, name in enumerate(files, 1):
        stem, ext = os.path.splitext(name)
        lab = next((p for p in (os.path.join(lab_dir, stem + LABEL_SUFFIX + e)
                                for e in (ext, ".png", ".jpg")) if os.path.exists(p)), None)
        if lab is None and not flat:
            cand = os.path.join(lab_dir, name)
            lab = cand if os.path.exists(cand) else None
        if lab is None:
            continue
        image = cv2.cvtColor(cv2.imread(os.path.join(img_dir, name), cv2.IMREAD_COLOR),
                             cv2.COLOR_BGR2RGB)
        gt, _ = decode_mask(cv2.imread(lab, cv2.IMREAD_COLOR), strict=False)
        pa = predict(model_a, image, size_a, device, nc)
        pb = predict(model_b, image, size_b, device, nc)

        ok_a, ok_b = pa == gt, pb == gt
        oracle = np.where(ok_a, pa, np.where(ok_b, pb, pa))

        g = gt.ravel()
        for cm, p in ((cm_a, pa), (cm_b, pb), (cm_o, oracle)):
            np.add.at(cm, (g, p.ravel()), 1)
        for c in range(nc):
            m = gt == c
            if not m.any():
                continue
            a, b = ok_a[m], ok_b[m]
            split4[c] += [int((a & b).sum()), int((a & ~b).sum()),
                          int((~a & b).sum()), int((~a & ~b).sum())]
        if i % 20 == 0 or i == len(files):
            print(f"  {i}/{len(files)}", flush=True)

    ia, ib, io = iou_from_cm(cm_a), iou_from_cm(cm_b), iou_from_cm(cm_o)

    print("\n" + "=" * 86)
    print(" PER-CLASS IoU AND THE PER-PIXEL ORACLE CEILING")
    print("=" * 86)
    print(f"{'class':<16}{'A':>9}{'B':>9}{'best':>9}{'ORACLE':>10}{'headroom':>11}")
    print("-" * 86)
    for c, n in enumerate(names):
        best = max(ia[c], ib[c])
        print(f"{n:<16}{ia[c]:>9.4f}{ib[c]:>9.4f}{best:>9.4f}{io[c]:>10.4f}{io[c]-best:>+11.4f}")
    ma, mb, mo = ia[1:].mean(), ib[1:].mean(), io[1:].mean()
    print("-" * 86)
    print(f"{'mIoU (6 defect)':<16}{ma:>9.4f}{mb:>9.4f}{max(ma,mb):>9.4f}{mo:>10.4f}"
          f"{mo-max(ma,mb):>+11.4f}")

    print("\n" + "=" * 86)
    print(" WHERE EACH CLASS'S PIXELS LAND  (% of that class's ground-truth pixels)")
    print("=" * 86)
    print(f"{'class':<16}{'both right':>13}{'only A':>10}{'only B':>10}{'both wrong':>13}"
          f"{'recoverable':>13}")
    print("-" * 86)
    for c, n in enumerate(names):
        tot = split4[c].sum()
        if tot == 0:
            continue
        p = 100.0 * split4[c] / tot
        print(f"{n:<16}{p[0]:>12.1f}%{p[1]:>9.1f}%{p[2]:>9.1f}%{p[3]:>12.1f}%"
              f"{p[1]+p[2]:>12.1f}%")

    gain = mo - max(ma, mb)
    print("\n" + "=" * 86)
    if gain < 0.02:
        print(f" VERDICT: ceiling is {gain:+.3f} over the better model. The two models fail on")
        print(" the same pixels. Per-pixel scale adaptation has almost nothing to win here;")
        print(" a mechanism built on that premise cannot pay off. Look elsewhere.")
    else:
        print(f" VERDICT: ceiling is {gain:+.3f} over the better model, so per-pixel selection")
        print(" has real headroom. No mechanism can exceed the ORACLE column - that is the")
        print(" ceiling, and a realistic module recovers a fraction of it. Read the")
        print(" 'recoverable' column per class: a class near 0% cannot be helped by scale")
        print(" adaptation however low its IoU, and needs a different kind of fix.")
    print("=" * 86)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_a", required=True, help="e.g. the 512 model")
    p.add_argument("--ckpt_b", required=True, help="e.g. the native-resolution model")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--split", default="test")
    main(p.parse_args())
