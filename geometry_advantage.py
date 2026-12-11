"""Is the two models' complementarity tied to local geometry, or just to class?

    python geometry_advantage.py --ckpt_a <detail model> --ckpt_b <context model> \
        --data_dir path/to/s2ds --split valid --out_dir geometry_advantage

The oracle shows that two architectures are right on different pixels. That is
NOT yet evidence for a geometry-adaptive mechanism: it is equally consistent
with each model simply having learnt one class better than the other. The two
claims need different mechanisms, so they have to be told apart before anything
is built.

This script measures, for every pixel where exactly ONE model is correct, the
local thickness of the ground-truth structure it belongs to - the distance
transform inside its class region, doubled, which is the local width in pixels.
It then reports who wins at each thickness, overall and WITHIN each class.

    A wins at small widths and B at large, inside a class as well as across
    classes
        -> the advantage tracks local geometry. "Geometry-adaptive" is earned,
           and the mechanism should condition on local structure.

    A wins uniformly across all widths inside a class
        -> the driver is class identity, not geometry. A geometry-conditioned
           module is the wrong design; the honest framing is class-conditional,
           which is a weaker and far more crowded idea.

The within-class test is the one that matters. Across classes, thickness and
class identity are confounded - cracks are thin, spalling is broad - so an
across-class trend proves nothing on its own.

Also writes comparison figures: pixels only A gets right in one colour, only B
in another, over the image.
"""
import argparse
import os

import cv2
import numpy as np
import torch

from datasets.s2ds import (DEFECT_IDX, LABEL_SUFFIX, S2DS_CLASSES, decode_mask,
                           resolve_split_dirs)
from datasets.transforms import MEAN, STD
from models import build_model
from training.checkpoint import load_checkpoint

BINS = [(1, 2), (3, 5), (6, 10), (11, 20), (21, 10 ** 6)]
BIN_NAMES = ["1-2 px", "3-5 px", "6-10 px", "11-20 px", "> 20 px"]


def load(path, device):
    ckpt = load_checkpoint(path, device)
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


def predict(model, image, size, device, nc):
    net = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
    x = (net.astype(np.float32) / 255.0 - np.array(MEAN)) / np.array(STD)
    x = torch.from_numpy(x.transpose(2, 0, 1)).float().unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
        if logits.shape[1] > nc:
            logits = logits[:, :nc]
        p = logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
    return cv2.resize(p, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)


def local_width(gt, nc):
    """Local structure width in pixels for every defect pixel.

    Distance transform inside each class region, doubled: a 2 px wide crack has
    a centreline 1 px from each edge, so 2 * 1 = 2.
    """
    width = np.zeros(gt.shape, np.float32)
    for c in range(1, nc):
        m = (gt == c).astype(np.uint8)
        if m.any():
            width[gt == c] = 2.0 * cv2.distanceTransform(m, cv2.DIST_L2, 5)[gt == c]
    return width


def bin_of(w):
    for i, (lo, hi) in enumerate(BINS):
        if lo <= w <= hi:
            return i
    return len(BINS) - 1


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_a, size_a, name_a, names = load(args.ckpt_a, device)
    model_b, size_b, name_b, _ = load(args.ckpt_b, device)
    nc = len(names)
    print(f"A (detail) : {name_a} @ {size_a}px")
    print(f"B (context): {name_b} @ {size_b}px")
    print(f"split '{args.split}'\n")

    dirs = resolve_split_dirs(args.data_dir, args.split)
    if dirs is None:
        raise SystemExit(f"No '{args.split}' split under '{args.data_dir}'.")
    img_dir, lab_dir = dirs
    flat = os.path.abspath(img_dir) == os.path.abspath(lab_dir)
    files = sorted(f for f in os.listdir(img_dir)
                   if f.lower().endswith((".png", ".jpg", ".jpeg"))
                   and not (flat and LABEL_SUFFIX in os.path.splitext(f)[0].lower()))

    nb = len(BINS)
    # [class, bin, (only A, only B, both right, both wrong)]
    tab = np.zeros((nc, nb, 4), np.int64)
    picks = []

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
        pa, pb = (predict(model_a, image, size_a, device, nc),
                  predict(model_b, image, size_b, device, nc))
        ok_a, ok_b = pa == gt, pb == gt
        width = local_width(gt, nc)

        defect = np.isin(gt, DEFECT_IDX)
        if defect.any():
            wb = np.vectorize(bin_of)(np.clip(width[defect], 1, None)).astype(int)
            cl = gt[defect]
            a, b = ok_a[defect], ok_b[defect]
            code = np.where(a & ~b, 0, np.where(~a & b, 1, np.where(a & b, 2, 3)))
            np.add.at(tab, (cl, wb, code), 1)

        only_a, only_b = ok_a & ~ok_b & defect, ok_b & ~ok_a & defect
        picks.append((name, image, only_a, only_b,
                      int(only_a.sum()) + int(only_b.sum())))
        if i % 20 == 0 or i == len(files):
            print(f"  {i}/{len(files)}", flush=True)

    # ---- across classes -----------------------------------------------------
    tot = tab.sum(axis=0)
    print("\n" + "=" * 92)
    print(" ACROSS ALL DEFECT CLASSES  (confounded: cracks are thin, spalling is broad)")
    print("=" * 92)
    print(f"{'local width':<14}{'pixels':>14}{'only A':>10}{'only B':>10}"
          f"{'A share of decided':>22}")
    print("-" * 92)
    for i, bn in enumerate(BIN_NAMES):
        n = tot[i].sum()
        dec = tot[i, 0] + tot[i, 1]
        share = f"{100.0*tot[i,0]/dec:.1f}%" if dec else "-"
        print(f"{bn:<14}{n:>14,}{tot[i,0]:>10,}{tot[i,1]:>10,}{share:>22}")

    # ---- within class: the test that counts ---------------------------------
    print("\n" + "=" * 92)
    print(" WITHIN EACH CLASS  -  A's share of the pixels exactly one model gets right")
    print(" A trend here is real evidence. A flat row means class, not geometry.")
    print("=" * 92)
    print(f"{'class':<16}" + "".join(f"{b:>14}" for b in BIN_NAMES) + f"{'trend':>10}")
    print("-" * 92)
    verdicts = {}
    for c in DEFECT_IDX:
        shares, cells = [], []
        for i in range(nb):
            dec = tab[c, i, 0] + tab[c, i, 1]
            if dec < args.min_pixels:
                cells.append("-")
                shares.append(np.nan)
            else:
                s = 100.0 * tab[c, i, 0] / dec
                cells.append(f"{s:.0f}% ({dec//1000}k)" if dec >= 1000 else f"{s:.0f}% ({dec})")
                shares.append(s)
        ok = [(i, s) for i, s in enumerate(shares) if s == s]
        if len(ok) >= 3:
            xs = np.array([i for i, _ in ok], float)
            ys = np.array([s for _, s in ok], float)
            slope = np.polyfit(xs, ys, 1)[0]
            verdicts[c] = slope
            trend = f"{slope:+.1f}/bin"
        else:
            trend = "too few"
        print(f"{S2DS_CLASSES[c]:<16}" + "".join(f"{c_:>14}" for c_ in cells) + f"{trend:>10}")

    print("\n  Each cell: A's share of the pixels exactly one model gets right, "
          "with that pixel count.\n  50% means the two models are interchangeable at that width.")

    print("\n" + "=" * 92)
    strong = {c: s for c, s in verdicts.items() if abs(s) >= args.slope_threshold}
    if strong:
        print(" VERDICT: A's advantage shifts with local width INSIDE these classes:")
        for c, s in sorted(strong.items(), key=lambda kv: -abs(kv[1])):
            who = "A (detail) at thin widths" if s < 0 else "A (detail) at broad widths"
            print(f"   {S2DS_CLASSES[c]:<16} {s:+.1f} points per bin  ->  {who}")
        print("\n Local geometry drives the complementarity, not class identity alone.")
        print(" 'Geometry-adaptive' is supported, and the module should condition on")
        print(" local structure rather than on predicted class.")
    else:
        print(" VERDICT: no class shows a within-class trend above "
              f"{args.slope_threshold:.0f} points per width bin.")
        print(" The complementarity tracks CLASS IDENTITY, not local geometry. A")
        print(" geometry-conditioned module is the wrong design here; a class-conditional")
        print(" framing would be honest, but it is weaker and far more crowded.")
        print(" Revisit the research question before building anything.")
    print("=" * 92)

    # ---- figures ------------------------------------------------------------
    if args.top:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.patches as mpatches
        import matplotlib.pyplot as plt
        os.makedirs(args.out_dir, exist_ok=True)
        picks.sort(key=lambda t: -t[4])
        for rank, (name, image, oa, ob, n) in enumerate(picks[:args.top], 1):
            overlay = image.copy()
            overlay[oa] = (0, 220, 0)
            overlay[ob] = (220, 0, 220)
            fig, axes = plt.subplots(1, 2, figsize=(13, 6.5))
            axes[0].imshow(image); axes[0].set_title("image"); axes[0].axis("off")
            axes[1].imshow(overlay)
            axes[1].set_title("pixels exactly one model gets right")
            axes[1].axis("off")
            fig.suptitle(f"{rank}. {name}   only A {int(oa.sum()):,}   "
                         f"only B {int(ob.sum()):,}", fontsize=12)
            fig.legend(handles=[mpatches.Patch(color="#00dc00", label=f"only A ({name_a})"),
                                mpatches.Patch(color="#dc00dc", label=f"only B ({name_b})")],
                       loc="lower center", ncol=2, frameon=False)
            fig.tight_layout(rect=[0, 0.05, 1, 0.95])
            out = os.path.join(args.out_dir, f"{rank:02d}_{os.path.splitext(name)[0]}.png")
            fig.savefig(out, dpi=125)
            plt.close(fig)
            print(f"  wrote {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_a", required=True, help="the detail-preserving model (e.g. U-Net)")
    p.add_argument("--ckpt_b", required=True, help="the context-aggregating model (e.g. SegFormer)")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--split", default="valid", help="develop on valid; keep test for the end")
    p.add_argument("--out_dir", default="geometry_advantage")
    p.add_argument("--top", type=int, default=5, help="figures to write; 0 for none")
    p.add_argument("--min_pixels", type=int, default=500,
                   help="skip a width bin with fewer decided pixels than this")
    p.add_argument("--slope_threshold", type=float, default=5.0,
                   help="points per width bin that count as a real trend")
    main(p.parse_args())
