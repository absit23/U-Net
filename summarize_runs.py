"""Evaluate every saved run on the test split and print the paper's table.

    python summarize_runs.py --runs_dir path/to/runs --data_dir path/to/s2ds

Walks `runs_dir` for `best_<model>.pth`, scores each on the test split, groups
the runs by their parent folder (one folder per model), and reports
mean +/- standard deviation per class.

Why this exists: the per-class spread is what decides whether a difference is
real. Crack and Efflorescence vary by +/-0.03 between identical runs while
every other class is stable to +/-0.006, so a single run cannot tell you
whether a 0.05 change on Crack means anything. Reading fifteen separate
evaluate.py outputs by eye hides exactly that.

    --markdown   also print the table in the form the paper uses
    --params     count parameters per model (slow: builds each architecture)
"""
import argparse
import os
import statistics as st

import numpy as np
import torch

from datasets.s2ds import S2DS_CLASSES, build_s2ds_loader
from datasets.s2ds import resolve_split_dirs as resolve_s2ds_split_dirs
from models import build_model
from training.checkpoint import load_checkpoint
from training.loops import evaluate_loader
from training.losses import WeightedCombinedLoss
from training.metrics import SegmentationMetrics


def find_checkpoints(runs_dir):
    """{model folder: [checkpoint path, ...]} for every best_*.pth under runs_dir."""
    groups = {}
    for root, _, files in os.walk(runs_dir):
        for f in files:
            if not (f.startswith("best_") and f.endswith(".pth")):
                continue
            run = os.path.basename(root)                       # e.g. S2DS_rep2
            model_dir = os.path.basename(os.path.dirname(root))  # e.g. Unet_MobilenetV3
            key = model_dir if model_dir and model_dir != os.path.basename(runs_dir) else run
            groups.setdefault(key, []).append(os.path.join(root, f))
    return {k: sorted(v) for k, v in sorted(groups.items())}


def score(ckpt_path, data_dir, split, batch_size, num_workers, device):
    ckpt = load_checkpoint(ckpt_path, device)
    class_names = ckpt.get("class_names") or S2DS_CLASSES
    model_name = ckpt.get("model_name", "unet_mobilenet")
    img_size = ckpt.get("img_size", 512)
    nc = len(class_names)

    loader = build_s2ds_loader(data_dir, split, img_size, batch_size, num_workers,
                               is_train=False, shuffle=False)
    model = build_model(model_name, 3, nc, pretrained=False,
                        head=ckpt.get("head", "flat"), class_names=class_names,
                        use_bag=ckpt.get("use_bag", True),
                        use_osh=ckpt.get("use_osh", False),
                        n_stages=ckpt.get("n_stages", 4),
                        psf_stages=ckpt.get("psf_stages", ())).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    n_params = sum(p.numel() for p in model.parameters())

    weights = torch.tensor(ckpt.get("class_weights") or [1.0] * nc,
                           dtype=torch.float32, device=device)
    m = evaluate_loader(model, loader, WeightedCombinedLoss(nc, class_weights=weights),
                        SegmentationMetrics(nc), device, desc=os.path.basename(ckpt_path))
    return {"model_name": model_name, "img_size": img_size, "params": n_params,
            "class_names": class_names,
            "iou": np.asarray(m["per_class_iou"], dtype=float),
            "miou": float(m["mIoU"]), "dice": float(m["mDice"]),
            "precision": float(m["mPrecision"]), "recall": float(m["mRecall"])}


def mean_sd(values):
    values = [v for v in values if v == v]          # drop NaN
    if not values:
        return float("nan"), float("nan")
    return st.mean(values), (st.stdev(values) if len(values) > 1 else 0.0)


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = "test" if resolve_s2ds_split_dirs(args.data_dir, "test") else "valid"
    if split != "test":
        print("WARNING: no test split found; scoring on 'valid'. Not reportable.\n")

    groups = find_checkpoints(args.runs_dir)
    if not groups:
        raise SystemExit(f"No best_*.pth found under '{args.runs_dir}'.")
    print(f"{sum(len(v) for v in groups.values())} checkpoints in {len(groups)} groups, "
          f"split '{split}', device {device}\n")

    results = {}
    for name, paths in groups.items():
        runs = []
        for p in paths:
            try:
                runs.append(score(p, args.data_dir, split, args.batch_size,
                                  args.num_workers, device))
            except Exception as exc:                       # noqa: BLE001
                print(f"  SKIP {p}: {type(exc).__name__}: {str(exc)[:90]}")
        if runs:
            results[name] = runs

    names = results[next(iter(results))][0]["class_names"]

    print("\n" + "=" * 96)
    print(" PER-CLASS IoU, mean +/- sd over runs")
    print("=" * 96)
    head = f"{'Model':<22}{'n':>3}{'Params':>12}"+"".join(f"{c[:11]:>13}" for c in names)
    print(head + f"{'mIoU':>13}")
    print("-" * len(head.expandtabs()) if False else "-" * 96)
    for name, runs in results.items():
        cells = []
        for i in range(len(names)):
            m, s = mean_sd([r["iou"][i] for r in runs])
            cells.append(f"{m:.3f}+-{s:.3f}" if len(runs) > 1 else f"{m:.3f}")
        mi, ms = mean_sd([r["miou"] for r in runs])
        mi_s = f"{mi:.3f}+-{ms:.3f}" if len(runs) > 1 else f"{mi:.3f}"
        print(f"{name[:21]:<22}{len(runs):>3}{runs[0]['params']:>12,}"
              + "".join(f"{c:>13}" for c in cells) + f"{mi_s:>13}")

    if args.markdown:
        print("\n\n### Results table\n")
        print("| Model | Params (M) | mIoU (%) | mDice (%) | Precision (%) | Recall (%) | n |")
        print("|---|---|---|---|---|---|---|")
        for name, runs in results.items():
            def pct(key):
                m, s = mean_sd([r[key] for r in runs])
                return f"{100*m:.1f} ± {100*s:.1f}" if len(runs) > 1 else f"{100*m:.1f}"
            print(f"| {name} | {runs[0]['params']/1e6:.2f} | {pct('miou')} | "
                  f"{pct('dice')} | {pct('precision')} | {pct('recall')} | {len(runs)} |")
        print("\nmIoU excludes the background class. Mean ± sd over independent runs "
              "on the official S2DS test split (93 images).")

    print("\nReminder: Crack and Efflorescence carry ~6x the run-to-run spread of the "
          "other classes.\nA change under 0.07 on either is inside the noise.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs_dir", required=True, help="folder holding one subfolder per model")
    p.add_argument("--data_dir", required=True, help="the S2DS root with train/ valid/ test/")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--markdown", action="store_true", help="also print the paper's table")
    main(p.parse_args())
