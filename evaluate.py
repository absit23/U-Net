"""Evaluate a saved checkpoint on the test split (falls back to valid).

    python evaluate.py --data_dir /content/dataset --checkpoint_path runs/round1/best_unet_mobilenet.pth
Class names / variant / model are read from the checkpoint.
"""
import argparse
import os

import numpy as np
import torch

from configs import get_class_names, get_mask_remap
from datasets import build_loader, resolve_split_dirs
from datasets.s2ds import resolve_split_dirs as resolve_s2ds_split_dirs
from models import build_model
from training.checkpoint import load_checkpoint
from training.class_weights import resolve_class_weights
from training.loops import evaluate_loader
from training.losses import WeightedCombinedLoss
from training.metrics import SegmentationMetrics
from training.tracker import print_results, save_confusion_matrix


def print_accuracy_metrics(confusion_matrix, class_names):
    """Pixel accuracy (aAcc) and mean class accuracy (mAcc) for comparison with papers that report them.
    Rows = ground truth, columns = prediction. mAcc = mean over classes of per-class pixel accuracy (= recall)."""
    cm = np.asarray(confusion_matrix, dtype=float)
    tp = np.diag(cm)
    gt = cm.sum(axis=1)
    per_class_acc = np.divide(tp, gt, out=np.full(len(gt), np.nan), where=gt > 0)
    print("Accuracy metrics (for comparison with papers; aAcc is dominated by the background class)")
    print(f"  aAcc  (pixel accuracy, all classes incl. background) : {tp.sum() / cm.sum():.4f}")
    print(f"  mAcc  (mean class accuracy, incl. background)        : {np.nanmean(per_class_acc):.4f}")
    print(f"  mAcc  (damage classes only, = mean Recall above)     : {np.nanmean(per_class_acc[1:]):.4f}")
    print("  per-class accuracy: " + ", ".join(f"{n} {a:.3f}" for n, a in zip(class_names, per_class_acc)) + "\n")


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not os.path.isfile(args.checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: '{args.checkpoint_path}'")
    ckpt = load_checkpoint(args.checkpoint_path, device)

    is_s2ds = args.dataset == "s2ds"
    if is_s2ds:
        from datasets.s2ds import S2DS_CLASSES
        class_names = ckpt.get("class_names") or S2DS_CLASSES
    else:
        class_names = ckpt.get("class_names") or get_class_names(args.variant)
    model_name = ckpt.get("model_name", args.model_name)
    img_size = args.img_size or ckpt.get("img_size", 512)
    num_classes = len(class_names)
    print(f"Dataset: {args.dataset} | img_size {img_size} | classes {num_classes}")

    resolver = resolve_s2ds_split_dirs if is_s2ds else resolve_split_dirs
    split = "test" if resolver(args.data_dir, "test") else "valid"
    if split == "valid":
        print("WARNING: no test split found; evaluating on 'valid'. Do not report this as a test result.")

    if is_s2ds:
        from datasets.s2ds import build_s2ds_loader
        remap = None
        loader = build_s2ds_loader(args.data_dir, split, img_size, args.batch_size,
                                   args.num_workers, is_train=False, shuffle=False)
    else:
        remap = get_mask_remap(ckpt.get("variant", args.variant))
        if remap is not None:
            print("NOTE: this checkpoint uses merged class IDs, so the ground truth is merged too.\n"
                  "      For the full taxonomy use reconstruct_eval.py instead.")
        loader = build_loader(args.data_dir, split, img_size, args.batch_size, args.num_workers,
                              False, remap=remap)

    #model = build_model(model_name, 3, num_classes, pretrained=False).to(device)
    model = build_model(model_name, 3, num_classes, pretrained=False,
                    head=ckpt.get("head", "flat"), class_names=class_names,
                    use_bag=ckpt.get("use_bag", True), use_osh=ckpt.get("use_osh", False),
                    n_stages=ckpt.get("n_stages", 4),
                        psf_stages=ckpt.get("psf_stages", ())).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    # Same (weighted) loss as training so test loss is comparable with val loss.
    saved = ckpt.get("class_weights")
    if saved is None:
        saved = ([1.0] * num_classes if is_s2ds
                 else resolve_class_weights(None, class_names, args.data_dir))
    weights = torch.tensor(saved, dtype=torch.float32, device=device)
    criterion = WeightedCombinedLoss(num_classes, class_weights=weights)

    m = evaluate_loader(model, loader, criterion, SegmentationMetrics(num_classes), device, desc=f"Eval ({split})")
    print_results(f"FINAL EVALUATION [{split}]: {model_name.upper()}  (loss {m['loss']:.4f})", m, class_names)
    print_accuracy_metrics(m["confusion_matrix"], class_names)

    out_dir = os.path.dirname(os.path.abspath(args.checkpoint_path))
    save_confusion_matrix(m["confusion_matrix"], class_names, out_dir, prefix=f"confusion_matrix_{split}")
    print(f"Confusion matrix saved to: {out_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Evaluate a concrete-damage segmentation checkpoint")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--checkpoint_path", required=True)
    p.add_argument("--dataset", default="s2ds", choices=["concrete", "s2ds"],
                   help="s2ds = Structural Defects Dataset | concrete = the Roboflow/Mendeley export")
    p.add_argument("--variant", default="7class", choices=["6class", "7class", "merged6", "orig8"], help="Only used if the checkpoint has no class names")
    p.add_argument("--model_name", default="unet_mobilenet", help="Only used if the checkpoint has no model name")
    p.add_argument("--img_size", type=int, default=None, help="Default: value stored in the checkpoint")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=2)
    main(p.parse_args())
