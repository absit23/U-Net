"""Train a concrete-damage segmentation model.

Colab example:
    from google.colab import drive; drive.mount('/content/drive')
    !python train.py --data_dir /content/dataset --variant 7class \
        --runs_dir "/content/drive/MyDrive/U-Net/runs"
"""
import argparse
import os
import random

import numpy as np
import torch

from configs import get_class_names, get_mask_remap, get_ordinal_chain, ORDINAL_CHAIN
from datasets import build_loader
from models import build_model, print_model_summary
from models.builder import AVAILABLE_MODELS
from training.checkpoint import best_path, last_path, save_checkpoint, load_checkpoint
from training.class_weights import resolve_class_weights
from training.loops import train_one_epoch, evaluate_loader
from training.losses import WeightedCombinedLoss
from training.loss_variants import build_loss, LOSS_CHOICES
from training.metrics import SegmentationMetrics
from training.tracker import ExperimentTracker, get_next_exp_name, new_history, print_results


def parse_args():
    p = argparse.ArgumentParser(description="Train concrete-damage segmentation models")
    p.add_argument("--data_dir", required=True, help="Dataset root with train/ and valid/")
    p.add_argument("--aug", default="s2ds", choices=["s2ds", "fortress", "generic"],
                   help="s2ds: the augmentation Benz & Rodehorst report | fortress: flip, "
                        "rotation, perspective, elastic, histogram equalisation | generic: "
                        "this repo's usual profile")
    p.add_argument("--dli_prob", type=float, default=0.0,
                   help="Dynamic Label Injection probability per training image (0 = off). "
                        "Pastes transformed minority-class defect patches into background regions.")
    p.add_argument("--dli_classes", default=None,
                   help="Class IDs to inject, comma-separated; default = all defect classes. "
                        "S2DS IDs: 1 Crack, 2 Spalling, 3 Corrosion, 4 Efflorescence, 5 Vegetation")
    p.add_argument("--dli_max", type=int, default=2, help="Max patches pasted per image")
    p.add_argument("--dli_poisson", type=float, default=0.5,
                   help="Fraction of pastes using Poisson blending; the rest are cut-paste, "
                        "which preserves the patch's own colour")
    p.add_argument("--dataset", default="concrete", choices=["concrete", "s2ds"],
                   help="concrete = the Roboflow/Mendeley export | s2ds = Structural Defects Dataset")
    p.add_argument("--variant", default="7class",
                   choices=["6class", "7class", "merged6", "orig8", "crackmerged"])
    p.add_argument("--model_name", default="unet_mobilenet", choices=AVAILABLE_MODELS)
    p.add_argument("--head", default="flat", choices=["flat", "hier", "hier2"],
               help="flat = original 1x1 conv | hier = hierarchical severity head (unet_mobilenet only)")
    p.add_argument("--img_size", type=int, default=512)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--weight_ce", type=float, default=1.0)
    p.add_argument("--weight_dice", type=float, default=1.0)
    p.add_argument("--class_weights", default=None,
                   help="None = manual defaults | 'auto' = from train masks | 'w0,w1,...' in class-ID order")
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--cp_prob", type=float, default=0.0,
                   help="Copy-paste augmentation probability per training image (0 = off)")
    p.add_argument("--cp_classes", default="2,3,4,5",
                   help="Mask IDs of the rare classes to paste (7class IDs: 2 Efflorescence, 3 Microcrack, 4 Minor, 5 Moderate)")
    p.add_argument("--cp_max", type=int, default=2, help="Max regions pasted per image")
    p.add_argument("--cp_min_area", type=int, default=30, help="Min region area in pixels")
    p.add_argument("--use_bag", action=argparse.BooleanOptionalAction, default=True,
                   help="sob_unet: Boundary Attention Gate on/off (ablation switch)")
    p.add_argument("--use_osh", action=argparse.BooleanOptionalAction, default=False,
                   help="sob_unet: Ordinal Stage Head on/off (not implemented yet)")
    p.add_argument("--weight_edge", type=float, default=0.3,
                   help="sob_unet: weight of the boundary loss term")
    p.add_argument("--weight_ordinal", type=float, default=0.3,
                   help="sob_unet: weight of the ordinal stage loss term")
    p.add_argument("--loss", default="ce_dice", choices=LOSS_CHOICES,
                   help="segmentation loss; ce_dice is the baseline used so far")
    p.add_argument("--tversky_alpha", type=float, default=0.3)
    p.add_argument("--tversky_beta", type=float, default=0.7)
    p.add_argument("--focal_gamma", type=float, default=2.0)
    p.add_argument("--val_img_size", type=int, default=None,
                   help="Input size for validation; default = --img_size. Set this when the "
                        "training images are tiles and the validation images are whole patches, "
                        "so both are seen at native scale (S2DS: --img_size 512 --val_img_size 1024)")
    p.add_argument("--val_batch_size", type=int, default=None,
                   help="Batch size for validation; default scales --batch_size down by the area ratio")
    p.add_argument("--edge_loss_weight", type=float, default=1.0,
                   help="weight of the edge BCE for models with an edge branch (unet_mobilenet_bacs)")
    p.add_argument("--edge_reweight", action=argparse.BooleanOptionalAction, default=True,
                   help="Class-aware edges: CASENet/DFF class-balanced BCE (default on); "
                        "--no-edge_reweight = plain multi-label BCE")
    p.add_argument("--edge_pos_weight", type=float, default=1.0,
                   help="BCE positive-class weight for edge pixels (1 = plain BCE as in BACS)")
    p.add_argument("--fail_check_epoch", type=int, default=0,
                   help="if > 0: at this epoch, stop the run if any non-background class has val IoU == 0 "
                        "(a class that was never learned); 0 = off")
    p.add_argument("--patience", type=int, default=0,
                   help="early stopping: stop after this many epochs without a new best val mIoU (0 = off)")
    p.add_argument("--seed", type=int, default=0,
                   help="random seed (default 0); pass -1 for an unseeded run")
    p.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--resume", default=None, help="Checkpoint to resume from")
    p.add_argument("--runs_dir", default="runs", help="Where experiment folders are saved (use a Drive path on Colab)")
    p.add_argument("--exp_name", default=None, help="Experiment folder; default = next roundN")
    return p.parse_args()


def main(args):
    if args.seed is not None and args.seed < 0:
        args.seed = None
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        print(f"Random seed fixed at {args.seed}")

    is_s2ds = args.dataset == "s2ds"
    if is_s2ds:
        from datasets.s2ds import S2DS_CLASSES
        class_names = list(S2DS_CLASSES)
    else:
        class_names = get_class_names(args.variant)
    num_classes = len(class_names)

    if not args.exp_name:
        args.exp_name = (os.path.basename(os.path.dirname(os.path.abspath(args.resume)))
                         if args.resume else get_next_exp_name(args.runs_dir))
    exp_dir = os.path.join(args.runs_dir, args.exp_name)
    os.makedirs(exp_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Variant: {args.variant} ({num_classes} IDs) | Output: {exp_dir}\n")

    tracker = ExperimentTracker(exp_dir, args, class_names)
    pin = device.type == "cuda"
    cp = None
    if args.cp_prob > 0:
        cp = dict(classes=[int(c) for c in args.cp_classes.split(",")], prob=args.cp_prob,
                  max_pastes=args.cp_max, min_area=args.cp_min_area)
    remap = None if is_s2ds else get_mask_remap(args.variant)
    if remap is not None:
        print(f"Mask remap active for variant '{args.variant}' (merged class IDs).")
    if is_s2ds:
        from datasets.s2ds import build_s2ds_loader
        if cp is not None:
            print("Copy-paste is not wired for S2DS; ignoring --cp_prob.")
        print(f"Augmentation profile: {args.aug}")
        # Validation may need a different input size from training. With tiled
        # training data the tiles are 512 at native scale while the validation
        # patches are whole 1024s: validating at 512 would resize them to half
        # scale, so the checkpoint would be selected on a signal the model was
        # never trained for. --val_img_size keeps both at native scale.
        val_size = args.val_img_size or args.img_size
        val_bs = args.val_batch_size or max(1, args.batch_size // max(1, (val_size // args.img_size) ** 2))
        if val_size != args.img_size:
            print(f"Validation at {val_size}px (batch {val_bs}), training at {args.img_size}px.")
        dli_ids = ([int(v) for v in args.dli_classes.split(",")]
                   if args.dli_classes else None)
        if args.dli_prob > 0:
            shown = dli_ids if dli_ids is not None else "all defect classes"
            print(f"Dynamic Label Injection: p={args.dli_prob}, max {args.dli_max} patches, "
                  f"{args.dli_poisson:.0%} Poisson-blended, classes {shown}")
        train_loader = build_s2ds_loader(args.data_dir, "train", args.img_size, args.batch_size,
                                         args.num_workers, True, pin, aug=args.aug,
                                         dli_prob=args.dli_prob, dli_classes=dli_ids,
                                         dli_max=args.dli_max, dli_poisson=args.dli_poisson)
        val_loader = build_s2ds_loader(args.data_dir, "valid", val_size, val_bs,
                                       args.num_workers, False, pin, aug=args.aug)
    else:
        train_loader = build_loader(args.data_dir, "train", args.img_size, args.batch_size, args.num_workers, True, pin,
                                    copy_paste=cp, remap=remap)
        val_loader = build_loader(args.data_dir, "valid", args.img_size, args.batch_size, args.num_workers, False, pin,
                                  remap=remap)

    #model = build_model(args.model_name, 3, num_classes, args.pretrained).to(device)
    chain = get_ordinal_chain(class_names)
    if args.use_osh and args.model_name.lower() in ("sob_unet", "sob"):
        if len(chain) < 3:
            raise ValueError(f"--use_osh needs the damage stages {ORDINAL_CHAIN} "
                             f"in the variant's class list; got {class_names}.")
        print("Ordinal stages: " + " -> ".join(f"{class_names[c]}({c})" for c in chain))

    model = build_model(args.model_name, 3, num_classes, args.pretrained,
                    head=args.head, class_names=class_names,
                    use_bag=args.use_bag, use_osh=args.use_osh,
                    n_stages=max(len(chain), 2)).to(device)
    
    print_model_summary(model, args.model_name, args.batch_size, args.img_size, device)

    # Re-seed after the model is built (and summarised): models with extra modules
    # consume different amounts of randomness at init, so without this the same
    # --seed would give different data order and augmentation across models.
    if args.seed is not None:
        s2 = args.seed + 1000
        random.seed(s2)
        np.random.seed(s2)
        torch.manual_seed(s2)
        torch.cuda.manual_seed_all(s2)

    if is_s2ds:
        from datasets.s2ds import compute_s2ds_frequencies
        from training.class_weights import auto_weights
        if args.class_weights == "auto":
            counts = compute_s2ds_frequencies(args.data_dir, "train")
            weights = auto_weights(counts)
            print("Pixel counts per class:", dict(zip(class_names, counts.tolist())))
            print("Auto class weights:   ", dict(zip(class_names, [round(w, 3) for w in weights])))
        elif args.class_weights:
            weights = [float(v) for v in args.class_weights.split(",")]
            if len(weights) != num_classes:
                raise ValueError(f"Got {len(weights)} weights for {num_classes} classes: {class_names}")
        else:
            weights = [1.0] * num_classes   # S2DS has no hand-tuned defaults
    else:
        weights = resolve_class_weights(args.class_weights, class_names, args.data_dir, remap=remap)
    w = torch.tensor(weights, dtype=torch.float32, device=device)
    base_loss = build_loss(args.loss, num_classes, w, args.weight_ce, args.weight_dice,
                           focal_gamma=args.focal_gamma,
                           tversky_alpha=args.tversky_alpha,
                           tversky_beta=args.tversky_beta).to(device)
    describe = base_loss.describe() if hasattr(base_loss, "describe") else args.loss

    is_sob = args.model_name.lower() in ("sob_unet", "sob")
    if is_sob and (args.use_bag or args.use_osh):
        from training.sob_loss import SOBLoss
        criterion = SOBLoss(num_classes, args.weight_ce, args.weight_dice, w,
                            weight_edge=args.weight_edge,
                            ordinal_chain=chain,
                            weight_ordinal=args.weight_ordinal,
                            base=base_loss).enable(args.use_bag, args.use_osh)
        extras = []
        if args.use_bag:
            extras.append(f"boundary ({args.weight_edge})")
        if args.use_osh:
            extras.append(f"ordinal ({args.weight_ordinal})")
        print(f"Loss: {describe} + " + " + ".join(extras))
    else:
        criterion = base_loss
        print(f"Loss: {describe}")
    if getattr(model, "use_edge", False):
        from training.edge_loss import EdgeAwareLoss
        criterion = EdgeAwareLoss(criterion, args.edge_loss_weight, args.edge_pos_weight,
                                  reweight=args.edge_reweight).to(device)
        if getattr(model, "n_edge_classes", 1) > 1:
            kind = ("reweighted multi-label BCE" if args.edge_reweight
                    else f"plain multi-label BCE (pos_weight {args.edge_pos_weight})")
            print(f"  + class-aware edge loss: {kind} on fused + side, "
                  f"{model.n_edge_classes} classes (weight {args.edge_loss_weight})")
        else:
            print(f"  + edge BCE (weight {args.edge_loss_weight}, pos_weight {args.edge_pos_weight})")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    metrics = SegmentationMetrics(num_classes)

    history, best_miou, best_epoch, best_metrics, start_epoch = new_history(), 0.0, 0, {}, 1

    resume_path = args.resume or last_path(exp_dir, args.model_name)
    if os.path.isfile(resume_path):
        ckpt = load_checkpoint(resume_path, device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_miou = float(ckpt.get("best_miou", 0.0))
        best_epoch = int(ckpt.get("best_epoch", 0))
        best_metrics = ckpt.get("best_metrics", {})
        history = ckpt.get("history", history)
        print(f"=> Resumed from '{resume_path}' at epoch {start_epoch} (best mIoU {best_miou:.4f})\n")

    if start_epoch > args.epochs:
        print(f"Checkpoint already at epoch {start_epoch - 1} >= --epochs {args.epochs}. Increase --epochs to continue.")

    for epoch in range(start_epoch, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val = evaluate_loader(model, val_loader, criterion, metrics, device)
        scheduler.step()
        tracker.log_epoch(epoch, train_loss, val, history)

        print(f"Epoch [{epoch:03d}/{args.epochs:03d}] | Train {train_loss:.4f} | Val {val['loss']:.4f} | "
              f"mIoU {val['mIoU']:.4f} | F1 {val['mDice']:.4f} | P {val['mPrecision']:.4f} | R {val['mRecall']:.4f}")
        pci = val.get("per_class_iou")
        if pci is not None:
            print("          per-class IoU | " + " | ".join(
                f"{n[:5]} {v:.3f}" for n, v in zip(class_names, pci)))
            if args.fail_check_epoch > 0 and epoch == args.fail_check_epoch:
                dead = [n for n, v in zip(class_names[1:], pci[1:]) if v == 0]
                if dead:
                    print(f"FAILED RUN at epoch {epoch}: class(es) never learned (val IoU = 0): "
                          f"{', '.join(dead)}. Stopping.")
                    break

        is_best = val["mIoU"] > best_miou
        if is_best:
            best_miou, best_epoch, best_metrics = float(val["mIoU"]), epoch, val

        state = {
            "epoch": epoch, "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(), "scheduler_state_dict": scheduler.state_dict(),
            "best_miou": best_miou, "best_epoch": best_epoch, "best_metrics": best_metrics,
            "history": history, "variant": args.variant, "class_names": class_names,
            "model_name": args.model_name, "head": args.head, "img_size": args.img_size, "class_weights": weights,
            "use_bag": args.use_bag, "use_osh": args.use_osh, "n_stages": max(len(chain), 2),
        }
        save_checkpoint(last_path(exp_dir, args.model_name), state)
        if is_best:
            save_checkpoint(best_path(exp_dir, args.model_name), state)
            tracker.save_confusion_matrix(val["confusion_matrix"])
            print(f"  -> new best saved (mIoU {best_miou:.4f})")
        if args.patience > 0 and epoch - best_epoch >= args.patience:
            print(f"Early stopping at epoch {epoch}: no improvement for {args.patience} epochs "
                  f"(best {best_miou:.4f} at epoch {best_epoch}).")
            break

    if best_metrics:
        print_results(f"BEST EPOCH {best_epoch}/{args.epochs}  ({args.exp_name})", best_metrics, class_names)


if __name__ == "__main__":
    main(parse_args())
