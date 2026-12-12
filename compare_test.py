"""Evaluate several checkpoints on the S2DS test split, side by side.
Each model is rebuilt from the model name stored in its checkpoint.

  py -3.10 compare_test.py <S2DS root> <ckpt1.pth> <ckpt2.pth> ...
"""
import os
import sys

import torch

from datasets.s2ds import S2DS_CLASSES, build_s2ds_loader
from models.builder import build_model
from training.checkpoint import load_checkpoint
from training.loops import evaluate_loader
from training.losses import WeightedCombinedLoss
from training.metrics import SegmentationMetrics

data_dir, paths = sys.argv[1], sys.argv[2:]
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
loader = build_s2ds_loader(data_dir, "test", 512, 8, 0, is_train=False, shuffle=False)

res = []
for p in paths:
    ck = load_checkpoint(p, dev)
    names = ck.get("class_names") or S2DS_CLASSES
    name = ck.get("model_name", "unet_mobilenet")
    m = build_model(name, 3, len(names), pretrained=False, head=ck.get("head", "flat"),
                    class_names=names).to(dev)
    m.load_state_dict(ck["model_state_dict"])
    crit = WeightedCombinedLoss(len(names), class_weights=torch.ones(len(names), device=dev))
    r = evaluate_loader(m, loader, crit, SegmentationMetrics(len(names)), dev, desc="Test")
    run = os.path.basename(os.path.dirname(os.path.abspath(p)))
    res.append((run, name, sum(q.numel() for q in m.parameters()), r))

w = 24
print(f"\n{'':16}" + "".join(f"{n[:w-2]:>{w}}" for n, *_ in res))
print(f"{'model':16}" + "".join(f"{mn[:w-2]:>{w}}" for _, mn, _, _ in res))
print(f"{'params':16}" + "".join(f"{pc:>{w},}" for _, _, pc, _ in res))
print(f"{'mIoU':16}" + "".join(f"{r['mIoU']:>{w}.4f}" for *_, r in res))
for i, c in enumerate(names):
    print(f"{c:16}" + "".join(f"{r['per_class_iou'][i]:>{w}.4f}" for *_, r in res))
if len(res) > 1:
    base = res[0][3]
    print(f"\nChange vs first ({res[0][0]}):")
    print(f"{'mIoU':16}" + "".join(f"{r['mIoU'] - base['mIoU']:>+{w}.4f}" for *_, r in res))
    for i, c in enumerate(names):
        print(f"{c:16}" + "".join(f"{r['per_class_iou'][i] - base['per_class_iou'][i]:>+{w}.4f}" for *_, r in res))
