"""Speed and cost of several models on the same hardware, for the accuracy-vs-cost table.

  python benchmark_speed.py                       # default model list, GPU if available
  python benchmark_speed.py --models unet_mobilenet cdba_final --size 512 --amp
  python benchmark_speed.py --device cpu --iters 30

For every model (eval mode, random weights, 7 classes):
  - Params
  - GMACs for one 3 x size x size image, counted with torch.utils.flop_counter
    (all conv / matmul ops, so attention in SegFormer is included); GMACs = FLOPs / 2
  - Latency at batch 1: median and p90 of --iters timed forward passes after --warmup
    passes, with torch.cuda.synchronize() around each pass
  - FPS at batch 1 (= 1000 / median latency) and throughput at --batch (images/s)
  - Peak GPU memory at batch 1 (inference)
Writes a CSV (--out) and prints a table.
"""
import argparse
import csv
import statistics
import time

import torch
from torch.utils.flop_counter import FlopCounterMode

from datasets.s2ds import S2DS_CLASSES
from models.builder import build_model

DEFAULT = ["unet_mobilenet", "cdba_final", "unet_mobilenet_bacs_pdc", "segformer_b0", "segformer",
           "deeplabv3plus", "unet_resnet34", "unet"]


def gmacs(model, size, device):
    x = torch.randn(1, 3, size, size, device=device)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(x)
    return fc.get_total_flops() / 2 / 1e9


def time_forward(model, x, warmup, iters, device, amp):
    ctx = torch.autocast(device_type=device.type, dtype=torch.float16) if amp else torch.autocast(
        device_type=device.type, enabled=False)
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    times = []
    with torch.no_grad(), ctx:
        for i in range(warmup + iters):
            sync()
            t0 = time.perf_counter()
            model(x)
            sync()
            if i >= warmup:
                times.append((time.perf_counter() - t0) * 1000)
    return times


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=DEFAULT)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8, help="batch size for the throughput number")
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--amp", action="store_true", help="time in float16 autocast (GPU)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="speed_benchmark.csv")
    a = ap.parse_args()

    dev = torch.device(a.device)
    torch.backends.cudnn.benchmark = True
    hw = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU"
    print(f"Device: {hw} | input 3x{a.size}x{a.size} | {'fp16 autocast' if a.amp else 'fp32'} | "
          f"{a.warmup} warm-up + {a.iters} timed passes\n")

    rows = []
    for name in a.models:
        try:
            m = build_model(name, 3, len(S2DS_CLASSES), pretrained=False, class_names=list(S2DS_CLASSES))
        except Exception as e:                        # a model that needs another setup: skip it
            print(f"{name:26} skipped ({type(e).__name__}: {e})")
            continue
        m = m.to(dev).eval()
        params = sum(p.numel() for p in m.parameters())
        g = gmacs(m, a.size, dev)
        if dev.type == "cuda":
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
        t1 = time_forward(m, torch.randn(1, 3, a.size, a.size, device=dev), a.warmup, a.iters, dev, a.amp)
        mem = torch.cuda.max_memory_allocated(dev) / 2**20 if dev.type == "cuda" else float("nan")
        tb = time_forward(m, torch.randn(a.batch, 3, a.size, a.size, device=dev),
                          max(5, a.warmup // 3), max(10, a.iters // 4), dev, a.amp)
        med, p90 = statistics.median(t1), sorted(t1)[int(0.9 * len(t1)) - 1]
        row = dict(model=name, params=params, gmacs=round(g, 3), latency_ms_median=round(med, 2),
                   latency_ms_p90=round(p90, 2), fps_b1=round(1000 / med, 1),
                   throughput_img_s=round(a.batch * 1000 / statistics.median(tb), 1),
                   peak_mem_mb_b1=round(mem, 0), device=hw, precision="fp16" if a.amp else "fp32", size=a.size)
        rows.append(row)
        print(f"{name:26} {params:>12,} params  {g:7.2f} GMACs  {med:7.2f} ms (p90 {p90:.2f})  "
              f"{row['fps_b1']:7.1f} FPS  {row['throughput_img_s']:7.1f} img/s @b{a.batch}  {mem:6.0f} MB")
        del m
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    if rows:
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        print(f"\nSaved {a.out}")


if __name__ == "__main__":
    main()
