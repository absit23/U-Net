"""Offline augmentation for S2DS, built so it cannot leak.

    python s2ds_offline_aug.py --src <s2ds> --dst <s2ds_aug> --tile 2 --copies 3

What it does, and why each choice:

TRAIN ONLY. valid/ and test/ are copied through untouched. Augmenting before
splitting puts transformed copies of the same source patch on both sides of the
split; the model then scores on near-duplicates of its own training data. That
is the most likely explanation for DeltaSeg reporting Control Point 42 and
Efflorescence 96 on "Augmented S2DS" when the dataset authors report 99-100 and
76. This script makes that mistake impossible: the split boundary is the source
patch, and nothing derived from a train patch can reach valid or test.

TILING instead of resizing. S2DS patches are 1024x1024. `A.Resize(512, 512)` in
the online pipeline halves every crack's width before the model sees it - a
2 px crack becomes 1 px, which is why the measured Crack error is one pixel of
placement. `--tile 2` cuts each patch into four 512x512 windows at NATIVE scale
instead. Same memory per sample, no information thrown away.

Because only train is tiled, the model trains on 512 native crops and is then
evaluated on whole 1024 patches - standard for a fully convolutional network,
and it keeps the test protocol identical to Benz & Rodehorst's, so the numbers
stay comparable to theirs.

GEOMETRY ONLY, no hue. Colour is the class signal for Efflorescence (whitish),
Corrosion (brownish) and Vegetation (greenish). Hue/saturation jitter attacks
three of the five defect classes. Brightness is kept mild because real
inspection photos vary in exposure.

Masks are transformed with nearest-neighbour interpolation and written as PNG,
then every written mask is re-decoded against the S2DS palette and the run
fails loudly if any pixel falls outside it.
"""
import argparse
import os
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from datasets.s2ds import LABEL_SUFFIX, S2DS_CLASSES, decode_mask, resolve_split_dirs

IMG_EXTS = (".png", ".jpg", ".jpeg")


def build_augmenter(seed):
    import albumentations as A
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.75),
        A.Affine(scale=(0.8, 1.25), translate_percent=(-0.1, 0.1), rotate=(-45, 45),
                 interpolation=cv2.INTER_LINEAR, mask_interpolation=cv2.INTER_NEAREST,
                 border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=0, p=0.9),
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.4),
        A.GaussianBlur(blur_limit=(3, 3), p=0.2),
    ], seed=seed)


def tiles_of(img, mask, n):
    """Cut into an n x n grid at native scale. n=1 yields the whole image."""
    if n <= 1:
        yield 0, img, mask
        return
    h, w = img.shape[:2]
    th, tw = h // n, w // n
    k = 0
    for r in range(n):
        for c in range(n):
            y0, x0 = r * th, c * tw
            yield k, img[y0:y0 + th, x0:x0 + tw], mask[y0:y0 + th, x0:x0 + tw]
            k += 1


def write_pair(out_dir, stem, img, mask_bgr):
    cv2.imwrite(os.path.join(out_dir, f"{stem}.png"), img)
    cv2.imwrite(os.path.join(out_dir, f"{stem}{LABEL_SUFFIX}.png"), mask_bgr)
    # Re-read and verify the palette survived. A silently corrupted mask is far
    # more expensive than a failed run.
    written = cv2.imread(os.path.join(out_dir, f"{stem}{LABEL_SUFFIX}.png"), cv2.IMREAD_COLOR)
    decode_mask(written, strict=True)


def copy_split(src_dir, dst_dir):
    os.makedirs(dst_dir, exist_ok=True)
    n = 0
    for name in sorted(os.listdir(src_dir)):
        if name.lower().endswith(IMG_EXTS):
            shutil.copy2(os.path.join(src_dir, name), os.path.join(dst_dir, name))
            n += 1
    return n


def main(args):
    src_train = resolve_split_dirs(args.src, "train")
    if src_train is None:
        raise FileNotFoundError(f"No 'train' folder under '{args.src}'.")
    img_dir, lab_dir = src_train
    flat = os.path.abspath(img_dir) == os.path.abspath(lab_dir)

    names = sorted(f for f in os.listdir(img_dir)
                   if f.lower().endswith(IMG_EXTS)
                   and not (flat and LABEL_SUFFIX in os.path.splitext(f)[0].lower()))
    if not names:
        raise ValueError(f"No training images found in '{img_dir}'.")

    out_train = os.path.join(args.dst, "train")
    os.makedirs(out_train, exist_ok=True)
    aug = build_augmenter(args.seed)

    print(f"source      : {args.src}")
    print(f"destination : {args.dst}")
    print(f"train patches {len(names)} | tile {args.tile}x{args.tile} | "
          f"{args.copies} augmented copies per tile\n")

    written = 0
    for i, name in enumerate(names, 1):
        stem, ext = os.path.splitext(name)
        lab_name = next((stem + LABEL_SUFFIX + e for e in (ext, ".png", ".jpg")
                         if os.path.exists(os.path.join(lab_dir, stem + LABEL_SUFFIX + e))), None)
        if lab_name is None and not flat:
            lab_name = name if os.path.exists(os.path.join(lab_dir, name)) else None
        if lab_name is None:
            raise FileNotFoundError(f"Label for '{name}' not found in '{lab_dir}'.")

        img = cv2.imread(os.path.join(img_dir, name), cv2.IMREAD_COLOR)
        lab = cv2.imread(os.path.join(lab_dir, lab_name), cv2.IMREAD_COLOR)
        if img is None or lab is None:
            raise FileNotFoundError(f"Could not read '{name}' or its label.")
        decode_mask(lab, strict=True)          # the source must be clean first

        for t, img_t, lab_t in tiles_of(img, lab, args.tile):
            base = f"{stem}_t{t}" if args.tile > 1 else stem
            write_pair(out_train, base, img_t, lab_t)       # the unaugmented tile
            written += 1
            for c in range(args.copies):
                out = aug(image=img_t, mask=lab_t)
                write_pair(out_train, f"{base}_a{c}", out["image"], out["mask"])
                written += 1

        if i % 25 == 0 or i == len(names):
            print(f"  {i:>4}/{len(names)} patches -> {written:,} train images", flush=True)

    print(f"\ntrain: {written:,} images written\n")

    for split in ("valid", "val", "test"):
        dirs = resolve_split_dirs(args.src, split)
        if dirs is None or split == "val":
            continue
        n = copy_split(dirs[0], os.path.join(args.dst, split))
        print(f"{split}: {n} files copied unchanged (never augmented)")

    print("\nDone. Train on the new folder, but keep evaluating at native size:")
    print("  --img_size 512   for training   (tiles are 512 at native scale)")
    print("  --img_size 1024  for evaluate.py / tolerance_eval.py (whole patches)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Offline augmentation for S2DS (train split only)")
    p.add_argument("--src", required=True, help="folder holding train/ valid/ test/")
    p.add_argument("--dst", required=True, help="output folder (created)")
    p.add_argument("--tile", type=int, default=2, help="n x n native-scale tiles per patch; 1 = no tiling")
    p.add_argument("--copies", type=int, default=3, help="augmented copies per tile, on top of the original")
    p.add_argument("--seed", type=int, default=0)
    main(p.parse_args())
