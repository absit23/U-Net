"""S2DS loader: colour-coded PNG masks -> single-channel class indices.

S2DS (Benz & Rodehorst, GCPR 2022) is SINGLE-label: every pixel carries exactly
one class, so the target is one integer per pixel and the model keeps the softmax
+ cross-entropy setup already used in this repo. Only the mask decoding differs:
the labels ship as RGB images, one colour per class, rather than as index masks.

Layout (the released export): one folder per split, each label beside its image
with a `_lab` suffix:

    <root>/train/000.png   <root>/train/000_lab.png
    <root>/valid/...       <root>/test/...

An <split>/images + <split>/masks layout is also accepted.

Published reference, HMA (HRNet-OCR), validation split, standard IoU:
    Background 98 · Crack 87 · Spalling 83 · Corrosion 90
    Efflorescence 76 · Vegetation 72 · Control Point 99 · mean 87

Compare against the VALIDATION row, not the test row. The authors state that
only images "with a fair chance of recognition" were put in the test split,
while blurry and hard ones went to train/valid - which is why their test score
(92) is higher than their validation score, "atypical for artificial neural
networks ... caused by the higher quality of data in the test set".
"""
import os

import cv2
import numpy as np
from torch.utils.data import Dataset, DataLoader

from .transforms import get_fortress_transforms, get_s2ds_transforms, get_transforms

IMG_EXTS = (".png", ".jpg", ".jpeg")
LABEL_SUFFIX = "_lab"

# Index order follows the paper's Table 1 so result tables line up directly.
S2DS_CLASSES = ["Background", "Crack", "Spalling", "Corrosion",
                "Efflorescence", "Vegetation", "Control Point"]
NUM_CLASSES = len(S2DS_CLASSES)

# Class colour as (R, G, B), taken from the dataset's own swatches.
S2DS_COLOURS = {
    "Background": (0, 0, 0),
    "Crack": (255, 255, 255),
    "Spalling": (255, 0, 0),
    "Corrosion": (255, 255, 0),
    "Efflorescence": (0, 255, 255),
    "Vegetation": (0, 255, 0),
    "Control Point": (0, 0, 255),
}

# Defect classes only - Background and Control Point are not structural defects.
# Control Point is a surveying marker the inspectors place on the surface; the
# authors include it "for simplicity", and it scores 99-100 IoU, so it inflates
# the mean without representing any detection achievement. Report both means.
DEFECT_CLASSES = ["Crack", "Spalling", "Corrosion", "Efflorescence", "Vegetation"]
DEFECT_IDX = [S2DS_CLASSES.index(c) for c in DEFECT_CLASSES]


def _colour_key(rgb):
    r, g, b = rgb
    return (int(r) << 16) | (int(g) << 8) | int(b)


COLOUR_TO_INDEX = {_colour_key(rgb): S2DS_CLASSES.index(name)
                   for name, rgb in S2DS_COLOURS.items()}


def decode_mask(label_bgr, strict=True):
    """RGB label image (as read by cv2, i.e. BGR) -> uint8 class-index mask.

    Returns (mask, n_unknown). Unknown colours are assigned Background; with
    strict=True anything beyond a rounding-error fraction raises, because a
    silently mislabelled mask is far more expensive than a loud failure.
    """
    b, g, r = label_bgr[:, :, 0], label_bgr[:, :, 1], label_bgr[:, :, 2]
    keys = (r.astype(np.int32) << 16) | (g.astype(np.int32) << 8) | b.astype(np.int32)

    mask = np.zeros(keys.shape, dtype=np.uint8)
    known = np.zeros(keys.shape, dtype=bool)
    for key, idx in COLOUR_TO_INDEX.items():
        hit = keys == key
        mask[hit] = idx
        known |= hit

    n_unknown = int((~known).sum())
    if strict and n_unknown > 0.001 * keys.size:
        rogue = np.unique(keys[~known])[:5]
        colours = [((k >> 16) & 255, (k >> 8) & 255, k & 255) for k in rogue]
        raise ValueError(
            f"{n_unknown:,} pixels ({100.0 * n_unknown / keys.size:.2f}%) have colours "
            f"outside the S2DS palette, e.g. RGB {colours}. The masks were probably "
            f"saved with JPEG compression or interpolation - re-export them as PNG.")
    return mask, n_unknown


def resolve_split_dirs(root, split):
    """(images_dir, labels_dir) for a split, or None. Accepts both layouts."""
    for name in (split, {"valid": "val", "val": "valid"}.get(split, split)):
        split_dir = os.path.join(root, name)
        if not os.path.isdir(split_dir):
            continue
        img_dir = os.path.join(split_dir, "images")
        lab_dir = os.path.join(split_dir, "masks")
        if os.path.isdir(img_dir) and os.path.isdir(lab_dir):
            return img_dir, lab_dir
        return split_dir, split_dir
    return None


class S2DSDataset(Dataset):
    """One item = (image tensor [3,S,S], mask tensor [S,S] of class indices)."""

    def __init__(self, images_dir, labels_dir, transform=None, strict=True,
                 dli_prob=0.0, dli_classes=None, dli_max=2, dli_poisson=0.5):
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.transform = transform
        self.strict = strict
        self.dli_prob = float(dli_prob)
        self.dli_max = int(dli_max)
        self.dli_poisson = float(dli_poisson)
        self.dli_classes = dli_classes
        self._bank = None
        self._rng = None
        flat = os.path.abspath(images_dir) == os.path.abspath(labels_dir)
        self.image_filenames = sorted(
            f for f in os.listdir(images_dir)
            if f.lower().endswith(IMG_EXTS)
            and not (flat and LABEL_SUFFIX in os.path.splitext(f)[0].lower()))
        if not self.image_filenames:
            raise ValueError(f"No images found in '{images_dir}'.")

    def __len__(self):
        return len(self.image_filenames)

    def build_bank(self, verbose=False):
        """Patch bank for DLI. Built on first use so it happens inside the
        worker process rather than being pickled across from the parent."""
        from .dli import PatchBank
        ids = self.dli_classes if self.dli_classes is not None else DEFECT_IDX
        self._bank = PatchBank(self, ids, verbose=verbose)
        return self._bank

    def label_path(self, img_name):
        stem, ext = os.path.splitext(img_name)
        candidates = [stem + LABEL_SUFFIX + e for e in (ext, ".png", ".jpg", ".jpeg")]
        if os.path.abspath(self.images_dir) != os.path.abspath(self.labels_dir):
            candidates += [img_name, stem + ".png"]
        for name in candidates:
            path = os.path.join(self.labels_dir, name)
            if os.path.exists(path):
                return path
        return None

    def __getitem__(self, idx):
        img_name = self.image_filenames[idx]
        path = self.label_path(img_name)
        if path is None:
            raise FileNotFoundError(f"Label for '{img_name}' not found in '{self.labels_dir}'.")

        image = cv2.imread(os.path.join(self.images_dir, img_name), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Failed to read image: {img_name}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        label = cv2.imread(path, cv2.IMREAD_COLOR)
        if label is None:
            raise FileNotFoundError(f"Failed to read label: {path}")
        mask, _ = decode_mask(label, strict=self.strict)

        # Dynamic Label Injection, at native resolution so a pasted patch is
        # resized together with the image it lands in.
        if self.dli_prob > 0:
            if self._rng is None:
                import numpy as _np
                import torch as _torch
                # Seeded from the worker's torch seed, which DataLoader derives
                # from the global seed, so --seed also fixes the injections.
                self._rng = _np.random.default_rng(_torch.initial_seed() % 2**32)
            if self._bank is None:
                self.build_bank()
            if self._rng.random() < self.dli_prob:
                from .dli import inject
                image, mask = inject(image, mask, self._bank, self._rng,
                                     n_max=self.dli_max,
                                     poisson_ratio=self.dli_poisson)

        if self.transform is not None:
            out = self.transform(image=image, mask=mask)
            image, mask = out["image"], out["mask"]
        else:
            import torch
            image = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))
            mask = torch.from_numpy(np.ascontiguousarray(mask))
        return {"image": image, "mask": mask.long()}


def compute_s2ds_frequencies(root, split="train", strict=True):
    """Pixel count per class over a split. The repo's generic counter cannot be
    used here: it reads masks as greyscale, which destroys the colour coding."""
    dirs = resolve_split_dirs(root, split)
    if dirs is None:
        raise FileNotFoundError(f"No '{split}' folder under '{root}'.")
    ds = S2DSDataset(*dirs, transform=None, strict=strict)
    counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    for name in ds.image_filenames:
        label = cv2.imread(ds.label_path(name), cv2.IMREAD_COLOR)
        mask, _ = decode_mask(label, strict=strict)
        counts += np.bincount(mask.ravel(), minlength=NUM_CLASSES)[:NUM_CLASSES]
    return counts


def build_s2ds_loader(root, split, img_size=512, batch_size=8, num_workers=2,
                      is_train=None, pin_memory=False, shuffle=None, strict=True,
                      aug="s2ds", dli_prob=0.0, dli_classes=None, dli_max=2,
                      dli_poisson=0.5):
    """aug: 's2ds' reproduces the published S2DS augmentation (default, so the
    baseline is comparable to Benz & Rodehorst); 'fortress' is the FORTRESS
    pipeline (flip, rotation, perspective, elastic, histogram equalisation);
    'generic' is this repo's usual profile.

    dli_prob > 0 adds Dynamic Label Injection on the training split only.
    """
    if is_train is None:
        is_train = split == "train"
    if shuffle is None:
        shuffle = is_train
    dirs = resolve_split_dirs(root, split)
    if dirs is None:
        raise FileNotFoundError(f"No '{split}' folder under '{root}'.")
    make = {"s2ds": get_s2ds_transforms,
            "fortress": get_fortress_transforms}.get(aug, get_transforms)
    dataset = S2DSDataset(*dirs, transform=make(img_size, is_train), strict=strict,
                          dli_prob=dli_prob if is_train else 0.0,
                          dli_classes=dli_classes, dli_max=dli_max,
                          dli_poisson=dli_poisson)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, pin_memory=pin_memory)
