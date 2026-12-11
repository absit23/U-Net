"""Dynamic Label Injection for S2DS.

Reimplements the augmentation core described by the FORTRESS authors:

    "Dynamic Label Injection (DLI), a technique that balances class
     representation by dynamically inserting minority class defect patches into
     background regions during training ... defect patches are transformed (via
     flipping, rotation, scaling, etc.) and then injected using a mix of Poisson
     blending and cut-paste methods."

Two differences from their CSDD setup, both forced by the data:

  - They had to synthesise 155 defect-free crops because CSDD has no clean
    images. S2DS needs none: background is 88.07% of all pixels, so every image
    already carries large clean regions to inject into.

  - Poisson blending (cv2.seamlessClone) rewrites the patch's colours to match
    the surrounding gradient field. For three of the five S2DS defect classes
    colour IS the discriminating cue - efflorescence is whitish, corrosion
    brownish, vegetation greenish - so blending every patch would erase the
    signal the model needs. Hence the mix: `poisson_ratio` of patches are
    blended, the rest are hard cut-pasted with their colours intact.

The patch bank is built once from the training masks by taking the connected
components of each requested class. Injection happens at native resolution in
__getitem__, before the resize, so a pasted patch is resized with the image it
lands in and keeps a plausible scale.
"""
import cv2
import numpy as np

MIN_BG_FRACTION = 0.95   # a paste site must be at least this much background


class PatchBank:
    """Connected components of the chosen classes, cropped from the train split."""

    def __init__(self, dataset, class_ids, max_per_class=250, min_area=200,
                 max_side=320, verbose=True):
        self.patches = {c: [] for c in class_ids}
        for name in dataset.image_filenames:
            if all(len(v) >= max_per_class for v in self.patches.values()):
                break
            lab_path = dataset.label_path(name)
            if lab_path is None:
                continue
            label = cv2.imread(lab_path, cv2.IMREAD_COLOR)
            if label is None:
                continue
            from .s2ds import decode_mask
            mask, _ = decode_mask(label, strict=False)
            image = cv2.imread(f"{dataset.images_dir}/{name}", cv2.IMREAD_COLOR)
            if image is None:
                continue
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            for c in class_ids:
                if len(self.patches[c]) >= max_per_class:
                    continue
                binary = (mask == c).astype(np.uint8)
                if not binary.any():
                    continue
                n, lab_map, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
                for i in range(1, n):
                    if len(self.patches[c]) >= max_per_class:
                        break
                    x, y, w, h, area = stats[i]
                    if area < min_area or w > max_side or h > max_side:
                        continue
                    piece = (lab_map[y:y + h, x:x + w] == i)
                    self.patches[c].append((image[y:y + h, x:x + w].copy(),
                                            piece.astype(np.uint8)))
        if verbose:
            from .s2ds import S2DS_CLASSES
            got = ", ".join(f"{S2DS_CLASSES[c]} {len(v)}" for c, v in self.patches.items())
            print(f"DLI patch bank: {got}")
        self.class_ids = [c for c in class_ids if self.patches[c]]

    def __bool__(self):
        return bool(self.class_ids)

    def sample(self, rng):
        c = self.class_ids[rng.integers(len(self.class_ids))]
        pool = self.patches[c]
        return c, pool[rng.integers(len(pool))]


def _transform_patch(patch, piece, rng):
    """Flip, rotate and scale a patch, as the paper describes."""
    if rng.random() < 0.5:
        patch, piece = patch[:, ::-1], piece[:, ::-1]
    if rng.random() < 0.5:
        patch, piece = patch[::-1], piece[::-1]
    k = int(rng.integers(4))
    if k:
        patch, piece = np.rot90(patch, k), np.rot90(piece, k)
    s = float(rng.uniform(0.7, 1.3))
    if abs(s - 1.0) > 0.05:
        h, w = patch.shape[:2]
        nh, nw = max(4, int(h * s)), max(4, int(w * s))
        patch = cv2.resize(patch, (nw, nh), interpolation=cv2.INTER_LINEAR)
        piece = cv2.resize(piece, (nw, nh), interpolation=cv2.INTER_NEAREST)
    return np.ascontiguousarray(patch), np.ascontiguousarray(piece)


def _find_site(mask, ph, pw, rng, tries=12):
    """A top-left corner whose ph x pw window is almost entirely background."""
    H, W = mask.shape
    if ph >= H or pw >= W:
        return None
    need = MIN_BG_FRACTION * ph * pw
    for _ in range(tries):
        y = int(rng.integers(0, H - ph))
        x = int(rng.integers(0, W - pw))
        if (mask[y:y + ph, x:x + pw] == 0).sum() >= need:
            return y, x
    return None


def inject(image, mask, bank, rng, n_max=2, poisson_ratio=0.5):
    """Paste up to n_max transformed defect patches into background regions.

    image: RGB uint8 [H,W,3]   mask: uint8 [H,W] of class indices.
    Returns new (image, mask); the originals are not modified.
    """
    if not bank:
        return image, mask
    image, mask = image.copy(), mask.copy()
    for _ in range(int(rng.integers(1, n_max + 1))):
        cls, (patch, piece) = bank.sample(rng)
        patch, piece = _transform_patch(patch, piece, rng)
        ph, pw = piece.shape
        site = _find_site(mask, ph, pw, rng)
        if site is None:
            continue
        y, x = site
        region = image[y:y + ph, x:x + pw]

        if rng.random() < poisson_ratio and ph > 6 and pw > 6 and piece.any():
            # Poisson blending: seamless, but it pulls the patch's colour toward
            # the destination, so it is used on only a fraction of the pastes.
            try:
                blended = cv2.seamlessClone(
                    np.ascontiguousarray(patch), np.ascontiguousarray(region),
                    (piece * 255).astype(np.uint8), (pw // 2, ph // 2), cv2.NORMAL_CLONE)
                image[y:y + ph, x:x + pw] = blended
            except cv2.error:
                region[piece > 0] = patch[piece > 0]
        else:
            region[piece > 0] = patch[piece > 0]

        mask[y:y + ph, x:x + pw][piece > 0] = cls
    return image, mask
