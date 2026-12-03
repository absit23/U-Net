import albumentations as A
from albumentations.pytorch import ToTensorV2

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def get_transforms(img_size=512, is_train=True):
    """Train: spatial + colour augmentation. Eval: resize + normalise only."""
    if is_train:
        return A.Compose([
            A.Resize(img_size, img_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Affine(scale=(0.9, 1.1), translate_percent=(-0.0625, 0.0625), rotate=(-45, 45), p=0.5),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.4),
            A.Normalize(mean=MEAN, std=STD),
            ToTensorV2(),
        ])
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=MEAN, std=STD),
        ToTensorV2(),
    ])


def get_s2ds_transforms(img_size=512, is_train=True):
    """The augmentation reported by Benz & Rodehorst for S2DS, so that a baseline
    trained here is comparable to their published per-class IoU:

        "Scaling, rotation, and shifting are applied to 80% of the samples during
         training. The images are cropped, if needed, and 20% of the samples
         obtain 3x3 Gaussian blur."

    Three deliberate differences from get_transforms():

    - Affine runs at p=0.8, not 0.5, and carries the scale/rotate/shift together
      as one transform, which is how the sentence above reads.
    - Gaussian blur at p=0.2, which the generic profile has no equivalent of. It
      matters here: the defects were photographed by inspectors with everything
      from DSLRs to phones, and the authors kept blurry frames in train and valid
      on purpose.
    - No ColorJitter. The paper does not mention photometric augmentation, and
      for this dataset it is not a free addition - colour is what separates
      efflorescence (whitish), corrosion (brownish) and vegetation (greenish).
      Perturbing hue attacks the main cue for three of the five defect classes.

    Flips are kept: they are standard, geometry-only, and cannot be the reason a
    comparison fails.
    """
    if is_train:
        return A.Compose([
            A.Resize(img_size, img_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Affine(scale=(0.8, 1.25), translate_percent=(-0.1, 0.1),
                     rotate=(-45, 45), p=0.8),
            A.GaussianBlur(blur_limit=(3, 3), p=0.2),
            A.Normalize(mean=MEAN, std=STD),
            ToTensorV2(),
        ])
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=MEAN, std=STD),
        ToTensorV2(),
    ])
