# Paper 2 — experiment log

Goal: a lightweight multi-class concrete defect segmentation model, validated on
S2DS and on a bridge/tunnel in Babil. Every number below is on the **test**
split; numbers printed at the end of training are validation and are not
reportable, because the epoch was selected using them.

---

## Dataset

**S2DS** — Benz & Rodehorst, GCPR 2022. 743 patches of 1024×1024, single-label
(one class per pixel), colour-coded PNG masks.

| | images |
|---|---|
| train | 563 |
| valid | 87 |
| test | 93 |

Seven classes, in index order: `Background, Crack, Spalling, Corrosion,
Efflorescence, Vegetation, Control Point`. Background is 88.07% of all pixels;
Crack is 0.099%.

**The official 563/87/93 split is never changed.** It is the only reason our
numbers can sit next to HMA's. Any re-split (k-fold, 80/10/10, augment-then-
split) destroys that comparability — it is what makes DeltaSeg's table unusable.

---

## Protocol

| | |
|---|---|
| Metric | mIoU over the **6 defect classes**, background excluded (`include_background=False`) |
| Reported from | `evaluate.py` on the test split, never the training log |
| Repeats | 3 independent runs, no seed; report mean ± sd |
| Optimiser | AdamW, lr 3e-4, weight decay 1e-4, cosine annealing, 100 epochs |
| Loss | CE + Dice |
| Input | 512, resized from 1024 |

**Metric warning:** HMA's published 0.92 **includes** background. Our 6-class
mean must be compared against their 6-class figure (0.912), not against 0.92.
Our 7-class mean is 0.794.

---

## Variance floor — measured, n=3

This is the ruler. Nothing below counts as a result unless it clears it.

| Class | mean ± sd |
|---|---|
| Background | 0.982 ± 0.001 |
| **Crack** | **0.454 ± 0.034** |
| Spalling | 0.893 ± 0.006 |
| Corrosion | 0.764 ± 0.003 |
| **Efflorescence** | **0.669 ± 0.030** |
| Vegetation | 0.835 ± 0.019 |
| Control Point | 0.964 ± 0.005 |
| **mIoU** | **0.763 ± 0.005** |

**Crack and Efflorescence are 6× noisier than every other class.** Any claim
about them needs three runs and a gain above **+0.07**. mIoU is stable enough
to judge from a single run above **+0.02**.

Validation is *noisier* than test, because best-epoch selection takes the
maximum over 100 noisy epochs. Judge nothing from the training log.

---

## Reference numbers

| Model | Params | mIoU (6 defect) | Crack | Efflorescence |
|---|---|---|---|---|
| **Ours (U-Net + MobileNetV3)** | **3.46M** | **0.763 ± 0.005** | 0.454 | 0.669 |
| SegFormer-B0 | 3.72M | 0.754 | 0.375 | 0.725 |
| HMA (HRNet-OCR), published | 70.3M | 0.912 | 0.91 | 0.90 |

Crack (−0.456) and Efflorescence (−0.231) are **77% of the gap to HMA**. The
other four classes are within 0.036 of a model 20× larger.

**Not comparable:** DeltaSeg's table uses a self-made "Augmented S2DS" split
(Control Point reads 42 where it should be 99 — leakage). FORTRESS *does* use
the official split; its S2DS numbers are comparable and should be extracted.

---

## Results table for the paper

Filled as runs complete. Params are measured by instantiation with 7 classes,
not quoted from other papers — DeltaSeg's table lists SegFormer at 2.67M where
ours measures 3.72M, because the implementations differ.

| Model | Params (M) | GFLOPs | mIoU (%) | mDice (%) | Precision (%) | Recall (%) | FPS |
|---|---|---|---|---|---|---|---|
| U-Net | 31.04 | | | | | | |
| DeepLabV3+ | 22.44 | | | | | | |
| U-Net++ | — | | | | | | |
| SegFormer-B0 | 3.72 | | 75.4 | 84.5 | 84.0 | 86.9 | |
| EGE-UNet | — | | | | | | |
| SA-UNet | — | | | | | | |
| **Proposed model** | **3.46** | | **76.3 ± 0.5** | **85.9** | **86.7** | **86.0** | |

Baseline row is U-Net + MobileNetV3, mean of three runs. SegFormer-B0 is n=1
so far; r2 and r3 are queued because it carries the thin/areal opposition claim.

**Not yet in the repo:** U-Net++, EGE-UNet (2.83M), SA-UNet (538,707 in the
original paper — ICPR 2020, peer reviewed, and the best Crack score in
DeltaSeg's table). These need implementing before the table can be finished.

**GFLOPs and FPS are not measured yet.** `torchinfo` already reports mult-adds
during training (26.35G for unet_mobilenet at batch 8 → ~3.3 GMac per image);
decide once whether the column reports MACs or FLOPs (= 2× MACs) and state it
in the caption, because papers differ and reviewers check.

---

## Runs

| Run | What it tested | Result | Verdict |
|---|---|---|---|
| `S2DS_rep1/2/3` | baseline, 512, online aug | 0.763 ± 0.005 | the reference |
| `S2DS_1024` | native resolution | 0.744 · Crack 0.536 · Eff 0.564 | worse overall |
| `S2DS_tileonly` | 2×2 native tiles, no copies | 0.745 · Crack 0.535 · Eff 0.566 | replicates 1024 to 0.001 |
| `S2DS_offaug` | tiles + offline copies | ≈ tileonly | offline augmentation adds nothing |
| `S2DS_lr1e3` | lr 1e-3 (DeltaSeg's) | 0.746, Vegetation −0.07 | worse; lr 3e-4 kept |
| `S2DS_segb0` | SegFormer-B0, same param budget | 0.754 · Crack 0.375 · Eff 0.725 | mirror-image failure |
| `S2DS_segb2` | SegFormer mit_b2, 24.7M | running | capacity vs representation |
| `S2DS_fortress_aug` | FORTRESS augmentation + DLI | running | see below |

### Current run — `S2DS_fortress_aug`

Reimplements the strategy Alshawi et al. report for FORTRESS, which they claim
gives **>4% IoU and F1 across all defect categories**.

```
--aug fortress --dli_prob 0.5 --dli_max 2 --dli_poisson 0.5
```

- **Dynamic Label Injection** — connected components of each defect class are
  cropped into a patch bank, transformed (flip, rot90, scale 0.7–1.3) and pasted
  into regions that are ≥95% background, at native resolution before the resize.
  Half the pastes use Poisson blending (`cv2.seamlessClone`), half are hard
  cut-paste. The mix is deliberate: blending rewrites a patch's colour to match
  its surroundings, and colour is the class signal for efflorescence (whitish),
  corrosion (brownish) and vegetation (greenish).
- **Standard pipeline** — horizontal flip, rotation ±50°, perspective, elastic,
  histogram equalisation. No hue/saturation, no cutout, no mosaic — their list
  has none of those either.
- S2DS needs no synthesised defect-free crops (FORTRESS made 155 for CSDD):
  background is 88.07% of its pixels.

Injection runs on the **training split only**. Validation and test are untouched.

**Success condition:** Crack above 0.52 or Efflorescence above 0.74, over three
runs. Anything smaller is inside the noise.

---

## The finding so far

Thin and areal defects demand **opposing** representations. Measured three ways:

| Axis changed | Crack | Efflorescence |
|---|---|---|
| HMA's scale set (their Table 2: 31→74 on Efflorescence when 0.25 is added) | ↑ fine | ↓ fine |
| Our resolution, 512 → native | ↑ | ↓ |
| Architecture, U-Net → SegFormer at equal size | ↓ | ↑ |

No single architecture or resolution serves both. The published remedies are
expensive — multi-scale inference at 70.3M params (HMA), or two separate
networks (RWTH 2024; Enstrect). Resolving it inside one lightweight
single-pass network is the contribution being aimed at.

**No mechanism has been built yet.** Everything above is baseline
characterisation and augmentation. The ablations come after a mechanism exists.

---

## Still open

- Confusion matrix for Efflorescence — why 22% of its error survives 5px of
  tolerance, when Crack's does not
- FORTRESS's S2DS numbers (official split) and a re-run from their public code
- Copy-paste restricted to Efflorescence alone, vs all classes
- Babil: 200 photos, 40–60 labelled in LabelMe with S2DS class names
