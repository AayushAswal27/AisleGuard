# Training

How BRIN — the Bird's-eye Risk Inference Network — was trained.

## Why from scratch

BRIN's input is a 6-channel bird's-eye velocity raster where channels encode
signed velocity in metres per second. No pretrained network exists for this
modality: ImageNet weights are built for 3-channel RGB photographs and carry no
information about a velocity field. Transfer learning is conceptually inapplicable,
so training from scratch is the correct choice — not a shortcut.

## Data

- Source: the procedural simulator (see `ARCHITECTURE.md`, stage 6).
- 160,000 labelled frames (2,000 scenarios x 80 frames), each a (6, 64, 64) raster.
- Class balance: SAFE ~64% / IMMINENT ~26% / CAUTION ~10%.
- Split: a random 85/15 split over individual frames (`random_split` in the
  notebook). This is not a scenario-level split: frames 0.1 s apart from the same
  scenario end up on both sides, so validation scores are optimistic. The saved
  `bev_dataset.npz` has no scenario id, so it has to be regenerated to split by
  scenario.

The full uncompressed raster dataset is ~15.7 GB, so training runs on Kaggle GPU;
the dataset is never loaded on the development laptop.

## Model

Residual CNN, ~491k parameters:

```
stem  (6 → 32)   64×64
res1  (32)
down1 (32 → 64)  32×32
res2  (64)
down2 (64 → 128) 16×16
res3  (128)
global average pool → 128-vector
head  (128 → 64 → 3)
```

Each downsampling halves spatial size and doubles channels, so by the final block
each cell's receptive field covers enough floor for two distant agents to interact.

## The instability problem and the fix

The first run at learning rate 1e-3 was unstable: per-class recall lurched between
epochs (one epoch all-SAFE, the next all-IMMINENT). The optimiser was overshooting.

Fixes:
- Learning rate lowered to **3e-4** (smaller, more stable steps).
- **Cosine annealing** scheduler so late epochs fine-tune with tiny steps.
- **Class-weighted cross-entropy** (inverse-frequency) so rare-class errors cost more.

Training loop is the standard `zero_grad → forward → loss → backward → step`, with
`scheduler.step()` once per epoch.

## Results

No accuracy figure is reported here on purpose. The validation split leaks (see
Data above), and the only baseline run so far is "always SAFE", which never
predicts a collision. The labels come from a time-to-collision and distance rule
(IMMINENT: under 1.5 s and under 4 m), so the CNN is learning to imitate that
rule, and the rule itself is the baseline it should be compared with.

The training log also shows the instability was not fully fixed by the lower
learning rate: epochs 5, 9, 10, 11 and 14 collapsed to predicting almost
everything as IMMINENT.

## What a fair evaluation needs

- Regenerate the dataset with a scenario id and split by scenario.
- Score the time-to-collision rule on the same validation scenes as a baseline.
- Report per-class recall for both, and eventually test on real near-miss
  footage.

## Reproducing

Training code is in `notebooks/04_brin_training.ipynb`. The trained weights
(`models/brin/brin_final.pt`, ~2 MB) are gitignored but regenerable from the
simulator + rasteriser + this notebook.