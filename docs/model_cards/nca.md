# Model card: neural cellular automata

25 small neural cellular automata in [`models/nca/`](../../models/nca). Each grows one 28 × 28 image from a single cell and, if training succeeded, repairs it after damage.

## Intended use

Demonstration and teaching only. **These models are not for medical use.** The target images come from a medical image collection, but each model has only memorised one picture. It classifies nothing, detects nothing and says nothing about any patient.

## The models

All 25 share one architecture: 16 numbers per cell, a fixed 3 × 3 perception filter, then a two-layer network (48 → 128 → 16) with 8,320 trained weights. A cell updates with probability 0.5 at each step. They differ in four ways:

| Setting | Values |
|---|---|
| Target | `blood`, `chest`, `retina` |
| Perception filter | Direction-aware: Sobel, Scharr. Symmetric: Gaussian, Laplacian, mean |
| Loss | L1, L2, Manhattan, Hinge |
| Damage during training | only `chest-l2-sobel-damage` |

Not every combination exists. Filters were compared with the L2 loss, and losses with the Sobel filter. An id reads `<target>-<loss>-<filter>`.

## Training

- **Origin:** 24 of the 25 checkpoints are exact copies from [erikhelmut/neural-cellular-automata](https://github.com/erikhelmut/neural-cellular-automata), as are the three target images. `chest-l2-sobel-damage` was trained separately with that repository's code. It has no licence, so its author keeps all rights.
- **Data:** one 28 × 28 image per model, originally from [MedMNIST](https://medmnist.com/) and stored as RGBA. Every pixel is opaque, so "growing" here means filling a square, not forming a shape.
- **Procedure:** trained in 2023 for 1000 iterations with learning rate 0.002, batch size 8 and a pool of 1024 states. The runs were not seeded, so retraining repeats the recipe, not the exact weights.
- **Files:** `<id>.pt` is the original PyTorch checkpoint and `<id>.npz` the same weights for the numpy version.

## Evaluation

Each model was grown 30 times for 1000 steps with different random firing patterns. After step 300 a random disc is erased. A model counts as having learned its target if its mean squared error is at most 0.005. "Steps to repair" is the time until the error is back near its level before the damage, averaged over the runs that got there within 700 steps. Brackets are 95% bootstrap intervals.

> **Read the intervals with care.** They cover only the randomness of running a finished model: which cells fire, and where the damage lands. Each model was **trained once**. How much results would change between training runs is not known, so a difference between two models may partly be training luck.

| Model | Error at 200 steps (× 10⁻³) | Error at 1000 steps (× 10⁻³) | Steps to repair | Runs repaired |
|---|---|---|---|---|
| `blood-hinge-sobel` | 34.34 [34.29, 34.40] | 33.90 [33.83, 33.97] | – | did not learn the target |
| `blood-l1-sobel` | 0.51 [0.50, 0.53] | 0.58 [0.54, 0.61] | 175 [131, 233] | 25 of 30 |
| `blood-l2-gaussian` | 47.05 [47.01, 47.09] | 25.84 [24.92, 26.76] | – | did not learn the target |
| `blood-l2-laplacian` | 9.47 [9.44, 9.49] | 11.77 [10.43, 13.34] | – | did not learn the target |
| `blood-l2-mean` | 11.69 [11.64, 11.73] | 11.41 [11.25, 11.58] | – | did not learn the target |
| `blood-l2-scharr` | 0.51 [0.50, 0.52] | 0.30 [0.30, 0.30] | 162 [151, 172] | 30 of 30 |
| `blood-l2-sobel` | 0.58 [0.57, 0.60] | 0.38 [0.38, 0.39] | 213 [197, 229] | 30 of 30 |
| `blood-manhattan-sobel` | 0.47 [0.46, 0.47] | 0.42 [0.42, 0.43] | 141 [116, 175] | 30 of 30 |
| `chest-hinge-sobel` | 51.76 [51.70, 51.82] | 60.45 [60.28, 60.61] | – | did not learn the target |
| `chest-l1-sobel` | 0.15 [0.15, 0.15] | 0.45 [0.26, 0.74] | 218 [160, 292] | 18 of 30 |
| `chest-l2-gaussian` | 33.97 [33.95, 33.99] | 33.89 [33.89, 33.89] | – | did not learn the target |
| `chest-l2-laplacian` | 32.67 [32.64, 32.71] | 40.36 [39.41, 41.30] | – | did not learn the target |
| `chest-l2-mean` | 34.40 [34.13, 34.72] | 33.76 [33.72, 33.81] | – | did not learn the target |
| `chest-l2-scharr` | 0.20 [0.20, 0.20] | 0.19 [0.17, 0.21] | 282 [230, 340] | 28 of 30 |
| `chest-l2-sobel` | 0.27 [0.26, 0.28] | 0.27 [0.25, 0.30] | 193 [160, 232] | 29 of 30 |
| `chest-l2-sobel-damage` | 0.26 [0.25, 0.28] | 0.21 [0.21, 0.21] | 79 [71, 88] | 30 of 30 |
| `chest-manhattan-sobel` | 0.15 [0.15, 0.16] | 0.26 [0.21, 0.31] | 108 [98, 118] | 17 of 30 |
| `retina-hinge-sobel` | 41.49 [41.47, 41.51] | 38.94 [38.88, 38.99] | – | did not learn the target |
| `retina-l1-sobel` | 0.17 [0.16, 0.17] | 0.14 [0.14, 0.14] | 105 [95, 117] | 30 of 30 |
| `retina-l2-gaussian` | 14.08 [13.98, 14.18] | 34.08 [29.55, 38.49] | – | did not learn the target |
| `retina-l2-laplacian` | 9.74 [9.71, 9.77] | 9.72 [9.70, 9.74] | – | did not learn the target |
| `retina-l2-mean` | 12.92 [12.79, 13.05] | 13.80 [13.49, 14.29] | – | did not learn the target |
| `retina-l2-scharr` | 0.41 [0.40, 0.42] | 0.25 [0.25, 0.25] | 163 [149, 177] | 30 of 30 |
| `retina-l2-sobel` | 0.39 [0.38, 0.39] | 0.29 [0.29, 0.29] | 104 [96, 111] | 30 of 30 |
| `retina-manhattan-sobel` | 0.32 [0.31, 0.32] | 0.30 [0.30, 0.30] | 92 [86, 99] | 30 of 30 |

Source: [`results/nca_eval.json`](../../results/nca_eval.json), made by `cellauto analyze nca-eval`.

## Limitations

- **One training run per configuration**, as above.
- **Twelve of the 25 models did not learn their target:** all nine with symmetric filters, and all three with the Hinge loss.
- **Repair is not guaranteed.** `chest-manhattan-sobel` recovered in 17 of 30 runs and `chest-l1-sobel` in 18. Their average repair times leave out the runs that failed, so they look better than they are.
- **The firing rate matters.** The models were trained at 0.5. When every cell fires at every step, the error at step 200 of every model that had learned its target rose, by between 3 and 80 times.
- **The damage comparison rests on one pair of models**, both on the chest image.
