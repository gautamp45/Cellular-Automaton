# P14: NCA retraining with our own code and targets

**Tier:** Could · **Prereqs:** P08, P12 · **Extra:** `[train]`

**Why:** (1) 24 of the 25 published models are copies from a repository without a licence, so they have to be replaced. (2) Their targets are opaque squares, so "growth" is filling a square. (3) Every configuration was trained once, so the P12 conclusions about filters are mixed up with training luck.

**Changed on 2026-12-30:** the plan was a cloud GPU, 40 px emoji and 8000 iterations. It is now a laptop, 32 px drawings of our own on a 48 × 48 grid, and 2000 iterations. No emoji are downloaded.

## Done
- `src/cellauto/nca/training/` written from the Distill article and its authors' notebook (Apache-2.0). It replaces the P08 port.
- Targets with transparency, drawn by `scripts/draw_targets.py`: `leaf` (no symmetry), `butterfly` (mirror symmetry), `rpentomino` (hard edges).
- Configs in `configs/nca/`. A run writes `runs/<id>-s<seed>/`.

## To do
1. **Time it.** Copy a config, set `iterations: 20`, `save_every: 10` and another `id`, and run it on an idle machine. One iteration unrolls up to 96 steps of 8 samples on 2304 cells, so watch memory as well as time; `batch_size: 4` halves it.
2. **Train** each config with `--seed 0`, `1` and `2`: 21 runs, one at a time.

   | Question | Configs |
   |---|---|
   | What do the pool and the damage teach? | `leaf-growing`, `leaf-persistent`, `leaf-regenerating` |
   | Does the filter matter once training luck is measured? | `leaf-regenerating`, `-scharr`, `-laplacian` |
   | Does the recipe work for other shapes? | `butterfly-regenerating`, `rpentomino-regenerating` |

3. **Evaluate** with the P12 protocol. Report the spread between training seeds separately from the spread between runs of one model. The comparisons in `evaluate.py` are written for the old model ids and need new ones.
4. **Publish** with `--resume --publish`, which copies a finished run into `models/nca/` and the manifest. Then remove the 25 old models, their GIFs and targets, and add the licence (D5).
5. Rewrite the model card, `content/nca.md` and REPORT §5 from the new results.

## Could
- **Gradient normalisation and learning-rate drop**, on and off, 3 seeds (`normalise_gradients`, `lr_drop_at`).
- **Isotropy:** laplacian-only perception with a seed that breaks the symmetry. See Mordvintsev, Randazzo and Fouts, *Growing Isotropic NCA*, arXiv:2205.01681 (2022).
