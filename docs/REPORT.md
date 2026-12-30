# From hand-written rules to learned rules

A technical report on `cellauto`. Every number below comes from a committed file in [`results/`](../results) or from a test, and section 9 gives the commands.

## Abstract

A cellular automaton is a grid of cells that all follow one local rule. This report follows that idea from rules written by hand to rules learned by a neural network, and then asks the reverse question: given the behaviour, can the rule be recovered or learned? Along the way it maps all 256 elementary rules and 131,072 life-like rules, evaluates 25 trained neural cellular automata over 30 runs each, and measures when gradient descent recovers a rule and when it does not.

The main results:

- Neural CAs whose perception filters know left from right learned their target, unless trained with a Hinge loss. None of the nine with symmetric filters did; their error was 20 to 600 times higher.
- A neural CA trained with damage repaired itself in 79 steps, against 193 for the same setup without. Each configuration was trained once, so part of any such difference may be training luck.
- Any life-like rule is exactly a ReLU network with at most 17 hidden units. Life needs four in this construction.
- Gradient descent always recovered a rule from two grids one step apart, and in 8% of attempts when they were four steps apart.
- Gradient descent can also find a very small network that plays Life exactly: with four hidden units it did in 21 of 30 runs, and with 12 or more in every run.

## 1. Introduction

The four model families in this project form a ladder:

| Model | State | Rule | Number of rules |
|---|---|---|---|
| Elementary CA | one row, cells 0 or 1 | table with 8 entries | 256 |
| Life-like CA | 2D grid, cells 0 or 1 | table with 18 entries | 262,144 |
| Lenia | 2D grid, cells between 0 and 1 | smooth kernel and growth function | continuous |
| Neural CA | 2D grid, 16 numbers per cell | network with 8,320 weights | continuous |

At the bottom, everything can be enumerated and much can be proved. At the top, the rule is found by gradient descent and can only be measured. Sections 2 to 5 climb the ladder. Sections 6 and 7 turn it around.

## 2. Elementary cellular automata

**Symmetry.** Mirroring a rule, or swapping 0 and 1, gives a rule with the same behaviour. Under these operations the 256 rules fall into 88 classes.

**Surjectivity and reversibility.** A rule is surjective if every infinite row has a predecessor, and reversible if that predecessor is unique. A subset construction on the de Bruijn graph finds 30 surjective rules. The Amoroso–Patt pair graph finds six reversible ones: 15, 51, 85, 170, 204 and 240.

**Finite rings behave differently.** Rule 90 is surjective on the infinite line. On a ring of 12 cells, 3,072 of its 4,096 states still have no predecessor. The count comes from transfer matrices and agrees with brute force.

**Rule 90 in closed form.** Rule 90 is linear over GF(2), so its state at step *t* is given by binomial coefficients modulo 2. One consequence is practical: on a ring whose size is a power of two, rule 90 erases every start. Experiments here use prime sizes for that reason.

**Behaviour without labels.** Each rule was run six times on 251 cells for 256 steps. Four features that do not change under the symmetries (damage spreading, compressibility, activity and block entropy) were clustered with k-means. Three clusters scored best (silhouette 0.50, against 0.48 for four).

![Elementary rules in two principal components, coloured by cluster](media/eca-clusters.png)

Of 18 reference rules with a known Wolfram class, all seven in class III and all three in class IV landed in the same cluster. These features find chaos, but they do not separate it from the "complex" behaviour of rule 110.

## 3. Life-like cellular automata

**Duality.** Swapping live and dead cells turns a life-like rule into another one. Life, B3/S23, becomes B0123478/S01234678. Exactly 512 of the 262,144 rules are their own dual.

**Mean field.** If cells were independent, the next density would be a polynomial in the current one, and its stable fixed points would predict the long-run density. Simulating each named rule on a 127 × 127 torus shows when that works:

![Predicted and simulated density for seven rules](media/mean-field.png)

The prediction is close for rules that keep cells well mixed, such as Seeds. For Life it says 0.370 and the simulation gives 0.062, because Life settles into sparse still lifes and blinkers. Coral and Diamoeba grow solid clusters that the prediction misses completely.

**An atlas of rule space.** All 131,072 rules without birth on zero neighbours were run once for 200 steps on a 61 × 61 torus from the same random start. (With birth on zero neighbours, empty space flashes at every step.) K-means on five features gives four groups:

| Group | Rules | Share |
|---|---|---|
| Noise: half the grid alive, half of it changing | 95,355 | 72.8% |
| Freezes into a dense state | 18,176 | 13.9% |
| Dies out to sparse remains | 17,340 | 13.2% |
| Flashes: most cells change at each step | 201 | 0.2% |

**Is there an edge of chaos?** Langton suggested that interesting behaviour sits at intermediate λ, the share of neighbourhoods that lead to a live cell. Mitchell, Hraber and Crutchfield questioned how general that is.

![Activity and damage spreading against lambda](media/edge-of-chaos.png)

Median activity and damage rise to a peak near λ = 0.5 and fall again. The curve is smooth, with no sharp transition and no band of structured rules in the middle: most rules there are noise. λ does predict the final density (Spearman 0.85). It says little about structure.

## 4. Lenia

Lenia replaces the binary cell with a value between 0 and 1, and the neighbour count with a weighted average over a ring. The implementation uses FFT convolution and follows Chan's reference code, from which the Orbium presets are taken.

Two checks tie it down. Orbium keeps its shape while it glides: its total mass stays between 69 and 74 from step 100 to 500 on a 128 × 128 grid, and it moves more than 20 cells between steps 100 and 200. And with a box kernel and a step-shaped growth function, Lenia reproduces Life exactly on 20 random grids, so Life is a special case.

This section is an implementation, not a study. No new claim about Lenia is made.

## 5. Neural cellular automata

### 5.1 Model

Each cell holds 16 numbers: colour, opacity and 12 hidden values. At each step a cell looks at its 3 × 3 neighbourhood through three fixed filters (itself, a horizontal one and a vertical one), feeds the 48 results through a small network and adds the output to its state. Half of the cells, chosen at random, update at each step. The design follows Mordvintsev and others (2020).

The 25 models were trained in 2023 on three 28 × 28 images. 24 of them are Erik Helmut's, copied from [erikhelmut/neural-cellular-automata](https://github.com/erikhelmut/neural-cellular-automata), and the other was trained with that code. This report's contribution is the evaluation, not the training. They vary the filter, the loss, and in one case damage during training. The [model card](model_cards/nca.md) lists all of them with their results.

### 5.2 Protocol

Each model was run 30 times for 1000 steps. Firing patterns and damage positions depend only on the seed, so models are compared on the same luck. After step 300 a random disc is erased. Intervals are 95% bootstrap intervals; paired differences use a sign-flip permutation test with Holm correction.

> **The main caveat.** These intervals cover the randomness of *running* a trained model, not of *training* it. Every configuration was trained once. A difference between two models can therefore be real for these two models and still not be a property of the filter or loss.

### 5.3 Filters and losses

![Error of each neural CA after 200 steps](media/nca-error.png)

All twelve configurations with Sobel or Scharr filters and an L1, L2 or Manhattan loss reached an error between 0.00015 and 0.0006 (the damage-trained model, not drawn, reached 0.0003). All nine with Gaussian, Laplacian or mean filters stayed between 0.009 and 0.047. That is 20 to 600 times worse.

A likely reason is that a symmetric filter looks the same after a quarter turn. The horizontal and vertical channels then carry the same information, and a cell cannot tell which side of the seed it is on. Starting from one centred cell, only the random firing breaks the symmetry. This matches the analysis of isotropic neural CA by Mordvintsev, Randazzo and Fouts (2022), but it was not tested separately here.

The Hinge loss failed for a simpler reason. As implemented it ignores errors below 0.5, so it stops giving a gradient long before the image is right. Its three models stayed between 0.034 and 0.052.

### 5.4 Repair

![Error before and after damage for two chest models](media/nca-regeneration.png)

The model trained with damage returned to its earlier error in 78.8 steps [71.0, 87.9]. The same setup trained without damage needed 192.7 [160.0, 232.0]. The paired difference has p < 0.0001 and d = −1.1, over the 29 seeds in which both recovered.

Two limits apply. This is one pair of models on one image. And several models trained without damage on other images or losses recovered in 92 to 141 steps, which shows how much repair speed varies for reasons this experiment does not control.

Recovery is also not certain: the chest models trained with L1 and Manhattan losses recovered within 700 steps in only 18 and 17 of 30 runs.

## 6. Recovering a rule

### 6.1 By counting

Given a grid and its successor, every cell reveals one entry of the rule table. With a flat prior, the posterior of each entry has a closed form even when outputs are flipped at random. One 64 × 64 pair at density 0.5 identified all five rules tested. With 5% of outputs flipped, the most likely rule was still the right one. A lone glider is not enough: it never visits most of the table, and those entries stay at 50%.

### 6.2 By trying every rule

There are only 262,144 life-like rules, so all of them can be simulated. This is exact at any distance between the two grids and took 8 to 20 seconds per case on 32 × 32 grids. How many rules fit depends on the data. In the reference case one rule fits; other starts left between 1 and 15 extra rules, because some neighbourhoods never occurred.

### 6.3 A rule is a small network

Let *n* be the number of live neighbours and *s* the cell itself, 0 or 1. Then *v = n + s/2* takes 18 different values, one per table entry. Any function on 18 points can be drawn as a line with corners, and a line with corners is a sum of ReLU units, one per corner. So every life-like rule is computed exactly by a 3 × 3 convolution, a ReLU layer and a weighted sum.

Over all 262,144 rules this takes 0 to 17 hidden units, with a mean of 12.5. Life takes four, with corners at 2, 2.5, 3.5 and 4.

### 6.4 By gradient descent

Make the table entries continuous, simulate, compare with the observed grid, and follow the gradient. This was tried on 20 rules, five from each group of the atlas, with ten random starts each.

![Success of gradient descent against the number of steps](media/inference-depth.png)

One step apart, the loss is convex and all 200 attempts succeeded (95% interval 98 to 100%). Two steps apart, 32% did, then 19% and 8%. Restarting helps: at least one of ten starts succeeded for 90% of the rules at two steps, 50% at three and 20% at four. Adding 2% or 5% noise changed little.

Gradient descent was faster (1 to 2 seconds for ten starts), but only the exhaustive search is reliable. Learning would earn its place where the rule space is too large to enumerate.

## 7. Can gradient descent find Life?

Section 6.3 gives a network that plays Life exactly. It has the shape a practitioner might train: a 3 × 3 convolution with *h* outputs, a ReLU, and a weighted sum, with 11*h* + 1 parameters. So a solution is known to exist at *h* = 4. Does training find it?

The question comes from Springer and Kenyon (2020), who found that small networks rarely learn Life and that reliable training needs many more parameters than the smallest solution. This is a different experiment, not a replication:

| | Springer and Kenyon | This study |
|---|---|---|
| Smallest network | two 3 × 3 filters, then two 1 × 1 layers, 25 weights | one 3 × 3 layer and one 1 × 1 layer |
| Steps predicted | 1 to 5 | 1 |
| Initial weights | unit normal | PyTorch default |
| Optimiser | Adam, learning rate 0.001, batches of 8 | Adam, learning rate 0.01, batches of 64 |
| Boards seen in training | 1,000,000 | 192,000 |
| Starts per size | 64 | 30 |

### 7.1 Protocol

Widths of 4, 5, 6, 8, 12, 16, 32 and 64 were trained from 30 random starts each, for 3000 steps. Every step uses 64 new random 32 × 32 boards, each with its own density between 5% and 95%. A run succeeds if, after the last step, it predicts every cell of 1000 held-out boards correctly.

Two controls start from the known solution instead. The first adds Gaussian noise to all of its weights. The second hides it among 28 random channels in a network of width 32.

**Four units are not the minimum.** The compiled network outputs exactly 0 or 1. The success rule only looks at which side of a threshold the output falls, and for that two units are enough: Life gives a live cell exactly when |*n + s/2* − 3| < 3/4, and an absolute value is two ReLUs. A test checks this on all 512 neighbourhoods. A run at width 4 therefore has twice the units it strictly needs.

**A faster but equivalent computation.** A one-step network sees only 3 × 3 neighbourhoods, and there are 512 of them. The loss on a batch depends only on how often each occurs, so training evaluates those 512 cases and weights them by their counts. A test confirms that the loss and gradients match those of the convolution on full boards. It also makes a stronger check possible: a network that is right on all 512 cases plays Life correctly on every grid.

### 7.2 Results

![Success rate by width, and training loss for three widths](media/learnability.png)

| Hidden units | Runs that learned Life | 95% interval | Median steps to get there |
|---|---|---|---|
| 4 | 21 of 30 | 52 to 83% | 409 |
| 5 | 26 of 30 | 70 to 95% | 449 |
| 6 | 29 of 30 | 83 to 99% | 373 |
| 8 | 29 of 30 | 83 to 99% | 317 |
| 12 | 30 of 30 | 89 to 100% | 235 |
| 16 | 30 of 30 | 89 to 100% | 204 |
| 32 | 30 of 30 | 89 to 100% | 157 |
| 64 | 30 of 30 | 89 to 100% | 120.5 |

**Yes, usually.** With four hidden units, gradient descent found a network that plays Life in 21 of 30 runs. Every successful run was also right on all 512 neighbourhoods, so these networks play Life exactly on any grid, not just on the test boards. This shows that training reaches *a* perfect network of that size. The learned weights were not compared with the compiled ones.

**Width buys reliability and speed.** From 12 units on, no run failed. The median number of steps falls from 409 at width 4 to 120.5 at width 64.

**Failures are of one kind.** Of the 15 failed runs from a random start, 14 ended with 82 to 86% of cells right. Predicting that every cell is dead scores 83%, so these runs learned next to nothing. The other one, at width 8, reached 96%. No run that ever got everything right was wrong again at the end.

**Starting near the solution helps only when it is very near.**

| Start | Runs that learned Life | 95% interval | Median steps |
|---|---|---|---|
| Exact solution, no noise | 30 of 30 | 89 to 100% | 0 |
| Noise σ = 0.1 | 30 of 30 | 89 to 100% | 13 |
| Noise σ = 0.3 | 30 of 30 | 89 to 100% | 117.5 |
| Noise σ = 1.0 | 14 of 30 | 30 to 64% | 871.5 |
| Exact solution inside a network of width 32 | 30 of 30 | 89 to 100% | 0 |

Training repairs noise of 0.3 every time. At σ = 1.0 the noise is as large as the weights of the 3 × 3 filters, and success falls to 14 of 30, no better than a random start (the intervals overlap). So the solution can be reached from nearby, and that region ends somewhere between 0.3 and 1.0.

The planted control says little. The 28 extra channels start with small weights, so all 30 networks were already right before the first training step. At that width random starts always succeed too.

**Compared with Springer and Kenyon.** They report 4.7% success for their smallest network and one step. The 70% here does not contradict that: width 4 is twice the smallest network that can work here, and the initial weights, learning rate, batch size and depth all differ. This study does not show which of these matters. It agrees with them on the direction: networks with more units than they need learn Life more reliably.

## 8. Limitations

- **One training run per neural CA.** This is the most important limit. Retraining with several seeds is [planned](ROADMAP.md) and needs a GPU.
- **Opaque targets.** The three images have no transparent pixels, so growth means filling a square.
- **One run per rule in the life-like atlas**, on one 61 × 61 start. It gives an overview of rule space, not a verdict on a single rule.
- **Rules with birth on zero neighbours are left out** of the atlas. The remaining set is not closed under duality.
- **Clusters depend on the chosen features.** Other features could split the groups differently.
- **Small grids for inference.** Section 6.4 uses 32 × 32 grids, one start density and 20 rules, so its intervals for the best of ten starts are wide.
- **One architecture and one optimiser setting in section 7.** Other learning rates, initialisations or training lengths could change the success rates.

## 9. Reproducing the results

```bash
python3 -m pip install -e ".[dev,train,docs]"

cellauto analyze eca-atlas                        #   2 s
cellauto analyze lifelike-atlas --workers 3       # 628 s
cellauto analyze nca-eval --workers 4             # 255 s
cellauto analyze inference-study --workers 4      # 377 s, needs PyTorch
cellauto experiment learnability --workers 4      # 464 s, needs PyTorch

python scripts/make_figures.py                    # figures in docs/media/
cellauto export-web                               # data for the front end
```

The first four times are from a four-core Linux machine, the last from an eight-core Apple laptop. Set `OPENBLAS_NUM_THREADS=1` when using several workers. Seeds are fixed in the protocol of each analysis and do not depend on the number of workers. Each results file records its versions, run time and the commit it was made from in `meta`; those commits are:

| Results file | Commit |
|---|---|
| `eca_atlas.json`, `lifelike_atlas/` | `4ca92b4` |
| `inference_study.json` | `2a4f2e6` |
| `nca_eval.json` | `dc2ca96` |
| `learnability.json` | `5ca72fa` |

`pytest -q` runs the fast tests, `pytest -q -m slow` the long ones.

## References

- Amoroso, S. and Patt, Y. (1972). Decision procedures for surjectivity and injectivity of parallel maps for tessellation structures. *Journal of Computer and System Sciences* 6.
- Chan, B. W.-C. (2019). Lenia: Biology of Artificial Life. *Complex Systems* 28(3).
- Hedlund, G. A. (1969). Endomorphisms and automorphisms of the shift dynamical system. *Mathematical Systems Theory* 3.
- Helmut, E. (2023). neural-cellular-automata. https://github.com/erikhelmut/neural-cellular-automata.
- Langton, C. G. (1990). Computation at the edge of chaos. *Physica D* 42.
- Mitchell, M., Hraber, P. T. and Crutchfield, J. P. (1993). Revisiting the edge of chaos. *Complex Systems* 7.
- Mordvintsev, A., Randazzo, E., Niklasson, E. and Levin, M. (2020). Growing Neural Cellular Automata. *Distill*.
- Mordvintsev, A., Randazzo, E. and Fouts, C. (2022). Growing Isotropic Neural Cellular Automata. arXiv:2205.01681.
- Springer, J. M. and Kenyon, G. T. (2020). It's Hard for Neural Networks To Learn the Game of Life. arXiv:2009.01398.
- Wolfram, S. (1983). Statistical mechanics of cellular automata. *Reviews of Modern Physics* 55.
- Yang, J. and others (2023). MedMNIST v2. *Scientific Data* 10.
