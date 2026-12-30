# cellauto

[![ci](https://github.com/gautamp45/Cellular-Automaton/actions/workflows/ci.yml/badge.svg)](https://github.com/gautamp45/Cellular-Automaton/actions/workflows/ci.yml)

A Python package for cellular automata, from simple hand-written rules to rules learned by a neural network. It also works in reverse: given a pattern changing over time, it recovers the rule behind it.

![Rule 30, Game of Life, Lenia, and a neural CA repairing damage](docs/images/hero.gif)

## What it covers

| Part | What you can do |
|---|---|
| **Elementary (1D)** | Run all 256 rules and study their symmetry, reversibility and long-term behaviour |
| **Life-like (2D)** | Run Game of Life and 26 other named rules, or explore an atlas of 131,072 rules |
| **Lenia** | Simulate smooth, continuous "creatures" such as Orbium |
| **Neural CA** | Grow and repair small images with 25 trained models (24 are Erik Helmut's, see [credits](#background-and-credits)); no PyTorch needed to run them |
| **Rule recovery** | Work out a life-like rule from observed patterns, by exhaustive search or by gradient descent |

## Findings

- **Training with damage makes repair faster.** A neural CA damaged during training repaired itself in about 79 steps, against 193 for the same setup without damage (30 runs each).
- **The perception filter matters.** Models using direction-aware filters (Sobel, Scharr) learned their target image, except those trained with Hinge loss. None of the nine models using symmetric filters did.
- **Recovering a rule gets hard quickly.** When each observation is one step apart, gradient descent recovered the rule in every noise-free trial. At four steps apart it succeeded in 8%.
- **Every life-like rule is a small neural network.** A compiler turns any of the 262,144 rules into an exact ReLU network with at most 17 hidden units. Life takes four.
- **Training can find such a network.** With four hidden units, gradient descent learned to play Life exactly in 21 of 30 runs. With 12 or more units it did every time.
- **A classic density estimate fails for Life.** Treating cells as independent predicts that 37% stay alive. In simulation 6% do.

Each neural CA was trained only once, so some differences between models could be training luck. The [technical report](docs/REPORT.md) explains the methods, and the full numbers are in [`results/`](results).

## Try it

```bash
git clone https://github.com/gautamp45/Cellular-Automaton.git
cd Cellular-Automaton
python3 -m pip install -e .

cellauto elementary --rule 30 --out rule30.png
cellauto life --preset highlife --pattern glider --steps 120 --out life.gif
cellauto lenia --preset O2u --steps 300 --out orbium.gif
cellauto nca run --model chest-l2-sobel-damage --damage-at 100 --out chest.gif
```

`cellauto list models` shows the trained models; `list` also accepts `elementary`, `lifelike`, `patterns` and `lenia`.

To open the website on your own machine (needs Node.js 22):

```bash
cd web
npm ci
npm run dev      # then open http://localhost:5173
```

## Development

```bash
python3 -m pip install -e ".[dev]"          # tests, linting and type checks
python3 -m pip install -e ".[dev,train]"    # adds PyTorch for training

ruff check . && ruff format --check . && mypy src && pytest -q
```

Other commands:

```bash
cellauto analyze {eca-atlas|lifelike-atlas|inference-study|nca-eval} [--quick]
cellauto experiment learnability [--quick]  # needs PyTorch
cellauto nca train --config configs/nca/leaf-regenerating.yaml --seed 0   # needs PyTorch; --resume continues
cellauto export-web --check                 # check the generated web data is current
```

### Layout

```mermaid
flowchart LR
  A[engines and trained models] --> B[analyses and experiments]
  B --> C[results/]
  A --> D[contract and export]
  C --> D
  D --> E[web/public/data]
  E --> F[browser front end]
```

```
src/cellauto/   engines/ catalog/ nca/ analysis/ inference/ learnability/ contract/ export/
models/nca/     25 trained checkpoints (.pt, torch-free .npz) and manifest.json
assets/nca/     target images and growth animations
results/        committed outputs of the analyses (atlases, inference study, NCA evaluation)
web/            the website's code (Vite, React, TypeScript); every simulation runs in the browser
web/public/data GENERATED static data backend for the frontend (committed; `export-web --check` in CI)
content/        explainer pages exported to the frontend
docs/           report, architecture, algorithms, data contract, model card, roadmap, plan/
experiments/    archived legacy code (a CA stream-cipher experiment), not maintained
```

### Documentation

- [Technical report](docs/REPORT.md): methods, results and limits
- [Model card](docs/model_cards/nca.md): the 25 neural CA models
- [Architecture](docs/ARCHITECTURE.md): how the parts fit together, and why there is no server
- [Algorithms](docs/ALGORITHMS.md): exact spec of everything the browser re-implements, with test cases
- [Data contract](docs/DATA_CONTRACT.md): every exported file and its schema
- [Roadmap](docs/ROADMAP.md)

## Status

The Python package, its web data, the report and the website are written. The website is in [`web/`](web) and online at <https://gautamp45.github.io/Cellular-Automaton/>. Still open: replacing the borrowed neural CA models with our own, trained with several seeds. The training code for that is ready. See the [progress log](docs/plan/STATUS.md).

## Background and credits

This began in 2023 as university research on cellular automata at NMIMS. In October 2026 it was rebuilt as a tested package using Claude Code; the commit history shows which commits those are. The original encryption experiment is archived in [`experiments/`](experiments).

- **Lenia:** Bert Wang-Chak Chan, [Chakazul/Lenia](https://github.com/Chakazul/Lenia) (MIT), source of the Orbium presets
- **Neural CA method:** Mordvintsev, Randazzo, Niklasson and Levin, [*Growing Neural Cellular Automata*](https://distill.pub/2020/growing-ca/), Distill 2020. The training code follows the article and the [notebook](https://github.com/google-research/self-organising-systems) its authors published (Apache-2.0)
- **Neural CA models and pictures:** [erikhelmut/neural-cellular-automata](https://github.com/erikhelmut/neural-cellular-automata) (2023). 24 of the 25 trained models, their original animations and the `blood`, `chest` and `retina` target images are exact copies, and the filters and losses they compare are its choice. The 25th, `chest-l2-sobel-damage`, was trained separately with the same code. The evaluation of all 25, the numpy version and the browser version were written for this project
- **Target images:** those three are 28 × 28 images from [MedMNIST](https://medmnist.com/); `leaf`, `butterfly` and `rpentomino` are drawn by [`scripts/draw_targets.py`](scripts/draw_targets.py)

There is no licence file yet. `pyproject.toml` says MIT, but that can't cover the neural CA models and pictures listed above: the repository they come from has no licence, so its author keeps all rights. They are due to be replaced.
