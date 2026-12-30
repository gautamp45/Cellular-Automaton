# Architecture

`cellauto` has two halves. A Python package computes everything that can be computed ahead of time and writes it to a folder of static files. A browser front end reads that folder and runs the simulations itself. There is no server.

```mermaid
flowchart LR
  E["engines/<br/>1D, 2D, Lenia"] --> A["analysis/ · inference/<br/>learnability/"]
  N["nca/<br/>trained models"] --> A
  A --> R["results/*.json<br/>(committed)"]
  C["catalog/ · content/"] --> X
  E --> X["export/"]
  N --> X
  R --> X
  M["contract/<br/>Pydantic models"] --> X
  X --> D["web/public/data/<br/>(committed)"]
  D --> F["browser front end"]
```

## Principles

1. **Python is the reference and the build step; the browser is the runtime.** Python decides what is correct and exports it. The browser re-implements the few algorithms that must run live.
2. **The front end should not need a backend change.** Each engine publishes its parameters (name, range, default, description) in `engines.json`, so controls are generated from data. Text for the pages is exported too.
3. **Engines are pure functions.** State in, state out, in numpy. No globals and no work at import time.
4. **Rules are tables.** An elementary rule is 8 entries; a life-like rule is a 2 × 9 table indexed by cell state and neighbour count. The same table works in numpy, TypeScript or a shader.
5. **PyTorch is optional.** The core needs numpy, Pillow and Pydantic. Only training, the gradient-descent inference study and the learnability experiment need the `[train]` extra. Trained neural CAs run in plain numpy.
6. **Exports are deterministic.** Sorted keys, no timestamps, a sha256 per file. Run times, versions and commit ids stay in the `meta` block of `results/*.json` and are never exported.

## Module map

| Module | Job |
|---|---|
| `engines/` | `elementary`, `lifelike` and `lenia` simulators |
| `catalog/` | Named rules, patterns and presets; the RLE parser |
| `nca/` | Neural CA: perception filters, numpy inference, checkpoints, evaluation; `training/` holds the PyTorch training code |
| `analysis/` | Symmetry, surjectivity, mean field, the two behaviour atlases, statistics |
| `inference/` | Recovering a rule: Bayesian, exhaustive, by gradient descent; the exact ReLU compiler |
| `learnability/` | Can gradient descent find a network that plays Life? |
| `contract/` | Pydantic models of every exported file, and their JSON Schemas |
| `export/` | Builds, writes and checks `web/public/data/` |
| `render.py`, `cli.py` | PNG and GIF output; the `cellauto` command |

Long computations sit behind `cellauto analyze …` and `cellauto experiment …`. They write `results/`, which is committed, so an export never has to repeat them. If a results file is missing, the exporter leaves out that dataset and nothing else breaks.

## Keeping Python and the browser in step

Two implementations of one algorithm drift apart unless something checks them. Three things do:

- [`ALGORITHMS.md`](ALGORITHMS.md) specifies each algorithm the browser runs, down to index order and padding.
- `fixtures/*.json` holds inputs and expected outputs from the Python reference. Front-end tests must reproduce them: exactly for integer automata, within a stated tolerance for Lenia and neural CA.
- `cellauto export-web --check` rebuilds the export in memory and fails CI if the committed files differ. Four float-heavy fixtures are compared within a tolerance, because numpy and BLAS builds differ in the last bits.

## Versioning the contract

`contract/models.py` is the single definition; the schemas are generated from it. Each dataset carries an integer `format_version`. Changes are additive: new datasets, or new optional fields. A breaking change needs a new `format_version` and a front-end change in the same pull request. Details are in [`DATA_CONTRACT.md`](DATA_CONTRACT.md).

## Why there is no API server

Every number the site shows is either fixed (rules, weights, study results) or cheap to compute in the browser. A server would add latency to each animation frame, a hosting cost and a second thing to keep running, and would give nothing in return. Static files can be hosted anywhere and keep working. A server would make sense for work the browser cannot do, such as training a model on request.
