"""Width versus trainability for one-step Life, with controls that start from an exact solution.

Inspired by Springer & Kenyon, "It's Hard for Neural Networks To Learn the Game of Life"
(arXiv:2009.01398). The architecture, data, optimiser settings and widths are this project's own,
so the success rates are not comparable with theirs number for number.

Speed. The mean loss over a batch of boards depends only on how often each of the 512
neighbourhoods occurs in it, so each training step evaluates the network on the 512
neighbourhoods and weights them by those counts. The loss and its gradient are those of the
convolution on the full boards (tested), at about 1/128 of the cost.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from cellauto.analysis.eca_atlas import run_info
from cellauto.analysis.stats import wilson_interval
from cellauto.learnability import models as M


@dataclass(frozen=True)
class Protocol:
    widths: Sequence[int] = (4, 5, 6, 8, 12, 16, 32, 64)
    seeds: int = 30
    steps: int = 3000
    batch: int = 64
    grid: int = 32
    density_low: float = 0.05
    density_high: float = 0.95
    lr: float = 0.01
    heldout_boards: int = 1000
    heldout_seed: int = 12345
    alpha: float = 10.0
    noise_sigmas: Sequence[float] = (0.0, 0.1, 0.3, 1.0)
    planted_width: int = 32
    curve_points: int = 100


@dataclass(frozen=True)
class Condition:
    """How the network is initialised; everything else is the same for all conditions."""

    init: str  # "random", "compiled_noise" or "planted"
    width: int
    sigma: float | None = None

    @property
    def key(self) -> str:
        return f"{self.init}-h{self.width}" + ("" if self.sigma is None else f"-s{self.sigma}")


def load_protocol(path: str | Path, quick: bool = False) -> Protocol:
    import yaml

    p = Protocol(**yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    return replace(p, widths=(4, 16), seeds=3, steps=200) if quick else p


def conditions(p: Protocol) -> list[Condition]:
    exact = M.compile_rule(M.LIFE).hidden_units
    return [
        *(Condition("random", h) for h in p.widths),
        *(Condition("compiled_noise", exact, s) for s in p.noise_sigmas),
        Condition("planted", p.planted_width),
    ]


# --- data ----------------------------------------------------------------------------------------


def random_boards(rng: np.random.Generator, n: int, p: Protocol) -> np.ndarray:
    """``n`` boards, each with its own density drawn from U(density_low, density_high)."""
    density = rng.uniform(p.density_low, p.density_high, size=(n, 1, 1)).astype(np.float32)
    return (rng.random((n, p.grid, p.grid), dtype=np.float32) < density).astype(np.uint8)


def neighbourhood_counts(boards: np.ndarray) -> np.ndarray:
    return np.bincount(M.neighbourhood_codes(boards).ravel(), minlength=512)


def heldout_counts(p: Protocol) -> np.ndarray:
    boards = random_boards(np.random.default_rng(p.heldout_seed), p.heldout_boards, p)
    return neighbourhood_counts(boards)


# --- one run -------------------------------------------------------------------------------------


def build_net(c: Condition, seed: int, p: Protocol) -> M.LifeNet:
    """PyTorch's default initialisation from ``seed``, then the condition's exact weights."""
    torch.manual_seed(seed)
    net = M.LifeNet(c.width)
    if c.init != "random":
        M.plant_life(net, p.alpha)
    if c.sigma:
        M.add_noise(net, c.sigma, torch.Generator().manual_seed(seed))
    return net


def train_one(c: Condition, seed: int, p: Protocol, heldout: np.ndarray) -> dict[str, Any]:
    """Train one network. Seed ``s`` sees the same boards in every condition."""
    net = build_net(c, seed, p)
    rng = np.random.default_rng([seed, 1])
    patches = torch.from_numpy(M.all_neighbourhoods())
    labels = torch.from_numpy(M.life_labels())
    seen = torch.from_numpy(heldout > 0)
    opt = torch.optim.Adam(net.parameters(), lr=p.lr)
    record = set(np.linspace(0, p.steps - 1, p.curve_points).round().astype(int).tolist())
    curve: list[float] = []
    first: int | None = None
    correct = torch.zeros(512, dtype=torch.bool)
    start_accuracy = 0.0
    total = int(heldout.sum())
    for t in range(p.steps + 1):  # iteration t sees the network after t updates
        with torch.set_grad_enabled(t < p.steps):
            logits = M.neighbourhood_logits(net, patches)
        correct = (logits > 0) == (labels > 0)
        if t == 0:
            start_accuracy = int(heldout[correct.numpy()].sum()) / total
        if first is None and bool(correct[seen].all()):
            first = t
        if t == p.steps:
            break
        counts = neighbourhood_counts(random_boards(rng, p.batch, p))
        share = torch.from_numpy((counts / counts.sum()).astype(np.float32))
        loss = (share * F.binary_cross_entropy_with_logits(logits, labels, reduction="none")).sum()
        if t in record:
            curve.append(loss.item())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {
        "condition": c.key,
        "seed": seed,
        "success": bool(correct[seen].all()),
        "exact": bool(correct.all()),  # right on all 512 neighbourhoods: plays Life on any grid
        "first_success_step": first,
        "start_accuracy": start_accuracy,
        "final_accuracy": int(heldout[correct.numpy()].sum()) / total,
        "all_dead": bool((logits <= 0).all()),
        "curve": curve,
    }


# --- the experiment ------------------------------------------------------------------------------


def _job(args: tuple[Condition, int, Protocol, np.ndarray, Path]) -> dict[str, Any]:
    torch.set_num_threads(1)
    c, seed, p, heldout, path = args
    run = train_one(c, seed, p, heldout)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(run), encoding="utf-8")
    tmp.replace(path)
    return run


def _rounded(x: Any) -> list[float]:
    return [float(f"{v:.6g}") for v in np.asarray(x)]


def summarise(c: Condition, runs: list[dict[str, Any]], p: Protocol) -> dict[str, Any]:
    n, ok = len(runs), sum(r["success"] for r in runs)
    lo, hi = wilson_interval(ok, n)
    steps = [r["first_success_step"] for r in runs if r["success"]]
    q25, q50, q75 = np.quantile([r["curve"] for r in runs], [0.25, 0.5, 0.75], axis=0)
    return {
        "init": c.init,
        "width": c.width,
        "sigma": c.sigma,
        "parameters": 11 * c.width + 1,
        "n_seeds": n,
        "n_success": ok,
        "success_rate": ok / n,
        "ci_low": lo,
        "ci_high": hi,
        "n_exact": sum(r["exact"] for r in runs),
        "n_reached": sum(r["first_success_step"] is not None for r in runs),
        "n_all_dead": sum(r["all_dead"] for r in runs),
        "median_steps_to_success": float(np.median(steps)) if steps else None,
        "median_start_accuracy": float(np.median([r["start_accuracy"] for r in runs])),
        "median_final_accuracy": float(np.median([r["final_accuracy"] for r in runs])),
        "loss_curve": {"median": _rounded(q50), "q25": _rounded(q25), "q75": _rounded(q75)},
    }


def run_experiment(
    p: Protocol, runs_dir: Path, workers: int | None = None, quick: bool = False
) -> dict[str, Any]:
    """Run (or resume) every condition and return ``{"results", "runs", "meta"}``.

    Each finished run is written to ``runs_dir/<protocol hash>/`` and reused by a later call.
    """
    t0 = time.perf_counter()
    digest = hashlib.sha256(json.dumps(asdict(p), sort_keys=True).encode()).hexdigest()[:12]
    folder = runs_dir / digest
    folder.mkdir(parents=True, exist_ok=True)
    heldout = heldout_counts(p)
    conds = conditions(p)
    done: dict[tuple[str, int], dict[str, Any]] = {}
    jobs = []
    for c in conds:
        for seed in range(p.seeds):
            path = folder / f"{c.key}-{seed}.json"
            if path.is_file():
                done[c.key, seed] = json.loads(path.read_text(encoding="utf-8"))
            else:
                jobs.append((c, seed, p, heldout, path))
    resumed = len(done)
    if workers == 1:
        for job in jobs:
            done[job[0].key, job[1]] = _job(job)
    elif jobs:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_job, job): job for job in jobs}
            for i, f in enumerate(as_completed(futures), start=1):
                c, seed = futures[f][:2]
                done[c.key, seed] = f.result()
                if i % 10 == 0 or i == len(jobs):
                    print(f"{i}/{len(jobs)} runs, {time.perf_counter() - t0:.0f} s", flush=True)
    summaries = [summarise(c, [done[c.key, s] for s in range(p.seeds)], p) for c in conds]
    return {
        "results": {
            "format_version": 1,
            "protocol": {
                **asdict(p),
                "widths": list(p.widths),
                "noise_sigmas": list(p.noise_sigmas),
                "optimizer": "Adam",
                "loss": "binary cross-entropy with logits",
                "init": "PyTorch default Conv2d initialisation",
                "architecture": "Conv3x3(1->h, circular padding, bias) -> ReLU -> "
                "Conv1x1(h->1, bias); 11h + 1 parameters",
                "success_rule": "every cell of the held-out boards is right after the last step",
            },
            "curve_steps": np.linspace(0, p.steps - 1, p.curve_points).round().astype(int).tolist(),
            "heldout_neighbourhoods_seen": int((heldout > 0).sum()),
            "by_width": [s for s in summaries if s["init"] == "random"],
            "compiled_init": [s for s in summaries if s["init"] == "compiled_noise"],
            "planted_init": [s for s in summaries if s["init"] == "planted"],
        },
        "runs": [
            {k: v for k, v in done[c.key, s].items() if k != "curve"}
            for c in conds
            for s in range(p.seeds)
        ],
        "meta": {
            **run_info(),
            "torch": torch.__version__,
            "workers": workers,
            "quick": quick,
            "resumed_runs": resumed,
            "runtime_s": round(time.perf_counter() - t0, 2),
        },
    }
