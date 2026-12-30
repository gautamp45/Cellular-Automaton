"""Draw the figures of ``docs/REPORT.md`` from the committed ``results/``.

    python scripts/make_figures.py          # needs the [docs] extra (matplotlib)

Writes ``docs/media/*.png``. Nothing is simulated here except the closed-form mean-field map.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.patheffects import withStroke

from cellauto.analysis.lifelike import iterate_mean_field
from cellauto.catalog import lifelike_rules
from cellauto.engines.lifelike import LifeRule

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT = ROOT / "docs" / "media"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": GRID,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "lines.linewidth": 2,
        "legend.frameon": False,
    }
)


def _load(name: str) -> Any:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def _save(fig: plt.Figure, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    # no Software metadata, so an unchanged figure gives an unchanged file
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    print(f"wrote {(OUT / name).relative_to(ROOT)}")


def _dots(ax: plt.Axes, x: Any, y: Any, color: str, label: str | None = None) -> None:
    ax.scatter(x, y, s=62, color=color, edgecolors="white", linewidths=1.3, label=label, zorder=3)


def _reference(ax: plt.Axes, value: float, label: str) -> None:
    ax.axvline(value, color=MUTED, linewidth=1.2, linestyle=(0, (6, 4)), zorder=2, label=label)


def eca_clusters() -> None:
    atlas = _load("eca_atlas.json")["atlas"]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    names = {0: "quiet", 1: "active but orderly", 2: "noisy"}
    for c, color in zip(sorted(names), (BLUE, AQUA, ORANGE), strict=True):
        rows = [r for r in atlas["rows"] if r["cluster"] == c]
        _dots(
            ax,
            [r["pca_x"] for r in rows],
            [r["pca_y"] for r in rows],
            color,
            f"{names[c]} ({len(rows)} rules)",
        )
    for rule in (0, 30, 110):
        r = atlas["rows"][rule]
        ax.annotate(
            f"rule {rule}",
            (r["pca_x"], r["pca_y"]),
            xytext=(7, 5),
            textcoords="offset points",
            fontsize=9,
            zorder=4,
            path_effects=[withStroke(linewidth=3, foreground="white")],
        )
    ev = atlas["embedding"]["explained_variance"]
    ax.set(
        xlabel=f"first principal component ({ev[0]:.0%} of variance)",
        ylabel=f"second ({ev[1]:.0%})",
        title="The 256 elementary rules by behaviour",
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncols=3, fontsize=9)
    _save(fig, "eca-clusters.png")


def mean_field() -> None:
    simulated = _load("lifelike_atlas/summary.json")["mean_field"]
    rules = {r["id"]: r for r in lifelike_rules()}
    ids = ["seeds", "day_and_night", "maze", "life", "highlife", "coral", "diamoeba"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    predicted = [iterate_mean_field(LifeRule.parse(rules[i]["rulestring"])) for i in ids]
    actual = [simulated[i]["simulated_density"] for i in ids]
    y = np.arange(len(ids))[::-1]
    ax.hlines(y, predicted, actual, color=GRID, linewidth=3, zorder=1)
    _dots(ax, predicted, y, BLUE, "mean-field prediction")
    _dots(ax, actual, y, ORANGE, "simulation")
    ax.set_yticks(y, [rules[i]["name"] for i in ids])
    ax.grid(axis="y", visible=False)
    ax.set(
        xlabel="long-run density of live cells",
        xlim=(-0.03, 1),
        title="Mean-field prediction and simulated density",
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.16), ncols=2, fontsize=9)
    _save(fig, "mean-field.png")


def edge_of_chaos() -> None:
    bins = _load("lifelike_atlas/summary.json")["summary"]["edge_of_chaos"]
    x = [(b["lambda_lo"] + b["lambda_hi"]) / 2 for b in bins]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
    for ax, key, title in (
        (axes[0], "activity", "Cells that change per step"),
        (axes[1], "damage", "Spread of a one-cell change"),
    ):
        ax.fill_between(
            x,
            [b[f"{key}_q1"] for b in bins],
            [b[f"{key}_q3"] for b in bins],
            color=BLUE,
            alpha=0.12,
            linewidth=0,
            label="middle half of the rules",
        )
        ax.plot(x, [b[f"{key}_median"] for b in bins], color=BLUE, label="median rule")
        ax.set(title=title, xlabel="λ (share of neighbourhoods that give a live cell)")
        ax.set_ylim(0, 0.75)
    axes[0].set_ylabel("fraction of the grid")
    axes[0].legend(loc="upper left", fontsize=9)
    fig.tight_layout(w_pad=2)
    _save(fig, "edge-of-chaos.png")


def nca_error() -> None:
    models = _load("nca_eval.json")["evaluation"]["models"]
    rows = [
        ("Scharr, L2 loss", "l2-scharr", BLUE),
        ("Sobel, L2 loss", "l2-sobel", BLUE),
        ("Sobel, L1 loss", "l1-sobel", BLUE),
        ("Sobel, Manhattan loss", "manhattan-sobel", BLUE),
        ("Laplacian, L2 loss", "l2-laplacian", ORANGE),
        ("Mean, L2 loss", "l2-mean", ORANGE),
        ("Gaussian, L2 loss", "l2-gaussian", ORANGE),
        ("Sobel, Hinge loss", "hinge-sobel", AQUA),
    ]
    labels = {
        BLUE: "direction-aware filter",
        ORANGE: "symmetric filter",
        AQUA: "direction-aware filter, Hinge loss",
    }
    mse = {m["id"]: m["mse_200"]["mean"] for m in models}
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    used: set[str] = set()
    for y, (_, suffix, color) in zip(reversed(range(len(rows))), rows, strict=True):
        values = [mse[f"{t}-{suffix}"] for t in ("blood", "chest", "retina")]
        _dots(ax, values, [y] * 3, color, None if color in used else labels[color])
        used.add(color)
    _reference(ax, 0.005, "convergence threshold (0.005)")
    ax.set_xscale("log")
    ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)])
    ax.grid(axis="y", visible=False)
    ax.set(
        xlabel="mean squared error after 200 steps (log scale); one dot per target image",
        title="Which neural CA learned their target image",
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.15), ncols=2, fontsize=9)
    _save(fig, "nca-error.png")


def nca_regeneration() -> None:
    evaluation = _load("nca_eval.json")["evaluation"]
    models = {m["id"]: m for m in evaluation["models"]}
    damage_at = evaluation["protocol"]["damage_at"]
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    for mid, color, label in (
        ("chest-l2-sobel", BLUE, "trained without damage"),
        ("chest-l2-sobel-damage", ORANGE, "trained with damage"),
    ):
        c = models[mid]["curve"]
        ax.fill_between(c["steps"], c["ci_low"], c["ci_high"], color=color, alpha=0.12, linewidth=0)
        ax.plot(c["steps"], c["mean"], color=color, label=label)
    _reference(ax, damage_at, f"damage after step {damage_at}")
    ax.set_yscale("log")
    ax.set(
        xlabel="step",
        ylabel="mean squared error (log scale)",
        xlim=(150, 1000),
        ylim=(1e-4, 3e-2),
        title="Repair after damage, mean of 30 runs per model",
    )
    ax.legend(loc="upper right", fontsize=9)
    _save(fig, "nca-regeneration.png")


def inference_depth() -> None:
    cells = [c for c in _load("inference_study.json")["study"]["cells"] if c["eps"] == 0.0]
    ks = np.array([c["k"] for c in cells])
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for key, lo, hi, color, label, dx in (
        ("best_of_restarts_rate", "best_ci_low", "best_ci_high", ORANGE, "best of 10 starts", 0.04),
        ("success_rate", "success_ci_low", "success_ci_high", BLUE, "one random start", -0.04),
    ):
        y = np.array([c[key] for c in cells])
        err = [y - [c[lo] for c in cells], [c[hi] for c in cells] - y]
        ax.errorbar(
            ks + dx,
            y,
            yerr=np.abs(err),
            color=color,
            elinewidth=1.2,
            marker="o",
            markersize=8,
            markeredgecolor="white",
            label=label,
        )
    ax.set_xticks(ks)
    ax.yaxis.set_major_formatter(PERCENT)
    ax.set(
        xlabel="steps between the two observed grids",
        ylabel="rule recovered",
        ylim=(0, 1.04),
        title="Recovering a rule by gradient descent",
    )
    ax.legend(loc="upper right", fontsize=9)
    _save(fig, "inference-depth.png")


def learnability() -> None:
    if not (RESULTS / "learnability.json").is_file():
        print("skipped learnability.png: run `cellauto experiment learnability` first")
        return
    r = _load("learnability.json")["results"]
    cells = r["by_width"]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.7))
    x = np.arange(len(cells))
    y = np.array([c["success_rate"] for c in cells])
    err = [y - [c["ci_low"] for c in cells], [c["ci_high"] for c in cells] - y]
    axes[0].errorbar(
        x,
        y,
        yerr=np.abs(err),
        color=BLUE,
        elinewidth=1.2,
        marker="o",
        markersize=8,
        markeredgecolor="white",
    )
    axes[0].set_xticks(x, [str(c["width"]) for c in cells])
    axes[0].yaxis.set_major_formatter(PERCENT)
    axes[0].set(
        xlabel="hidden units",
        ylabel="runs that learn Life",
        ylim=(-0.02, 1.04),
        title=f"Success in {r['protocol']['seeds']} random starts",
    )
    shown = [c for c in cells if c["width"] in (4, 8, 16)]
    for c, color in zip(shown, (ORANGE, AQUA, BLUE), strict=True):
        curve = c["loss_curve"]
        axes[1].fill_between(
            r["curve_steps"], curve["q25"], curve["q75"], color=color, alpha=0.12, linewidth=0
        )
        axes[1].plot(r["curve_steps"], curve["median"], color=color, label=f"{c['width']} units")
    axes[1].set_yscale("log")
    axes[1].set(
        xlabel="training step", ylabel="loss (log scale)", title="Median loss, middle half shaded"
    )
    axes[1].legend(fontsize=9)
    fig.tight_layout(w_pad=2.5)
    _save(fig, "learnability.png")


PERCENT = matplotlib.ticker.PercentFormatter(1.0)

if __name__ == "__main__":
    for draw in (
        eca_clusters,
        mean_field,
        edge_of_chaos,
        nca_error,
        nca_regeneration,
        inference_depth,
        learnability,
    ):
        draw()
