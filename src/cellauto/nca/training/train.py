"""Train a growing neural CA in one of the three regimes of the Distill article.

* ``growing``: every sample starts from the seed. Nothing teaches the CA to stop.
* ``persistent``: samples start from a pool of earlier results, so the pattern must also last.
* ``regenerating``: as above, and the best samples of each batch lose a random disc first.

A run lives in ``<runs_dir>/<id>-s<seed>/`` and can be stopped and resumed. Paths in the config
are relative to the working directory, so run from the repository root.
"""

from __future__ import annotations

import csv
import json
import os
import platform
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator

from cellauto.nca.checkpoints import upsert_manifest_entry
from cellauto.nca.image import circle_mask, load_target, make_seed, pad
from cellauto.nca.spec import NCAConfig
from cellauto.nca.training.model import GrowingNCA


class TrainConfig(BaseModel):
    """The defaults are the Distill article's, except for the smaller grid and shorter run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")
    target_path: str
    regime: Literal["growing", "persistent", "regenerating"] = "regenerating"
    seed: int = Field(0, ge=0)

    image_size: int = Field(32, ge=4)
    padding: int = Field(8, ge=0)
    n_channels: int = 16
    hidden_channels: int = 128
    filter: str = "sobel"
    fire_rate: float = 0.5

    iterations: int = Field(2000, ge=1)
    batch_size: int = Field(8, ge=1)
    pool_size: int = Field(1024, ge=1)
    min_steps: int = Field(64, ge=1)
    max_steps: int = Field(96, ge=1)
    damaged_per_batch: int = Field(3, ge=1)
    loss: Literal["l1", "l2"] = "l2"
    learning_rate: float = Field(2e-3, gt=0)
    lr_drop_at: int | None = Field(None, description="iteration at which the rate falls to a tenth")
    normalise_gradients: bool = True

    device: str | None = Field(None, description="null picks cuda, then mps, then cpu")
    save_every: int = Field(200, ge=1)
    runs_dir: str = "runs"

    @model_validator(mode="after")
    def _consistent(self) -> TrainConfig:
        self.nca  # noqa: B018  (NCAConfig validates the architecture)
        if self.batch_size > self.pool_size:
            raise ValueError("batch_size must not exceed pool_size")
        if self.min_steps > self.max_steps:
            raise ValueError("min_steps must not exceed max_steps")
        return self

    @property
    def nca(self) -> NCAConfig:
        return NCAConfig(self.n_channels, self.hidden_channels, self.filter, self.fire_rate)

    @property
    def run_id(self) -> str:
        return f"{self.id}-s{self.seed}"

    @property
    def run_dir(self) -> Path:
        return Path(self.runs_dir) / self.run_id


@dataclass
class Run:
    """Everything that changes while training, and so everything a resumed run needs."""

    model: GrowingNCA
    optimizer: torch.optim.Optimizer
    pool: torch.Tensor
    rng: np.random.Generator  # batches, step counts, damage
    fire: torch.Generator  # which cells update
    losses: list[float] = field(default_factory=list)
    seconds: float = 0.0


def pick_device(name: str | None) -> torch.device:
    if name is None:
        name = "cuda" if torch.cuda.is_available() else "cpu"
        if name == "cpu" and torch.backends.mps.is_available():
            name = "mps"
    return torch.device(name)


def sample_losses(state: torch.Tensor, target: torch.Tensor, kind: str) -> torch.Tensor:
    """Mean RGBA error of each sample; the hidden channels are free."""
    error = state[:, :4] - target
    return (error.abs() if kind == "l1" else error.square()).mean(dim=(1, 2, 3))


def start_run(cfg: TrainConfig, seed_state: torch.Tensor) -> Run:
    torch.manual_seed(cfg.seed)  # weight initialisation
    device = seed_state.device
    model = GrowingNCA(cfg.nca).to(device)
    return Run(
        model=model,
        optimizer=torch.optim.Adam(model.parameters(), lr=cfg.learning_rate),
        pool=seed_state.repeat(1 if cfg.regime == "growing" else cfg.pool_size, 1, 1, 1),
        rng=np.random.default_rng(cfg.seed),
        fire=torch.Generator(device=device).manual_seed(cfg.seed),
    )


def draw_batch(
    cfg: TrainConfig, run: Run, seed_state: torch.Tensor, target: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Starting states and their pool slots (``None`` without a pool).

    The worst sample is replaced by the seed, so the CA never forgets how to grow, and in the
    ``regenerating`` regime the best ones are damaged. The seed itself is never damaged.
    """
    if cfg.regime == "growing":
        return seed_state.repeat(cfg.batch_size, 1, 1, 1), None
    picked = run.rng.choice(cfg.pool_size, cfg.batch_size, replace=False)
    slots = torch.from_numpy(picked).to(seed_state.device)
    batch = run.pool[slots]
    worst_first = sample_losses(batch, target, cfg.loss).argsort(descending=True)
    slots, batch = slots[worst_first], batch[worst_first]
    batch[0] = seed_state[0]
    if cfg.regime == "regenerating":
        for i in range(max(1, cfg.batch_size - cfg.damaged_per_batch), cfg.batch_size):
            hole = torch.from_numpy(circle_mask(batch.shape[-1], run.rng)).to(batch.device)
            batch[i] = batch[i] * (1 - hole)
    return batch, slots


def train_step(cfg: TrainConfig, run: Run, seed_state: torch.Tensor, target: torch.Tensor) -> float:
    batch, slots = draw_batch(cfg, run, seed_state, target)
    steps = int(run.rng.integers(cfg.min_steps, cfg.max_steps, endpoint=True))
    final = run.model(batch, steps, run.fire)
    loss = sample_losses(final, target, cfg.loss).mean()
    value = float(loss.item())
    if not np.isfinite(value):
        raise RuntimeError(f"{cfg.run_id} diverged at iteration {len(run.losses)}")

    run.optimizer.zero_grad()
    loss.backward()
    if cfg.normalise_gradients:
        # Long rollouts give gradients of wildly different sizes; keep only their direction.
        for p in run.model.parameters():
            if p.grad is not None:
                p.grad /= p.grad.norm() + 1e-8
    dropped = cfg.lr_drop_at is not None and len(run.losses) >= cfg.lr_drop_at
    for group in run.optimizer.param_groups:
        group["lr"] = cfg.learning_rate * (0.1 if dropped else 1.0)
    run.optimizer.step()

    if slots is not None:
        run.pool[slots] = final.detach()
    return value


def save_state(cfg: TrainConfig, run: Run) -> None:
    """Write to a side file first, so stopping halfway keeps the previous state."""
    path = cfg.run_dir / "state.pt"
    state = {
        "config": cfg.model_dump_json(),
        "model": run.model.state_dict(),
        "optimizer": run.optimizer.state_dict(),
        "pool": run.pool.cpu(),
        "rng": json.dumps(run.rng.bit_generator.state),
        "fire": run.fire.get_state(),
        "losses": run.losses,
        "seconds": run.seconds,
    }
    torch.save(state, path.with_suffix(".tmp"))
    os.replace(path.with_suffix(".tmp"), path)


def load_state(cfg: TrainConfig, run: Run) -> None:
    path = cfg.run_dir / "state.pt"
    if not path.is_file():
        raise FileNotFoundError(f"nothing to resume: {path} does not exist")
    state = torch.load(path, map_location="cpu", weights_only=True)
    changed = {
        key
        for key, value in json.loads(cfg.model_dump_json()).items()
        if json.loads(state["config"]).get(key) != value
    } - {"iterations", "save_every", "device", "runs_dir"}
    if changed:
        raise ValueError(f"{path} was made with different settings: {sorted(changed)}")
    run.model.load_state_dict(state["model"])
    run.optimizer.load_state_dict(state["optimizer"])
    run.pool = state["pool"].to(run.pool.device)
    run.rng.bit_generator.state = json.loads(state["rng"])
    run.fire.set_state(state["fire"])
    run.losses, run.seconds = state["losses"], state["seconds"]


def write_results(cfg: TrainConfig, run: Run) -> None:
    from cellauto.nca.animate import growth_gif
    from cellauto.nca.numpy_model import NumpyNCA

    arrays = run.model.arrays()
    np.savez(cfg.run_dir / "model.npz", **arrays)
    growth_gif(
        NumpyNCA(**arrays, config=cfg.nca),
        cfg.run_dir / "growth.gif",
        grid_size=cfg.image_size,
        padding=cfg.padding,
        seed=cfg.seed,
    )
    with open(cfg.run_dir / "losses.csv", "w", newline="", encoding="utf-8") as f:
        rows = csv.writer(f)
        rows.writerow(["iteration", "loss"])
        rows.writerows(enumerate(run.losses))
    summary: dict[str, Any] = {
        "config": cfg.model_dump(),
        "iterations_done": len(run.losses),
        "mean_loss_last_100": float(np.mean(run.losses[-100:])),
        "seconds": round(run.seconds, 1),
        "device": str(run.pool.device),
        "torch": torch.__version__,
        "python": platform.python_version(),
    }
    (cfg.run_dir / "run.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def train(cfg: TrainConfig, *, resume: bool = False) -> Path:
    """Train until ``cfg.iterations`` iterations are done; return the run's folder."""
    device = pick_device(cfg.device)
    target_image = pad(load_target(cfg.target_path, cfg.image_size), cfg.padding)
    target = torch.from_numpy(target_image)[None].to(device)
    seed_state = torch.from_numpy(make_seed(cfg.image_size, cfg.n_channels, cfg.padding))
    seed_state = seed_state[None].to(device)

    run = start_run(cfg, seed_state)
    if resume:
        load_state(cfg, run)
    elif (cfg.run_dir / "state.pt").is_file():
        raise FileExistsError(f"{cfg.run_dir} already holds a run; resume it or remove it")
    cfg.run_dir.mkdir(parents=True, exist_ok=True)

    clock = time.monotonic()
    while len(run.losses) < cfg.iterations:
        run.losses.append(train_step(cfg, run, seed_state, target))
        done = len(run.losses)
        if done % cfg.save_every == 0 or done == cfg.iterations:
            now = time.monotonic()
            run.seconds, clock = run.seconds + now - clock, now
            save_state(cfg, run)
            recent = float(np.mean(run.losses[-cfg.save_every :]))
            print(
                f"{cfg.run_id} {done}/{cfg.iterations} loss {recent:.5f} {run.seconds:.0f}s",
                flush=True,
            )
    write_results(cfg, run)
    return cfg.run_dir


def publish(cfg: TrainConfig, root: Path) -> str:
    """Copy a finished run into ``models/nca`` and the manifest; return its model id."""
    summary = json.loads((cfg.run_dir / "run.json").read_text(encoding="utf-8"))
    weights = Path("models/nca") / f"{cfg.run_id}.npz"
    animation = Path("assets/nca/animations") / f"{cfg.run_id}.gif"
    shutil.copyfile(cfg.run_dir / "model.npz", root / weights)
    shutil.copyfile(cfg.run_dir / "growth.gif", root / animation)
    entry = {
        "id": cfg.run_id,
        "target": Path(cfg.target_path).stem,
        "target_image": Path(cfg.target_path).as_posix(),
        "loss": cfg.loss,
        "filter": cfg.filter,
        "regime": cfg.regime,
        "seed": cfg.seed,
        "trained_with_damage": cfg.regime == "regenerating",
        "n_channels": cfg.n_channels,
        "hidden_channels": cfg.hidden_channels,
        "fire_rate": cfg.fire_rate,
        "grid_size": cfg.image_size,
        "padding": cfg.padding,
        "weights": weights.as_posix(),
        "torch_checkpoint": None,
        "animation": animation.as_posix(),
        "provenance": (
            f"trained with cellauto nca train ({cfg.regime}, seed {cfg.seed}, "
            f"{summary['iterations_done']} iterations, lr {cfg.learning_rate}, "
            f"batch {cfg.batch_size}, pool {cfg.pool_size})"
        ),
    }
    upsert_manifest_entry(root / "models/nca/manifest.json", entry)
    return cfg.run_id
