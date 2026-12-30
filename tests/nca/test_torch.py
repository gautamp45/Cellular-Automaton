import dataclasses
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
yaml = pytest.importorskip("yaml")

from pydantic import ValidationError  # noqa: E402

from cellauto.nca.checkpoints import find_repo_root, load_manifest, load_model  # noqa: E402
from cellauto.nca.image import make_seed  # noqa: E402
from cellauto.nca.spec import FILTERS, NCAConfig, perception_kernels  # noqa: E402
from cellauto.nca.training import train as training  # noqa: E402
from cellauto.nca.training.model import GrowingNCA  # noqa: E402
from cellauto.nca.training.train import TrainConfig, publish, sample_losses, train  # noqa: E402

pytestmark = pytest.mark.torch

ROOT = find_repo_root(Path(__file__))
MANIFEST = load_manifest(ROOT)
TINY = {"image_size": 16, "padding": 2, "iterations": 4, "pool_size": 6, "batch_size": 4,
        "min_steps": 3, "max_steps": 5, "save_every": 2, "device": "cpu"}  # fmt: skip


def tiny(tmp_path: Path, **changes) -> TrainConfig:
    target = str(ROOT / "assets/nca/targets/leaf.png")
    settings = {"id": "tiny", "target_path": target, "runs_dir": str(tmp_path), **TINY, **changes}
    return TrainConfig(**settings)


def weights(run_dir: Path) -> dict[str, np.ndarray]:
    with np.load(run_dir / "model.npz") as z:
        return {k: z[k] for k in z.files}


# --- the model -------------------------------------------------------------------------------


@pytest.mark.parametrize("entry", MANIFEST, ids=[m["id"] for m in MANIFEST])
def test_every_published_model_gives_the_same_states_as_numpy(entry: dict) -> None:
    numpy_model = load_model(entry["id"], ROOT)
    config = dataclasses.replace(numpy_model.config, fire_rate=1.0)
    model = GrowingNCA.from_npz(ROOT / entry["weights"], config)
    state = make_seed(entry["grid_size"], entry["n_channels"], entry["padding"])
    with torch.no_grad():
        grown = model(torch.from_numpy(state)[None], steps=10)[0].numpy()
    for _ in range(10):
        state = numpy_model.step(state, fire_rate=1.0)
    assert np.allclose(grown, state, atol=1e-4)


@pytest.mark.parametrize("name", sorted(FILTERS))
def test_perception_puts_filter_k_of_channel_c_at_3c_plus_k(name: str) -> None:
    kernels = GrowingNCA(NCAConfig(n_channels=5, filter=name)).kernels
    assert kernels.shape == (15, 1, 3, 3)
    for channel in range(5):
        block = kernels[3 * channel : 3 * channel + 3, 0].numpy()
        assert np.array_equal(block, perception_kernels(name))


def test_an_untrained_model_changes_nothing() -> None:
    state = torch.from_numpy(make_seed(16))[None]
    assert torch.equal(GrowingNCA()(state, steps=5), state)


def test_the_fire_rate_is_the_share_of_cells_that_update() -> None:
    model = GrowingNCA(NCAConfig(fire_rate=0.3))
    with torch.no_grad():
        model.b1.fill_(1.0)
        model.w1.zero_()
        model.w2.fill_(0.01)
    state = torch.ones(1, 16, 100, 100)
    changed = (model(state, 1, torch.Generator().manual_seed(0)) != state).any(dim=1)
    assert changed.float().mean().item() == pytest.approx(0.3, abs=0.02)
    again = (model(state, 1, torch.Generator().manual_seed(0)) != state).any(dim=1)
    assert torch.equal(changed, again)


def test_npz_round_trip(tmp_path: Path) -> None:
    model = GrowingNCA(NCAConfig(hidden_channels=20))
    np.savez(tmp_path / "m.npz", **model.arrays())
    loaded = GrowingNCA.from_npz(tmp_path / "m.npz", model.config)
    assert all(np.array_equal(a, loaded.arrays()[k]) for k, a in model.arrays().items())


# --- batches and losses ------------------------------------------------------------------------


def test_losses_only_look_at_rgba() -> None:
    state = torch.zeros(2, 16, 3, 3)
    state[1, :4] = 0.5
    state[:, 4:] = 9.0
    target = torch.zeros(1, 4, 3, 3)
    assert sample_losses(state, target, "l2").tolist() == [0.0, 0.25]
    assert sample_losses(state, target, "l1").tolist() == [0.0, 0.5]


def _pool_batch(tmp_path: Path, regime: str):
    """A pool whose slot i holds states with error growing in i; every cell is alive."""
    cfg = tiny(tmp_path, regime=regime, batch_size=6, damaged_per_batch=2)
    seed = torch.from_numpy(make_seed(16, 16, 2))[None]
    run = training.start_run(cfg, seed)
    run.pool = torch.stack([torch.full((16, 20, 20), 1.0 + i) for i in range(6)])
    batch, slots = training.draw_batch(cfg, run, seed, torch.ones(1, 4, 20, 20))
    return batch, slots, seed


def test_the_worst_sample_restarts_from_the_seed(tmp_path: Path) -> None:
    batch, slots, seed = _pool_batch(tmp_path, "persistent")
    assert slots.tolist() == [5, 4, 3, 2, 1, 0]  # worst first
    assert torch.equal(batch[0], seed[0])
    assert all((batch[i] == 1.0 + s).all() for i, s in enumerate(slots.tolist()) if i)


def test_only_the_best_samples_are_damaged(tmp_path: Path) -> None:
    batch, _, seed = _pool_batch(tmp_path, "regenerating")
    holes = [(batch[i] == 0).any().item() for i in range(1, 6)]
    assert holes == [False, False, False, True, True]
    assert torch.equal(batch[0], seed[0])


def test_growing_always_starts_from_the_seed(tmp_path: Path) -> None:
    cfg = tiny(tmp_path, regime="growing")
    seed = torch.from_numpy(make_seed(16, 16, 2))[None]
    run = training.start_run(cfg, seed)
    batch, slots = training.draw_batch(cfg, run, seed, torch.zeros(1, 4, 20, 20))
    assert slots is None and all(torch.equal(b, seed[0]) for b in batch)


# --- runs ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("regime", ["growing", "persistent", "regenerating"])
def test_a_run_writes_its_results(tmp_path: Path, regime: str) -> None:
    folder = train(tiny(tmp_path, regime=regime, seed=3))
    assert folder == tmp_path / "tiny-s3"
    assert weights(folder)["w1"].shape == (128, 48)
    assert np.any(weights(folder)["w2"] != 0)  # it moved away from its zero start
    assert len((folder / "losses.csv").read_text().splitlines()) == 5
    assert json.loads((folder / "run.json").read_text())["iterations_done"] == 4
    assert (folder / "growth.gif").is_file()


def test_the_seed_decides_the_run(tmp_path: Path) -> None:
    a, b, c = (
        weights(train(tiny(tmp_path / name, seed=seed)))
        for name, seed in (("a", 5), ("b", 5), ("c", 6))
    )
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert any(not np.array_equal(a[k], c[k]) for k in a)


def test_a_stopped_run_resumes_exactly(tmp_path: Path) -> None:
    whole = train(tiny(tmp_path / "whole", lr_drop_at=3))
    train(tiny(tmp_path / "parts", lr_drop_at=3, iterations=2))
    parts = train(tiny(tmp_path / "parts", lr_drop_at=3), resume=True)
    assert all(np.array_equal(a, weights(parts)[k]) for k, a in weights(whole).items())
    assert (whole / "losses.csv").read_text() == (parts / "losses.csv").read_text()


def test_a_run_is_not_overwritten_or_resumed_with_other_settings(tmp_path: Path) -> None:
    train(tiny(tmp_path))
    with pytest.raises(FileExistsError):
        train(tiny(tmp_path))
    with pytest.raises(ValueError, match="learning_rate"):
        train(tiny(tmp_path, learning_rate=0.5), resume=True)
    with pytest.raises(FileNotFoundError):
        train(tiny(tmp_path, seed=9), resume=True)


def test_a_few_iterations_reduce_the_loss(tmp_path: Path) -> None:
    cfg = tiny(tmp_path, regime="growing", iterations=40, max_steps=12, min_steps=12, save_every=40)
    train(cfg)
    rows = (cfg.run_dir / "losses.csv").read_text().splitlines()[1:]
    losses = [float(row.split(",")[1]) for row in rows]
    assert np.mean(losses[-5:]) < 0.9 * np.mean(losses[:5])


def test_publish_adds_a_model_that_the_package_can_load(tmp_path: Path) -> None:
    for folder in ("models/nca", "assets/nca/animations"):
        (tmp_path / folder).mkdir(parents=True)
    shutil.copy(ROOT / "models/nca/manifest.json", tmp_path / "models/nca/manifest.json")
    cfg = tiny(tmp_path / "runs")
    train(cfg)
    assert publish(cfg, tmp_path) == "tiny-s0"
    entry = next(m for m in load_manifest(tmp_path) if m["id"] == "tiny-s0")
    assert entry["regime"] == "regenerating" and entry["trained_with_damage"] is True
    assert (tmp_path / entry["animation"]).is_file()
    assert np.array_equal(load_model("tiny-s0", tmp_path).w1, weights(cfg.run_dir)["w1"])


# --- configs --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path", sorted((ROOT / "configs/nca").glob("*.yaml")), ids=lambda p: p.stem
)
def test_committed_configs_are_valid(path: Path) -> None:
    cfg = TrainConfig(**yaml.safe_load(path.read_text(encoding="utf-8")))
    assert cfg.id == path.stem
    assert (ROOT / cfg.target_path).is_file()


@pytest.mark.parametrize(
    "bad",
    [{"bogus": 1}, {"loss": "mse"}, {"filter": "blur"}, {"batch_size": 7}, {"min_steps": 6},
     {"id": "../escape"}, {"fire_rate": 0.0}],
    ids=lambda b: next(iter(b)),
)  # fmt: skip
def test_bad_configs_are_refused(tmp_path: Path, bad: dict) -> None:
    with pytest.raises(ValidationError):
        tiny(tmp_path, **bad)
