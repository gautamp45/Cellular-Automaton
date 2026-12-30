from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cellauto.contract.models import LearnabilityResults  # noqa: E402
from cellauto.engines.lifelike import random_grid, step  # noqa: E402
from cellauto.learnability import experiment as E  # noqa: E402
from cellauto.learnability import models as M  # noqa: E402

pytestmark = pytest.mark.torch

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "experiments" / "learnability.yaml"


def _forward(net: M.LifeNet, boards: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return net(torch.from_numpy(boards.astype(np.float32))[:, None])[:, 0].numpy()


def test_config_file_is_the_documented_protocol() -> None:
    p = E.load_protocol(CONFIG)
    assert replace(p, widths=tuple(p.widths), noise_sigmas=tuple(p.noise_sigmas)) == E.Protocol()


def test_compiled_net_plays_life_exactly_on_1000_boards() -> None:
    net = M.LifeNet(4)
    M.plant_life(net, alpha=10.0)
    assert net.conv.bias.tolist() == [-2.0, -2.5, -3.5, -4.0]
    assert net.readout.weight.flatten().tolist() == [20.0, -20.0, -20.0, 20.0]
    assert net.readout.bias.item() == -5.0
    boards = E.random_boards(np.random.default_rng(12345), 1000, E.Protocol())
    expected = np.stack([step(b, M.LIFE, "wrap") for b in boards])
    logits = _forward(net, boards)
    assert np.array_equal(logits > 0, expected == 1)
    assert np.allclose(logits, np.where(expected, 5.0, -5.0), atol=1e-4)


def test_two_units_are_enough_when_only_the_sign_counts() -> None:
    """|v - 3| < 3/4 is Life, and |v - 3| is two ReLUs: the compiled 4 units are not minimal."""
    net = M.LifeNet(2)
    kernel = torch.ones(3, 3)
    kernel[1, 1] = 0.5
    with torch.no_grad():
        net.conv.weight[:] = torch.stack([kernel, -kernel])[:, None]
        net.conv.bias[:] = torch.tensor([-3.0, 3.0])
        net.readout.weight[:] = -1.0
        net.readout.bias[:] = 0.75
        logits = M.neighbourhood_logits(net, torch.from_numpy(M.all_neighbourhoods()))
    assert np.array_equal(logits.numpy() > 0, M.life_labels() == 1)


def test_neighbourhood_form_equals_the_convolution() -> None:
    """Same logits, loss and gradients on real boards; the labels are the engine's."""
    torch.manual_seed(0)
    net = M.LifeNet(6)
    p = E.Protocol()
    boards = E.random_boards(np.random.default_rng(1), 16, p)
    codes = M.neighbourhood_codes(boards)
    target = np.stack([step(b, M.LIFE, "wrap") for b in boards]).astype(np.float32)
    assert np.array_equal(M.life_labels()[codes], target)

    full = net(torch.from_numpy(boards.astype(np.float32))[:, None])[:, 0]
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    loss = bce(full, torch.from_numpy(target))
    grads = torch.autograd.grad(loss, list(net.parameters()))

    logits = M.neighbourhood_logits(net, torch.from_numpy(M.all_neighbourhoods()))
    assert np.allclose(logits.detach().numpy()[codes], full.detach().numpy(), atol=1e-5)
    share = torch.from_numpy(E.neighbourhood_counts(boards) / codes.size).float()
    fast = (share * bce(logits, torch.from_numpy(M.life_labels()), reduction="none")).sum()
    assert fast.item() == pytest.approx(loss.item(), rel=1e-5)
    for a, b in zip(torch.autograd.grad(fast, list(net.parameters())), grads, strict=True):
        assert torch.allclose(a, b, atol=1e-5)


def test_planting_keeps_the_other_channels() -> None:
    p = E.Protocol()
    plain = E.build_net(E.Condition("random", 32), 3, p)
    planted = E.build_net(E.Condition("planted", 32), 3, p)
    assert torch.equal(plain.conv.weight[4:], planted.conv.weight[4:])
    assert torch.equal(plain.readout.weight[:, 4:], planted.readout.weight[:, 4:])
    assert planted.conv.bias[:4].tolist() == [-2.0, -2.5, -3.5, -4.0]


def test_run_is_seeded_and_starts_from_the_solution_without_noise() -> None:
    p = replace(E.Protocol(), steps=20, heldout_boards=20, curve_points=5)
    held = E.heldout_counts(p)
    c = E.Condition("compiled_noise", 4, 0.0)
    a, b = E.train_one(c, 1, p, held), E.train_one(c, 1, p, held)
    assert a == b and len(a["curve"]) == 5
    assert a["first_success_step"] == 0 and a["start_accuracy"] == 1.0
    other = E.train_one(E.Condition("random", 4), 2, p, held)
    assert other["curve"] != E.train_one(E.Condition("random", 4), 1, p, held)["curve"]


def test_quick_experiment_is_valid_and_resumes(tmp_path: Path) -> None:
    p = E.load_protocol(CONFIG, quick=True)
    assert (list(p.widths), p.seeds, p.steps) == ([4, 16], 3, 200)
    p = replace(p, noise_sigmas=(0.0, 1.0))
    first = E.run_experiment(p, tmp_path, workers=1, quick=True)
    results = LearnabilityResults.model_validate(first["results"])
    assert [c.width for c in results.by_width] == [4, 16]
    assert [c.sigma for c in results.compiled_init] == [0.0, 1.0]
    for c in [*results.by_width, *results.compiled_init, *results.planted_init]:
        assert c.ci_low <= c.success_rate <= c.ci_high
        assert c.n_exact <= c.n_success <= c.n_reached
        assert len(c.loss_curve.median) == len(results.curve_steps) == 100
    again = E.run_experiment(p, tmp_path, workers=1, quick=True)
    assert again["meta"]["resumed_runs"] == 15
    assert again["results"] == first["results"] and again["runs"] == first["runs"]


def test_random_grid_codes_match_a_loop() -> None:
    g = random_grid(7, 9, 0.5, seed=4)
    codes = M.neighbourhood_codes(g[None])[0]
    for r in range(7):
        for c in range(9):
            bits = [g[(r + i - 1) % 7, (c + j - 1) % 9] for i in range(3) for j in range(3)]
            assert codes[r, c] == sum(int(b) << k for k, b in enumerate(bits))
