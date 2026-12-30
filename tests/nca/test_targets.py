"""Our own target drawings match the script that makes them and suit a growing CA."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from cellauto.nca.checkpoints import find_repo_root

ROOT = find_repo_root(Path(__file__))
spec = importlib.util.spec_from_file_location("draw_targets", ROOT / "scripts/draw_targets.py")
assert spec is not None and spec.loader is not None
draw_targets = importlib.util.module_from_spec(spec)
spec.loader.exec_module(draw_targets)


@pytest.mark.parametrize("name", sorted(draw_targets.TARGETS))
def test_target(name: str) -> None:
    with Image.open(ROOT / f"assets/nca/targets/{name}.png") as image:
        committed = np.asarray(image.convert("RGBA")).astype(int)
    # Pillow versions may round differently.
    assert np.abs(committed - np.asarray(draw_targets.render(name)).astype(int)).max() <= 4
    alpha = committed[..., 3]
    middle = draw_targets.SIZE // 2
    assert alpha[middle, middle] == 255  # the seed cell belongs to the shape
    assert 0.2 < (alpha > 25).mean() < 0.6
    assert alpha[0].max() == alpha[-1].max() == alpha[:, 0].max() == alpha[:, -1].max() == 0
