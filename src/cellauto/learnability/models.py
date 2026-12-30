"""The one-step network ``Conv3x3(1 -> h) -> ReLU -> Conv1x1(h -> 1)`` and its exact Life weights.

A one-step network only ever sees 3x3 neighbourhoods, and there are 2^9 = 512 of them, so its
behaviour on every possible grid is fixed by 512 logits (:func:`neighbourhood_logits`).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from cellauto.engines.lifelike import LifeRule
from cellauto.inference.relu_compiler import compile_rule

LIFE = LifeRule.parse("B3/S23")


class LifeNet(nn.Module):
    """Outputs a logit per cell; a cell is predicted alive when its logit is above 0."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, width, 3, padding=1, padding_mode="circular")
        self.readout = nn.Conv2d(width, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x``: (B, 1, H, W) with 0/1 cells."""
        return self.readout(torch.relu(self.conv(x)))


def plant_life(net: LifeNet, alpha: float) -> None:
    """Overwrite the first channels (and the readout bias) with the compiled Life network.

    The compiler's readout is exactly 0 or 1; scaling it to ``alpha * (out - 1/2)`` turns it into
    a logit with the right sign. Channels beyond the compiled ones keep their weights.
    """
    compiled = compile_rule(LIFE)
    h = compiled.hidden_units
    kernel = torch.ones(3, 3)
    kernel[1, 1] = compiled.centre_weight
    with torch.no_grad():
        net.conv.weight[:h] = kernel
        net.conv.bias[:h] = torch.as_tensor(compiled.biases, dtype=torch.float32)
        net.readout.weight[0, :h, 0, 0] = torch.as_tensor(
            alpha * compiled.out_weights, dtype=torch.float32
        )
        net.readout.bias[0] = alpha * (compiled.out_bias - 0.5)


def add_noise(net: LifeNet, sigma: float, gen: torch.Generator) -> None:
    """Add Gaussian noise to every weight and bias."""
    with torch.no_grad():
        for p in net.parameters():
            p += sigma * torch.randn(p.shape, generator=gen)


# --- the 512 neighbourhoods --------------------------------------------------------------------


def neighbourhood_codes(boards: np.ndarray) -> np.ndarray:
    """9-bit code of each cell's 3x3 neighbourhood on a torus; ``boards`` is (B, H, W) of 0/1.

    Bit ``3 * i + j`` is the cell that kernel entry ``(i, j)`` multiplies.
    """
    x = boards.astype(np.uint16)
    row = np.roll(x, 1, axis=-1) | (x << 1) | (np.roll(x, -1, axis=-1) << 2)
    return np.roll(row, 1, axis=-2) | (row << 3) | (np.roll(row, -1, axis=-2) << 6)


def all_neighbourhoods() -> np.ndarray:
    """(512, 9) float32 array: row ``c`` holds the bits of code ``c``."""
    return ((np.arange(512)[:, None] >> np.arange(9)) & 1).astype(np.float32)


def life_labels() -> np.ndarray:
    """Next state of the centre cell under Life for each of the 512 neighbourhoods."""
    bits = all_neighbourhoods().astype(int)
    centre = bits[:, 4]
    return LIFE.table()[centre, bits.sum(axis=1) - centre].astype(np.float32)


def neighbourhood_logits(net: LifeNet, patches: torch.Tensor) -> torch.Tensor:
    """The network's logit for each row of ``patches`` (N, 9); equals ``forward`` cell by cell."""
    hidden = torch.relu(patches @ net.conv.weight.flatten(1).T + net.conv.bias)
    return hidden @ net.readout.weight.flatten() + net.readout.bias
