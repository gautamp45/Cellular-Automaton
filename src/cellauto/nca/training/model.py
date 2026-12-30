"""The trainable twin of :class:`cellauto.nca.numpy_model.NumpyNCA`.

The parameters are the three arrays of the ``.npz`` format (``w1``, ``b1``, ``w2``), so a trained
model needs no conversion before the numpy and browser versions can run it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from cellauto.nca.spec import ALIVE_THRESHOLD, ALPHA_CHANNEL, NCAConfig, perception_kernels


def living(state: torch.Tensor) -> torch.Tensor:
    """``(N, 1, H, W)`` bool: some cell in the 3x3 neighbourhood has alpha above the threshold."""
    alpha = state[:, ALPHA_CHANNEL, None]
    return F.max_pool2d(alpha, 3, stride=1, padding=1) > ALIVE_THRESHOLD


class GrowingNCA(nn.Module):
    kernels: torch.Tensor

    def __init__(self, config: NCAConfig | None = None) -> None:
        super().__init__()
        self.config = config or NCAConfig()
        channels, hidden = self.config.n_channels, self.config.hidden_channels
        self.w1 = nn.Parameter(torch.empty(hidden, 3 * channels))
        self.b1 = nn.Parameter(torch.zeros(hidden))
        # Zero output weights: an untrained CA leaves its state alone, which keeps the first
        # iterations stable.
        self.w2 = nn.Parameter(torch.zeros(channels, hidden))
        nn.init.xavier_uniform_(self.w1)
        # One (identity, dx, dy) triple per channel, so output 3c + k is filter k on channel c.
        triple = torch.from_numpy(perception_kernels(self.config.filter))
        self.register_buffer("kernels", triple.repeat(channels, 1, 1)[:, None], persistent=False)

    def step(self, state: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        """One asynchronous update of a ``(N, C, H, W)`` batch."""
        n, channels, height, width = state.shape
        seen = F.conv2d(state, self.kernels, padding=1, groups=channels)
        features = F.relu(F.conv2d(seen, self.w1[:, :, None, None], self.b1))
        change = F.conv2d(features, self.w2[:, :, None, None])
        draw = torch.rand((n, 1, height, width), device=state.device, generator=generator)
        updated = state + change * (draw <= self.config.fire_rate)
        return updated * (living(state) & living(updated))

    def forward(
        self, state: torch.Tensor, steps: int = 1, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        for _ in range(steps):
            state = self.step(state, generator)
        return state

    def arrays(self) -> dict[str, np.ndarray]:
        """``w1 (hidden, 3C)``, ``b1 (hidden,)``, ``w2 (C, hidden)`` as float32."""
        return {
            name: p.detach().cpu().numpy().astype(np.float32) for name, p in self.named_parameters()
        }

    @classmethod
    def from_npz(cls, path: str | Path, config: NCAConfig | None = None) -> GrowingNCA:
        model = cls(config)
        with np.load(path) as arrays:
            model.load_state_dict({name: torch.from_numpy(arrays[name]) for name in arrays.files})
        return model
