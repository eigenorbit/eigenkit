"""Sequence models of a given size: an LSTM and a small transformer.

They are the classical neural baselines for time-series tasks, built so that their
number of trainable parameters is close to a chosen budget.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Literal

import torch
from torch import nn

from .generic import GenericRegressor
from .timeseries import QuantumTimeSeriesRegressor


class _LSTMNet(nn.Module):
    """One LSTM layer and a linear head on its last output."""

    def __init__(self, in_features: int, hidden: int):
        super().__init__()
        self.lstm = nn.LSTM(in_features, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.lstm(x)[0][:, -1])


class _TransformerNet(nn.Module):
    """Two encoder layers with two heads, sinusoidal positions and a linear head.

    The head reads the last position, so each output depends on the whole window.
    """

    def __init__(self, in_features: int, d_model: int):
        super().__init__()
        self.embed = nn.Linear(in_features, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model, 2, 4 * d_model, dropout=0.0, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, 1)

    def reset_parameters(self) -> None:
        # nn.MultiheadAttention names its initialiser `_reset_parameters`, so
        # `GenericRegressor` would otherwise keep the weights of construction.
        for module in self.modules():
            if isinstance(module, nn.MultiheadAttention):
                module._reset_parameters()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        steps, d_model = x.shape[1], self.embed.out_features
        options = {"device": x.device, "dtype": x.dtype}
        angle = torch.arange(steps, **options)[:, None] * torch.exp(
            torch.arange(0, d_model, 2, **options) * (-math.log(1e4) / d_model)
        )
        positions = torch.zeros(steps, d_model, **options)
        positions[:, 0::2] = torch.sin(angle)
        positions[:, 1::2] = torch.cos(angle)[:, : d_model // 2]
        return self.head(self.encoder(self.embed(x) + positions)[:, -1])


def _n_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def _nearest_size(build: Callable[[int], nn.Module], budget: int) -> int:
    """The size whose parameter count is nearest to `budget`, by binary search.

    The count grows with the size, so the search brackets the budget by doubling
    the size and then halves the bracket.
    """
    high = 1
    while _n_parameters(build(high)) < budget:
        high *= 2
    low = high // 2 + 1 if high > 1 else 1
    while low < high:
        middle = (low + high) // 2
        if _n_parameters(build(middle)) < budget:
            low = middle + 1
        else:
            high = middle
    below = max(low - 1, 1)
    return min((below, low), key=lambda size: abs(_n_parameters(build(size)) - budget))


def sequence_baseline(
    kind: Literal["lstm", "transformer"],
    n_parameters: int,
    window: int,
    in_features: int = 1,
    random_state: int | None = 42,
    **kwargs: Any,
) -> QuantumTimeSeriesRegressor:
    """An LSTM or a small transformer with about `n_parameters` trainable parameters
    (Bendi-Ouis et al., arXiv:2605.19758, Sect. 4), over windows of `window` rows.
    `predict` returns one value per complete window, for the rows `window - 1` on.

    Args:
        kind: `"lstm"` or `"transformer"`.
        n_parameters: The number of trainable parameters to approach, positive.
        window: The number of rows in each window, at least 1.
        in_features: The number of input features; the model has one output.
            Default: `1`.
        random_state: The seed of the weights and of the training. Default: `42`.
        **kwargs: Further arguments of
            [`GenericRegressor`][eigenkit.torch.estimators.GenericRegressor], such
            as `lr`, `epochs`, `batch_size` and `show_progress`.

    Returns:
        An unfitted
            [`QuantumTimeSeriesRegressor`][eigenkit.torch.estimators.QuantumTimeSeriesRegressor].

    Raises:
        ValueError: If `kind` is not `"lstm"` or `"transformer"`, or if
            `n_parameters`, `window` or `in_features` is not positive.

    Example:
        ```python
        import numpy as np
        from eigenkit.torch.estimators import sequence_baseline

        series = np.sin(np.arange(200) / 5)
        model = sequence_baseline(
            "lstm", n_parameters=1_000, window=12, epochs=5, show_progress=False
        )
        model.fit(series[:150, None], series[:150])
        predictions = model.predict(series[150:, None])  # 50 - 12 + 1 values
        ```
    """
    if kind not in ("lstm", "transformer"):
        raise ValueError(f"kind must be 'lstm' or 'transformer', got {kind!r}")
    if n_parameters < 1 or window < 1 or in_features < 1:
        raise ValueError("n_parameters, window and in_features must be positive")
    if kind == "lstm":

        def build(size: int) -> nn.Module:
            return _LSTMNet(in_features, size)

    else:

        def build(size: int) -> nn.Module:
            return _TransformerNet(in_features, 2 * size)

    module = build(_nearest_size(build, n_parameters))
    estimator = GenericRegressor(
        model=module,
        in_features=in_features,
        sequence_input=True,
        random_state=random_state,
        **kwargs,
    )
    return QuantumTimeSeriesRegressor(estimator, in_size=window, shift=0)
