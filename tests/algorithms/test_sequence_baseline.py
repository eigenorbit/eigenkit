"""Tests for `sequence_baseline`, the LSTM and transformer of a given size."""

from __future__ import annotations

import numpy as np
import pytest


torch = pytest.importorskip("torch")

from eigenkit.torch.estimators import sequence_baseline  # noqa: E402


def _n_parameters(model):
    return sum(p.numel() for p in model.estimator.model.parameters())


# The parameter count of each size, from the layer shapes: an LSTM layer of h units on
# one input with its linear head has 4h^2 + 13h + 1; the transformer of width d = 2s,
# two encoder layers of 12d^2 + 13d, the embedding (2d) and the head (d + 1), has
# 96s^2 + 58s + 1. At 10,000 the nearest LSTM lies below the budget and the nearest
# transformer above it.
COUNTS = {
    "lstm": lambda h: 4 * h * h + 13 * h + 1,
    "transformer": lambda s: 96 * s * s + 58 * s + 1,
}


@pytest.mark.parametrize("kind", COUNTS)
def test_sequence_baseline_has_the_parameter_count_nearest_to_the_budget(kind):
    count = COUNTS[kind]
    nearest = min(range(1, 200), key=lambda size: abs(count(size) - 10_000))
    model = sequence_baseline(kind, 10_000, window=12)
    assert _n_parameters(model) == count(nearest)


def test_sequence_baseline_predicts_one_value_per_complete_window():
    X = np.c_[np.sin(np.arange(60) / 4), np.cos(np.arange(60) / 4)]
    model = sequence_baseline(
        "lstm",
        1_000,
        window=5,
        in_features=2,
        epochs=1,
        batch_size=16,
        show_progress=False,
    )
    model.fit(X[:40], X[:40, 0])
    predictions = model.predict(X[:50])
    assert predictions.shape == (46,)


def test_transformer_draws_other_attention_weights_for_another_random_state():
    series = np.sin(np.arange(30) / 4)
    weights = []
    for random_state in (0, 1):
        torch.manual_seed(123)  # the same weights at construction
        model = sequence_baseline(
            "transformer",
            1_000,
            window=5,
            random_state=random_state,
            lr=0.0,
            epochs=1,
            show_progress=False,
        )
        model.fit(series[:, None], series)
        attention = model.estimator.model_.encoder.layers[0].self_attn
        weights.append(attention.in_proj_weight.detach().clone())
    assert not np.array_equal(weights[0].numpy(), weights[1].numpy())


@pytest.mark.parametrize(
    "arguments, message",
    [
        ({"kind": "gru", "n_parameters": 1_000, "window": 5}, "kind must be"),
        ({"kind": "lstm", "n_parameters": 0, "window": 5}, "must be positive"),
    ],
    ids=["kind", "n_parameters"],
)
def test_sequence_baseline_rejects_invalid_arguments(arguments, message):
    with pytest.raises(ValueError, match=message):
        sequence_baseline(**arguments)
