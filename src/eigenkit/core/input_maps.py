r"""The maps that turn an input into the value its `InputRef` reads.

A `CircuitSpec` can name a map for each input (`CircuitSpec.input_maps`).
`Circuit` applies the maps here to the inputs before the provider sees them, so a
provider only ever reads angles and needs no support for the maps.

`"population"`: \(\theta = 2 \arcsin \sqrt{s}\) for an input \(s \in [0, 1]\). After
`RY(theta)` on \(|0\rangle\), the qubit is \(\sqrt{1 - s}|0\rangle + \sqrt{s}|1\rangle\),
so \(s\) is the population of \(|1\rangle\). An input outside \([0, 1]\), which test
data scaled with the range of the training data can be, is clipped to it with a
warning, as a hardware input saturates. An input that is not finite raises a
`ValueError`.
"""

from __future__ import annotations

import warnings

import numpy as np

from .ir import CircuitSpec


def mapped_inputs(spec: CircuitSpec) -> np.ndarray:
    """Return the indices of the inputs of `spec` that have the population map.

    Args:
        spec (CircuitSpec): The circuit.

    Returns:
        The indices, in increasing order; empty when no input has a map.
    """
    return np.flatnonzero([m == "population" for m in spec.input_maps])


def check_population(values: np.ndarray) -> np.ndarray:
    r"""Return population inputs clipped to \([0, 1]\), with a warning if any was out.

    Args:
        values (np.ndarray): The inputs of a population encoding.

    Returns:
        `values`, or a clipped copy when one of them is outside \([0, 1]\).

    Raises:
        ValueError: If an input is not finite.
    """
    if not np.isfinite(values).all():
        raise ValueError("an input of a population encoding must be finite")
    if values.size and (values.min() < 0.0 or values.max() > 1.0):
        warnings.warn(
            "inputs of a population encoding outside [0, 1] were clipped to it",
            RuntimeWarning,
            stacklevel=4,
        )
        values = np.clip(values, 0.0, 1.0)
    return values


def apply_input_maps(spec: CircuitSpec, inputs: np.ndarray) -> np.ndarray:
    """Return `inputs` with every input map of `spec` applied, along the last axis.

    Args:
        spec (CircuitSpec): The circuit whose maps to apply.
        inputs (np.ndarray): The inputs, of shape `(..., n_inputs)`.

    Returns:
        The values the `InputRef`s of `spec` read: `inputs` itself when `spec` has
            no map, else a new array.
    """
    index = mapped_inputs(spec)
    if index.size == 0:
        return inputs
    out = np.array(inputs, dtype=np.float64)
    s = check_population(out[..., index])
    out[..., index] = 2.0 * np.arcsin(np.sqrt(s))
    return out


def input_map_derivative(spec: CircuitSpec, inputs: np.ndarray) -> np.ndarray:
    r"""Return the derivative of each mapped input with respect to the raw input.

    It is 1 for an input without a map, and \(1 / \sqrt{s (1 - s)}\) for a population
    input, infinite at \(s = 0\) and \(s = 1\) and 0 where `apply_input_maps` clips.

    Args:
        spec (CircuitSpec): The circuit whose maps to differentiate.
        inputs (np.ndarray): The raw inputs, of shape `(..., n_inputs)`.

    Returns:
        The derivatives, of the shape of `inputs`.
    """
    out = np.ones(np.shape(inputs), dtype=np.float64)
    index = mapped_inputs(spec)
    if index.size:
        s = np.asarray(inputs, dtype=np.float64)[..., index]
        inside = (s >= 0.0) & (s <= 1.0)
        with np.errstate(divide="ignore"):
            out[..., index] = np.where(
                inside, 1.0 / np.sqrt(np.clip(s * (1.0 - s), 0.0, None)), 0.0
            )
    return out
