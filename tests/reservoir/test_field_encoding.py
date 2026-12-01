"""Tests for `FieldEncoding`: the closed form, the Trotter error, the qubit map."""

from __future__ import annotations

import itertools
from functools import reduce

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.stats import norm

from eigenkit.core.blocks import assemble
from eigenkit.core.circuit import Circuit
from eigenkit.core.ir import collect_input_dependencies
from eigenkit.core.observables import from_string
from eigenkit.reservoir import FieldEncoding


PAULI = {
    "I": np.eye(2),
    "X": np.array([[0, 1], [1, 0]]),
    "Y": np.array([[0, -1j], [1j, 0]]),
    "Z": np.diag([1.0, -1.0]),
}


def unitary(block, x) -> np.ndarray:
    """The dense unitary of a block at the input `x`, qubit 0 the top bit."""
    spec = assemble([block])
    d = 2**spec.n_qubits
    inputs = np.tile(np.asarray(x, dtype=np.float64), (d, 1))
    states = Circuit(spec, None, "numpy").statevector(
        np.zeros(0), inputs, initial_state=np.eye(d)
    )
    return np.asarray(states).T


def term(n: int, letters: dict[int, str]) -> np.ndarray:
    return reduce(np.kron, [PAULI[letters.get(q, "I")] for q in range(n)])


def test_one_qubit_field_rotates_about_its_axis():
    weight, time = 0.8, 1.5
    block = FieldEncoding(
        {"Z": 0.0}, time=time, n_qubits=1, steps=4, axis="Y", weights=weight
    ).sample()
    circuit = Circuit(assemble([block]), [from_string(f"{p}0") for p in "XYZ"], "numpy")
    x = np.array([-0.4, 0.3, 1.1])
    values = circuit(np.zeros(0), x[:, None])
    expected = []
    for xi in x:
        psi = expm(-1j * time * weight * xi * PAULI["Y"]) @ np.array([1.0, 0.0])
        expected.append([(psi.conj() @ PAULI[p] @ psi).real for p in "XYZ"])
    np.testing.assert_allclose(values, expected, atol=1e-12)


@pytest.mark.parametrize("order, rate, bound", [(1, 1, 5e-2), (2, 2, 2e-3)])
def test_trotter_error_falls_as_the_order_says(order, rate, bound):
    n, time, x, random_state = 3, 2.0, 0.7, 0
    terms = {"ZZ": (-0.5, 0.5), "X": -1.0}
    rng = np.random.default_rng(random_state)
    couplings = rng.uniform(-0.5, 0.5, size=3)
    weights = rng.uniform(0.5, 1.5, size=n)
    H = sum(
        c * term(n, {i: "Z", j: "Z"})
        for c, (i, j) in zip(couplings, itertools.combinations(range(n), 2))
    )
    H = H - sum(term(n, {q: "X"}) for q in range(n))
    H = H + sum(x * w * term(n, {q: "Z"}) for q, w in enumerate(weights))
    exact = expm(-1j * time * H)

    def error(steps):
        family = FieldEncoding(
            terms, time, n, steps, order=order, copies=n, weights=(0.5, 1.5)
        )
        return np.linalg.norm(unitary(family.sample(random_state), [x]) - exact, 2)

    err_32, err_64 = error(32), error(64)
    assert err_64 < bound
    assert np.log2(err_32 / err_64) == pytest.approx(rate, abs=0.1)


def test_inputs_are_written_on_the_qubits_of_their_copies():
    block = FieldEncoding(
        {"ZZ": 0.5}, time=1.0, n_qubits=6, steps=2, in_features=2, copies=2
    ).sample()
    spec = assemble([block])
    readers: dict[int, set[int]] = {}
    for gate in spec.gates:
        for parameter in gate.params:
            for index in collect_input_dependencies(parameter):
                for q in gate.qubits:
                    readers.setdefault(q, set()).add(index)
    assert readers == {0: {0}, 1: {0}, 2: {1}, 3: {1}}
    assert (spec.n_inputs, spec.n_weights) == (2, 0)


def test_families_built_from_equal_arguments_compare_equal():
    field = lambda terms, weights: FieldEncoding(terms, 1.0, 3, 2, weights=weights)
    terms = {"ZZ": norm(0.0, 0.5), "X": -1.0}
    assert field(terms, norm(1.0, 0.1)) == field(dict(terms), norm(1.0, 0.1))
    # The order of the terms sets the order of the draws.
    assert field(terms, 1.0) != field({"X": -1.0, "ZZ": norm(0.0, 0.5)}, 1.0)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(in_features=2, copies=2, n_qubits=3), "qubits read an input"),
        (dict(in_features=0), "in_features and copies"),
        (dict(steps=0), "steps"),
        (dict(axis="W"), "axis"),
        (dict(order=3), "order"),
        (dict(weights="a"), "weights"),
        (dict(terms={"ZI": 1.0}), "a key must be one or two of X, Y, Z"),
    ],
    ids=[
        "too-many-field-qubits",
        "no-inputs",
        "no-steps",
        "axis",
        "order",
        "weights",
        "term",
    ],
)
def test_invalid_arguments_raise(kwargs, message):
    arguments = dict(terms={"ZZ": 0.5}, time=1.0, n_qubits=4, steps=2) | kwargs
    with pytest.raises(ValueError, match=message):
        FieldEncoding(**arguments)
