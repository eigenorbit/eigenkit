"""The noise of a device on Aer's density matrix: `QiskitAerConfig(backend_instance=...)`.

The references are NumPy without the noise (the layout, the routing and the carried
state), and the fake device itself on shots (the noise and the readout errors). The
reservoir runs in one pass on both IBM's FakeFez and IQM's Garnet.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from eigenkit.configs import Encoding, NumpyConfig
from eigenkit.core.blocks import assemble
from eigenkit.core.circuit import Circuit
from eigenkit.core.observables import from_string
from eigenkit.reservoir import RandomHamiltonian, Rolling, measure_reservoir


pytest.importorskip("qiskit_aer")

TEXTS = ["Z0", "Z1", "Z2", "Z3", "X1", "Y2 Z0", "Z0 Z1 Z3"]


def _fez():
    pytest.importorskip("qiskit_ibm_runtime")
    from qiskit_ibm_runtime.fake_provider import FakeFez

    return FakeFez()


def _garnet():
    pytest.importorskip("iqm.qiskit_iqm")
    from iqm.qiskit_iqm.fake_backends.fake_garnet import IQMFakeGarnet

    return IQMFakeGarnet()


DEVICES = {"FakeFez": _fez, "IQMFakeGarnet": _garnet}
on_devices = pytest.mark.parametrize("make", DEVICES.values(), ids=DEVICES)


def _config(device, **kwargs):
    from eigenkit.configs import QiskitAerConfig

    return QiskitAerConfig(
        method="density_matrix", backend_instance=device, seed_transpiler=7, **kwargs
    )


@pytest.fixture(scope="module")
def spec():
    block = RandomHamiltonian.preset("ising_one_step", 4).sample(random_state=0)
    return assemble([Encoding(in_features=1), block])


@pytest.fixture
def quiet(monkeypatch):
    """The device path without any noise."""
    from qiskit_aer.noise import NoiseModel

    from eigenkit.core.backends import qiskit_aer_backend

    monkeypatch.setattr(qiskit_aer_backend, "_device_noise_model", lambda d: NoiseModel())


@on_devices
def test_without_noise_the_device_path_is_numpy(spec, make, quiet):
    # Any start state, placed on the initial qubits and read off the final ones.
    observables = [from_string(t) for t in TEXTS]
    circuit = Circuit(spec, observables, _config(make()))
    rng = np.random.default_rng(3)
    a = rng.normal(size=(2, 16, 16)) + 1j * rng.normal(size=(2, 16, 16))
    start = a @ a.conj().transpose(0, 2, 1)
    start /= np.trace(start, axis1=1, axis2=2)[:, None, None]
    rows = rng.uniform(-2, 2, (2, 1))
    expected = Circuit(spec, observables, NumpyConfig()).density_matrix(
        np.empty(0), rows, initial_state=start
    )
    got = circuit.density_matrix(np.empty(0), rows, initial_state=start)
    np.testing.assert_allclose(got, expected, atol=1e-10, rtol=0)

    # The reservoir, in one pass.
    sequences = rng.uniform(-1, 1, (2, 6, 1))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # a replay would warn
        features, _ = measure_reservoir(circuit, Rolling(), sequences, np.empty(0))
    reference, _ = measure_reservoir(
        Circuit(spec, observables, NumpyConfig()), Rolling(), sequences, np.empty(0)
    )
    np.testing.assert_allclose(features, reference, atol=1e-10, rtol=0)


@on_devices
def test_the_probabilities_match_the_device_on_shots(spec, make):
    # The same transpiled circuit, measured on the fake device: its noise and its
    # readout errors.
    from qiskit import ClassicalRegister

    device = make()
    circuit = Circuit(spec, [from_string("Z0")], _config(device))
    compiled = circuit.compiled
    row = np.array([0.8])
    measured = compiled.transpiled.assign_parameters(compiled._binding(np.empty(0), row))
    bits = ClassicalRegister(4)
    measured.add_register(bits)
    for i, q in enumerate(compiled.physical_qubits):
        measured.measure(q, bits[i])
    shots = 200_000
    counts = device.run(measured, shots=shots, seed_simulator=5).result().get_counts()
    empirical = np.zeros(16)
    for key, count in counts.items():
        empirical[int(key.replace(" ", "")[::-1], 2)] += count / shots  # qubit 0 first
    exact = circuit.compiled.probabilities(np.empty(0), row)
    sigma = np.sqrt(np.maximum(exact * (1 - exact), 1e-12) / shots)
    assert np.all(np.abs(empirical - exact) <= 4 * sigma + 1e-4)
    ideal = Circuit(spec, [from_string("Z0")], NumpyConfig()).compiled.probabilities(
        np.empty(0), row
    )
    assert np.max(np.abs(exact - ideal)) > 0.01  # the noise is there


@on_devices
def test_the_expectation_values_follow_the_probabilities(spec, make):
    # Z strings from the measured distribution equal the values with readout errors.
    observables = [from_string(t) for t in ("Z0", "Z1 Z2", "Z0 Z1 Z3")]
    circuit = Circuit(spec, observables, _config(make()))
    row = np.array([-0.4])
    p = circuit.compiled.probabilities(np.empty(0), row).reshape((2,) * 4)
    signs = 1 - 2 * np.indices((2,) * 4)
    expected = [
        np.sum(p * signs[0]),
        np.sum(p * signs[1] * signs[2]),
        np.sum(p * signs[0] * signs[1] * signs[3]),
    ]
    # probabilities() clips round-off below zero, which moves the values by ~1e-10.
    np.testing.assert_allclose(circuit(np.empty(0), row), expected, atol=1e-8, rtol=0)


def _exact_density(compiled, model, row):
    """The reduced state of the logical qubits, in the library's order, from the
    transpiled circuit and the device's full noise model, with qiskit.quantum_info:
    each instruction, then the Kraus operators of its error, on the physical qubits.
    """
    from qiskit.quantum_info import DensityMatrix, Kraus, Operator, partial_trace

    placed = compiled.transpiled.assign_parameters(compiled._binding(np.empty(0), row))
    n = compiled._n_qubits
    initial = list(placed.layout.initial_index_layout()[:n])
    final = list(placed.layout.final_index_layout())
    used = sorted(
        {placed.qubits.index(q) for i in placed.data for q in i.qubits}
        | set(initial)
        | set(final)
    )
    index = {q: i for i, q in enumerate(used)}
    rho = DensityMatrix.from_label("0" * len(used))
    for instruction in placed.data:
        name = instruction.operation.name
        if name in ("barrier", "measure"):
            continue
        physical = [placed.qubits.index(q) for q in instruction.qubits]
        qargs = [index[p] for p in physical]
        rho = rho.evolve(Operator(instruction.operation), qargs)
        error = model._local_quantum_errors.get(name, {}).get(tuple(physical))
        error = error or model._default_quantum_errors.get(name)
        if error is not None:
            rho = rho.evolve(Kraus(error), qargs)
    kept = [index[q] for q in final]
    reduced = partial_trace(rho, [i for i in range(len(used)) if i not in kept])
    # Qubit i of `reduced` is the i-th smallest of `kept`; axis 0 of the reshaped
    # tensor is its last qubit. Put logical qubit 0 first.
    order = sorted(kept)
    tensor = reduced.data.reshape((2,) * (2 * n))
    axis = {q: n - 1 - order.index(q) for q in kept}
    rows = [axis[kept[j]] for j in range(n)]
    return tensor.transpose(rows + [n + a for a in rows]).reshape(2**n, 2**n)


@on_devices
def test_the_density_is_the_exact_noisy_channel(make):
    # The device's channels preserve the trace to 1e-15, so the state must equal the
    # exact channel, not only have trace 1. Aer drops the terms of an error with
    # probability below 1e-10, which moved it by ~1e-8 on FakeFez.
    from eigenkit.core.backends.qiskit_aer_backend import _device_noise_model

    device = make()
    block = RandomHamiltonian.preset("ising", 4, steps=5).sample(random_state=0)
    spec = assemble([Encoding(in_features=1), block])
    circuit = Circuit(spec, [from_string("Z0")], _config(device))
    row = np.array([0.6])
    got = circuit.density_matrix(np.empty(0), row)
    expected = _exact_density(circuit.compiled, _device_noise_model(device), row)
    np.testing.assert_allclose(got, expected, atol=1e-12, rtol=0)


def test_the_carried_state_keeps_its_trace_on_a_long_series():
    # Aer dropped the error terms below 1e-10: with 20 Trotter steps on FakeFez
    # that lost 1e-6 of the trace per input, and the carried state failed the trace
    # check of the next step after about 17 inputs.
    block = RandomHamiltonian.preset("ising", 4, steps=20).sample(random_state=0)
    spec = assemble([Encoding(in_features=1), block])
    circuit = Circuit(spec, [from_string("Z0")], _config(_fez()))
    rho = circuit.density_matrix(np.empty(0), np.array([0.3]))
    assert abs(np.trace(rho) - 1) < 1e-12
    np.testing.assert_array_equal(rho, rho.conj().T)
    sequences = np.random.default_rng(0).uniform(-1, 1, (1, 30, 1))
    features, _ = measure_reservoir(circuit, Rolling(), sequences, np.empty(0))
    assert np.all(np.isfinite(features))


def test_the_restricted_noise_model_is_built_without_from_dict(spec):
    # NoiseModel.from_dict is deprecated since qiskit-aer 0.15.
    from eigenkit.core.backends.qiskit_aer_backend import (
        _device_noise_model,
        _restricted_noise,
    )

    device = _fez()
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="from_dict", category=DeprecationWarning)
        compiled = Circuit(spec, [from_string("Z0")], _config(device)).compiled
    # The errors of the kept qubits are carried over, renumbered, as the same channel
    # in one Kraus term; and so is the relaxation of `delay`.
    from qiskit.quantum_info import SuperOp
    from qiskit_aer.noise.passes import RelaxationNoisePass

    model = _device_noise_model(device)
    positions = [compiled.physical_qubits[i] for i in (2, 0, 3, 1)]  # any order
    restricted = _restricted_noise(model, positions)
    local = {q: i for i, q in enumerate(positions)}
    kept = 0
    for name in ("sx", "cz"):
        for qubits, error in model._local_quantum_errors[name].items():
            if all(q in local for q in qubits):
                renumbered = tuple(local[q] for q in qubits)
                carried = restricted._local_quantum_errors[name][renumbered]
                assert carried.size == 1
                np.testing.assert_allclose(
                    SuperOp(carried).data, SuperOp(error).data, atol=1e-14, rtol=0
                )
                kept += 1
    assert kept > 0
    for q, i in local.items():
        assert restricted._local_readout_errors[(i,)] is model._local_readout_errors[(q,)]
    (relaxation,) = restricted._custom_noise_passes
    (original,) = model._custom_noise_passes
    assert isinstance(relaxation, RelaxationNoisePass)
    np.testing.assert_array_equal(relaxation._t1s, original._t1s[positions])
    np.testing.assert_array_equal(relaxation._t2s, original._t2s[positions])


def test_a_readout_error_on_several_qubits_is_reported():
    from qiskit_aer.noise import NoiseModel, ReadoutError

    from eigenkit.core.backends.qiskit_aer_backend import _readout_factors

    model = NoiseModel()
    flip = [[0.9, 0.1, 0, 0], [0.1, 0.9, 0, 0], [0, 0, 0.9, 0.1], [0, 0, 0.1, 0.9]]
    model.add_readout_error(ReadoutError(flip), [5, 9])
    with pytest.warns(UserWarning, match="several qubits"):
        factors = _readout_factors(model, [5, 9])
    np.testing.assert_array_equal(factors, [[0, 1], [0, 1]])


def test_the_configuration_is_checked():
    from eigenkit.configs import QiskitAerConfig

    device = object()
    for kwargs in (
        {"method": "statevector"},
        {"method": "density_matrix", "shots": 100},
    ):
        with pytest.raises(ValueError, match="backend_instance needs"):
            QiskitAerConfig(backend_instance=device, **kwargs)


def test_a_wide_circuit_is_refused():
    block = RandomHamiltonian.preset("ising_one_step", 13).sample(random_state=0)
    spec = assemble([Encoding(in_features=1), block])
    with pytest.raises(ValueError, match="holds at most 12"):
        Circuit(spec, [from_string("Z0")], _config(_fez())).compiled  # noqa: B018


def test_the_random_state_fixes_the_physical_qubits(spec):
    from eigenkit.configs import QiskitAerConfig
    from eigenkit.core.provider import resolve_provider
    from eigenkit.reservoir.driver import with_transpiler_seed

    device = _fez()
    config = QiskitAerConfig(method="density_matrix", backend_instance=device)
    seeded = with_transpiler_seed(resolve_provider(config), 5)
    assert seeded.config.seed_transpiler == 5
    qubits = {
        Circuit(
            spec, [from_string("Z0")], with_transpiler_seed(resolve_provider(config), 5)
        ).compiled.physical_qubits
        for _ in range(2)
    }
    assert len(qubits) == 1
    plain = resolve_provider(QiskitAerConfig(method="density_matrix"))
    assert with_transpiler_seed(plain, 5) is plain  # no transpilation to seed
