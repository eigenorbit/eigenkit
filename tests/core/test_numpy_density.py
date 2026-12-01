"""The density matrix of the NumPy simulator.

The reference for the noise, `Reset` and the gate translation is Aer's density-matrix
method, at `atol=1e-12`; without noise or a `Reset`, the statevector of the same
simulator.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from eigenkit import Noise
from eigenkit.configs import NumpyConfig
from eigenkit.core.backends import numpy_backend
from eigenkit.core.circuit import Circuit
from eigenkit.core.ir import (
    CircuitSpec,
    Constant,
    Gate,
    InputRef,
    WeightRef,
    _array_to_data,
)
from eigenkit.core.observables import from_string


RNG = np.random.default_rng(7)


def _unitary(k):
    d = 2**k
    q, _ = np.linalg.qr(RNG.normal(size=(d, d)) + 1j * RNG.normal(size=(d, d)))
    return _array_to_data(q)


def _density(k, rng):
    """A random mixed state on `k` qubits."""
    a = rng.normal(size=(2**k, 2**k)) + 1j * rng.normal(size=(2**k, 2**k))
    rho = a @ a.conj().T
    return rho / np.trace(rho)


AMPLITUDES = RNG.normal(size=4) + 1j * RNG.normal(size=4)
AMPLITUDES /= np.linalg.norm(AMPLITUDES)
PREPARE = Gate("AmplitudeEncoding", (0, 2), data=(_array_to_data(AMPLITUDES),))
w, x = WeightRef, InputRef
# Every gate that noise is defined for, on weights and inputs, with a Reset in between.
GATES = (
    Gate("H", (0,)),
    Gate("RX", (1,), (w(0),)),
    Gate("RY", (2,), (x(0) * 1.3,)),
    Gate("RZ", (0,), (w(1),)),
    Gate("CNOT", (0, 1)),
    Gate("S", (2,)),
    Gate("Sdg", (1,)),
    Gate("X", (2,)),
    Gate("Z", (0,)),
    Gate("PhaseShift", (1,), (x(1),)),
    Gate("CRY", (2, 0), (w(2) + x(0),)),
    Gate("CPHASE", (0, 2), (w(3),)),
    Gate("SWAP", (1, 2)),
    Gate("Reset", (1,)),
    Gate("QubitUnitary", (2, 0), data=(_unitary(2),)),
    Gate("QubitUnitary", (1,), data=(_unitary(1),)),
    PREPARE,
    Gate("RX", (2,), (x(1),)),
    Gate("CNOT", (2, 1)),
)
SPEC = CircuitSpec(n_qubits=3, n_weights=4, n_inputs=2, gates=GATES)
TEXTS = ["Z0", "X1", "Y2", "X0 Y1 Z2", "Y0 Y2", "0.7 X0 Y1 Z2 - 0.2 Y2"]
WEIGHTS = RNG.normal(size=4)

ALL_THREE = dict(
    amplitude_damping=(0.1, 0.3), phase_damping=(0.2, 0.05), depolarizing=(0.05, 0.2)
)
NOISES = {
    "exact": None,
    "amplitude damping": Noise(amplitude_damping=0.1),
    "phase damping": Noise(phase_damping=0.2),
    "phase damping, kraus": Noise(phase_damping=0.2, convention="kraus"),
    "depolarizing": Noise(depolarizing=(0.15, 0.1)),
    "depolarizing, kraus": Noise(depolarizing=(0.15, 0.1), convention="kraus"),
    "all three": Noise(**ALL_THREE),
    "all three, kraus": Noise(**ALL_THREE, convention="kraus"),
}


def _circuits(spec, noise):
    """The circuit on NumPy and on Aer's density-matrix method."""
    pytest.importorskip("qiskit_aer")
    from eigenkit.configs import QiskitAerConfig

    observables = [from_string(t) for t in TEXTS]
    aer = QiskitAerConfig(method="density_matrix", noise=noise)
    return Circuit(spec, observables, NumpyConfig(noise)), Circuit(spec, observables, aer)


class TestAgainstAer:
    @pytest.mark.parametrize("name", NOISES)
    def test_the_density_matrix_and_the_values_equal_aer(self, name, monkeypatch):
        numpy, aer = _circuits(SPEC, NOISES[name])
        rng = np.random.default_rng(0)
        rows = rng.normal(size=(5, 2))
        starts = np.stack([_density(3, rng) for _ in rows])
        # Two rows per chunk, so the batch runs in three chunks.
        monkeypatch.setattr(numpy_backend, "_DENSITY_BATCH", 2 * 4**3)
        np.testing.assert_allclose(
            numpy.density_matrix(WEIGHTS, rows, initial_state=starts),
            aer.density_matrix(WEIGHTS, rows, initial_state=starts),
            atol=1e-12,
            rtol=0,
        )
        np.testing.assert_allclose(
            numpy.density_matrix(WEIGHTS, rows[0], initial_state=starts[0]),
            aer.density_matrix(WEIGHTS, rows[0], initial_state=starts[0]),
            atol=1e-12,
            rtol=0,
        )
        np.testing.assert_allclose(
            numpy(WEIGHTS, rows), aer(WEIGHTS, rows), atol=1e-12, rtol=0
        )

    def test_the_gates_without_noise_run_exactly_with_a_reset(self):
        unitary = _unitary(1)
        gates = (
            Gate("H", (0,)),
            Gate("H", (1,)),
            Gate("MCX", (0, 1, 2)),
            Gate("Reset", (0,)),
            Gate("RY", (0,), (Constant(0.7),)),
            Gate("MCZ", (2, 0, 1)),
            Gate("ControlledQubitUnitary", (2, 1, 0), data=(unitary, (1, 0))),
        )
        numpy, aer = _circuits(CircuitSpec(3, 0, 0, gates), None)
        np.testing.assert_allclose(
            numpy.density_matrix(np.empty(0)),
            aer.density_matrix(np.empty(0)),
            atol=1e-12,
            rtol=0,
        )

    @pytest.mark.parametrize("name", ["MCX", "MCZ", "ControlledQubitUnitary"])
    def test_a_gate_without_noise_raises_under_noise(self, name):
        data = (_unitary(1), (1, 1)) if name == "ControlledQubitUnitary" else ()
        spec = CircuitSpec(3, 0, 0, (Gate(name, (0, 1, 2), data=data),))
        with pytest.raises(ValueError, match=f"noise is not defined for {name}"):
            Circuit(spec, None, NumpyConfig(Noise(depolarizing=0.1)))


class TestWithoutNoise:
    def test_the_density_matrix_is_the_pure_state(self):
        # With the adjoint of the state preparation, which Aer does not run.
        inverse = replace(PREPARE, qubits=(2, 1), adjoint=True)
        gates = tuple(g for g in GATES if g.name != "Reset") + (inverse,)
        spec = CircuitSpec(3, 4, 2, gates)
        circuit = Circuit(spec, None, "numpy")
        rows = np.random.default_rng(1).normal(size=(3, 2))
        psi = circuit.statevector(WEIGHTS, rows)
        np.testing.assert_allclose(
            circuit.density_matrix(WEIGHTS, rows),
            np.einsum("bi,bj->bij", psi, psi.conj()),
            atol=1e-12,
            rtol=0,
        )

    def test_run_stays_on_the_statevector(self):
        # 4**20 density entries would not fit in memory; 2**20 amplitudes do.
        spec = CircuitSpec(20, 0, 0, tuple(Gate("H", (q,)) for q in range(20)))
        circuit = Circuit(spec, [from_string("X0"), from_string("Z0")], "numpy")
        np.testing.assert_allclose(circuit(np.empty(0)), [1.0, 0.0], atol=1e-12, rtol=0)


class TestFusedRuns:
    """Without noise, runs of fixed gates become one matrix; the result is unchanged."""

    def _spec(self):
        fixed = [
            Gate("H", (1,)),
            Gate("CNOT", (1, 2)),
            Gate("RZ", (2,), (Constant(0.7),)),
            Gate("RX", (0,), (Constant(-1.1),)),
            Gate("CNOT", (2, 0)),
        ]
        gates = (
            Gate("RY", (0,), (InputRef(0),)),
            *fixed,
            Gate("RX", (1,), (WeightRef(0),)),
            *fixed,
            Gate("Reset", (0,)),
            *fixed,
        )
        return CircuitSpec(3, 1, 1, gates)

    def test_only_the_fixed_runs_are_fused(self):
        fused = numpy_backend._fuse_fixed_runs(self._spec().gates)
        names = [g.name for g in fused]
        assert names == [
            "RY",
            "QubitUnitary",
            "RX",
            "QubitUnitary",
            "Reset",
            "QubitUnitary",
        ]
        assert all(g.qubits == (0, 1, 2) for g in fused if g.name == "QubitUnitary")

    def test_the_density_matrix_is_unchanged(self, monkeypatch):
        spec = self._spec()
        rng = np.random.default_rng(2)
        rows, weights = rng.uniform(-2, 2, (3, 1)), np.array([0.4])
        a = rng.normal(size=(3, 8, 8)) + 1j * rng.normal(size=(3, 8, 8))
        start = a @ a.conj().transpose(0, 2, 1)
        start /= np.trace(start, axis1=1, axis2=2)[:, None, None]

        def evolve():
            circuit = Circuit(spec, None, NumpyConfig())
            return circuit.density_matrix(weights, rows, initial_state=start)

        fused = evolve()
        monkeypatch.setattr(numpy_backend, "_FUSE_FACTOR", 0)  # nothing is fused
        np.testing.assert_allclose(fused, evolve(), atol=1e-12, rtol=0)


class TestMixedState:
    @pytest.fixture
    def circuit(self):
        return Circuit(SPEC, [from_string("Z0")], NumpyConfig(Noise(**ALL_THREE)))

    def test_the_probabilities_are_the_diagonal(self, circuit):
        rows = np.random.default_rng(2).normal(size=(3, 2))
        diagonal = np.diagonal(circuit.density_matrix(WEIGHTS, rows), axis1=1, axis2=2)
        np.testing.assert_allclose(
            circuit.probabilities(WEIGHTS, rows[1]), diagonal[1].real, atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(
            circuit.zero_state_probabilities(WEIGHTS, rows),
            diagonal[:, 0].real,
            atol=1e-12,
            rtol=0,
        )
        assert circuit.zero_state_probability(WEIGHTS, rows[2]) == pytest.approx(
            diagonal[2, 0].real, abs=1e-12
        )

    @pytest.mark.parametrize("noise", [None, Noise(**ALL_THREE)])
    def test_the_statevector_raises_and_the_gradient_shifts_the_parameters(self, noise):
        # A Reset, and noise that does not depend on the angles, keep the rule exact.
        spec = SPEC if noise is None else CircuitSpec(3, 4, 2, GATES[:13])
        circuit = Circuit(spec, [from_string(t) for t in TEXTS], NumpyConfig(noise))
        x = np.array([0.3, -0.8])
        with pytest.raises(NotImplementedError, match="density_matrix"):
            circuit.statevector(WEIGHTS, x)
        h = 1e-5
        central = [
            (circuit(WEIGHTS + h * e, x) - circuit(WEIGHTS - h * e, x)) / (2 * h)
            for e in np.eye(len(WEIGHTS))
        ]
        np.testing.assert_allclose(
            circuit.jacobian(WEIGHTS, x), np.stack(central, axis=1), atol=1e-8, rtol=0
        )

    @pytest.mark.parametrize(
        "state,message",
        [
            (np.eye(4) / 4, "shape"),
            (np.eye(8), "not valid"),
            (np.triu(np.ones((8, 8))) / 8, "not valid"),
        ],
    )
    def test_a_start_that_is_not_a_density_matrix_raises(self, circuit, state, message):
        with pytest.raises(ValueError, match=message):
            circuit.density_matrix(WEIGHTS, np.zeros(2), initial_state=state)


class TestConfig:
    def test_a_saved_mapping_gives_the_noise(self):
        config = NumpyConfig(noise={"depolarizing": [0.1, 0.2], "convention": "kraus"})
        assert config.noise == Noise(depolarizing=(0.1, 0.2), convention="kraus")

    def test_a_number_is_not_a_noise(self):
        with pytest.raises(TypeError, match="Noise"):
            NumpyConfig(noise=1e-3)
