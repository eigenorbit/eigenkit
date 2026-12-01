"""The `Channel` gate, `KrausChannel` and `CircuitBuilder.channel`.

The references are independent of the library: the closed forms of the channels on a
density matrix, and a dense density-matrix calculation in this file, where every
operator is embedded on its qubits with qubit 0 as the most significant bit. The
density-matrix providers (Qiskit Aer, PennyLane `default.mixed`, Braket `braket_dm`)
are compared with NumPy and skipped when their SDK is not installed.
"""

from __future__ import annotations

import numpy as np
import pytest

import eigenkit
from eigenkit import Noise
from eigenkit.configs import NumpyConfig
from eigenkit.core import CircuitBuilder, KrausChannel, assemble
from eigenkit.core.blocks import (
    AngleEncoding,
    _circuit_spec_from_json,
    _circuit_spec_to_json,
)
from eigenkit.core.channels import amplitude_damping, depolarizing, phase_damping
from eigenkit.core.circuit import Circuit
from eigenkit.core.ir import CircuitSpec, Constant, Gate, WeightRef, adjoint
from eigenkit.core.observables import from_string


EMPTY = np.empty(0)

I2 = np.eye(2, dtype=complex)
PX = np.array([[0, 1], [1, 0]], dtype=complex)
PY = np.array([[0, -1j], [1j, 0]], dtype=complex)
PZ = np.diag([1.0, -1.0]).astype(complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)


def ry(theta):
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def rx(theta):
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)


def embed(op, wires, n):
    """`op` on `wires` of `n` qubits (qubit 0 most significant), as a dense matrix."""
    k = len(wires)
    rest = [q for q in range(n) if q not in wires]
    full = np.kron(op, np.eye(2 ** len(rest)))
    # `full` acts on the qubit order wires + rest; move its axes to 0..n-1.
    order = list(wires) + rest
    tensor = full.reshape((2,) * (2 * n))
    perm = [order.index(q) for q in range(n)]
    tensor = tensor.transpose(perm + [n + p for p in perm])
    assert k <= n
    return tensor.reshape(2**n, 2**n)


def apply_kraus(rho, kraus, wires, n):
    ops = [embed(k, wires, n) for k in kraus]
    return sum(k @ rho @ k.conj().T for k in ops)


def apply_unitary(rho, u, wires, n):
    full = embed(u, wires, n)
    return full @ rho @ full.conj().T


def pauli_string(text, n):
    """The dense matrix of a Pauli product such as `"Z0 X2"`."""
    letters = {"X": PX, "Y": PY, "Z": PZ}
    out = np.eye(2**n, dtype=complex)
    for token in text.split():
        out = embed(letters[token[0]], [int(token[1:])], n) @ out
    return out


def random_kraus(n_ops, n_qubits, seed):
    """A random trace-preserving channel: the blocks of a random isometry."""
    rng = np.random.default_rng(seed)
    d = 2**n_qubits
    a = rng.normal(size=(n_ops * d, d)) + 1j * rng.normal(size=(n_ops * d, d))
    q, _ = np.linalg.qr(a)
    return [q[i * d : (i + 1) * d] for i in range(n_ops)]


def zero_state(n):
    rho = np.zeros((2**n, 2**n), dtype=complex)
    rho[0, 0] = 1.0
    return rho


def values(spec, texts, provider="numpy"):
    return Circuit(spec, [from_string(t) for t in texts], provider)(EMPTY, EMPTY)


def random_density(seed):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = a @ a.conj().T
    return rho / np.trace(rho)


# --------------------------------------------------------------------------- #
# The constructors against the closed forms
# --------------------------------------------------------------------------- #


class TestConstructors:
    @pytest.mark.parametrize("p", [0.0, 0.3, 1.0])
    def test_amplitude_damping_moves_the_population_of_one_to_zero(self, p):
        rho = random_density(1)
        out = apply_kraus(rho, amplitude_damping(p), [0], 1)
        expected = np.array(
            [
                [rho[0, 0] + p * rho[1, 1], np.sqrt(1 - p) * rho[0, 1]],
                [np.sqrt(1 - p) * rho[1, 0], (1 - p) * rho[1, 1]],
            ]
        )
        np.testing.assert_allclose(out, expected, atol=1e-14)

    @pytest.mark.parametrize("convention,factor", [("aer", np.sqrt(0.7)), ("kraus", 0.7)])
    def test_phase_damping_shrinks_the_coherence_only(self, convention, factor):
        rho = random_density(2)
        out = apply_kraus(rho, phase_damping(0.3, convention), [0], 1)
        expected = rho.copy()
        expected[0, 1] *= factor
        expected[1, 0] *= factor
        np.testing.assert_allclose(out, expected, atol=1e-14)

    def test_depolarizing_aer_mixes_with_the_maximally_mixed_state(self):
        rho = random_density(3)
        out = apply_kraus(rho, depolarizing(0.3), [0], 1)
        np.testing.assert_allclose(out, 0.7 * rho + 0.3 * I2 / 2, atol=1e-14)

    def test_depolarizing_kraus_is_each_pauli_error_with_probability_p_over_3(self):
        rho = random_density(4)
        out = apply_kraus(rho, depolarizing(0.3, convention="kraus"), [0], 1)
        expected = 0.7 * rho + 0.1 * sum(p @ rho @ p for p in (PX, PY, PZ))
        np.testing.assert_allclose(out, expected, atol=1e-14)

    @pytest.mark.parametrize("convention", ["aer", "kraus"])
    def test_two_qubit_depolarizing(self, convention):
        rng = np.random.default_rng(5)
        a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        rho = a @ a.conj().T
        rho /= np.trace(rho)
        p = 0.4
        out = apply_kraus(rho, depolarizing(p, 2, convention), [0, 1], 2)
        if convention == "aer":
            expected = (1 - p) * rho + p * np.eye(4) / 4
        else:
            paulis = [np.kron(a, b) for a in (I2, PX, PY, PZ) for b in (I2, PX, PY, PZ)]
            expected = (1 - p) * rho + p / 15 * sum(q @ rho @ q for q in paulis[1:])
        np.testing.assert_allclose(out, expected, atol=1e-14)

    @pytest.mark.parametrize("p", [-0.1, 1.5, float("nan"), "0.1", (0.1, 0.2)])
    def test_a_strength_outside_zero_one_is_rejected(self, p):
        with pytest.raises(ValueError):
            amplitude_damping(p)

    def test_an_unknown_convention_is_rejected(self):
        with pytest.raises(ValueError, match="convention"):
            phase_damping(0.1, "qiskit")

    def test_depolarizing_is_defined_on_one_or_two_qubits(self):
        with pytest.raises(ValueError, match="n_qubits"):
            depolarizing(0.1, 3)


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def test_32_bit_operators_are_checked_to_32_bit_precision():
    """Amplitude damping in complex64 deviates from trace preservation by about 1e-8,
    round-off at 32 bits; the same operators scaled by 0.99 are refused."""
    single = [K.astype(np.complex64) for K in amplitude_damping(0.3)]
    KrausChannel(single, (0,))
    with pytest.raises(ValueError, match="not trace preserving"):
        KrausChannel([0.99 * K for K in single], (0,))
    with pytest.raises(ValueError, match="not trace preserving"):
        KrausChannel([K * (1 + 1e-8) for K in amplitude_damping(0.3)], (0,))


class TestValidation:
    def test_a_set_that_is_not_trace_preserving_is_rejected(self):
        kraus = amplitude_damping(0.2)
        kraus[1] = kraus[1] * 1.001
        with pytest.raises(ValueError, match="not trace preserving"):
            KrausChannel(kraus, wires=(0,))

    def test_the_tolerance_is_1e_10(self):
        # One operator sqrt(1 + d) I has sum K^dag K - I = d I, a deviation of d.
        KrausChannel([np.sqrt(1 + 5e-11) * I2], wires=(0,))
        with pytest.raises(ValueError, match="not trace preserving"):
            KrausChannel([np.sqrt(1 + 5e-10) * I2], wires=(0,))

    def test_matrices_of_the_wrong_size_are_rejected(self):
        with pytest.raises(ValueError, match="4x4"):
            KrausChannel(amplitude_damping(0.2), wires=(0, 1))

    def test_an_empty_set_is_rejected(self):
        with pytest.raises(ValueError):
            KrausChannel([], wires=(0,))

    def test_non_finite_operators_are_rejected(self):
        with pytest.raises(ValueError, match="finite"):
            KrausChannel([np.full((2, 2), np.nan)], wires=(0,))

    def test_non_numeric_operators_are_rejected(self):
        with pytest.raises(ValueError, match="numeric"):
            KrausChannel([[["a", "b"], ["c", "d"]]], wires=(0,))

    @pytest.mark.parametrize("wires", [(), (0, 0), (-1,)])
    def test_bad_wires_are_rejected(self, wires):
        kraus = depolarizing(0.1, 2) if len(wires) == 2 else amplitude_damping(0.1)
        with pytest.raises(ValueError, match="wire"):
            KrausChannel(kraus, wires=wires)

    def test_the_builder_checks_the_qubits(self):
        qc = CircuitBuilder(2)
        with pytest.raises(ValueError, match="at least one qubit"):
            qc.channel(amplitude_damping(0.1))
        with pytest.raises(ValueError, match="distinct"):
            qc.channel(depolarizing(0.1, 2), 1, 1)
        with pytest.raises(ValueError, match="out of"):
            qc.channel(amplitude_damping(0.1), 2)
        with pytest.raises(ValueError, match="not trace preserving"):
            qc.channel([2 * I2], 0)
        assert len(qc) == 0

    def test_a_block_too_wide_for_the_circuit_is_rejected(self):
        with pytest.raises(ValueError, match="needs 3 qubits"):
            KrausChannel(amplitude_damping(0.1), wires=(2,)).build(2)


# --------------------------------------------------------------------------- #
# The IR
# --------------------------------------------------------------------------- #


class TestIR:
    def test_the_block_and_the_builder_give_the_same_gate(self):
        kraus = random_kraus(3, 2, seed=1)
        qc = CircuitBuilder(3)
        qc.channel(kraus, 2, 0)
        block_spec = assemble([KrausChannel(kraus, wires=(2, 0))])
        assert qc.build().gates == block_spec.gates
        gate = block_spec.gates[0]
        assert gate.name == "Channel" and gate.qubits == (2, 0) and gate.params == ()
        np.testing.assert_allclose(np.array(gate.data), np.array(kraus), atol=0)

    def test_a_channel_has_no_adjoint(self):
        spec = assemble([KrausChannel(amplitude_damping(0.1), wires=(0,))])
        with pytest.raises(ValueError, match="no adjoint"):
            adjoint(spec)

    def test_the_circuit_survives_json(self):
        qc = CircuitBuilder(2)
        qc.ry(0.4, 0).channel(random_kraus(2, 2, seed=2), 1, 0)
        spec = qc.build()
        assert _circuit_spec_from_json(_circuit_spec_to_json(spec)) == spec

    def test_the_block_survives_to_dict(self):
        block = KrausChannel(random_kraus(2, 1, seed=3), wires=(1,))
        again = KrausChannel.from_dict(block.to_dict())
        assert again.wires == block.wires
        assert again.build(2) == block.build(2)

    def test_a_saved_model_restores_the_channel(self):
        pytest.importorskip("sklearn")
        import json

        from eigenkit.qml._serialization import (
            deserialize_circuit_spec,
            serialize_circuit_spec,
        )

        qc = CircuitBuilder(2)
        qc.h(0).channel(random_kraus(2, 2, seed=9), 1, 0)
        blocks = [
            AngleEncoding(1, "RX"),
            KrausChannel(random_kraus(3, 1, seed=10), wires=(1,)),
            qc.to_block(),
        ]
        observables = [from_string("Z0"), from_string("X0 Y1")]
        saved = json.loads(json.dumps(serialize_circuit_spec(blocks, observables)))
        loaded, _ = deserialize_circuit_spec(saved)
        assert assemble(loaded) == assemble(blocks)
        x = np.array([0.6])
        np.testing.assert_allclose(
            eigenkit.Circuit(loaded, observables, "numpy")(EMPTY, x),
            eigenkit.Circuit(blocks, observables, "numpy")(EMPTY, x),
            atol=0,
        )


def _raw_channel(data, qubits=(0,), **kwargs):
    gate = Gate("Channel", qubits, data=data, **kwargs)
    return CircuitSpec(n_qubits=2, n_weights=1, n_inputs=0, gates=(gate,))


class TestAChannelWrittenByHand:
    """A `Gate("Channel", ...)` that skips the block and the builder is still checked."""

    def test_a_set_that_is_not_trace_preserving_is_rejected(self):
        spec = _raw_channel((((2.0, 0.0), (0.0, 2.0)),))
        with pytest.raises(ValueError, match="not trace preserving"):
            Circuit(spec, [from_string("Z0")], "numpy")

    def test_a_set_loaded_from_json_is_checked_too(self):
        spec = _circuit_spec_from_json(
            _circuit_spec_to_json(_raw_channel((((2.0, 0.0), (0.0, 2.0)),)))
        )
        with pytest.raises(ValueError, match="not trace preserving"):
            Circuit(spec, [from_string("Z0")], "numpy")

    def test_matrices_of_the_wrong_size_are_rejected(self):
        spec = _raw_channel((((1.0, 0.0), (0.0, 1.0)),), qubits=(0, 1))
        with pytest.raises(ValueError, match="4x4"):
            Circuit(spec, [from_string("Z0")], "numpy")

    def test_a_channel_that_reads_a_weight_is_rejected(self):
        identity = (((1.0, 0.0), (0.0, 1.0)),)
        spec = _raw_channel(identity, params=(WeightRef(0),))
        with pytest.raises(ValueError, match="reads no weight"):
            Circuit(spec, [from_string("Z0")], "numpy")

    def test_repeated_qubits_are_rejected(self):
        spec = _raw_channel(
            tuple(map(lambda k: tuple(map(tuple, k)), depolarizing(0.1, 2))),
            qubits=(1, 1),
        )
        with pytest.raises(ValueError, match="distinct"):
            Circuit(spec, [from_string("Z0")], "numpy")

    def test_a_valid_channel_written_by_hand_runs(self):
        kraus = tuple(tuple(map(tuple, k)) for k in amplitude_damping(0.25))
        gates = (Gate("X", (0,)), Gate("Channel", (0,), data=kraus))
        spec = CircuitSpec(n_qubits=1, n_weights=0, n_inputs=0, gates=gates)
        np.testing.assert_allclose(values(spec, ["Z0"]), [-0.5], atol=1e-14)


# --------------------------------------------------------------------------- #
# NumPy against the dense reference
# --------------------------------------------------------------------------- #


class TestNumpy:
    def test_a_channel_between_gates_matches_the_dense_calculation(self):
        n = 3
        k2 = random_kraus(3, 2, seed=4)
        qc = CircuitBuilder(n)
        qc.h(0).ry(0.7, 1).cnot(0, 2).rx(0.3, 2)
        qc.channel(k2, 2, 0)  # the reversed order checks the qubit order of the matrices
        qc.channel(amplitude_damping(0.3), 1)
        qc.h(0).cnot(1, 2)

        rho = zero_state(n)
        rho = apply_unitary(rho, H, [0], n)
        rho = apply_unitary(rho, ry(0.7), [1], n)
        rho = apply_unitary(rho, CNOT, [0, 2], n)
        rho = apply_unitary(rho, rx(0.3), [2], n)
        rho = apply_kraus(rho, k2, [2, 0], n)
        rho = apply_kraus(rho, amplitude_damping(0.3), [1], n)
        rho = apply_unitary(rho, H, [0], n)
        rho = apply_unitary(rho, CNOT, [1, 2], n)

        circuit = Circuit(qc.build(), [from_string("Z0")], "numpy")
        np.testing.assert_allclose(circuit.density_matrix(EMPTY, EMPTY), rho, atol=1e-13)
        texts = ["Z0", "X2", "Z0 Z1", "Y0 X2", "X1 Y2"]
        expected = [np.trace(pauli_string(t, n) @ rho).real for t in texts]
        np.testing.assert_allclose(values(qc.build(), texts), expected, atol=1e-13)
        probabilities = Circuit(qc.build(), [from_string("Z0")], "numpy").probabilities(
            EMPTY, EMPTY
        )
        np.testing.assert_allclose(probabilities, np.diag(rho).real, atol=1e-13)

    def test_a_circuit_with_a_channel_has_no_statevector(self):
        qc = CircuitBuilder(1)
        qc.channel(amplitude_damping(0.1), 0)
        circuit = Circuit(qc.build(), [from_string("Z0")], "numpy")
        with pytest.raises(NotImplementedError, match="Channel"):
            circuit.statevector(EMPTY, EMPTY)

    def test_a_channel_starts_from_a_given_density_matrix(self):
        rho0 = random_density(6)
        qc = CircuitBuilder(1)
        qc.channel(amplitude_damping(0.4), 0)
        circuit = Circuit(qc.build(), [from_string("Z0")], "numpy")
        got = circuit.density_matrix(EMPTY, EMPTY, initial_state=rho0)
        np.testing.assert_allclose(
            got, apply_kraus(rho0, amplitude_damping(0.4), [0], 1), atol=1e-14
        )

    def test_gradient_through_a_channel(self):
        # RY(w) then amplitude damping p: <Z> = 1 - (1 - p)(1 - cos w),
        # so d<Z>/dw = -(1 - p) sin w.
        p, w = 0.35, 0.8
        qc = CircuitBuilder(1)
        (weight,) = qc.add_weights(1)
        qc.ry(weight, 0).channel(amplitude_damping(p), 0)
        circuit = Circuit(qc.build(), [from_string("Z0")], "numpy")
        np.testing.assert_allclose(
            circuit(np.array([w]), EMPTY), [1 - (1 - p) * (1 - np.cos(w))], atol=1e-14
        )
        np.testing.assert_allclose(
            circuit.jacobian(np.array([w])), [[-(1 - p) * np.sin(w)]], atol=1e-12
        )

    def test_a_batch_of_inputs_through_a_channel(self):
        p = 0.25
        blocks = [AngleEncoding(1, "RX"), KrausChannel(amplitude_damping(p), wires=(0,))]
        circuit = eigenkit.Circuit(blocks, [from_string("Z0")], "numpy")
        x = np.linspace(0, np.pi, 5)
        got = circuit(EMPTY, x[:, None])
        np.testing.assert_allclose(got[:, 0], 1 - (1 - p) * (1 - np.cos(x)), atol=1e-14)

    def test_the_docstring_examples(self):
        qc = CircuitBuilder(1)
        qc.x(0)
        qc.channel(amplitude_damping(0.25), 0)
        np.testing.assert_allclose(values(qc.build(), ["Z0"]), [-0.5], atol=1e-14)
        blocks = [
            AngleEncoding(1, "RX"),
            KrausChannel(amplitude_damping(0.5), wires=(0,)),
        ]
        circuit = eigenkit.Circuit(blocks, [from_string("Z0")], "numpy")
        np.testing.assert_allclose(circuit(EMPTY, np.array([np.pi])), [0.0], atol=1e-14)


# --------------------------------------------------------------------------- #
# A channel against `Noise`
# --------------------------------------------------------------------------- #


def _noisy_gate_values(gate, n, noise, texts, prepare):
    spec = CircuitSpec(
        n_qubits=n, n_weights=0, n_inputs=0, gates=tuple(prepare) + (gate,)
    )
    return values(spec, texts, NumpyConfig(noise=noise))


def _prepare(n):
    """Gates that make a state with every Bloch component nonzero, in matrix form."""
    rng = np.random.default_rng(7)
    a = rng.normal(size=(2**n, 2**n)) + 1j * rng.normal(size=(2**n, 2**n))
    u, _ = np.linalg.qr(a)
    return (Gate("QubitUnitary", tuple(range(n)), data=(tuple(map(tuple, u)),)),)


TWO_QUBIT_TEXTS = ["Z0", "Z1", "X0", "Y1", "Z0 Z1", "X0 Y1", "Y0 X1"]


class TestAgainstNoise:
    @pytest.mark.parametrize(
        "kwargs,channel",
        [
            (dict(amplitude_damping=0.2), amplitude_damping(0.2)),
            (dict(phase_damping=0.2), phase_damping(0.2)),
            (dict(phase_damping=0.2, convention="kraus"), phase_damping(0.2, "kraus")),
            (dict(depolarizing=0.2), depolarizing(0.2)),
            (dict(depolarizing=0.2, convention="kraus"), depolarizing(0.2, 1, "kraus")),
        ],
    )
    def test_noise_after_a_one_qubit_gate_is_the_channel(self, kwargs, channel):
        gate = Gate("RY", (0,), (Constant(0.4),))
        noisy = _noisy_gate_values(
            gate, 1, Noise(**kwargs), ["X0", "Y0", "Z0"], _prepare(1)
        )
        qc = CircuitBuilder(1)
        qc.ry(0.4, 0).channel(channel, 0)
        spec = CircuitSpec(1, 0, 0, _prepare(1) + qc.build().gates)
        np.testing.assert_allclose(noisy, values(spec, ["X0", "Y0", "Z0"]), atol=1e-13)

    @pytest.mark.parametrize("name", ["amplitude_damping", "phase_damping"])
    @pytest.mark.parametrize("convention", ["aer", "kraus"])
    def test_damping_after_a_two_qubit_gate_is_one_channel_on_each_qubit(
        self, name, convention
    ):
        p = 0.3
        one = (
            amplitude_damping(p)
            if name == "amplitude_damping"
            else phase_damping(p, convention)
        )
        gate = Gate("CNOT", (0, 1))
        noisy = _noisy_gate_values(
            gate,
            2,
            Noise(**{name: p}, convention=convention),
            TWO_QUBIT_TEXTS,
            _prepare(2),
        )
        qc = CircuitBuilder(2)
        qc.cnot(0, 1).channel(one, 0).channel(one, 1)
        spec = CircuitSpec(2, 0, 0, _prepare(2) + qc.build().gates)
        np.testing.assert_allclose(noisy, values(spec, TWO_QUBIT_TEXTS), atol=1e-13)

    @pytest.mark.parametrize("convention", ["aer", "kraus"])
    def test_depolarizing_after_a_two_qubit_gate_is_one_channel_on_the_pair(
        self, convention
    ):
        p = 0.3
        gate = Gate("CNOT", (0, 1))
        noisy = _noisy_gate_values(
            gate,
            2,
            Noise(depolarizing=p, convention=convention),
            TWO_QUBIT_TEXTS,
            _prepare(2),
        )
        pair = CircuitBuilder(2)
        pair.cnot(0, 1).channel(depolarizing(p, 2, convention), 0, 1)
        np.testing.assert_allclose(
            noisy,
            values(
                CircuitSpec(2, 0, 0, _prepare(2) + pair.build().gates), TWO_QUBIT_TEXTS
            ),
            atol=1e-13,
        )
        each = CircuitBuilder(2)
        each.cnot(0, 1)
        each.channel(depolarizing(p, 1, convention), 0).channel(
            depolarizing(p, 1, convention), 1
        )
        separate = values(
            CircuitSpec(2, 0, 0, _prepare(2) + each.build().gates), TWO_QUBIT_TEXTS
        )
        assert np.abs(noisy - separate).max() > 1e-3

    def test_a_channel_carries_no_noise(self):
        qc = CircuitBuilder(1)
        qc.channel([I2], 0)
        spec = CircuitSpec(1, 0, 0, _prepare(1) + qc.build().gates)
        noisy = values(
            spec, ["X0", "Y0", "Z0"], NumpyConfig(noise=Noise(depolarizing=0.5))
        )
        np.testing.assert_allclose(noisy, values(spec, ["X0", "Y0", "Z0"]), atol=1e-13)


# --------------------------------------------------------------------------- #
# The other providers
# --------------------------------------------------------------------------- #


def _density_provider(kind, shots=None):
    if kind == "aer":
        pytest.importorskip("qiskit_aer")
        from eigenkit.configs import QiskitAerConfig

        if shots is None:
            return QiskitAerConfig(method="density_matrix")
        return QiskitAerConfig(method="statevector", shots=shots, seed_simulator=11)
    if kind == "pennylane":
        pytest.importorskip("pennylane")
        from eigenkit.configs import PennyLaneConfig

        return PennyLaneConfig(device_name="default.mixed")
    pytest.importorskip("braket")
    from eigenkit.configs import BraketConfig

    return BraketConfig(local_backend="braket_dm")


def _mixed_circuit():
    qc = CircuitBuilder(3)
    qc.h(0).ry(0.7, 1).cnot(0, 2).rx(0.3, 2)
    qc.channel(random_kraus(3, 2, seed=8), 2, 0)
    qc.channel(amplitude_damping(0.3), 1)
    qc.channel(depolarizing(0.2, 2), 1, 2)
    qc.h(0).cnot(1, 2)
    return qc.build()


TEXTS = ["Z0", "X2", "Z0 Z1", "Y0 X2", "X1 Y2", "Z1"]


class TestProviders:
    @pytest.mark.parametrize("kind", ["aer", "pennylane", "braket"])
    def test_every_density_matrix_provider_matches_numpy(self, kind):
        spec = _mixed_circuit()
        got = values(spec, TEXTS, _density_provider(kind))
        np.testing.assert_allclose(got, values(spec, TEXTS), atol=1e-12, rtol=0)

    @pytest.mark.parametrize("kind", ["aer", "pennylane"])
    def test_the_density_matrix_matches_numpy(self, kind):
        spec = _mixed_circuit()
        reference = Circuit(spec, [from_string("Z0")], "numpy").density_matrix(
            EMPTY, EMPTY
        )
        got = Circuit(spec, [from_string("Z0")], _density_provider(kind)).density_matrix(
            EMPTY, EMPTY
        )
        np.testing.assert_allclose(got, reference, atol=1e-12, rtol=0)

    def test_aer_with_shots_samples_the_channel(self):
        shots = 40_000
        spec = _mixed_circuit()
        exact = values(spec, TEXTS)
        got = values(spec, TEXTS, _density_provider("aer", shots=shots))
        sigma = np.sqrt((1 - exact**2) / shots)
        assert np.all(np.abs(got - exact) < 5 * sigma + 1e-12)

    @pytest.mark.parametrize(
        "kind",
        [
            "pennylane-statevector",
            "aer-statevector-exact",
            "aer-device",
            "aer-mps-shots",
            "braket-statevector",
        ],
    )
    def test_a_provider_without_a_density_matrix_refuses_the_channel(self, kind):
        if kind == "pennylane-statevector":
            pytest.importorskip("pennylane")
            provider = "pennylane"
        elif kind == "aer-statevector-exact":
            pytest.importorskip("qiskit_aer")
            provider = "qiskit-aer"
        elif kind == "aer-device":
            pytest.importorskip("qiskit_aer")
            pytest.importorskip("qiskit_ibm_runtime")
            from qiskit_ibm_runtime.fake_provider import FakeManilaV2

            from eigenkit.configs import QiskitAerConfig

            provider = QiskitAerConfig(
                method="density_matrix", backend_instance=FakeManilaV2()
            )
        elif kind == "aer-mps-shots":
            # Aer's matrix product state method samples a Kraus channel on qubits
            # that are not adjacent wrongly, so it must not declare Channel.
            pytest.importorskip("qiskit_aer")
            from eigenkit.configs import QiskitAerConfig

            provider = QiskitAerConfig(method="matrix_product_state", shots=1000)
        else:
            pytest.importorskip("braket")
            from eigenkit.configs import BraketConfig

            provider = BraketConfig()
        with pytest.raises(
            ValueError, match="A Channel needs a density-matrix simulator"
        ):
            Circuit(_mixed_circuit(), [from_string("Z0")], provider)


def test_the_text_drawer_marks_every_qubit_of_a_channel():
    qc = CircuitBuilder(3)
    qc.channel(depolarizing(0.1, 2), 2, 0)
    rows = [
        line
        for line in Circuit(qc.build(), [from_string("Z0")], "numpy").draw().splitlines()
        if line.startswith("q_")
    ]
    assert "Channel" in rows[0] and "Channel" in rows[2]
    assert "Channel" not in rows[1]


def test_the_reservoir_driver_sizes_a_circuit_with_a_channel_as_a_density_matrix():
    from eigenkit.reservoir.driver import _density

    qc = CircuitBuilder(2)
    qc.h(0)
    plain = qc.build()
    qc.channel(amplitude_damping(0.1), 1)
    spec = qc.build()
    assert not _density(Circuit(plain, [from_string("Z0")], "numpy"), plain)
    assert _density(Circuit(spec, [from_string("Z0")], "numpy"), spec)


# --------------------------------------------------------------------------- #
# A wide channel on scattered qubits, gradients and noise on every provider
# --------------------------------------------------------------------------- #


K3 = random_kraus(2, 3, seed=21)  # a 3-qubit channel with no symmetry between qubits
K2 = random_kraus(3, 2, seed=22)


def _wide_spec():
    """4 qubits: rotations with three weights, a 3-qubit channel on (3, 0, 2) and a
    2-qubit channel on (1, 3), then more gates."""
    qc = CircuitBuilder(4)
    w = qc.add_weights(3)
    qc.h(0).ry(w[0], 1).ry(1.1, 2).h(3).cnot(0, 2).rx(w[1], 3)
    qc.channel(K3, 3, 0, 2)
    qc.channel(K2, 1, 3)
    qc.ry(w[2], 0).cnot(3, 1).h(2)
    return qc.build()


def _wide_dense(w):
    n = 4
    rho = zero_state(n)
    for u, wires in [
        (H, [0]),
        (ry(w[0]), [1]),
        (ry(1.1), [2]),
        (H, [3]),
        (CNOT, [0, 2]),
        (rx(w[1]), [3]),
    ]:
        rho = apply_unitary(rho, u, wires, n)
    rho = apply_kraus(rho, K3, [3, 0, 2], n)
    rho = apply_kraus(rho, K2, [1, 3], n)
    for u, wires in [(ry(w[2]), [0]), (CNOT, [3, 1]), (H, [2])]:
        rho = apply_unitary(rho, u, wires, n)
    return rho


WIDE_TEXTS = ["Z0", "X3", "Z0 Z1", "Y0 X3", "X1 Y2", "Z2 Z3", "Y1"]
WEIGHTS = np.array([0.4, -0.9, 1.3])


def _wide_expected(w):
    rho = _wide_dense(w)
    return np.array([np.trace(pauli_string(t, 4) @ rho).real for t in WIDE_TEXTS])


def _wide_jacobian(w, h=1e-5):
    """Central differences of the dense reference."""
    columns = []
    for i in range(len(w)):
        step = np.zeros(len(w))
        step[i] = h
        columns.append((_wide_expected(w + step) - _wide_expected(w - step)) / (2 * h))
    return np.stack(columns, axis=1)


def _provider(kind):
    if kind == "numpy":
        return "numpy"
    return _density_provider(kind)


class TestAWideChannel:
    @pytest.mark.parametrize("kind", ["numpy", "aer", "pennylane"])
    def test_values_match_the_dense_calculation(self, kind):
        circuit = Circuit(
            _wide_spec(), [from_string(t) for t in WIDE_TEXTS], _provider(kind)
        )
        np.testing.assert_allclose(
            circuit(WEIGHTS, EMPTY), _wide_expected(WEIGHTS), atol=1e-12, rtol=0
        )

    @pytest.mark.parametrize("kind", ["numpy", "aer", "pennylane"])
    def test_the_jacobian_matches_finite_differences_of_the_dense_calculation(self, kind):
        circuit = Circuit(
            _wide_spec(), [from_string(t) for t in WIDE_TEXTS], _provider(kind)
        )
        np.testing.assert_allclose(
            circuit.jacobian(WEIGHTS), _wide_jacobian(WEIGHTS), atol=1e-7, rtol=0
        )

    def test_a_batch_of_weights_matches_the_dense_calculation(self):
        batch = np.array([WEIGHTS, -WEIGHTS, 2 * WEIGHTS])
        circuit = Circuit(_wide_spec(), [from_string(t) for t in WIDE_TEXTS], "numpy")
        got = circuit(batch, np.zeros((3, 0)))
        np.testing.assert_allclose(
            got, np.stack([_wide_expected(w) for w in batch]), atol=1e-12, rtol=0
        )

    def test_aer_statevector_with_shots_samples_it(self):
        shots = 40_000
        exact = _wide_expected(WEIGHTS)
        circuit = Circuit(
            _wide_spec(),
            [from_string(t) for t in WIDE_TEXTS],
            _density_provider("aer", shots),
        )
        got = circuit(WEIGHTS, EMPTY)
        sigma = np.sqrt((1 - exact**2) / shots)
        assert np.all(np.abs(got - exact) < 5 * sigma + 1e-12)

    def test_braket_refuses_a_channel_on_more_than_two_qubits(self):
        with pytest.raises(ValueError, match="at most 2 qubits"):
            Circuit(_wide_spec(), [from_string("Z0")], _density_provider("braket"))


class TestGradientsOnTheOtherProviders:
    """The jacobian of a circuit with a 2-qubit channel, which Braket also runs."""

    @staticmethod
    def _spec():
        qc = CircuitBuilder(3)
        w = qc.add_weights(2)
        qc.ry(w[0], 0).h(1).cnot(1, 2)
        qc.channel(K2, 2, 0)
        qc.rx(w[1], 1).cnot(0, 1)
        return qc.build()

    @staticmethod
    def _expected(w):
        n = 3
        rho = zero_state(n)
        for u, wires in [(ry(w[0]), [0]), (H, [1]), (CNOT, [1, 2])]:
            rho = apply_unitary(rho, u, wires, n)
        rho = apply_kraus(rho, K2, [2, 0], n)
        for u, wires in [(rx(w[1]), [1]), (CNOT, [0, 1])]:
            rho = apply_unitary(rho, u, wires, n)
        return np.array([np.trace(pauli_string(t, n) @ rho).real for t in TEXTS])

    @pytest.mark.parametrize("kind", ["numpy", "aer", "pennylane", "braket"])
    def test_the_jacobian_matches_finite_differences(self, kind):
        w, h = np.array([0.7, -0.4]), 1e-5
        expected = np.stack(
            [
                (self._expected(w + h * e) - self._expected(w - h * e)) / (2 * h)
                for e in np.eye(2)
            ],
            axis=1,
        )
        circuit = Circuit(self._spec(), [from_string(t) for t in TEXTS], _provider(kind))
        np.testing.assert_allclose(
            circuit(w, EMPTY), self._expected(w), atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(circuit.jacobian(w), expected, atol=1e-7, rtol=0)


class TestNoiseAroundAChannel:
    """With a Noise on Aer and Braket, the gates are noisy and the channel is not."""

    @pytest.mark.parametrize("kind", ["aer", "braket"])
    def test_a_channel_carries_no_noise_and_the_gates_do(self, kind):
        noise = Noise(depolarizing=(0.05, 0.1), amplitude_damping=0.02)
        if kind == "aer":
            pytest.importorskip("qiskit_aer")
            from eigenkit.configs import QiskitAerConfig

            provider = QiskitAerConfig(method="density_matrix", noise=noise)
        else:
            pytest.importorskip("braket")
            from eigenkit.configs import BraketConfig

            provider = BraketConfig(local_backend="braket_dm", noise=noise)
        spec = _mixed_circuit()
        # The reference: every gate followed by the Noise channels, written out as
        # channels, and the Channel gates left alone.
        explicit = CircuitBuilder(3)
        for gate in spec.gates:
            explicit._append(gate.name, gate.qubits, gate.params, gate.data)
            if gate.name != "Channel":
                k = len(gate.qubits)
                if k == 1:
                    explicit.channel(amplitude_damping(0.02), *gate.qubits)
                    explicit.channel(depolarizing(0.05), *gate.qubits)
                else:
                    for q in gate.qubits:
                        explicit.channel(amplitude_damping(0.02), q)
                    explicit.channel(depolarizing(0.1, 2), *gate.qubits)
        got = values(spec, TEXTS, provider)
        np.testing.assert_allclose(
            got, values(explicit.build(), TEXTS), atol=1e-12, rtol=0
        )


def test_braket_declares_a_channel_on_dm1_and_not_on_sv1():
    pytest.importorskip("braket")
    from eigenkit.configs import BraketConfig

    base = "arn:aws:braket:::device/quantum-simulator/amazon/"
    dm1 = BraketConfig(device_arn=base + "dm1").make_backend().capabilities
    sv1 = BraketConfig(device_arn=base + "sv1").make_backend().capabilities
    assert "Channel" in dm1.supported_gates and dm1.max_channel_qubits == 2
    assert "Channel" not in sv1.supported_gates
