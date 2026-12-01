"""A `Noise` on the density-matrix simulators against closed forms.

Most tests run on NumPy, Aer and Braket, and skip an SDK that is not installed. The
reference for the exact gates is the numpy simulator, and for the noisy ones the
closed form of each channel on the Bloch vector. The tests with shots run on Aer and
Braket, as NumPy has no shots, and `run()` with shots is compared with Aer's exact
density matrix of the circuit with the rotation gates appended. A few tests run on
Aer only.
"""

from __future__ import annotations

import numpy as np
import pytest

from eigenkit import Noise
from eigenkit.configs import Encoding, NumpyConfig
from eigenkit.core.blocks import assemble
from eigenkit.core.circuit import Circuit
from eigenkit.core.ir import CircuitSpec, Constant, Gate, _array_to_data
from eigenkit.core.observables import from_string
from eigenkit.reservoir import RandomGates, Rolling, measure_reservoir


KINDS = ("aer", "braket", "numpy")


def _provider(kind, noise):
    if kind == "numpy":
        return NumpyConfig(noise=noise)
    if kind == "aer":
        pytest.importorskip("qiskit_aer")
        from eigenkit.configs import QiskitAerConfig

        return QiskitAerConfig(method="density_matrix", noise=noise)
    pytest.importorskip("braket")
    from eigenkit.configs import BraketConfig

    return BraketConfig(local_backend="braket_dm", noise=noise)


def _unitary(matrix, *qubits):
    return Gate("QubitUnitary", qubits, data=(_array_to_data(matrix),))


def _gate(name, *qubits, angle=None):
    params = () if angle is None else (Constant(angle),)
    return Gate(name, qubits, params=params)


def _spec(n_qubits, *gates):
    return CircuitSpec(n_qubits=n_qubits, n_weights=0, n_inputs=0, gates=tuple(gates))


def _values(spec, texts, provider):
    circuit = Circuit(spec, [from_string(t) for t in texts], provider)
    return circuit(np.empty(0), np.empty(0))


H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
X = np.array([[0, 1], [1, 0]], dtype=complex)
S = np.diag([1, 1j])
# The unitary that takes |0> to each Bloch axis state, with that state's Bloch vector.
AXIS_STATES = {
    "+x": (H, (1, 0, 0)),
    "-x": (H @ X, (-1, 0, 0)),
    "+y": (S @ H, (0, 1, 0)),
    "-y": (S.conj().T @ H, (0, -1, 0)),
    "+z": (np.eye(2), (0, 0, 1)),
    "-z": (X, (0, 0, -1)),
}


def _noisy_bloch(vector, convention, amplitude=None, phase=None, depolarizing=None):
    """The Bloch vector after amplitude damping, phase damping and depolarizing."""
    x, y, z = vector
    if amplitude is not None:
        x, y, z = (
            np.sqrt(1 - amplitude) * x,
            np.sqrt(1 - amplitude) * y,
            (1 - amplitude) * z + amplitude,
        )
    if phase is not None:
        f = np.sqrt(1 - phase) if convention == "aer" else 1 - phase
        x, y = f * x, f * y
    if depolarizing is not None:
        f = 1 - depolarizing if convention == "aer" else 1 - 4 * depolarizing / 3
        x, y, z = f * x, f * y, f * z
    return np.array([x, y, z])


# Pairs give the one-qubit strength first, which is the one that RZ(0) meets.
SETTINGS = {
    "amplitude damping": dict(amplitude_damping=0.1),
    "phase damping": dict(phase_damping=0.1),
    "depolarizing": dict(depolarizing=0.1),
    "all three": dict(
        amplitude_damping=(0.1, 0.4), phase_damping=(0.2, 0.5), depolarizing=(0.05, 0.3)
    ),
}


# Amplitude damping is the same in both conventions, and the channels follow each other
# in the same order in both, so those two settings run in one convention.
ACTION_CASES = [
    (setting, convention)
    for setting in SETTINGS
    for convention in ("aer", "kraus")
    if convention == "aer" or setting in ("phase damping", "depolarizing")
]


class TestOneQubitAction:
    @pytest.mark.parametrize("setting,convention", ACTION_CASES)
    @pytest.mark.parametrize("kind", KINDS)
    def test_a_noisy_gate_maps_the_bloch_vector_as_the_channels_do(
        self, kind, setting, convention
    ):
        kwargs = SETTINGS[setting]
        first = {k: v[0] if isinstance(v, tuple) else v for k, v in kwargs.items()}
        provider = _provider(kind, Noise(**kwargs, convention=convention))
        for name, (prepare, vector) in AXIS_STATES.items():
            spec = _spec(1, _unitary(prepare, 0), _gate("RZ", 0, angle=0.0))
            got = _values(spec, ["X0", "Y0", "Z0"], provider)
            expected = _noisy_bloch(
                vector,
                convention,
                first.get("amplitude_damping"),
                first.get("phase_damping"),
                first.get("depolarizing"),
            )
            np.testing.assert_allclose(got, expected, atol=1e-12, rtol=0, err_msg=name)


BELL = np.array(
    [[1, 0, 1, 0], [0, 1, 0, 1], [0, 1, 0, -1], [1, 0, -1, 0]], dtype=complex
) / np.sqrt(2)


class TestTwoQubitGates:
    @pytest.mark.parametrize("kind", KINDS)
    def test_damping_after_the_last_gate_on_one_qubit_leaves_the_other_alone(self, kind):
        p = 0.1
        # The exact unitary makes the Bell state, then RZ(0) on qubit 0 is noisy.
        spec = _spec(2, _unitary(BELL, 0, 1), _gate("RZ", 0, angle=0.0))
        provider = _provider(kind, Noise(amplitude_damping=p))
        np.testing.assert_allclose(
            _values(spec, ["Z0", "Z1"], provider), [p, 0.0], atol=1e-12, rtol=0
        )

    @pytest.mark.parametrize("kind", KINDS)
    def test_the_two_qubit_strength_is_the_second_of_a_pair(self, kind):
        spec = _spec(2, _unitary(np.kron(H, H), 0, 1), _gate("SWAP", 0, 1))
        provider = _provider(kind, Noise(amplitude_damping=(0.9, 0.2)))
        # SWAP keeps |+>|+>, and then each qubit gets <Z> = p_two.
        np.testing.assert_allclose(
            _values(spec, ["Z0", "Z1"], provider), [0.2, 0.2], atol=1e-12, rtol=0
        )


def _random_state_unitary(n_qubits):
    rng = np.random.default_rng(5)
    d = 2**n_qubits
    q, _ = np.linalg.qr(rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d)))
    return q


PLACEMENT_TEXTS = [f"{p}{q}" for p in "ZX" for q in range(4)]


class TestPlacement:
    """Noise follows one- and two-qubit gates and leaves matrix gates exact."""

    @staticmethod
    def _difference(kind, gate):
        """How far noise moves the features of one gate on a random 4-qubit state."""
        prepare = _unitary(_random_state_unitary(4), 0, 1, 2, 3)
        spec = _spec(4, prepare, gate)
        noisy = _values(spec, PLACEMENT_TEXTS, _provider(kind, Noise(depolarizing=0.1)))
        off = _values(spec, PLACEMENT_TEXTS, _provider(kind, Noise(depolarizing=0.0)))
        return np.abs(noisy - off).max()

    def test_aer_leaves_amplitude_encoding_exact(self):
        psi = np.random.default_rng(2).standard_normal(4) + 0j
        psi /= np.linalg.norm(psi)
        encoding = Gate("AmplitudeEncoding", (1, 2), data=(_array_to_data(psi),))
        assert self._difference("aer", encoding) < 1e-12

    @pytest.mark.parametrize("kind", KINDS)
    def test_a_multi_controlled_gate_raises_under_noise(self, kind):
        # The SDKs translate `MCZ` into different noisy gates, so there is no one noise.
        spec = _spec(3, _gate("MCZ", 0, 1, 2))
        provider = _provider(kind, Noise(depolarizing=0.1))
        with pytest.raises(ValueError, match="noise is not defined for MCZ"):
            Circuit(spec, [from_string("Z0")], provider)


def _reservoir(n_qubits=3, n_gates=12):
    block = RandomGates.preset("G3", n_qubits=n_qubits, n_gates=n_gates)
    return assemble([Encoding(in_features=1), block.sample(random_state=1)])


RESERVOIR_TEXTS = ["Z0", "Z1", "Z2", "X1 X2", "Y0 Z2"]


class TestOnAReservoir:
    @pytest.mark.parametrize("kind", KINDS)
    def test_zero_strength_gives_the_noiseless_features(self, kind):
        noise = Noise(amplitude_damping=0.0, phase_damping=0.0, depolarizing=0.0)
        circuit = Circuit(
            _reservoir(), [from_string(t) for t in RESERVOIR_TEXTS], "numpy"
        )
        sequences = np.random.default_rng(0).uniform(-2, 2, (2, 3, 1))
        policy = Rolling(window=3, input_reset=True)
        reference, _ = measure_reservoir(circuit, policy, sequences, np.empty(0))
        zero = Circuit(
            _reservoir(),
            [from_string(t) for t in RESERVOIR_TEXTS],
            _provider(kind, noise),
        )
        features, _ = measure_reservoir(zero, policy, sequences, np.empty(0))
        np.testing.assert_allclose(features, reference, atol=1e-12, rtol=0)


class TestMeasurementRotations:
    @pytest.mark.parametrize("kind", ["aer", "braket"])
    def test_with_shots_the_gate_that_rotates_x_into_z_carries_the_noise(self, kind):
        # <X0> of |0> is 0. The sampled circuit puts a noisy H before the Z readout,
        # and damping on |+> leaves <Z> = p, as on a device.
        p, shots = 0.3, 20000
        spec = _spec(1, _gate("RZ", 0, angle=0.0))
        noise = Noise(amplitude_damping=p)
        if kind == "aer":
            pytest.importorskip("qiskit_aer")
            from eigenkit.configs import QiskitAerConfig

            provider = QiskitAerConfig(
                method="density_matrix", shots=shots, seed_simulator=1, noise=noise
            )
        else:
            pytest.importorskip("braket")
            from eigenkit.configs import BraketConfig

            provider = BraketConfig(local_backend="braket_dm", shots=shots, noise=noise)
        counts = Circuit(spec, [from_string("X0")], provider).sample(
            np.empty(0), basis="X"
        )
        estimate = (counts.get("0", 0) - counts.get("1", 0)) / shots
        assert abs(estimate - p) < 5 * np.sqrt((1 - p**2) / shots)


class TestRunWithShots:
    """`run()` with shots measures X and Y through noisy rotations on both SDKs."""

    TEXTS = ["X0", "Y1", "0.5 X0 X1", "Z0"]  # the term's first entry has its weight
    WEIGHTS = np.array([1.0, 1.0, 0.5, 1.0])
    NOISE = Noise(amplitude_damping=0.1, depolarizing=(0.05, 0.1))
    GATES = (_gate("RY", 0, angle=0.9), _gate("CNOT", 0, 1), _gate("RX", 1, angle=0.5))
    SHOTS = 20000

    def _exact_with_rotations(self):
        """Exact <Z...> after the circuit and the rotation gates, on Aer's density matrix."""
        rotations = {
            "X0": [_gate("H", 0)],
            "Y1": [_gate("Sdg", 1), _gate("H", 1)],
            "0.5 X0 X1": [_gate("H", 0), _gate("H", 1)],
            "Z0": [],
        }
        z_text = {"X0": "Z0", "Y1": "Z1", "0.5 X0 X1": "0.5 Z0 Z1", "Z0": "Z0"}
        provider = _provider("aer", self.NOISE)
        return np.array(
            [
                _values(_spec(2, *self.GATES, *rotations[t]), [z_text[t]], provider)[0]
                for t in self.TEXTS
            ]
        )

    def test_both_sdks_agree_with_the_noisy_rotated_circuit(self, monkeypatch):
        pytest.importorskip("qiskit_aer")
        pytest.importorskip("braket")
        from eigenkit.configs import BraketConfig, QiskitAerConfig

        spec = _spec(2, *self.GATES)
        exact = self._exact_with_rotations()
        noise_free = _values(spec, self.TEXTS, "numpy")
        # Braket has no sampling seed, so the generator of its simulator is fixed here.
        monkeypatch.setattr(
            np.random,
            "default_rng",
            lambda *a, **k: np.random.Generator(np.random.PCG64(0)),
        )
        braket = _values(
            spec,
            self.TEXTS,
            BraketConfig(local_backend="braket_dm", shots=self.SHOTS, noise=self.NOISE),
        )
        monkeypatch.undo()
        aer = _values(
            spec,
            self.TEXTS,
            QiskitAerConfig(
                method="density_matrix",
                shots=self.SHOTS,
                seed_simulator=0,
                noise=self.NOISE,
            ),
        )
        # The standard error of each weighted term is its weight times that of P.
        error = self.WEIGHTS * np.sqrt((1 - (exact / self.WEIGHTS) ** 2) / self.SHOTS)
        np.testing.assert_array_less(np.abs(aer - exact), 3 * error)
        np.testing.assert_array_less(np.abs(braket - exact), 3 * error)
        # <X0> is 0 without noise and 0.095 with it, 13 standard errors apart.
        assert abs(braket[0] - noise_free[0]) > 5 * error[0]


class TestTrajectories:
    def test_statevector_with_shots_samples_the_channels_of_the_density_matrix(self):
        # `CRY` is split into several gates, and the statevector method splits it in
        # the same way as the density-matrix method, so each piece carries a channel.
        pytest.importorskip("qiskit_aer")
        from eigenkit.configs import QiskitAerConfig

        shots = 200_000
        spec = _spec(2, _gate("X", 0), _gate("CRY", 0, 1, angle=0.7))
        noise = Noise(depolarizing=0.1)
        exact = _values(spec, ["Z0", "Z1"], _provider("aer", noise))
        sampled = _values(
            spec,
            ["Z0", "Z1"],
            QiskitAerConfig(shots=shots, seed_simulator=3, noise=noise),
        )
        np.testing.assert_array_less(
            np.abs(sampled - exact), 3 * np.sqrt((1 - exact**2) / shots)
        )
