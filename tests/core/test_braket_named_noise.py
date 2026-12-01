"""Channels on Braket: named noise channels where Braket has one, and the error of a
task that ends without a result.

The reference for each channel is the same channel as one `Kraus` instruction, on
the local density-matrix simulator. DM1 runs Braket's named noise channels but, at
the time of writing, fails to compile every `kraus` pragma, so a channel that is a
named one must be sent as that.
"""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import numpy as np
import pytest


pytest.importorskip("braket")

from braket.circuits import Circuit as BraketCircuit  # noqa: E402
from braket.circuits import Instruction, noises  # noqa: E402
from braket.circuits.serialization import IRType  # noqa: E402
from braket.devices import LocalSimulator  # noqa: E402

from eigenkit.core.backends.braket_backend import (  # noqa: E402
    BraketBackend,
    BraketConfig,
    _noise_instructions,
)
from eigenkit.core.channels import (  # noqa: E402
    amplitude_damping,
    depolarizing,
    phase_damping,
)
from eigenkit.core.ir import CircuitSpec, Gate, _array_to_data  # noqa: E402
from eigenkit.core.noise import Noise  # noqa: E402
from eigenkit.core.observables import all_z  # noqa: E402
from eigenkit.core.provider import CostWarning  # noqa: E402
from eigenkit.reservoir import WeakReadout  # noqa: E402


_PAULIS = (
    np.eye(2),
    np.array([[0, 1], [1, 0]]),
    np.array([[0, -1j], [1j, 0]]),
    np.diag([1, -1]),
)


def _generalized_amplitude_damping(gamma: float, p: float) -> list[np.ndarray]:
    return [
        np.sqrt(p) * np.array([[1, 0], [0, np.sqrt(1 - gamma)]]),
        np.sqrt(p) * np.array([[0, np.sqrt(gamma)], [0, 0]]),
        np.sqrt(1 - p) * np.array([[np.sqrt(1 - gamma), 0], [0, 1]]),
        np.sqrt(1 - p) * np.array([[0, 0], [np.sqrt(gamma), 0]]),
    ]


def _two_qubit_pauli(probabilities: np.ndarray) -> list[np.ndarray]:
    """The Kraus operators of the Pauli channel with these probabilities of II, IX,
    ..., ZZ (first qubit most significant)."""
    pairs = [(a, b) for a in _PAULIS for b in _PAULIS]
    return [np.sqrt(p) * np.kron(a, b) for p, (a, b) in zip(probabilities, pairs)]


def _dephasing_probabilities() -> np.ndarray:
    p = np.zeros(16)
    p[[3, 12, 15]] = 0.04  # IZ, ZI, ZZ
    p[0] = 1 - p.sum()
    return p


def _random_pauli_probabilities() -> np.ndarray:
    p = np.random.default_rng(3).dirichlet(np.ones(16)) * 0.3
    p[0] += 0.7
    return p


def _after_z(matrices) -> list[np.ndarray]:
    """The channel followed by a Z: its transfer matrix has negative X and Y entries,
    which a test on their squares alone does not see."""
    return [np.diag([1, -1]) @ m for m in matrices]


def _strong_dephasing_probabilities() -> np.ndarray:
    """Two-qubit dephasing past Braket's bound of 3/4 for `TwoQubitDephasing`."""
    p = np.zeros(16)
    p[[3, 12, 15]] = 0.3
    p[0] = 1 - p.sum()
    return p


#: (Kraus operators, targets, the instructions eigenkit sends for them).
CHANNELS = {
    "amplitude damping": (amplitude_damping(0.2), [1], ["AmplitudeDamping"]),
    "reset to |0>": (
        [np.array([[1, 0], [0, 0]]), np.array([[0, 1], [0, 0]])],
        [1],
        ["AmplitudeDamping"],
    ),
    "phase damping (aer)": (phase_damping(0.3), [0], ["PauliChannel"]),
    "phase damping (kraus)": (phase_damping(0.3, "kraus"), [0], ["PauliChannel"]),
    "depolarizing": (depolarizing(0.1), [0], ["PauliChannel"]),
    "generalized amplitude damping": (
        _generalized_amplitude_damping(0.3, 0.7),
        [1],
        ["GeneralizedAmplitudeDamping"],
    ),
    "amplitude damping after a two-qubit gate": (
        Noise(amplitude_damping=0.05).kraus(2)[0],
        [0, 1],
        ["AmplitudeDamping", "AmplitudeDamping"],
    ),
    "phase damping after a two-qubit gate": (
        Noise(phase_damping=0.05).kraus(2)[0],
        [1, 0],
        ["PauliChannel", "PauliChannel"],
    ),
    "two-qubit depolarizing (aer)": (
        depolarizing(0.1, 2),
        [0, 1],
        ["TwoQubitDepolarizing"],
    ),
    "two-qubit depolarizing (kraus)": (
        depolarizing(0.1, 2, "kraus"),
        [1, 0],
        ["TwoQubitDepolarizing"],
    ),
    "two-qubit dephasing": (
        _two_qubit_pauli(_dephasing_probabilities()),
        [0, 1],
        ["TwoQubitDephasing"],
    ),
    "a two-qubit Pauli channel Braket has no name for": (
        _two_qubit_pauli(_random_pauli_probabilities()),
        [0, 1],
        ["Kraus"],
    ),
    "the tilted reset of a weak readout": (
        WeakReadout(1.2, np.pi / 2).kraus(),
        [1],
        ["Kraus"],
    ),
    "amplitude damping followed by Z": (
        _after_z(amplitude_damping(0.36)),
        [0],
        ["Kraus"],
    ),
    "generalized amplitude damping followed by Z": (
        _after_z(_generalized_amplitude_damping(0.3, 0.7)),
        [1],
        ["Kraus"],
    ),
    "two-qubit depolarizing just below Braket's bound of 15/16": (
        depolarizing(0.99, 2),
        [0, 1],
        ["TwoQubitDepolarizing"],
    ),
    "two-qubit depolarizing past Braket's bound": (
        depolarizing(0.95, 2, "kraus"),
        [0, 1],
        ["Kraus"],
    ),
    "complete two-qubit depolarizing (kraus)": (
        depolarizing(1.0, 2, "kraus"),
        [1, 0],
        ["Kraus"],
    ),
    "two-qubit dephasing past Braket's bound": (
        _two_qubit_pauli(_strong_dephasing_probabilities()),
        [0, 1],
        ["Kraus"],
    ),
}


def _density_matrix(matrices, targets, named: bool) -> np.ndarray:
    circuit = BraketCircuit().ry(0, 0.7).rx(1, 1.1).cnot(0, 1).rz(1, 0.4).h(0)
    if named:
        for instruction in _noise_instructions(matrices, targets):
            circuit.add_instruction(instruction)
    else:
        kraus = noises.Kraus([np.asarray(m, dtype=np.complex128) for m in matrices])
        circuit.add_instruction(Instruction(kraus, targets))
    circuit.density_matrix()
    result = LocalSimulator("braket_dm").run(circuit, shots=0).result()
    return np.asarray(result.values[0])


@pytest.mark.parametrize("name", list(CHANNELS))
def test_a_channel_is_sent_as_the_named_channel_braket_has_for_it(name):
    matrices, targets, expected = CHANNELS[name]
    sent = _noise_instructions(matrices, targets)
    assert [type(i.operator).__name__ for i in sent] == expected
    np.testing.assert_allclose(
        _density_matrix(matrices, targets, named=True),
        _density_matrix(matrices, targets, named=False),
        rtol=0,
        atol=1e-12,
    )


def test_a_channel_within_the_kraus_tolerance_is_still_named():
    """Operators off by 1e-11, which the `Channel` gate accepts, give the named
    channel, not a `kraus` pragma that DM1 fails to compile."""
    matrices = [m * (1 + 1e-11) for m in amplitude_damping(0.2)]
    sent = _noise_instructions(matrices, [0])
    assert [type(i.operator).__name__ for i in sent] == ["AmplitudeDamping"]
    np.testing.assert_allclose(
        _density_matrix(matrices, [0], named=True),
        _density_matrix(matrices, [0], named=False),
        rtol=0,
        atol=1e-9,
    )


def test_a_product_channel_keeps_each_factor_on_its_qubit():
    """Amplitude damping on the first target and phase damping on the second."""
    product = [np.kron(a, b) for a in amplitude_damping(0.2) for b in phase_damping(0.3)]
    sent = _noise_instructions(product, [2, 0])
    assert [(type(i.operator).__name__, [int(q) for q in i.target]) for i in sent] == [
        ("AmplitudeDamping", [2]),
        ("PauliChannel", [0]),
    ]


def _program(spec: CircuitSpec, config: BraketConfig) -> str:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CostWarning)
        compiled = BraketBackend(config=config).compile(spec, all_z(spec.n_qubits))
    return compiled._group_circuits[0].to_ir(ir_type=IRType.OPENQASM).source


def test_the_program_has_no_kraus_pragma_for_named_channels():
    """A `Channel` of amplitude damping and a `Noise` after every gate, as DM1 runs
    them: no `kraus` pragma, the same values as with Kraus."""
    spec = CircuitSpec(
        n_qubits=2,
        n_weights=0,
        n_inputs=0,
        gates=(
            Gate("H", (0,)),
            Gate("CNOT", (0, 1)),
            Gate(
                "Channel",
                (1,),
                data=tuple(_array_to_data(m) for m in amplitude_damping(0.2)),
            ),
        ),
    )
    noise = Noise(amplitude_damping=0.05, phase_damping=0.02, depolarizing=0.01)
    source = _program(spec, BraketConfig(local_backend="braket_dm", noise=noise))
    assert "kraus" not in source
    assert "amplitude_damping(0.2) q[1]" in source
    assert "two_qubit_depolarizing" in source


DM1 = "arn:aws:braket:::device/quantum-simulator/amazon/dm1"


def _channel_spec(matrices, qubits=(1,)) -> CircuitSpec:
    gates = (
        Gate("H", (0,)),
        Gate("CNOT", (0, 1)),
        Gate("Channel", qubits, data=tuple(_array_to_data(m) for m in matrices)),
    )
    return CircuitSpec(n_qubits=2, n_weights=0, n_inputs=0, gates=gates)


def test_dm1_refuses_a_kraus_pragma_before_any_task():
    """A channel with no Braket name would go to DM1 as a `kraus` pragma, which DM1
    fails to compile: refused when the circuit is compiled, before the device is
    reached or a task is created. The named channels compile, and the local
    density-matrix simulator runs the others."""
    tilted = WeakReadout(1.2, np.pi / 2).kraus()
    with pytest.raises(ValueError, match="kraus pragma.*nothing was submitted"):
        _program(_channel_spec(tilted), BraketConfig(device_arn=DM1))
    past_bound = depolarizing(0.95, 2, "kraus")
    with pytest.raises(ValueError, match="Channel on qubits \\(0, 1\\)"):
        _program(_channel_spec(past_bound, (0, 1)), BraketConfig(device_arn=DM1))
    noise = Noise(depolarizing=(0.01, 0.95), convention="kraus")
    with pytest.raises(ValueError, match="2-qubit gates.*kraus pragma"):
        _program(
            _channel_spec(amplitude_damping(0.2)),
            BraketConfig(device_arn=DM1, noise=noise),
        )
    named = _program(
        _channel_spec(amplitude_damping(0.2)),
        BraketConfig(device_arn=DM1, noise=Noise(depolarizing=0.01)),
    )
    assert "kraus" not in named
    local = _program(_channel_spec(tilted), BraketConfig(local_backend="braket_dm"))
    assert "kraus" in local


class _FailedTask:
    """A task that ended FAILED, as `AwsQuantumTask` reports it."""

    id = "arn:aws:braket:us-east-1:123456789012:quantum-task/failed"

    def result(self):
        return None

    def state(self):
        return "FAILED"

    def metadata(self):
        return {"failureReason": "Compilation failed: Internal service error occurred."}


def test_a_failed_task_raises_with_its_reason():
    """A task that ends without a result raises `RuntimeError` with its id and the
    reason AWS gives."""
    spec = CircuitSpec(n_qubits=1, n_weights=0, n_inputs=0, gates=(Gate("H", (0,)),))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CostWarning)
        compiled = BraketBackend(config=BraketConfig(local_backend="braket_sv")).compile(
            spec, all_z(1)
        )
    compiled._device = SimpleNamespace(run=lambda *args, **kwargs: _FailedTask())
    with pytest.raises(RuntimeError, match="ended FAILED") as raised:
        compiled.run(np.zeros(0), np.zeros(0))
    message = str(raised.value)
    assert _FailedTask.id in message
    assert "Internal service error occurred" in message
