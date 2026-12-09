"""Mid-circuit measurements (`Measure`) and the clicks of a weak readout recorded
shot by shot, on Qiskit and as trajectories on the statevector of "numpy".

The references: the exact click rates of the Kraus route (checked against the
reference arrays in `test_weak_readout.py`), two-step click probabilities computed
here from the click branch of the density matrix, and circuits whose bits are known.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from weak_readout_reference import I2, X, kron, meter, on, ry

from eigenkit import AngleEncoding
from eigenkit.core import assemble
from eigenkit.core.backends.numpy_backend import NumpyConfig
from eigenkit.core.blocks import QubitUnitary
from eigenkit.core.circuit import Circuit
from eigenkit.core.ir import (
    CircuitSpec,
    Constant,
    Gate,
    InputRef,
    Observable,
    PauliTerm,
    adjoint,
)
from eigenkit.core.provider import Capabilities, validate_circuit
from eigenkit.reservoir import (
    Rolling,
    WeakReadout,
    measure_reservoir,
    record_clicks,
    stitch_windows,
    window_starts,
)


pytest.importorskip("qiskit_aer")
from eigenkit.configs import QiskitAerConfig  # noqa: E402


def random_unitary(d, seed):
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))
    return q * (np.diag(r) / np.abs(np.diag(r)))


def reservoir(U, provider="numpy"):
    n = int(np.log2(len(U)))
    spec = assemble(
        [
            AngleEncoding(1, "RY", angle="population"),
            QubitUnitary(U, wires=tuple(range(n))),
        ]
    )
    return Circuit(spec, None, provider)


def aer(shots, seed):
    return QiskitAerConfig(shots=shots, seed_simulator=seed)


def records(U, inputs, readout, engine, shots, seed):
    """The clicks from mid-circuit measurements on Aer, or from trajectories on the
    statevector of "numpy"."""
    if engine == "aer":
        return record_clicks(reservoir(U, aer(shots, seed)), inputs, readout)
    return record_clicks(reservoir(U), inputs, readout, shots=shots, random_state=seed)


ENGINES = ["aer", "numpy"]


INPUTS = np.random.default_rng(3).uniform(size=8)


# --------------------------------------------------------------------------- #
# The Measure operation
# --------------------------------------------------------------------------- #
def run_records(gates, n_qubits, shots=200):
    spec = CircuitSpec(n_qubits=n_qubits, n_weights=0, n_inputs=0, gates=tuple(gates))
    return Circuit(spec, None, aer(shots, 1)).records(np.zeros(0))


def test_measure_writes_each_qubit_to_its_bit():
    # X on qubit 1 only; qubit 0 into bit 1, qubit 1 into bit 0.
    bits = run_records(
        [
            Gate("X", (1,)),
            Gate("Measure", (0,), data=(1,)),
            Gate("Measure", (1,), data=(0,)),
        ],
        2,
    )
    assert bits.shape == (200, 2)
    np.testing.assert_array_equal(bits, np.tile([1, 0], (200, 1)))


def test_a_reset_after_a_measure_starts_the_qubit_again():
    # H, measure, reset, measure: the first bit is a coin, the second is always 0;
    # X after the reset makes the third always 1.
    bits = run_records(
        [
            Gate("H", (0,)),
            Gate("Measure", (0,), data=(0,)),
            Gate("Reset", (0,)),
            Gate("Measure", (0,), data=(1,)),
            Gate("X", (0,)),
            Gate("Measure", (0,), data=(2,)),
        ],
        1,
        shots=4000,
    )
    assert 0.45 < bits[:, 0].mean() < 0.55
    np.testing.assert_array_equal(bits[:, 1], 0)
    np.testing.assert_array_equal(bits[:, 2], 1)


def test_a_measured_qubit_keeps_its_outcome():
    # H, measure into bit 0, CNOT onto qubit 1, measure it: the bits always agree.
    bits = run_records(
        [
            Gate("H", (0,)),
            Gate("Measure", (0,), data=(0,)),
            Gate("CNOT", (0, 1)),
            Gate("Measure", (1,), data=(1,)),
        ],
        2,
        shots=2000,
    )
    np.testing.assert_array_equal(bits[:, 0], bits[:, 1])
    assert 0 < bits[:, 0].mean() < 1


@pytest.mark.parametrize(
    "gate",
    [
        Gate("Measure", (0, 1), data=(0,)),
        Gate("Measure", (0,)),
        Gate("Measure", (0,), data=(-1,)),
        Gate("Measure", (0,), data=(1.0,)),
    ],
)
def test_validation_refuses_a_malformed_measure(gate):
    spec = CircuitSpec(n_qubits=2, n_weights=0, n_inputs=0, gates=(gate,))
    caps = Capabilities(
        supported_gates=frozenset({"Measure"}),
        supports_batching=False,
        supports_shots=True,
    )
    with pytest.raises(ValueError, match="Measure"):
        validate_circuit(spec, caps)


def test_validation_takes_a_numpy_integer_bit():
    spec = CircuitSpec(
        n_qubits=1,
        n_weights=0,
        n_inputs=0,
        gates=(Gate("Measure", (0,), data=(np.int64(0),)),),
    )
    caps = Capabilities(
        supported_gates=frozenset({"Measure"}),
        supports_batching=False,
        supports_shots=True,
    )
    validate_circuit(spec, caps)


def test_providers_without_records_refuse_measure():
    spec = CircuitSpec(
        n_qubits=1, n_weights=0, n_inputs=0, gates=(Gate("Measure", (0,), data=(0,)),)
    )
    for provider in ("numpy", QiskitAerConfig()):
        with pytest.raises(ValueError, match="A Measure needs a provider"):
            Circuit(spec, None, provider).records(np.zeros(0))


def test_a_measure_has_no_adjoint():
    spec = CircuitSpec(
        n_qubits=1, n_weights=0, n_inputs=0, gates=(Gate("Measure", (0,), data=(0,)),)
    )
    with pytest.raises(ValueError, match="no adjoint"):
        adjoint(spec)


def test_a_circuit_with_measure_gives_records_not_expectations():
    spec = CircuitSpec(
        n_qubits=1, n_weights=0, n_inputs=0, gates=(Gate("Measure", (0,), data=(0,)),)
    )
    circuit = Circuit(spec, None, aer(100, 1))
    with pytest.raises(ValueError, match="records"):
        circuit(np.zeros(0))


# --------------------------------------------------------------------------- #
# Recorded clicks
# --------------------------------------------------------------------------- #
CASES = [
    dict(theta=1.2, phi=np.pi / 2),
    dict(theta=0.9, phi=0.7, axis="x", qubits=(2, 0), measurement_bases=("Y", "X")),
    # A projective read and a quarter turn about x: the sign of the tilt shows.
    dict(theta=np.pi, phi=np.pi / 2, axis="x", measurement_bases=("Z", "X")),
    # The input qubit read directly, as without an ancilla.
    dict(theta=1.0, phi=np.pi / 2, direct_qubits=(0,), measurement_bases=("Z", "Y")),
    # A hidden qubit read directly: no rotation after its clicks.
    dict(theta=1.0, phi=2.0, direct_qubits=(0, 2), measurement_bases=("X",)),
]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("kwargs", CASES)
def test_click_frequencies_are_within_five_sigma_of_the_exact_rates(kwargs, engine):
    U = random_unitary(8, 4)
    shots = 20_000
    readout = WeakReadout(**kwargs)
    clicks = records(U, INPUTS, readout, engine, shots, 5)
    m = len(readout.read_qubits(3))
    assert clicks.shape == (len(readout.measurement_bases), shots, len(INPUTS), m)
    assert set(np.unique(clicks)) <= {0, 1}
    got = readout.click_frequencies(clicks, 3)
    exact, _ = measure_reservoir(
        reservoir(U),
        Rolling(input_reset=True),
        INPUTS[None, :, None],
        np.zeros(0),
        features=WeakReadout(route="kraus", **kwargs),
    )
    exact = exact[0]
    sigma = np.sqrt(exact * (1 - exact) / shots)
    assert np.all(np.abs(got - exact) <= 5 * sigma + 1e-12)


@pytest.mark.parametrize("engine", ENGINES)
def test_the_clicks_of_one_shot_are_one_trajectory(engine):
    """P(a click at step 0 and at step 1), computed here from the click branch
    K1 rho K1^dag of the density matrix (unnormalised), carried to the next step;
    clicks drawn independently per step would give P(c0) P(c1) instead."""
    n, theta, phi = 3, 2.0, 2.4
    U = random_unitary(8, 7)
    readout = WeakReadout(
        theta, phi, qubits=(1,), measurement_bases="Z", correlation_order=1
    )
    shots = 40_000
    clicks = records(U, INPUTS[:2], readout, engine, shots, 9)[0, :, :, 0]

    c, s = np.cos(theta / 2), np.sin(theta / 2)
    cp, sp = np.cos(phi / 2), np.sin(phi / 2)
    K1 = on(np.array([[cp, -sp], [sp, cp]]) @ np.diag([0, s]), 1, n)
    K0 = on(np.diag([1, c]).astype(complex), 1, n)

    def amplitude(x):
        psi = np.array([np.sqrt(1 - x), np.sqrt(x)], dtype=complex)
        return np.outer(psi, psi.conj())

    zero = np.diag([1.0, 0.0]).astype(complex)
    rho = U @ kron(amplitude(INPUTS[0]), zero, zero) @ U.conj().T
    clicked = K1 @ rho @ K1.conj().T  # trace = P(click at step 0)
    p0 = np.trace(clicked).real
    averaged = clicked + K0 @ rho @ K0.conj().T

    def next_step(state):
        rest = np.einsum("aiaj->ij", state.reshape(2, 4, 2, 4))
        return U @ np.kron(amplitude(INPUTS[1]), rest) @ U.conj().T

    p01 = np.trace(K1 @ next_step(clicked) @ K1.conj().T).real
    p1 = np.trace(K1 @ next_step(averaged) @ K1.conj().T).real
    assert abs(p01 - p0 * p1) > 0.01  # the two steps are correlated
    freq = (clicks[:, 0] & clicks[:, 1]).mean()
    assert abs(freq - p01) <= 5 * np.sqrt(p01 * (1 - p01) / shots)
    assert abs(clicks[:, 0].mean() - p0) <= 5 * np.sqrt(p0 * (1 - p0) / shots)
    assert abs(clicks[:, 1].mean() - p1) <= 5 * np.sqrt(p1 * (1 - p1) / shots)


def test_click_frequencies_by_hand():
    readout = WeakReadout(1.0, qubits=(0, 2), measurement_bases=("Z", "X"))
    clicks = np.zeros((2, 4, 1, 2), dtype=np.uint8)
    clicks[0, :, 0] = [[1, 1], [1, 0], [0, 1], [1, 1]]  # Z: singles 3/4, 3/4; pair 2/4
    clicks[1, :, 0] = [[0, 0], [1, 0], [0, 0], [0, 0]]  # X: 1/4, 0; pair 0
    np.testing.assert_allclose(
        readout.click_frequencies(clicks, 3), [[0.75, 0.75, 0.5, 0.25, 0.0, 0.0]]
    )
    with pytest.raises(ValueError, match="clicks must have shape"):
        readout.click_frequencies(clicks[:1], 3)


@pytest.mark.parametrize("engine", ENGINES)
def test_a_projective_read_clicks_exactly_on_the_input(engine):
    """theta = pi reads qubit 0 projectively; with U = 1 it holds the input, 0 or 1,
    so every shot clicks exactly when the input is 1, and qubit 1 never clicks."""
    inputs = np.array([1.0, 0.0, 1.0, 1.0, 0.0, 1.0])
    readout = WeakReadout(np.pi, measurement_bases="Z")
    clicks = records(np.eye(4), inputs, readout, engine, 50, 0)
    np.testing.assert_array_equal(clicks[0, :, :, 0], np.tile(inputs, (50, 1)))
    assert not clicks[0, :, :, 1].any()


def test_inputs_of_another_width_are_refused():
    """The step circuit reads one input; two columns would be read one per step on
    a device and dropped on the statevector, so both refuse."""
    wide = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    readout = WeakReadout(np.pi, measurement_bases="Z")
    with pytest.raises(ValueError, match="n_inputs = 1"):
        record_clicks(reservoir(np.eye(4)), wide, readout, shots=4, random_state=0)
    with pytest.raises(ValueError, match="n_inputs = 1"):
        record_clicks(reservoir(np.eye(4), aer(4, 1)), wide, readout)
    spec = CircuitSpec(
        n_qubits=1,
        n_weights=0,
        n_inputs=1,
        gates=(
            Gate("RY", (0,), (InputRef(0),)),
            Gate("Measure", (0,), data=(0,)),
        ),
    )
    with pytest.raises(ValueError, match="inputs"):
        Circuit(spec, None, aer(4, 1)).records(np.zeros(0), [np.pi, 0.0, 0.0])


def test_every_provider_needs_a_hidden_qubit():
    """The input reset needs a qubit that reads no input, on every provider: the
    ancillas of the read do not count."""
    spec = assemble([AngleEncoding(2, "RY", angle="population")])
    readout = WeakReadout(1.0, measurement_bases="Z")
    with pytest.raises(ValueError, match="hidden qubit"):
        record_clicks(
            Circuit(spec, None, "numpy"), INPUTS[:, None] * [1, 1], readout, shots=2
        )
    with pytest.raises(ValueError, match="hidden qubit"):
        record_clicks(Circuit(spec, None, aer(2, 1)), INPUTS[:, None] * [1, 1], readout)


def test_a_spec_with_measure_and_barrier_is_saved():
    from eigenkit.core.wire import circuit_spec_from_json, circuit_spec_to_json

    spec = CircuitSpec(
        n_qubits=2,
        n_weights=0,
        n_inputs=0,
        gates=(
            Gate("H", (0,)),
            Gate("Barrier", (0, 1)),
            Gate("Measure", (0,), data=(1,)),
            Gate("Measure", (1,), data=(np.int64(0),)),
        ),
    )
    loaded = circuit_spec_from_json(json.loads(json.dumps(circuit_spec_to_json(spec))))
    assert loaded.gates[1:] == (
        Gate("Barrier", (0, 1)),
        Gate("Measure", (0,), data=(1,)),
        Gate("Measure", (1,), data=(0,)),
    )
    assert isinstance(loaded.gates[2].data[0], int)


def test_runtime_refuses_measured_circuits_before_any_job(monkeypatch):
    """Counts, probabilities and every submit of a circuit with Measure fail before
    a primitive is built, so no device time is spent."""
    pytest.importorskip("qiskit_ibm_runtime")
    from qiskit_ibm_runtime.fake_provider import FakeManilaV2

    from eigenkit.configs import QiskitRuntimeConfig

    spec = CircuitSpec(
        n_qubits=2,
        n_weights=0,
        n_inputs=0,
        gates=(Gate("H", (0,)), Gate("Measure", (0,), data=(0,)), Gate("H", (1,))),
    )
    circuit = Circuit(
        spec, None, QiskitRuntimeConfig(backend_instance=FakeManilaV2(), shots=100)
    )
    compiled = circuit.compiled

    def no_job(*args, **kwargs):
        raise AssertionError("a primitive was built")

    monkeypatch.setattr(compiled, "_sampler", no_job)
    monkeypatch.setattr(compiled, "_estimator", no_job)
    calls = [
        lambda: compiled.sample(np.zeros(0), np.zeros(0)),
        lambda: compiled.counts(np.zeros(0), np.zeros(0)),
        lambda: compiled.probabilities(np.zeros(0), np.zeros(0)),
        lambda: compiled.submit(np.zeros(0), np.zeros(0), method="sample"),
        lambda: compiled.submit(np.zeros(0), np.zeros(0), method="run"),
        lambda: compiled.submit_zero_state_probabilities(np.zeros(0), np.zeros(0)),
    ]
    for call in calls:
        with pytest.raises(ValueError, match="nothing was submitted"):
            call()


def test_the_seed_fixes_the_trajectories():
    U = random_unitary(8, 2)
    readout = WeakReadout(1.1, 0.8, measurement_bases=("Z", "Y"))

    def run(seed):
        return record_clicks(reservoir(U), INPUTS, readout, shots=300, random_state=seed)

    np.testing.assert_array_equal(run(4), run(4))
    np.testing.assert_array_equal(run(4), run(np.random.default_rng(4)))
    assert not np.array_equal(run(4), run(5))


def test_record_clicks_refuses():
    from eigenkit.core.noise import Noise

    U = random_unitary(8, 4)
    with pytest.raises(ValueError, match="needs shots"):
        record_clicks(reservoir(U), INPUTS, WeakReadout(1.0))
    with pytest.raises(ValueError, match="shots must be at least 1"):
        record_clicks(reservoir(U), INPUTS, WeakReadout(1.0), shots=0)
    with pytest.raises(TypeError, match="shots must be an integer"):
        record_clicks(reservoir(U), INPUTS, WeakReadout(1.0), shots=10.0)
    with pytest.raises(ValueError, match="has neither"):
        record_clicks(reservoir(U, QiskitAerConfig()), INPUTS, WeakReadout(1.0))
    noisy = NumpyConfig(noise=Noise(depolarizing=0.01))
    with pytest.raises(ValueError, match="has neither"):
        record_clicks(reservoir(U, noisy), INPUTS, WeakReadout(1.0), shots=10)
    with pytest.raises(ValueError, match="sets the shots"):
        record_clicks(reservoir(U, aer(10, 1)), INPUTS, WeakReadout(1.0), shots=10)
    with pytest.raises(ValueError, match="sets the shots"):
        record_clicks(reservoir(U, aer(10, 1)), INPUTS, WeakReadout(1.0), random_state=1)
    with pytest.raises(TypeError, match="WeakReadout"):
        record_clicks(reservoir(U, aer(10, 1)), INPUTS, "probabilities")
    with pytest.raises(ValueError, match="inputs"):
        record_clicks(reservoir(U, aer(10, 1)), np.zeros((1, 2, 1)), WeakReadout(1.0))

    # A device cannot follow a subclass's own channel, even one that says which of
    # its operators click.
    with pytest.raises(ValueError, match="overrides kraus"):
        record_clicks(reservoir(U, aer(10, 1)), INPUTS, AlwaysTilt(1.0, 0.5))


# --------------------------------------------------------------------------- #
# Readouts with their own Kraus operators, recorded as trajectories
# --------------------------------------------------------------------------- #
# The operators come from their definitions: A0 = diag(1, cos(theta/2)),
# A1 = diag(0, sin(theta/2)), V = R_y(phi).
class AlwaysTilt(WeakReadout):
    """V after every read, click or not."""

    def kraus(self):
        A0, A1 = meter(self.theta)
        return [ry(self.phi) @ A0, ry(self.phi) @ A1]

    def clicking_operators(self):
        return (False, True)


class RandomTilt(WeakReadout):
    """V with probability q = sin^2(theta/2) / 2, whatever the outcome."""

    def kraus(self):
        A0, A1 = meter(self.theta)
        q = np.sin(self.theta / 2) ** 2 / 2
        V = ry(self.phi)
        return [
            np.sqrt(1 - q) * A0,
            np.sqrt(1 - q) * A1,
            np.sqrt(q) * V @ A0,
            np.sqrt(q) * V @ A1,
        ]

    def clicking_operators(self):
        return (False, True, False, True)


class MixedFlip(WeakReadout):
    """After a click, X with probability sin^2(phi/2), with no coherence."""

    def kraus(self):
        A0, A1 = meter(self.theta)
        r = np.sin(self.phi / 2) ** 2
        return [A0, np.sqrt(1 - r) * A1, np.sqrt(r) * X @ A1]

    def clicking_operators(self):
        return (False, True, True)


OWN_KRAUS = [
    (AlwaysTilt, dict(theta=1.2, phi=2.1)),
    (RandomTilt, dict(theta=1.5, phi=np.pi / 2, measurement_bases=("Z", "X"))),
    (MixedFlip, dict(theta=2.2, phi=np.pi / 2, measurement_bases=("Y",))),
    # A direct read stays projective, whatever kraus() says.
    (RandomTilt, dict(theta=1.0, phi=2.0, direct_qubits=(0,), measurement_bases="Z")),
]


@pytest.mark.parametrize("cls, kwargs", OWN_KRAUS)
def test_own_kraus_click_frequencies_are_within_five_sigma_of_its_channel(cls, kwargs):
    """The exact rates come from the Kraus route on the density matrix, which applies
    the subclass's channel; the base readout with the same angles gives other rates,
    so a trajectory that ignored kraus() would fail."""
    U = random_unitary(8, 4)
    shots = 20_000
    readout = cls(**kwargs)
    clicks = record_clicks(reservoir(U), INPUTS, readout, shots=shots, random_state=6)
    got = readout.click_frequencies(clicks, 3)

    def exact(r):
        values, _ = measure_reservoir(
            reservoir(U),
            Rolling(input_reset=True),
            INPUTS[None, :, None],
            np.zeros(0),
            features=r,
        )
        return values[0]

    want = exact(cls(route="kraus", **kwargs))
    sigma = np.sqrt(want * (1 - want) / shots)
    assert np.any(np.abs(want - exact(WeakReadout(route="kraus", **kwargs))) > 10 * sigma)
    assert np.all(np.abs(got - want) <= 5 * sigma + 1e-12)


def test_own_kraus_clicks_of_one_shot_are_one_trajectory():
    """P(a click at step 0 and at step 1) with RandomTilt: the click branch is the sum
    over its two clicking operators, carried to the next step."""
    n, theta, phi = 3, 2.0, 2.4
    U = random_unitary(8, 7)
    readout = RandomTilt(
        theta, phi, qubits=(1,), measurement_bases="Z", correlation_order=1
    )
    shots = 40_000
    clicks = record_clicks(
        reservoir(U), INPUTS[:2], readout, shots=shots, random_state=9
    )[0, :, :, 0]

    A0, A1 = meter(theta)
    q = np.sin(theta / 2) ** 2 / 2
    V = ry(phi)
    click_ops = [on(np.sqrt(1 - q) * A1, 1, n), on(np.sqrt(q) * V @ A1, 1, n)]
    other_ops = [on(np.sqrt(1 - q) * A0, 1, n), on(np.sqrt(q) * V @ A0, 1, n)]

    def branch(ops, rho):
        return sum(K @ rho @ K.conj().T for K in ops)

    def amplitude(x):
        psi = np.array([np.sqrt(1 - x), np.sqrt(x)], dtype=complex)
        return np.outer(psi, psi.conj())

    zero = np.diag([1.0, 0.0]).astype(complex)
    rho = U @ kron(amplitude(INPUTS[0]), zero, zero) @ U.conj().T
    clicked = branch(click_ops, rho)
    averaged = clicked + branch(other_ops, rho)

    def next_step(state):
        rest = np.einsum("aiaj->ij", state.reshape(2, 4, 2, 4))
        return U @ np.kron(amplitude(INPUTS[1]), rest) @ U.conj().T

    p0 = np.trace(clicked).real
    p01 = np.trace(branch(click_ops, next_step(clicked))).real
    p1 = np.trace(branch(click_ops, next_step(averaged))).real
    assert abs(p01 - p0 * p1) > 0.01
    for freq, p in [
        ((clicks[:, 0] & clicks[:, 1]).mean(), p01),
        (clicks[:, 0].mean(), p0),
        (clicks[:, 1].mean(), p1),
    ]:
        assert abs(freq - p) <= 5 * np.sqrt(p * (1 - p) / shots)


def test_own_kraus_measure_and_reset_by_hand():
    """U flips qubit 1 every step. A projective read whose click resets the qubit
    clicks at every step; the plain projective read, with no reset, at every other
    one."""

    class MeasureAndReset(WeakReadout):
        def kraus(self):
            return [np.diag([1.0, 0.0]).astype(complex), X @ np.diag([0.0, 1.0])]

        def clicking_operators(self):
            return (False, True)

    U = kron(I2, X)
    inputs = np.zeros(6)
    for readout, want in [
        (MeasureAndReset(np.pi, qubits=(1,), measurement_bases="Z"), [1] * 6),
        (WeakReadout(np.pi, qubits=(1,), measurement_bases="Z"), [1, 0] * 3),
    ]:
        clicks = record_clicks(reservoir(U), inputs, readout, shots=20, random_state=1)
        np.testing.assert_array_equal(clicks[0, :, :, 0], np.tile(want, (20, 1)))


def test_own_kraus_needs_valid_clicking_operators():
    U = random_unitary(8, 2)

    def run(readout):
        record_clicks(reservoir(U), INPUTS, readout, shots=10, random_state=0)

    class NoFlags(WeakReadout):
        def kraus(self):
            return AlwaysTilt.kraus(self)

    class ShortFlags(AlwaysTilt):
        def clicking_operators(self):
            return (True,)

    class SwappedFlags(AlwaysTilt):
        def clicking_operators(self):
            return (True, False)

    class Leaky(AlwaysTilt):
        def kraus(self):
            return [0.5 * K for K in super().kraus()]

    with pytest.raises(ValueError, match="clicking_operators"):
        run(NoFlags(1.0, 0.5))
    with pytest.raises(ValueError, match="1 flags for 2"):
        run(ShortFlags(1.0, 0.5))
    with pytest.raises(ValueError, match="keep the meter"):
        run(SwappedFlags(1.0, 0.5))
    with pytest.raises(ValueError, match="trace-preserving"):
        run(Leaky(1.0, 0.5))


def test_the_base_readout_names_its_clicking_operator():
    assert WeakReadout(1.0).clicking_operators() == (False, True)


def test_record_clicks_on_a_runtime_device():
    """A fake IBM device runs the mid-circuit measurements and resets; its noise
    moves the rates, so only the shape and a loose agreement are checked."""
    pytest.importorskip("qiskit_ibm_runtime")
    from qiskit_ibm_runtime.fake_provider import FakeBrisbane

    from eigenkit.configs import QiskitRuntimeConfig
    from eigenkit.reservoir import RandomHamiltonian

    blocks = [
        AngleEncoding(1, "RY", angle="population"),
        RandomHamiltonian.preset("ising", 2, time=1.0, steps=2).sample(random_state=1),
    ]
    provider = QiskitRuntimeConfig(backend_instance=FakeBrisbane(), shots=2000)
    readout = WeakReadout(
        np.pi, np.pi, qubits=(1,), measurement_bases="Z", correlation_order=1
    )
    clicks = record_clicks(Circuit(assemble(blocks), None, provider), INPUTS[:2], readout)
    assert clicks.shape == (1, 2000, 2, 1)
    exact, _ = measure_reservoir(
        Circuit(assemble(blocks), None, "numpy"),
        Rolling(input_reset=True),
        INPUTS[None, :2, None],
        np.zeros(0),
        features=WeakReadout(
            np.pi, np.pi, qubits=(1,), measurement_bases="Z", correlation_order=1
        ),
    )
    got = readout.click_frequencies(clicks, 2)
    np.testing.assert_allclose(got, exact[0], atol=0.1)


# --------------------------------------------------------------------------- #
# Shot bootstrap
# --------------------------------------------------------------------------- #
def test_bootstrap_draws_whole_shots_per_basis():
    """Each resample takes, per basis, the shots at indices drawn with replacement
    and computes the click rates of those shots, written here by indexing."""
    rng = np.random.default_rng(1)
    clicks = (rng.random((2, 7, 4, 3)) < 0.4).astype(np.uint8)
    readout = WeakReadout(1.0, measurement_bases=("Z", "X"))
    got = readout.bootstrap_frequencies(clicks, 3, 5, random_state=9)
    draws = np.random.default_rng(9)
    for r in range(5):
        expected = []
        for b in range(2):
            idx = draws.integers(0, 7, 7)
            one = WeakReadout(1.0, measurement_bases=readout.measurement_bases[b])
            expected.append(one.click_frequencies(clicks[b : b + 1, idx], 3))
        np.testing.assert_allclose(got[r], np.concatenate(expected, axis=-1), atol=1e-15)


def test_bootstrap_spread_is_the_shot_noise():
    """With independent clicks of rate f, the spread of the resampled rates is
    sqrt(f (1 - f) / shots)."""
    rng = np.random.default_rng(2)
    shots, f = 4000, 0.3
    clicks = (rng.random((1, shots, 1, 1)) < f).astype(np.uint8)
    readout = WeakReadout(1.0, qubits=(0,), measurement_bases="Z", correlation_order=1)
    rates = readout.bootstrap_frequencies(clicks, 2, 2000, random_state=3)[:, 0, 0]
    observed = clicks.mean()
    expected = np.sqrt(observed * (1 - observed) / shots)
    assert rates.std(ddof=1) == pytest.approx(expected, rel=0.1)
    assert rates.mean() == pytest.approx(
        observed, abs=3 * expected / np.sqrt(2000) + 1e-12
    )


def test_bootstrap_refuses():
    readout = WeakReadout(1.0, measurement_bases="Z")
    clicks = np.zeros((1, 3, 2, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="n_resamples"):
        readout.bootstrap_frequencies(clicks, 3, 0)
    with pytest.raises(TypeError, match="n_resamples"):
        readout.bootstrap_frequencies(clicks, 3, 2.0)
    with pytest.raises(ValueError, match="clicks must have shape"):
        readout.bootstrap_frequencies(clicks[..., :2], 3, 2)
    with pytest.raises(ValueError, match="at least one shot"):
        readout.bootstrap_frequencies(clicks[:, :0], 3, 2)


# --------------------------------------------------------------------------- #
# Barrier
# --------------------------------------------------------------------------- #
def pauli(letter):
    return Observable(terms=(PauliTerm(1.0, ((letter, 0),)),))


def _rz_barrier_rz(barrier=True):
    gates = [Gate("RZ", (0,), (Constant(0.3),))]
    if barrier:
        gates.append(Gate("Barrier", (0, 1)))
    gates += [Gate("RZ", (0,), (Constant(0.4),)), Gate("H", (0,))]
    return CircuitSpec(n_qubits=2, n_weights=0, n_inputs=0, gates=tuple(gates))


@pytest.mark.parametrize(
    "gate",
    [
        Gate("Barrier", ()),
        Gate("Barrier", (0, 0)),
        Gate("Barrier", (0,), (Constant(0.1),)),
        Gate("Barrier", (0,), data=(1,)),
    ],
)
def test_validation_refuses_a_malformed_barrier(gate):
    spec = CircuitSpec(n_qubits=2, n_weights=0, n_inputs=0, gates=(gate,))
    with pytest.raises(ValueError, match="Barrier"):
        validate_circuit(
            spec,
            Capabilities(
                supported_gates=frozenset({"Barrier"}),
                supports_batching=False,
                supports_shots=False,
            ),
        )
    with pytest.raises(ValueError, match="Barrier"):
        Circuit(spec, pauli("Z"), "numpy")


def test_a_barrier_leaves_the_state_alone_and_stays_in_the_spec():
    with_barrier = Circuit(_rz_barrier_rz(), [pauli(p) for p in "ZXY"], "numpy")
    without = Circuit(_rz_barrier_rz(False), [pauli(p) for p in "ZXY"], "numpy")
    np.testing.assert_allclose(
        with_barrier(np.zeros(0)), without(np.zeros(0)), rtol=0, atol=1e-15
    )
    assert [g.name for g in with_barrier.spec.gates] == ["RZ", "Barrier", "RZ", "H"]
    # the adjoint runs the gates backwards: H, RZ, Barrier, RZ
    assert adjoint(_rz_barrier_rz()).gates[2] == Gate("Barrier", (0, 1))


def test_a_barrier_keeps_qiskit_from_merging_across_it():
    """Two RZ on one qubit merge into one when transpiled, but not across a barrier."""
    from qiskit import transpile

    def rz_count(spec):
        base = Circuit(spec, pauli("Z"), aer(10, 1)).compiled._base
        ops = transpile(
            base, basis_gates=["rz", "h", "cx"], optimization_level=3
        ).count_ops()
        return ops.get("rz", 0), ops.get("barrier", 0)

    assert rz_count(_rz_barrier_rz(False)) == (1, 0)
    assert rz_count(_rz_barrier_rz()) == (2, 1)


def test_the_series_has_a_barrier_before_each_step_s_measurements():
    from eigenkit.reservoir._records import _series_spec

    U = random_unitary(8, 4)
    readout = WeakReadout(1.0, qubits=(1, 2), measurement_bases="Z")
    gates = _series_spec(reservoir(U).spec, readout, "Z", 3).gates
    names = [g.name for g in gates]
    assert names.count("Barrier") == 3
    for i, g in enumerate(gates):
        if g.name == "Barrier":
            assert g.qubits == tuple(range(5))  # 3 qubits and 2 ancillas
            assert names[i + 1 : i + 3] == ["Measure", "Measure"]
            assert names[i - 1] != "Measure"


# --------------------------------------------------------------------------- #
# Windows
# --------------------------------------------------------------------------- #
def test_window_starts_by_hand():
    # The windows of the hardware runs of Franceschetto et al., arXiv:2606.18991:
    # 368 steps, overlapping by 50.
    # 0 + 368 < 1000, then 318; 318 + 368 < 1000, then 636; 636 + 368 >= 1000.
    assert window_starts(1000, 368, 50) == [0, 318, 636]
    assert window_starts(686, 368, 50) == [0, 318]  # the second ends on the last step
    assert window_starts(300, 368, 50) == [0]
    assert window_starts(10, 4, 0) == [0, 4, 8]


@pytest.mark.parametrize("n_steps", [1, 7, 50, 999])
@pytest.mark.parametrize("window, overlap", [(1, 0), (5, 2), (40, 39), (64, 0)])
def test_windows_cover_the_series_with_the_overlap(n_steps, window, overlap):
    starts = window_starts(n_steps, window, overlap)
    assert starts[0] == 0
    assert all(b - a == window - overlap for a, b in zip(starts, starts[1:]))
    assert starts[-1] + window >= n_steps
    assert len(starts) == 1 or starts[-2] + window < n_steps


def test_stitch_keeps_the_first_window_and_drops_each_later_overlap():
    """Each window holds the series where it starts, with its first `overlap` rows
    spoilt; the stitched series is the series itself."""
    series = np.arange(100.0)[:, None] * [1.0, -2.0]
    starts = window_starts(100, 30, 8)
    pieces = []
    for s in starts:
        piece = series[s : s + 30].copy()
        if s:
            piece[:8] = 1e9
        pieces.append(piece)
    np.testing.assert_array_equal(stitch_windows(pieces, starts, 100, 8), series)


def test_windows_refuse():
    with pytest.raises(ValueError, match="overlap"):
        window_starts(100, 10, 10)
    with pytest.raises(ValueError, match="overlap"):
        window_starts(100, 10, -1)
    with pytest.raises(ValueError, match="window must be at least 1"):
        window_starts(100, 0, 0)
    with pytest.raises(TypeError, match="n_steps must be an integer"):
        window_starts(10.0, 4, 0)
    with pytest.raises(TypeError, match="overlap must be an integer"):
        window_starts(10, 4, 1.0)
    piece = np.zeros((10, 2))
    with pytest.raises(ValueError, match="same nonzero length"):
        stitch_windows([piece], [0, 5], 15, 5)
    with pytest.raises(ValueError, match="past the end"):
        stitch_windows([piece, piece], [0, 8], 15, 2)
    with pytest.raises(ValueError, match="no window covers step 10"):
        stitch_windows([piece], [0], 15, 0)
    with pytest.raises(ValueError, match="n_features"):
        stitch_windows([piece, np.zeros((10, 3))], [0, 5], 15, 5)


def test_a_barrier_is_not_missing_where_it_is_dropped():
    """The device check counts only what a provider cannot run: on "numpy" the
    barrier is dropped, so nothing is missing."""
    from eigenkit.core.provider import resolve_provider
    from eigenkit.reservoir.diagnostics import _missing

    spec = _rz_barrier_rz()
    assert _missing(spec, resolve_provider("numpy").capabilities) == []
    unknown = CircuitSpec(
        n_qubits=1, n_weights=0, n_inputs=0, gates=(Gate("Reset", (0,)),)
    )
    no_reset = Capabilities(
        supported_gates=frozenset({"RZ"}), supports_batching=False, supports_shots=False
    )
    assert _missing(unknown, no_reset) == ["Reset"]


def test_the_drawers_draw_reset_measure_and_barrier():
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    from eigenkit.core.draw import draw_text
    from eigenkit.core.draw_mpl import draw_mpl

    spec = CircuitSpec(
        n_qubits=2,
        n_weights=0,
        n_inputs=0,
        gates=(
            Gate("H", (0,)),
            Gate("Barrier", (0, 1)),
            Gate("Measure", (0,), data=(0,)),
            Gate("Reset", (1,)),
        ),
    )
    draw_mpl(spec)
    text = draw_text(spec)
    assert "Barrier" in text and "Measure" in text and "Reset" in text


# --------------------------------------------------------------------------- #
# Measure and reset; PennyLane
# --------------------------------------------------------------------------- #
def pennylane(shots, seed):
    pytest.importorskip("pennylane")
    from eigenkit.configs import PennyLaneConfig

    return PennyLaneConfig(shots=shots, seed=seed)


MEASURE_RESET = CircuitSpec(
    n_qubits=2,
    n_weights=0,
    n_inputs=0,
    gates=(
        Gate("X", (0,)),
        Gate("Measure", (0,), data=(0, True)),  # reads 1, then |0>
        Gate("Measure", (0,), data=(1,)),  # reads 0
        Gate("X", (1,)),
        Gate("Measure", (1,), data=(2,)),  # reads 1, stays |1>
        Gate("Measure", (1,), data=(3,)),  # reads 1
    ),
)


@pytest.mark.parametrize("provider", ["aer", "pennylane"])
def test_a_measure_can_reset_its_qubit(provider):
    config = aer(50, 1) if provider == "aer" else pennylane(50, 1)
    bits = Circuit(MEASURE_RESET, None, config).records(np.zeros(0))
    np.testing.assert_array_equal(bits, np.tile([1, 0, 1, 1], (50, 1)))


def test_a_measure_and_reset_is_checked_and_saved():
    from eigenkit.core.wire import circuit_spec_from_json, circuit_spec_to_json

    for data in [(0, 1), (0, "yes"), (0, True, 2)]:
        spec = CircuitSpec(
            n_qubits=1, n_weights=0, n_inputs=0, gates=(Gate("Measure", (0,), data=data),)
        )
        with pytest.raises(ValueError, match="optionally"):
            validate_circuit(
                spec,
                Capabilities(
                    supported_gates=frozenset({"Measure"}),
                    supports_batching=False,
                    supports_shots=True,
                ),
            )
    loaded = circuit_spec_from_json(
        json.loads(json.dumps(circuit_spec_to_json(MEASURE_RESET)))
    )
    assert loaded.gates == MEASURE_RESET.gates


def test_pennylane_measures_only_on_default_qubit_with_shots():
    pytest.importorskip("pennylane")
    from eigenkit.configs import PennyLaneConfig
    from eigenkit.core.provider import resolve_provider

    def gates(**kwargs):
        return resolve_provider(PennyLaneConfig(**kwargs)).capabilities.supported_gates

    assert "Measure" in gates(shots=10)
    assert "Measure" not in gates()
    assert "Measure" not in gates(device_name="default.mixed", shots=10)
    assert "Reset" not in gates(shots=10)  # Rolling's input reset stays as it is
    circuit = Circuit(MEASURE_RESET, pauli("Z"), pennylane(10, 1))
    with pytest.raises(ValueError, match="records"):
        circuit(np.zeros(0))
    with pytest.raises(ValueError, match="records"):
        circuit.compiled.sample(np.zeros(0), np.zeros(0))
    with pytest.raises(ValueError, match="records"):
        circuit.compiled.probabilities(np.zeros(0), np.zeros(0))
    gap = CircuitSpec(
        n_qubits=1, n_weights=0, n_inputs=0, gates=(Gate("Measure", (0,), data=(1,)),)
    )
    with pytest.raises(ValueError, match="no Measure writes bit 0"):
        Circuit(gap, None, pennylane(10, 1)).records(np.zeros(0))


def test_without_reset_the_series_resets_by_measuring():
    """On a provider without Reset, each ancilla is reset by its own measurement,
    and the input qubit by one into a bit after the clicks."""
    from eigenkit.reservoir._records import _series_spec

    readout = WeakReadout(1.0, qubits=(1, 2), measurement_bases="Z")
    spec = _series_spec(reservoir(random_unitary(8, 4)).spec, readout, "Z", 3, True)
    assert not any(g.name == "Reset" for g in spec.gates)
    measures = [(g.qubits, g.data) for g in spec.gates if g.name == "Measure"]
    clicks = [(q, d) for q, d in measures if d[0] < 6]
    assert clicks == [
        ((3,), (0, True)),
        ((4,), (1, True)),
        ((3,), (2, True)),
        ((4,), (3, True)),
        ((3,), (4, True)),
        ((4,), (5, True)),
    ]
    assert [(q, d) for q, d in measures if d[0] >= 6] == [
        ((0,), (6, True)),
        ((0,), (7, True)),
    ]


def test_record_clicks_on_pennylane():
    """Exactly on the input with a projective read, and within 5 sigma of the exact
    rates otherwise."""
    inputs = np.array([1.0, 0.0, 1.0])
    clicks = record_clicks(
        reservoir(np.eye(4), pennylane(40, 2)),
        inputs,
        WeakReadout(np.pi, measurement_bases="Z"),
    )
    np.testing.assert_array_equal(clicks[0, :, :, 0], np.tile(inputs, (40, 1)))
    assert not clicks[0, :, :, 1].any()

    U = random_unitary(8, 4)
    shots = 3000
    readout = WeakReadout(1.2, 0.9, "x", qubits=(2, 0), measurement_bases=("Y",))
    got = readout.click_frequencies(
        record_clicks(reservoir(U, pennylane(shots, 7)), INPUTS[:3], readout), 3
    )
    exact, _ = measure_reservoir(
        reservoir(U),
        Rolling(input_reset=True),
        INPUTS[None, :3, None],
        np.zeros(0),
        features=WeakReadout(
            1.2, 0.9, "x", qubits=(2, 0), measurement_bases=("Y",), route="kraus"
        ),
    )
    sigma = np.sqrt(exact[0] * (1 - exact[0]) / shots)
    assert np.all(np.abs(got - exact[0]) <= 5 * sigma + 1e-12)
