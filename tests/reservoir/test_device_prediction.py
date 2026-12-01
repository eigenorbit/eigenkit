"""The click rates that a device would give a weak readout (`device_click_rates`).

The references: the exact click rates of the Kraus route (checked against the
reference arrays in `test_weak_readout.py`) for a device without noise; readout
errors applied here, bit by bit, to the exact joint rates; and the device circuit
read gate by gate.
"""

from __future__ import annotations

import numpy as np
import pytest

from eigenkit.core.circuit import Circuit
from eigenkit.reservoir import (
    Rolling,
    WeakReadout,
    device_click_rates,
    measure_reservoir,
)
from eigenkit.reservoir._records import _series_spec


pytest.importorskip("qiskit_aer")
pytest.importorskip("qiskit_ibm_runtime")
from qiskit_aer.noise import NoiseModel, ReadoutError  # noqa: E402
from qiskit_ibm_runtime.fake_provider import FakeMarrakesh  # noqa: E402
from weak_readout_reference import LAYOUT, chain_reservoir  # noqa: E402


DEVICE = FakeMarrakesh()
INPUTS = np.random.default_rng(0).uniform(size=10)


def exact(circuit, readout, inputs=INPUTS):
    features, _ = measure_reservoir(
        circuit,
        Rolling(input_reset=True),
        inputs[None, :, None],
        np.zeros(0),
        features=readout,
    )
    return features[0]


READOUTS = [
    # the input read directly, the hidden qubits weakly: plain, damping, tilted
    dict(theta=5 * np.pi / 8, phi=0.0, qubits=(0, 1, 3, 5), direct_qubits=(0,)),
    dict(theta=5 * np.pi / 8, phi=np.pi, qubits=(0, 1, 3, 5), direct_qubits=(0,)),
    dict(theta=5 * np.pi / 8, phi=np.pi / 2, qubits=(0, 1, 3, 5), direct_qubits=(0,)),
    # a hidden qubit read directly: measured, collapsed and carried on
    dict(
        theta=5 * np.pi / 8,
        phi=np.pi / 2,
        qubits=(0, 1, 3),
        direct_qubits=(1,),
        measurement_bases=("X",),
    ),
    # the x tilt, every qubit weakly, triples, two bases
    dict(
        theta=1.1,
        phi=0.7,
        axis="x",
        qubits=(1, 3, 5),
        correlation_order=3,
        measurement_bases=("Y", "X"),
    ),
]


@pytest.mark.parametrize("kwargs", READOUTS)
def test_without_noise_the_device_gives_the_exact_click_rates(kwargs):
    """Compiled to the device, scheduled, measurements turned into idle periods and
    the probabilities saved at the barriers: without noise, the exact features."""
    readout = WeakReadout(**kwargs)
    circuit = chain_reservoir()
    layout = LAYOUT[: 6 + len(readout.read_qubits(6)) - len(readout.direct_qubits)]
    got = device_click_rates(
        circuit, INPUTS, readout, DEVICE, layout=layout, noise_model=NoiseModel()
    )
    np.testing.assert_allclose(got.features, exact(circuit, readout), atol=1e-12)
    # The same physical qubits; the compiler may route them onto one another.
    assert sorted(got.physical_qubits) == sorted(layout)


def test_readout_errors_act_on_the_joint_rates():
    """Two read bits with readout errors (P(1|0), P(0|1)): the measured singles and
    pair, from the true joint distribution of the exact rates, by hand."""
    readout = WeakReadout(1.3, np.pi / 2, qubits=(1, 3), measurement_bases="Z")
    circuit = chain_reservoir()
    a, b, ab = exact(circuit, readout).T  # singles of 1 and 3, then their pair
    errors = {10: (0.02, 0.05), 32: (0.07, 0.01)}  # the ancillas of qubits 1 and 3
    layout = LAYOUT[:8]  # ancilla 10 of qubit 1, then 32 of qubit 3
    got = device_click_rates(
        circuit,
        INPUTS,
        readout,
        DEVICE,
        layout=layout,
        noise_model=NoiseModel(),
        readout_errors=errors,
    ).features

    def one(p10, p01):  # P(read 1 | true bit)
        return {0: p10, 1: 1 - p01}

    ra, rb = one(*errors[10]), one(*errors[32])
    true = {(1, 1): ab, (1, 0): a - ab, (0, 1): b - ab, (0, 0): 1 - a - b + ab}
    single_a = sum(p * ra[i] for (i, j), p in true.items())
    single_b = sum(p * rb[j] for (i, j), p in true.items())
    pair = sum(p * ra[i] * rb[j] for (i, j), p in true.items())
    np.testing.assert_allclose(got, np.stack([single_a, single_b, pair], 1), atol=1e-12)

    # The same errors from the noise model, without readout_errors.
    noise = NoiseModel()
    for q, (p10, p01) in errors.items():
        noise.add_readout_error(ReadoutError([[1 - p10, p10], [p01, 1 - p01]]), [q])
    from_model = device_click_rates(
        circuit, INPUTS, readout, DEVICE, layout=layout, noise_model=noise
    ).features
    np.testing.assert_allclose(from_model, got, atol=1e-12)


def _swap_before_the_last_step(placed, k: int):
    """`placed` with the first two read qubits of the last step swapped before the
    barrier that ends it, and measured where they went: what routing does when it
    moves qubits between steps, whichever the version of the transpiler."""
    from qiskit.circuit.library import SwapGate

    data = list(placed.data)
    last_barrier = max(i for i, x in enumerate(data) if x.operation.name == "barrier")
    measures = [i for i, x in enumerate(data) if x.operation.name == "measure"][-k:]
    a, b = data[measures[0]].qubits[0], data[measures[1]].qubits[0]
    data[measures[0]] = data[measures[0]].replace(qubits=(b,))
    data[measures[1]] = data[measures[1]].replace(qubits=(a,))
    moved = placed.copy_empty_like()
    for i, instruction in enumerate(data):
        if i == last_barrier:
            moved.append(SwapGate(), [a, b])
        moved.append(instruction)
    return moved


def test_each_step_takes_the_readout_errors_of_the_qubits_it_measures():
    """The read qubits move to other physical qubits at the last step, as routing
    does; each step's rates carry the readout errors of the physical qubits
    measured at that step."""
    from qiskit_ibm_runtime.fake_provider import FakeManilaV2

    from eigenkit.core.blocks import AngleEncoding, assemble
    from eigenkit.reservoir import RandomHamiltonian
    from eigenkit.reservoir._device_prediction import _bit_qubits

    family = RandomHamiltonian(
        {"ZZ": (-0.5, 0.5), "X": 0.1},
        3.0,
        4,
        2,
        order=1,
        coupling=[(0, 1), (1, 2), (2, 3), (0, 3), (0, 2), (1, 3)],
    )
    blocks = [AngleEncoding(1, "RY", angle="population"), family.sample(random_state=3)]
    circuit = Circuit(assemble(blocks), None, "numpy")
    readout = WeakReadout(
        1.0, qubits=(0, 1, 2, 3), direct_qubits=(0, 1, 2, 3), measurement_bases="Z"
    )
    inputs = INPUTS[:4]
    errors = {q: (0.01 * (q + 1), 0.02 * (5 - q)) for q in range(5)}
    device = FakeManilaV2()
    placed = device_click_rates(
        circuit, inputs, readout, device, noise_model=NoiseModel()
    ).compiled["Z"]
    moved = _swap_before_the_last_step(placed, 4)
    got = device_click_rates(
        circuit,
        inputs,
        readout,
        device,
        noise_model=NoiseModel(),
        readout_errors=errors,
        compiled={"Z": moved},
    )
    bit_qubit = _bit_qubits(moved)
    measured = [[bit_qubit[4 * s + i] for i in range(4)] for s in range(4)]
    assert measured[3] != measured[2]  # the last step reads other physical qubits
    true = exact(circuit, readout, inputs)[:, :4]
    p10 = np.array([[errors[q][0] for q in m] for m in measured])
    p01 = np.array([[errors[q][1] for q in m] for m in measured])
    expected = p10 * (1 - true) + (1 - p01) * true
    np.testing.assert_allclose(got.features[:, :4], expected, atol=1e-12)


def test_the_idle_periods_carry_the_device_decay():
    """With the device's noise, the schedule's idle periods (and the measurements
    turned into them) relax the qubits: leaving them out changes the rates."""
    readout = WeakReadout(
        5 * np.pi / 8, np.pi / 2, qubits=(0, 1, 3, 5), direct_qubits=(0,)
    )
    from eigenkit.core.backends.qiskit_aer_backend import _device_noise_model

    circuit = chain_reservoir()
    # The device's noise model, built once for both calls instead of by each.
    noise = _device_noise_model(DEVICE)
    scheduled = device_click_rates(
        circuit, INPUTS[:4], readout, DEVICE, layout=LAYOUT, noise_model=noise
    ).features
    unscheduled = device_click_rates(
        circuit,
        INPUTS[:4],
        readout,
        DEVICE,
        layout=LAYOUT,
        scheduling_method=None,
        noise_model=noise,
    ).features
    assert np.abs(scheduled - unscheduled).max() > 1e-4
    noiseless = exact(circuit, readout, INPUTS[:4])
    assert np.abs(scheduled - noiseless).max() > 1e-3  # the device's noise shows


def test_the_result_names_its_versions_and_circuits():
    readout = WeakReadout(1.0, qubits=(1, 3), measurement_bases=("Z", "X"))
    circuit = chain_reservoir()

    def run(layout):
        return device_click_rates(
            circuit, INPUTS[:3], readout, DEVICE, layout=layout, noise_model=NoiseModel()
        )

    first, again = run(LAYOUT[:8]), run(LAYOUT[:8])
    elsewhere = run([126, 125, 124, 123, 136, 143, 117, 122])
    assert set(first.versions) >= {"qiskit", "qiskit-aer", "numpy"}
    assert set(first.circuits) == {"Z", "X"}
    assert first.circuits == again.circuits
    assert first.circuits["Z"] != elsewhere.circuits["Z"]
    # inputs a little smaller: the same gates at other angles
    other = device_click_rates(
        circuit,
        INPUTS[:3] * 0.999,
        readout,
        DEVICE,
        layout=LAYOUT[:8],
        noise_model=NoiseModel(),
    )
    assert other.circuits["Z"] != first.circuits["Z"]
    assert all(len(d) == 64 for d in first.circuits.values())


def test_device_click_rates_refuses(monkeypatch):
    import eigenkit.core.backends.qiskit_aer_backend as aer_backend
    from eigenkit.core.blocks import AngleEncoding, assemble
    from eigenkit.reservoir import RandomHamiltonian

    def no_noise_model(device):
        raise AssertionError("the noise model of the device was built")

    # The layout and the width are checked before the noise model, which takes
    # seconds for a device of 156 qubits.
    monkeypatch.setattr(aer_backend, "_device_noise_model", no_noise_model)
    circuit = chain_reservoir()
    readout = WeakReadout(1.0, qubits=(1, 3), measurement_bases="Z")
    with pytest.raises(ValueError, match="layout"):
        device_click_rates(circuit, INPUTS, readout, DEVICE, layout=LAYOUT)
    wide = Circuit(
        assemble(
            [
                AngleEncoding(1, "RY", angle="population"),
                RandomHamiltonian.preset("ising", 8, time=1.0).sample(random_state=0),
            ]
        ),
        None,
        "numpy",
    )
    with pytest.raises(ValueError, match="13 qubits.*at most 12"):
        device_click_rates(wide, INPUTS, WeakReadout(1.0, qubits=(1, 2, 3, 4, 5)), DEVICE)
    monkeypatch.undo()
    with pytest.raises(ValueError, match="n_inputs = 1"):
        device_click_rates(circuit, np.ones((3, 2)), readout, DEVICE)
    with pytest.raises(TypeError, match="WeakReadout"):
        device_click_rates(circuit, INPUTS, "readout", DEVICE)

    class Control(WeakReadout):
        def kraus(self):
            return super().kraus()

    with pytest.raises(ValueError, match="overrides kraus"):
        device_click_rates(circuit, INPUTS, Control(1.0), DEVICE)


# --------------------------------------------------------------------------- #
# The circuit of a device run
# --------------------------------------------------------------------------- #
def test_a_direct_input_qubit_is_measured_itself_and_not_turned_back():
    """Qubit 0 (the input) read directly in X: measured itself, with no ancilla
    and no rotation back; qubits 1 and 3 through ancillas 6 and 7, turned back."""
    readout = WeakReadout(1.0, np.pi, qubits=(0, 1, 3), direct_qubits=(0,))
    spec = _series_spec(chain_reservoir().spec, readout, "X", 2)
    assert spec.n_qubits == 8
    gates = list(spec.gates)
    barriers = [i for i, g in enumerate(gates) if g.name == "Barrier"]
    first = gates[barriers[0] + 1 : barriers[0] + 4]
    assert [(g.name, g.qubits, g.data) for g in first] == [
        ("Measure", (0,), (0,)),
        ("Measure", (6,), (1,)),
        ("Measure", (7,), (2,)),
    ]
    back = gates[barriers[0] + 4 : barriers[0] + 6]
    assert [(g.name, g.qubits) for g in back] == [("H", (1,)), ("H", (3,))]
    before = gates[: barriers[0]]
    assert ("CNOT", (6, 1)) in [(g.name, g.qubits) for g in before]  # phi = pi
    assert not any(g.name == "CRY" and 0 in g.qubits for g in gates)
    resets = [g.qubits for g in gates[barriers[0] : barriers[1]] if g.name == "Reset"]
    assert resets == [(0,), (6,), (7,)]


def test_the_digest_reads_gates_qubits_and_angles():
    from qiskit import QuantumCircuit

    from eigenkit.reservoir._device_prediction import _digest

    def circuit(angle, qubit=0, name="rz"):
        qc = QuantumCircuit(2)
        getattr(qc, name)(angle, qubit)
        qc.cx(0, 1)
        return qc

    base = _digest(circuit(0.3))
    assert base == _digest(circuit(0.3))
    assert base == _digest(circuit(0.3 + 1e-12))  # angles to 10 digits
    assert base != _digest(circuit(0.3 + 1e-8))
    assert base != _digest(circuit(0.3, qubit=1))
    assert base != _digest(circuit(0.3, name="rx"))


def test_barriers_of_the_step_circuit_are_not_the_end_of_a_step():
    """A Barrier inside the step circuit stays in the compiled circuit; the
    probabilities are saved at the barrier that ends each step."""
    from dataclasses import replace

    from eigenkit.core.ir import Gate

    plain = chain_reservoir()
    gates = list(plain.spec.gates)
    gates.insert(1, Gate("Barrier", tuple(range(6))))
    fenced = Circuit(replace(plain.spec, gates=tuple(gates)), None, "numpy")
    readout = WeakReadout(1.0, qubits=(1, 3), measurement_bases="Z")
    got = device_click_rates(
        fenced, INPUTS[:4], readout, DEVICE, layout=LAYOUT[:8], noise_model=NoiseModel()
    )
    np.testing.assert_allclose(
        got.features, exact(plain, readout, INPUTS[:4]), atol=1e-12
    )


def test_a_qubit_s_own_readout_error_comes_before_the_one_for_every_qubit():
    from eigenkit.reservoir._device_prediction import _readout_matrix

    noise = NoiseModel()
    noise.add_all_qubit_readout_error(ReadoutError([[0.9, 0.1], [0.2, 0.8]]))
    noise.add_readout_error(ReadoutError([[0.99, 0.01], [0.03, 0.97]]), [5])
    np.testing.assert_allclose(
        _readout_matrix(noise, 5, None), [[0.99, 0.03], [0.01, 0.97]]
    )
    np.testing.assert_allclose(_readout_matrix(noise, 6, None), [[0.9, 0.2], [0.1, 0.8]])
    np.testing.assert_allclose(_readout_matrix(NoiseModel(), 6, None), np.eye(2))
    np.testing.assert_allclose(
        _readout_matrix(noise, 5, {5: (0.05, 0.07)}), [[0.95, 0.07], [0.05, 0.93]]
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    "direct, basis",
    [((0,), "Z"), ((0, 1), "X")],  # the input; then also a carried hidden qubit
)
def test_the_prediction_agrees_with_a_run_of_shots_on_the_device_noise(direct, basis):
    """The same compiled circuit run with its measurements and resets, as on the
    device, on the device's noise with shots: the click rates of the shots agree
    with the prediction (measurements as idle periods) within 5 sigma."""
    from qiskit import QuantumCircuit, transpile
    from qiskit_aer import AerSimulator

    from eigenkit.core.backends.qiskit_backend import _apply_gate_symbolic, _n_clbits
    from eigenkit.core.input_maps import apply_input_maps

    circuit = chain_reservoir()
    inputs = INPUTS[:3]
    readout = WeakReadout(
        5 * np.pi / 8,
        np.pi / 2,
        qubits=(0, 1, 3, 5),
        direct_qubits=direct,
        measurement_bases=basis,
        correlation_order=1,
    )
    layout = LAYOUT[: 6 + 4 - len(direct)] if direct == (0,) else LAYOUT[:6] + [32, 38]
    predicted = device_click_rates(circuit, inputs, readout, DEVICE, layout=layout)
    spec = _series_spec(circuit.spec, readout, basis, len(inputs))
    logical = QuantumCircuit(spec.n_qubits, _n_clbits(spec))
    angles = apply_input_maps(spec, inputs.reshape(1, -1))[0]
    for gate in spec.gates:
        _apply_gate_symbolic(logical, gate, [], list(angles))
    compiled = transpile(
        logical,
        backend=DEVICE,
        initial_layout=layout,
        optimization_level=2,
        seed_transpiler=1,
        scheduling_method="alap",
    )
    # Leave out the idle periods of the qubits the circuit does not use (in |0>).
    used = {
        compiled.find_bit(q).index
        for i in compiled.data
        if i.operation.name not in ("delay", "barrier")
        for q in i.qubits
    }
    trimmed = compiled.copy_empty_like()
    for i in compiled.data:
        on = [compiled.find_bit(q).index for q in i.qubits]
        if i.operation.name != "delay" or on[0] in used:
            trimmed.append(i)
    shots = 40_000
    from eigenkit.core.backends.qiskit_aer_backend import _device_noise_model

    memory = (
        AerSimulator(noise_model=_device_noise_model(DEVICE), seed_simulator=3)
        .run(trimmed, shots=shots, memory=True)
        .result()
        .get_memory()
    )
    bits = np.array([[int(b) for b in m.replace(" ", "")[::-1]] for m in memory])
    rates = bits.mean(0).reshape(len(inputs), 4)
    expected = predicted.features
    sigma = np.sqrt(expected * (1 - expected) / shots)
    assert np.all(np.abs(rates - expected) <= 5 * sigma + 1e-12)
