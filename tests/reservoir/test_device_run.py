"""A device run of a weak readout (`submit_clicks`, `DeviceRun`, `DeviceClicks`) and
the Qiskit Runtime settings it uses, on fake IBM devices, which run locally.

The references: the exact prediction of `device_click_rates` for the same compiled
circuit (shots against a density matrix), the readout errors of the device's noise
model, and features stitched here by hand.
"""

from __future__ import annotations

import functools
import json
import threading

import numpy as np
import pytest

from eigenkit.core.circuit import Circuit
from eigenkit.core.ir import CircuitSpec, Gate
from eigenkit.reservoir import (
    DeviceClicks,
    DeviceRun,
    WeakReadout,
    device_click_rates,
    submit_clicks,
)


pytest.importorskip("qiskit_aer")
pytest.importorskip("qiskit_ibm_runtime")
from qiskit_ibm_runtime.fake_provider import FakeMarrakesh  # noqa: E402
from weak_readout_reference import LAYOUT, chain_reservoir  # noqa: E402

from eigenkit.configs import QiskitRuntimeConfig  # noqa: E402
from eigenkit.core.backends.qiskit_aer_backend import _device_noise_model  # noqa: E402
from eigenkit.reservoir._device_prediction import (  # noqa: E402
    _bit_qubits,
    _readout_matrix,
)


class _FakeMarrakesh(FakeMarrakesh):
    """`FakeMarrakesh`, which the local mode of Qiskit Runtime does not copy.

    The local mode deep-copies the options of every job, and the backend with them.
    A copy has no simulator yet and builds the noise model of all 156 qubits again,
    about 10 s per job; this device keeps one simulator for all the jobs.
    """

    _setting_up = threading.Lock()

    def __deepcopy__(self, memo):
        return self

    def run(self, run_input, **options):
        # The jobs run in threads. The fake backend sets its simulator up on the
        # first run and adds the noise model after: a job that started meanwhile
        # would run without noise. The other jobs wait until it is set up.
        with self._setting_up:
            if self.sim is None:
                self._setup_sim()
        return super().run(run_input, **options)


DEVICE = _FakeMarrakesh()
INPUTS = np.random.default_rng(0).uniform(size=5)


@functools.cache
def device_noise():
    """The noise model of `DEVICE`, which `device_click_rates` would otherwise build
    again, for 156 qubits, on every call."""
    return _device_noise_model(DEVICE)


def runtime(shots, **kwargs):
    return QiskitRuntimeConfig(
        backend_instance=DEVICE,
        shots=shots,
        optimization_level=2,
        seed_transpiler=1,
        **kwargs,
    )


# --------------------------------------------------------------------------- #
# The Runtime settings
# --------------------------------------------------------------------------- #
def test_the_runtime_settings_are_checked():
    with pytest.raises(ValueError, match="scheduling_method"):
        QiskitRuntimeConfig(backend_instance=DEVICE, scheduling_method="later")
    with pytest.raises(ValueError, match="initial_layout"):
        QiskitRuntimeConfig(backend_instance=DEVICE, initial_layout=(1, 1))
    with pytest.raises(ValueError, match="initial_layout"):
        QiskitRuntimeConfig(backend_instance=DEVICE, initial_layout=(1, -2))
    with pytest.raises(ValueError, match="enabel"):
        QiskitRuntimeConfig(
            backend_instance=DEVICE,
            primitive_options={"dynamical_decoupling": {"enabel": False}},
        )
    with pytest.raises(ValueError, match="resilience_level"):
        QiskitRuntimeConfig(
            backend_instance=DEVICE,
            primitive="sampler",
            primitive_options={"resilience_level": 1},
        )
    assert QiskitRuntimeConfig(initial_layout=[3, 4]).initial_layout == (3, 4)
    numpy_layout = QiskitRuntimeConfig(initial_layout=np.array([3, 4])).initial_layout
    assert numpy_layout == (3, 4) and all(type(q) is int for q in numpy_layout)
    with pytest.raises(ValueError, match="initial_layout"):
        QiskitRuntimeConfig(initial_layout=(True, 2))


def test_the_layout_schedule_and_primitive_options_reach_the_job():
    spec = CircuitSpec(
        n_qubits=2,
        n_weights=0,
        n_inputs=0,
        gates=(
            Gate("X", (0,)),
            Gate("Barrier", (0, 1)),
            Gate("Measure", (0,), data=(0,)),
            Gate("Measure", (1,), data=(1,)),
        ),
    )
    config = runtime(
        200,
        initial_layout=(12, 11, 18),  # a longer layout: the first qubits are used
        scheduling_method="alap",
        primitive_options={
            "dynamical_decoupling": {"enable": False},
            "twirling": {"enable_gates": False},
        },
    )
    compiled = Circuit(spec, None, config).compiled
    placed = compiled._transpiled_circuit
    assert placed.layout.initial_index_layout()[:2] == [12, 11]
    delays = [i for i in placed.data if i.operation.name == "delay"]
    assert delays and {placed.find_bit(q).index for i in delays for q in i.qubits} <= {
        12,
        11,
    }  # the idle periods, but only on the qubits the circuit uses
    sampler = compiled._sampler()
    assert sampler.options.dynamical_decoupling.enable is False
    assert sampler.options.twirling.enable_gates is False
    bits = compiled.submit(np.zeros(0), np.zeros(0), method="records").result()
    assert bits.shape == (200, 2)
    assert bits[:, 0].mean() > 0.9 and bits[:, 1].mean() < 0.1
    with pytest.raises(ValueError, match="initial_layout has 3 qubits"):
        Circuit(
            CircuitSpec(n_qubits=4, n_weights=0, n_inputs=0, gates=()),
            None,
            config,
        )


def test_a_records_job_needs_measurements():
    spec = CircuitSpec(n_qubits=1, n_weights=0, n_inputs=0, gates=(Gate("X", (0,)),))
    from eigenkit.core.ir import Observable, PauliTerm

    z = Observable(terms=(PauliTerm(1.0, (("Z", 0),)),))
    with pytest.raises(ValueError, match="needs a circuit with Measure"):
        Circuit(spec, z, runtime(10)).compiled.submit(
            np.zeros(0), np.zeros(0), method="records"
        )


# --------------------------------------------------------------------------- #
# The run
# --------------------------------------------------------------------------- #
READOUT = WeakReadout(
    5 * np.pi / 8,
    np.pi / 2,
    qubits=(0, 1, 3, 5),
    direct_qubits=(0,),
    measurement_bases=("X",),
    correlation_order=1,
)


@pytest.mark.slow
def test_a_device_run_agrees_with_the_prediction():
    """The shots of the run, with the fake device's noise, against the exact
    prediction of the same compiled circuit; the readout calibration against the
    device's noise model; both within 5 sigma."""
    shots = 3000
    config = runtime(shots, initial_layout=tuple(LAYOUT), scheduling_method="alap")
    step = chain_reservoir()
    run = submit_clicks(Circuit(step.spec, None, config), INPUTS[:3], READOUT)
    got = run.result()
    # The circuits the run sent, not a compile of its own: compiling numeric
    # angles here gives other gates than the run's symbolic compile.
    predicted = device_click_rates(
        step,
        INPUTS[:3],
        READOUT,
        DEVICE,
        noise_model=device_noise(),
        compiled=run.compiled_circuits(0),
    )
    expected = predicted.features
    sigma = np.sqrt(expected * (1 - expected) / shots)
    assert np.all(np.abs(got.features() - expected) <= 5 * sigma + 1e-12)
    # The measured qubits: the input itself, then the ancillas of 1, 3 and 5.
    noise = device_noise()
    errors = np.array(
        [
            [_readout_matrix(noise, q, None)[1, 0], _readout_matrix(noise, q, None)[0, 1]]
            for q in (12, 10, 32, 38)
        ]
    )
    sigma = np.sqrt(np.clip(errors * (1 - errors), 1e-6, None) / shots)
    assert np.all(np.abs(got.readout_errors - errors) <= 5 * sigma)


class _Service:
    """Looks a job up by id, as QiskitRuntimeService.job does."""

    def __init__(self):
        self.jobs = {}

    def job(self, job_id):
        return self.jobs[job_id]


def test_a_saved_run_attaches_to_its_jobs(monkeypatch):
    """Saved to JSON, a run is rebuilt in another process and attaches to the same
    jobs: the same clicks, nothing submitted."""
    service = _Service()
    monkeypatch.setattr(DEVICE, "service", service, raising=False)
    config = runtime(100)
    circuit = Circuit(chain_reservoir().spec, None, config)
    # NumPy integers, as a window computed from an array gives: the saved run is
    # still plain JSON.
    run = submit_clicks(
        circuit, INPUTS[:5], READOUT, window=np.int64(3), overlap=np.int64(1)
    )
    for entry, handle in zip(run.entries, run._handles):
        service.jobs[entry["job_id"]] = handle._job
    assert [(e["kind"], e.get("start")) for e in run.entries] == [
        ("calibration", None),
        ("calibration", None),
        ("series", 0),
        ("series", 2),
    ]
    saved = json.loads(json.dumps(run.to_json()))
    import eigenkit.core.backends.qiskit_runtime_backend as runtime_backend

    def no_submit(*args, **kwargs):
        raise AssertionError("a job was submitted")

    monkeypatch.setattr(runtime_backend.QiskitRuntimeCompiled, "submit", no_submit)
    again = DeviceRun.from_json(saved, circuit)
    assert again.job_ids() == run.job_ids()
    first, second = run.result(), again.result()
    assert first.clicks.keys() == second.clicks.keys()
    for key in first.clicks:
        np.testing.assert_array_equal(first.clicks[key], second.clicks[key])
    np.testing.assert_array_equal(first.readout_errors, second.readout_errors)
    # P(1|0) and P(0|1) of the four measured qubits: small, as on a device.
    assert first.readout_errors.shape == (4, 2)
    assert np.all(first.readout_errors < 0.2)
    errors = first.readout_error_map()
    assert sorted(errors) == sorted(run.measured_qubits) and len(errors) == 4
    # The calibration jobs measure each read qubit on the physical qubit that the
    # series measures it on at step 0, although the provider sets no layout.
    for entry, compiled in zip(run.entries, run.circuits):
        qubit = _bit_qubits(compiled)
        if entry["kind"] == "calibration":
            assert tuple(qubit[k] for k in range(4)) == run.measured_qubits
    saved["window"] = 4
    with pytest.raises(ValueError, match="do not match"):
        DeviceRun.from_json(saved, circuit)
    saved["window"] = 3
    other = Circuit(chain_reservoir(steps=2).spec, None, config)
    with pytest.raises(ValueError, match="not the step circuit"):
        DeviceRun.from_json(saved, other)


def test_the_windows_are_stitched_by_hand():
    """Two windows of 3 steps overlapping by 1: the first window gives steps 0-2,
    the second (from step 2) its steps 1-2, which are steps 3-4."""
    readout = WeakReadout(1.0, qubits=(1,), measurement_bases=("Z",), correlation_order=1)
    first = np.zeros((4, 3, 1), dtype=np.uint8)
    first[:, 1] = 1  # step 1 always clicks
    second = np.zeros((4, 3, 1), dtype=np.uint8)
    second[:2, 0] = 1  # dropped: the overlap
    second[:1, 2] = 1  # step 4: one shot in four
    clicks = DeviceClicks(readout, 3, 5, 1, {(0, "Z"): first, (2, "Z"): second})
    np.testing.assert_allclose(clicks.features()[:, 0], [0, 1, 0, 0, 0.25])


def test_submit_clicks_refuses():
    with pytest.raises(ValueError, match="does not"):
        submit_clicks(chain_reservoir(), INPUTS, READOUT)
    circuit = Circuit(chain_reservoir().spec, None, runtime(10))
    with pytest.raises(ValueError, match="n_inputs = 1"):
        submit_clicks(circuit, np.ones((3, 2)), READOUT)
    with pytest.raises(TypeError, match="WeakReadout"):
        submit_clicks(circuit, INPUTS, "readout")
    with pytest.raises(ValueError, match="overlap"):
        submit_clicks(circuit, INPUTS, READOUT, window=2, overlap=2)
    with pytest.raises(ValueError, match="window must be at least 1"):
        submit_clicks(circuit, INPUTS, READOUT, window=0)
    with pytest.raises(TypeError, match="window must be an integer"):
        submit_clicks(circuit, INPUTS, READOUT, window=2.0)


def test_a_least_busy_run_sends_every_job_to_one_device(monkeypatch):
    """With `backend_name="least_busy"`, the service is asked once, when the step
    circuit is compiled, and every job of the run, the calibration included, goes
    to that device, although the service would name another one each time."""
    import itertools
    import warnings

    from qiskit_ibm_runtime.fake_provider import FakeBelemV2, FakeManilaV2, FakeQuitoV2

    import eigenkit.core.backends.qiskit_runtime_backend as runtime_backend
    from eigenkit.core.blocks import AngleEncoding, assemble
    from eigenkit.reservoir import RandomHamiltonian

    class Service:
        def __init__(self):
            self.devices = itertools.cycle([FakeManilaV2(), FakeBelemV2(), FakeQuitoV2()])
            self.asked = 0

        def least_busy(self, operational=True, simulator=False):
            self.asked += 1
            return next(self.devices)

    service = Service()
    monkeypatch.setattr(runtime_backend, "_resolve_service", lambda config: service)
    family = RandomHamiltonian(
        {"ZZ": (-0.5, 0.5), "X": 0.1}, 3.0, 3, 1, order=1, coupling=[(0, 1), (1, 2)]
    )
    spec = assemble(
        [AngleEncoding(1, "RY", angle="population"), family.sample(random_state=3)]
    )
    config = QiskitRuntimeConfig(backend_name="least_busy", shots=20, seed_transpiler=1)
    circuit = Circuit(spec, None, config)
    readout = WeakReadout(1.0, 0.5, qubits=(1, 2), measurement_bases=("Z",))
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        run = submit_clicks(circuit, INPUTS[:4], readout, window=2)
    assert [e["kind"] for e in run.entries] == ["calibration"] * 2 + ["series"] * 2
    assert service.asked == 1
    assert len({type(h._job.backend()).__name__ for h in run._handles}) == 1


def test_a_run_made_by_hand_has_no_jobs_to_collect():
    run = DeviceRun(readout=READOUT, inputs=np.zeros((2, 1)), window=None, overlap=0)
    with pytest.raises(ValueError, match="no jobs to collect"):
        run.result()


class _Done:
    """A handle whose job is done, with the given bits."""

    def __init__(self, bits):
        self.bits = np.asarray(bits, dtype=np.uint8)

    def result(self):
        return self.bits


def test_the_calibration_and_the_clicks_are_read_by_hand():
    """Prepared 0: qubit 1 reads 1 in one shot of four, P(1|0) = 0.25; prepared 1:
    qubit 0 reads 0 in two of four, P(0|1) = 0.5. The clicks of one window of 2
    steps, 2 read qubits, are bits t * 2 + k; later bits (resets) are dropped."""
    readout = WeakReadout(
        1.0, qubits=(0, 1), measurement_bases=("Z",), correlation_order=1
    )
    run = DeviceRun(
        readout=readout,
        inputs=np.zeros((2, 1)),
        window=None,
        overlap=0,
        entries=[
            {"kind": "calibration", "prepared": 0, "job_id": "a"},
            {"kind": "calibration", "prepared": 1, "job_id": "b"},
            {"kind": "series", "basis": "Z", "start": 0, "n_steps": 2, "job_id": "c"},
        ],
        measured_qubits=(7, 9),
    )
    run._circuit = chain_reservoir()
    run._handles = [
        _Done([[0, 0], [0, 1], [0, 0], [0, 0]]),
        _Done([[1, 1], [0, 1], [1, 1], [0, 1]]),
        _Done([[1, 0, 0, 1, 1], [1, 1, 0, 0, 0]]),
    ]
    got = run.result()
    np.testing.assert_allclose(got.readout_errors, [[0.0, 0.5], [0.25, 0.0]])
    assert got.readout_error_map() == {7: (0.0, 0.5), 9: (0.25, 0.0)}
    np.testing.assert_array_equal(
        got.clicks[(0, "Z")], [[[1, 0], [0, 1]], [[1, 1], [0, 0]]]
    )


def test_a_run_writes_the_inputs_through_the_input_maps():
    """The input qubit read directly holds the input, 0 or 1 (written by RY with
    the input map of a population): every shot reads it, up to the device's readout
    error, in windows of 2 steps with a last window of 1."""
    from dataclasses import replace

    from eigenkit import AngleEncoding
    from eigenkit.core import assemble
    from eigenkit.core.ir import Constant

    # The input on qubit 0; qubit 1, hidden, holds |0>.
    encoding = assemble([AngleEncoding(1, "RY", angle="population")])
    spec = replace(
        encoding,
        n_qubits=2,
        gates=encoding.gates + (Gate("RZ", (1,), (Constant(0.0),)),),
    )

    readout = WeakReadout(
        1.0, qubits=(0,), direct_qubits=(0,), measurement_bases="Z", correlation_order=1
    )
    inputs = np.array([1.0, 0.0, 1.0, 1.0, 0.0])
    run = submit_clicks(
        Circuit(spec, None, runtime(200)), inputs, readout, window=2, calibrate=False
    )
    assert [e["start"] for e in run.entries] == [0, 2, 4]
    got = run.result()
    assert got.clicks[(4, "Z")].shape == (200, 1, 1)
    np.testing.assert_allclose(got.features()[:, 0], inputs, atol=0.1)
    with pytest.raises(ValueError, match="calibration"):
        got.readout_error_map()


def test_the_prediction_takes_readout_errors_by_physical_qubit():
    from qiskit_aer.noise import NoiseModel

    step = chain_reservoir()
    readout = WeakReadout(1.0, qubits=(1, 3), measurement_bases="Z")
    with pytest.raises(TypeError, match="physical qubits"):
        device_click_rates(
            step,
            INPUTS[:2],
            readout,
            DEVICE,
            layout=LAYOUT[:8],
            noise_model=NoiseModel(),
            readout_errors=np.array([[0.1, 0.2], [0.0, 0.1]]),
        )


# --------------------------------------------------------------------------- #
# The circuits a run ran
# --------------------------------------------------------------------------- #
#: Two bases, so that the circuits of a window are told apart by their basis.
TWO_BASES = WeakReadout(
    5 * np.pi / 8,
    np.pi / 2,
    qubits=(0, 1, 3, 5),
    direct_qubits=(0,),
    measurement_bases=("X", "Z"),
    correlation_order=1,
)


def _sent_to_the_sampler(monkeypatch):
    """Every PUB a job hands the sampler, bound to its parameter values: the
    circuits the device receives."""
    import eigenkit.core.backends.qiskit_runtime_backend as runtime_backend

    sent = []
    original = runtime_backend.QiskitRuntimeCompiled._sampler

    class Recording:
        def __init__(self, sampler):
            self._sampler = sampler

        def __getattr__(self, name):
            return getattr(self._sampler, name)

        def run(self, pubs, *args, **kwargs):
            for circuit, values in pubs:
                sent.append(circuit.assign_parameters(np.asarray(values).ravel()))
            return self._sampler.run(pubs, *args, **kwargs)

    def sampler(self):
        return Recording(original(self))

    monkeypatch.setattr(runtime_backend.QiskitRuntimeCompiled, "_sampler", sampler)
    return sent


def test_a_run_keeps_the_circuits_its_jobs_ran(monkeypatch):
    sent = _sent_to_the_sampler(monkeypatch)
    circuit = Circuit(chain_reservoir().spec, None, runtime(20))
    run = submit_clicks(circuit, INPUTS[:5], TWO_BASES, window=3, overlap=1)
    # Two calibrations, then each window in the order of the bases.
    order = [(e["kind"], e.get("start"), e.get("basis")) for e in run.entries]
    assert order == [
        ("calibration", None, None),
        ("calibration", None, None),
        ("series", 0, "X"),
        ("series", 0, "Z"),
        ("series", 2, "X"),
        ("series", 2, "Z"),
    ]
    assert len(run.circuits) == len(sent) == 6
    for kept, ran in zip(run.circuits, sent):
        assert not kept.parameters
        assert kept == ran
    assert run.compiled_circuits(0) == {"X": sent[2], "Z": sent[3]}
    assert run.compiled_circuits(2) == {"X": sent[4], "Z": sent[5]}
    with pytest.raises(ValueError, match="no window starts at 1"):
        run.compiled_circuits(1)


def test_a_saved_run_attaches_without_compiling(monkeypatch):
    """With its circuits saved (QPY), a run attaches to its jobs and nothing is
    compiled; the circuits come back equal. Without them, or with circuits this
    Qiskit cannot read, it compiles again."""
    import eigenkit.core.backends.qiskit_runtime_backend as runtime_backend

    service = _Service()
    monkeypatch.setattr(DEVICE, "service", service, raising=False)
    circuit = Circuit(chain_reservoir().spec, None, runtime(50))
    run = submit_clicks(circuit, INPUTS[:5], READOUT, window=3, overlap=1)
    for entry, handle in zip(run.entries, run._handles):
        service.jobs[entry["job_id"]] = handle._job
    saved = json.loads(json.dumps(run.to_json()))
    assert isinstance(saved["qpy"], str) and saved["qpy_qiskit"]

    def no_compile(*args, **kwargs):
        raise AssertionError("a circuit was compiled")

    monkeypatch.setattr(runtime_backend.QiskitRuntimeCompiled, "__init__", no_compile)
    again = DeviceRun.from_json(saved, circuit)
    assert again.circuits == run.circuits
    first, second = run.result(), again.result()
    for key in first.clicks:
        np.testing.assert_array_equal(first.clicks[key], second.clicks[key])
    np.testing.assert_array_equal(first.readout_errors, second.readout_errors)
    # The width of the bits is checked against the circuit's.
    job = run.entries[2]["job_id"]
    n_bits = run.circuits[2].num_clbits
    wrong = circuit.provider.attach_records(job, n_bits + 1)
    # The handle reports a result it cannot decode as a ValueError.
    with pytest.raises(
        ValueError, match=f"have {n_bits} classical bits, and its circuit {n_bits + 1}"
    ):
        wrong.result()
    monkeypatch.undo()
    monkeypatch.setattr(DEVICE, "service", service, raising=False)
    older = {k: v for k, v in saved.items() if k not in ("qpy", "qpy_qiskit")}
    rebuilt = DeviceRun.from_json(older, circuit)
    assert rebuilt.circuits == []
    for key, clicks in rebuilt.result().clicks.items():
        np.testing.assert_array_equal(clicks, first.clicks[key])
    unreadable = dict(saved, qpy="bm90IGEgUVBZIGZpbGU=")
    with pytest.warns(RuntimeWarning, match="compiled again"):
        fallback = DeviceRun.from_json(unreadable, circuit)
    assert fallback.circuits == []
    for key, clicks in fallback.result().clicks.items():
        np.testing.assert_array_equal(clicks, first.clicks[key])
    again.circuits = again.circuits[:3]
    short = dict(saved, qpy=again.to_json()["qpy"])
    with pytest.raises(ValueError, match="3 circuits for 4 jobs"):
        DeviceRun.from_json(short, circuit)


def test_the_prediction_of_the_circuits_a_run_ran():
    """Without noise, the circuits the run sent give the exact click rates of the
    Kraus route; the prediction keeps them and names them by their digest."""
    from qiskit_aer.noise import NoiseModel
    from test_device_prediction import exact

    from eigenkit.reservoir._device_prediction import _digest

    step = chain_reservoir()
    config = runtime(10, initial_layout=tuple(LAYOUT), scheduling_method="alap")
    run = submit_clicks(Circuit(step.spec, None, config), INPUTS[:4], TWO_BASES)
    ran = run.compiled_circuits(0)
    predicted = device_click_rates(
        step, INPUTS[:4], TWO_BASES, DEVICE, noise_model=NoiseModel(), compiled=ran
    )
    np.testing.assert_allclose(
        predicted.features, exact(step, TWO_BASES, INPUTS[:4]), rtol=0, atol=1e-10
    )
    assert predicted.compiled == ran
    assert predicted.circuits == {b: _digest(ran[b]) for b in ("X", "Z")}
    assert predicted.physical_qubits[: len(LAYOUT)] == tuple(LAYOUT)


def test_the_schedule_of_given_circuits_is_read_from_them():
    """A hidden qubit read directly is carried on, so the idle period of its
    measurement decays it. An unscheduled run has no such period: whatever
    scheduling_method says, its circuits give the same prediction, and a
    scheduled compile of the same series a different one."""
    readout = WeakReadout(
        5 * np.pi / 8,
        0.0,
        qubits=(0, 1, 3),
        direct_qubits=(0, 1),
        measurement_bases=("Z",),
        correlation_order=1,
    )
    step = chain_reservoir()
    # The chain, then the ancilla of qubit 3 (qubits 0 and 1 are read directly).
    layout = LAYOUT[:6] + [32]
    config = runtime(10, initial_layout=tuple(layout))
    run = submit_clicks(Circuit(step.spec, None, config), INPUTS[:3], readout)
    ran = run.compiled_circuits(0)
    assert not any(i.operation.name == "delay" for i in ran["Z"].data)
    kwargs = dict(noise_model=device_noise(), compiled=ran)
    a = device_click_rates(
        step, INPUTS[:3], readout, DEVICE, scheduling_method="alap", **kwargs
    )
    b = device_click_rates(
        step, INPUTS[:3], readout, DEVICE, scheduling_method=None, **kwargs
    )
    np.testing.assert_array_equal(a.features, b.features)
    scheduled = device_click_rates(
        step, INPUTS[:3], readout, DEVICE, layout=layout, noise_model=device_noise()
    )
    assert np.abs(scheduled.features - a.features).max() > 1e-6


def test_a_prediction_saves_its_circuits_and_predicts_them_again():
    import io

    from qiskit import qpy

    step = chain_reservoir()
    noise = device_noise()
    first = device_click_rates(
        step, INPUTS[:3], TWO_BASES, DEVICE, layout=LAYOUT, noise_model=noise
    )
    assert list(first.compiled) == ["X", "Z"]
    loaded = qpy.load(io.BytesIO(first.to_qpy()))
    assert loaded == [first.compiled["X"], first.compiled["Z"]]
    again = device_click_rates(
        step,
        INPUTS[:3],
        TWO_BASES,
        DEVICE,
        noise_model=noise,
        compiled=dict(zip(("X", "Z"), loaded)),
    )
    # Aer's density matrix sums in parallel threads, which can move the last bit.
    np.testing.assert_allclose(again.features, first.features, rtol=0, atol=1e-12)
    assert again.circuits == first.circuits
    swapped = device_click_rates(
        step,
        INPUTS[:3],
        TWO_BASES,
        DEVICE,
        noise_model=noise,
        compiled={"X": loaded[1], "Z": loaded[0]},
    )
    assert np.abs(swapped.features - first.features).max() > 1e-3


def test_compiled_circuits_are_checked():
    step = chain_reservoir()
    noise = device_noise()
    first = device_click_rates(
        step, INPUTS[:3], TWO_BASES, DEVICE, layout=LAYOUT, noise_model=noise
    )
    with pytest.raises(ValueError, match="no circuit for the basis 'Z'"):
        device_click_rates(
            step,
            INPUTS[:3],
            TWO_BASES,
            DEVICE,
            noise_model=noise,
            compiled={"X": first.compiled["X"]},
        )
    with pytest.raises(ValueError, match="classical bits"):
        device_click_rates(
            step,
            INPUTS[:2],
            TWO_BASES,
            DEVICE,
            noise_model=noise,
            compiled=first.compiled,
        )
    compiled = Circuit(step.spec, None, runtime(10)).compiled
    with pytest.raises(ValueError, match="free parameters"):
        device_click_rates(
            step,
            INPUTS[:3],
            READOUT,
            DEVICE,
            noise_model=noise,
            compiled={"X": compiled._transpiled_circuit},
        )


def test_attach_records_refuses():
    from eigenkit.core.backends.qiskit_runtime_backend import QiskitRuntimeBackend

    provider = QiskitRuntimeBackend(runtime(10))
    with pytest.raises(ValueError, match="job_id"):
        provider.attach_records("not a job id", 4)
    with pytest.raises(ValueError, match="n_bits"):
        provider.attach_records("abc", 0)
    with pytest.raises(ValueError, match="QiskitRuntimeService"):
        QiskitRuntimeBackend(
            QiskitRuntimeConfig(backend_instance=FakeMarrakesh())
        ).attach_records("abc", 4)
