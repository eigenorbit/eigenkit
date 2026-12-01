"""A device run of a weak readout: submit its jobs, keep their ids, collect the clicks."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import warnings
import zlib
from collections.abc import Mapping
from dataclasses import dataclass, field, replace

import numpy as np

from eigenkit.core.circuit import Circuit
from eigenkit.core.input_maps import apply_input_maps
from eigenkit.core.ir import CircuitSpec, Gate
from eigenkit.core.wire import circuit_spec_to_json

from ._device_prediction import _bit_qubits, _qpy_bytes, _versions
from ._records import (
    _check_readout,
    _device_ancillas,
    _series,
    _series_spec,
    stitch_windows,
    window_starts,
)
from .weak import WeakReadout, _positive_int


def _calibration_targets(step: CircuitSpec, readout: WeakReadout) -> list[int]:
    """The qubits of a device read: each read qubit's ancilla, or the qubit itself if
    read directly, in the order of the read qubits."""
    ancilla = _device_ancillas(step, readout)
    return [ancilla.get(q, q) for q in readout.read_qubits(step.n_qubits)]


def _calibration_spec(
    step: CircuitSpec, readout: WeakReadout, prepared: int
) -> CircuitSpec:
    """The qubits of a device read, prepared in |`prepared`> and measured into bits
    `0` to `m - 1`."""
    n = step.n_qubits
    ancilla = _device_ancillas(step, readout)
    targets = _calibration_targets(step, readout)
    gates = [Gate(name="X", qubits=(q,)) for q in targets] if prepared else []
    gates.append(Gate(name="Barrier", qubits=tuple(range(n + len(ancilla)))))
    gates += [Gate(name="Measure", qubits=(q,), data=(k,)) for k, q in enumerate(targets)]
    return CircuitSpec(
        n_qubits=n + len(ancilla), n_weights=0, n_inputs=0, gates=tuple(gates)
    )


def _spec_digest(spec: CircuitSpec) -> str:
    """A SHA-256 of the step circuit, to tell another reservoir from this one."""
    text = json.dumps(circuit_spec_to_json(spec), sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def _measured_qubits(compiled, m: int) -> tuple | None:
    """The physical qubit that each of the bits `0` to `m - 1` is measured on, from
    the circuit compiled for the device, or `None` if the provider does not say."""
    if not hasattr(compiled, "transpiled_circuit"):
        return None
    qubit = _bit_qubits(compiled.transpiled_circuit(measured=False))
    return (
        tuple(qubit[k] for k in range(m)) if all(k in qubit for k in range(m)) else None
    )


def _pinned_provider(circuit: Circuit):
    """The provider of `circuit`, with the device that compiling `circuit` found
    passed as `backend_instance`, so that every job of a run goes to that device.

    With `backend_name="least_busy"`, each compile asks the service again, and the
    jobs of one run could go to different devices. A provider that already has a
    `backend_instance`, or that names no device, is returned as it is.
    """
    config = getattr(circuit.provider, "config", None)
    device = getattr(circuit.compiled, "_backend", None)
    if device is None or getattr(config, "backend_instance", device) is not None:
        return circuit.provider
    return replace(config, backend_instance=device)


def _calibration_provider(provider, spec: CircuitSpec, targets, measured):
    """`provider` with an `initial_layout` that puts each calibration target on the
    physical qubit the series measures it on, or `provider` itself if it takes no
    layout.

    The calibration has no two-qubit gate, so the transpiler keeps this layout; the
    other qubits of `spec` take the remaining physical qubits, in increasing order.
    """
    config = getattr(provider, "config", provider)
    if measured is None or not hasattr(config, "initial_layout"):
        return provider
    layout = [None] * spec.n_qubits
    for logical, physical in zip(targets, measured):
        layout[logical] = int(physical)
    spare = (q for q in range(len(layout) + max(measured) + 1) if q not in measured)
    layout = [q if q is not None else next(spare) for q in layout]
    return replace(config, initial_layout=tuple(layout))


def _pack_circuits(circuits) -> str:
    """The circuits in one QPY file, compressed, as text that JSON can store."""
    return base64.b64encode(zlib.compress(_qpy_bytes(circuits), 9)).decode("ascii")


def _unpack_circuits(text: str) -> list:
    """The circuits that `_pack_circuits` stored."""
    from qiskit import qpy

    return qpy.load(io.BytesIO(zlib.decompress(base64.b64decode(text))))


def _jobs_of(
    circuit: Circuit,
    readout: WeakReadout,
    x: np.ndarray,
    window: int | None,
    overlap: int,
    calibrate: bool,
) -> list[tuple[dict, CircuitSpec, np.ndarray]]:
    """`(entry, spec, inputs)` for every job of the run, in submission order."""
    step = circuit.spec
    n_steps = len(x)
    starts = window_starts(n_steps, window or n_steps, overlap)
    out = []
    if calibrate:
        for prepared in (0, 1):
            out.append(
                (
                    {"kind": "calibration", "prepared": prepared},
                    _calibration_spec(step, readout, prepared),
                    np.zeros(0),
                )
            )
    for start in starts:
        part = x[start : start + (window or n_steps)]
        for basis in readout.measurement_bases:
            out.append(
                (
                    {
                        "kind": "series",
                        "basis": basis,
                        "start": int(start),
                        "n_steps": len(part),
                    },
                    _series_spec(step, readout, basis, len(part)),
                    part.reshape(-1),
                )
            )
    return out


@dataclass
class DeviceClicks:
    """The clicks of a device run, from [`DeviceRun.result()`][eigenkit.reservoir.DeviceRun.result].

    Attributes:
        readout: The weak readout of the run.
        n_qubits: The number of qubits of the step circuit, without the ancillas.
        n_steps: The length of the input series.
        overlap: The steps that a window shares with the one before.
        clicks: For each window and basis, `(start, basis)`, the clicks of every
            shot, of shape `(shots, n_steps, m)` with the `m` read qubits in
            increasing order.
        readout_errors: For each read qubit, in increasing order, `(P(1|0), P(0|1))`
            measured by the calibration jobs, or `None` without them.
        measured_qubits: The physical qubit measured for each read qubit, in
            increasing order (its ancilla's, or its own if read directly), or `None`
            if the provider does not say.
    """

    readout: WeakReadout
    n_qubits: int
    n_steps: int
    overlap: int
    clicks: dict = field(default_factory=dict)
    readout_errors: np.ndarray | None = None
    measured_qubits: tuple | None = None

    def readout_error_map(self) -> dict:
        """The readout errors by physical qubit, `{qubit: (P(1|0), P(0|1))}`, which
        [`device_click_rates()`][eigenkit.reservoir.device_click_rates] takes as
        `readout_errors`.

        Returns:
            The readout errors of the measured qubits.

        Raises:
            ValueError: Without calibration jobs, or if the provider did not say
                which physical qubits were measured.
        """
        if self.readout_errors is None or self.measured_qubits is None:
            raise ValueError(
                "readout_error_map needs the calibration jobs and the measured "
                "physical qubits"
            )
        return {
            int(q): (float(p10), float(p01))
            for q, (p10, p01) in zip(self.measured_qubits, self.readout_errors)
        }

    def features(self) -> np.ndarray:
        """The click rates of the whole series: per basis, the windows stitched
        (each window after the first drops its first `overlap` steps).

        Returns:
            The features, of shape `(n_steps, n_features)`, in the order of the
                features of the readout.
        """
        blocks = []
        for basis in self.readout.measurement_bases:
            one = replace(self.readout, measurement_bases=(basis,))
            keys = sorted(k for k in self.clicks if k[1] == basis)
            pieces = [
                one.click_frequencies(self.clicks[k][None], self.n_qubits) for k in keys
            ]
            blocks.append(
                stitch_windows(pieces, [k[0] for k in keys], self.n_steps, self.overlap)
            )
        return np.concatenate(blocks, axis=1)


@dataclass
class DeviceRun:
    """The submitted jobs of a device run of a weak readout, from
    [`submit_clicks()`][eigenkit.reservoir.submit_clicks].

    `to_json()` keeps what is needed to collect the results later, in another
    process: the inputs, the windows, the IBM job id of each job and the circuit
    each job ran. [`DeviceRun.from_json()`][eigenkit.reservoir.DeviceRun.from_json]
    attaches to the jobs again.

    Attributes:
        readout: The weak readout of the run.
        inputs: The input series, of shape `(n_steps, n_inputs)`.
        window: The largest number of steps in one circuit, or `None` for the
            whole series in one circuit.
        overlap: The steps that a window shares with the one before.
        entries: One dictionary per job, in submission order: `kind`
            (`"calibration"` or `"series"`), `prepared` for a calibration, or
            `basis`, `start` and `n_steps` for a window, and `job_id`.
        measured_qubits: The physical qubit measured for each read qubit, or
            `None` if the provider does not say.
        weights: The weights of the reservoir.
        circuit_digest: A SHA-256 of the step circuit, which `from_json()` checks.
        circuits: The circuit each job ran, in submission order: compiled for the
            device, with the values of its parameters, as a `qiskit.QuantumCircuit`,
            before any dynamical decoupling or twirling that the service adds.
            [`device_click_rates()`][eigenkit.reservoir.device_click_rates] with
            `compiled=run.compiled_circuits(start)` predicts the clicks of exactly
            these circuits.
    """

    readout: WeakReadout
    inputs: np.ndarray
    window: int | None
    overlap: int
    entries: list = field(default_factory=list)
    measured_qubits: tuple | None = None
    weights: list = field(default_factory=list)
    circuit_digest: str = ""
    circuits: list = field(default_factory=list, repr=False)
    _circuit: Circuit | None = field(default=None, init=False, repr=False)
    _handles: list = field(default_factory=list, init=False, repr=False)

    def job_ids(self) -> list[str]:
        """The IBM job ids, in submission order.

        Returns:
            The job ids.
        """
        return [e["job_id"] for e in self.entries]

    def compiled_circuits(self, start: int = 0) -> dict:
        """The circuits that the jobs of one window ran, by measurement basis.

        Args:
            start (int): The first step of the window, as in `entries`. Default:
                `0`, the first window.

        Returns:
            `{basis: QuantumCircuit}`, the compiled circuits with the values of
                their parameters.

        Raises:
            ValueError: If no window starts at `start`, or the run kept no circuits.
        """
        if len(self.circuits) != len(self.entries):
            raise ValueError("this run kept no circuits")
        out = {
            e["basis"]: c
            for e, c in zip(self.entries, self.circuits)
            if e["kind"] == "series" and e["start"] == start
        }
        if not out:
            starts = sorted({e["start"] for e in self.entries if e["kind"] == "series"})
            raise ValueError(
                f"no window starts at {start}; the windows start at {starts}"
            )
        return out

    def to_json(self) -> dict:
        """What `from_json()` needs to attach to the jobs again, with the circuit
        each job ran (one QPY file, compressed and base64-encoded, under `"qpy"`).

        Returns:
            A dictionary that JSON can store.
        """
        saved = {
            "__device_run__": 1,
            "readout": self.readout.to_json_dict(),
            "inputs": np.asarray(self.inputs).tolist(),
            "window": self.window,
            "overlap": self.overlap,
            "entries": [dict(e) for e in self.entries],
            "measured_qubits": None
            if self.measured_qubits is None
            else list(self.measured_qubits),
            "weights": list(self.weights),
            "circuit": self.circuit_digest,
        }
        if self.circuits:
            saved["qpy"] = _pack_circuits(self.circuits)
            saved["qpy_qiskit"] = _versions()["qiskit"]
        return saved

    @classmethod
    def from_json(cls, data: Mapping, circuit: Circuit) -> "DeviceRun":
        """Attach to the jobs of a run saved by `to_json()`.

        Nothing is submitted. A run saved with its circuits (`"qpy"`) keeps them,
        and nothing is compiled. Without saved circuits, or if this version of
        Qiskit cannot read them (with a warning), the circuits are compiled again
        from `circuit` and the saved inputs.

        Args:
            data (Mapping): The output of `to_json()`.
            circuit (Circuit): The reservoir step circuit the run was submitted
                with, on the same provider.

        Returns:
            The run, whose `result()` waits for the jobs and collects them.

        Raises:
            ValueError: If `circuit` is not the step circuit of the saved run (its
                SHA-256 differs), the saved jobs contradict the saved readout,
                inputs and windows, or the saved circuits are not one per job.
        """
        if data.get("circuit") != _spec_digest(circuit.spec):
            raise ValueError(
                "circuit is not the step circuit that the saved run was submitted with"
            )
        readout = WeakReadout.from_json_dict(dict(data["readout"]))
        x = np.asarray(data["inputs"], dtype=np.float64)
        jobs = _jobs_of(
            circuit,
            readout,
            x,
            data["window"],
            data["overlap"],
            any(e["kind"] == "calibration" for e in data["entries"]),
        )
        saved = [{k: v for k, v in e.items() if k != "job_id"} for e in data["entries"]]
        if saved != [entry for entry, _, _ in jobs]:
            raise ValueError("the saved jobs do not match the circuits of this run")
        measured = data["measured_qubits"]
        run = cls(
            readout=readout,
            inputs=x,
            window=data["window"],
            overlap=data["overlap"],
            measured_qubits=None if measured is None else tuple(measured),
            weights=list(data["weights"]),
            circuit_digest=data["circuit"],
        )
        run._circuit = circuit
        if "qpy" in data:
            try:
                run.circuits = _unpack_circuits(data["qpy"])
            except Exception as error:  # noqa: BLE001 - any QPY or decoding failure
                warnings.warn(
                    f"the saved circuits cannot be read ({error}); they were written "
                    f"by Qiskit {data.get('qpy_qiskit', 'unknown')}. The circuits are "
                    "compiled again.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                run.circuits = []
            if run.circuits and len(run.circuits) != len(jobs):
                raise ValueError(
                    f"the run saved {len(run.circuits)} circuits for {len(jobs)} jobs"
                )
        for k, ((entry, spec, _), e) in enumerate(zip(jobs, data["entries"])):
            if run.circuits:
                n_bits = run.circuits[k].num_clbits
                handle = circuit.provider.attach_records(e["job_id"], n_bits)
            else:
                compiled = Circuit(spec, None, circuit.provider).compiled
                handle = compiled.attach(e["job_id"], method="records")
            run._handles.append(handle)
            run.entries.append(dict(entry, job_id=e["job_id"]))
        return run

    def result(self) -> DeviceClicks:
        """Wait for every job and collect the clicks.

        Returns:
            The clicks of every window and basis, and the readout errors of the
                calibration jobs.

        Raises:
            ValueError: If the run was not made by `submit_clicks()` or
                `from_json()`, and so has no jobs to collect.
        """
        if self._circuit is None:
            raise ValueError(
                "this run has no jobs to collect; make it with submit_clicks() or "
                "DeviceRun.from_json()"
            )
        n = self._circuit.spec.n_qubits
        m = len(self.readout.read_qubits(n))
        out = DeviceClicks(
            self.readout,
            n,
            len(self.inputs),
            self.overlap,
            measured_qubits=self.measured_qubits,
        )
        calibration = {}
        for entry, handle in zip(self.entries, self._handles):
            bits = np.asarray(handle.result())
            if entry["kind"] == "calibration":
                calibration[entry["prepared"]] = bits[:, :m].mean(axis=0)
            else:
                steps = entry["n_steps"]
                out.clicks[(entry["start"], entry["basis"])] = (
                    bits[:, : steps * m].reshape(len(bits), steps, m).astype(np.uint8)
                )
        if calibration:
            # P(1 | prepared 0) and P(0 | prepared 1) of each read qubit.
            out.readout_errors = np.stack([calibration[0], 1 - calibration[1]], axis=1)
        return out


def submit_clicks(
    circuit: Circuit,
    inputs: np.ndarray,
    readout: WeakReadout,
    weights: np.ndarray | None = None,
    *,
    window: int | None = None,
    overlap: int = 0,
    calibrate: bool = True,
    tags: Mapping[str, str] | None = None,
) -> DeviceRun:
    r"""Submit a device run of a weak readout, and return without waiting.

    The run is the circuits that [`record_clicks()`][eigenkit.reservoir.record_clicks]
    runs, one per measurement basis and window: a long series runs in windows of at
    most `window` steps, each from a fresh state and starting `overlap` steps
    before the end of the one before
    ([`window_starts()`][eigenkit.reservoir.window_starts]). With `calibrate`, two
    jobs come first, which prepare the measured qubits in \(|0\rangle\) and in
    \(|1\rangle\) and measure them, for the readout errors of the day. They are
    placed on the physical qubits that the series measures at step 0. Each circuit
    is one job of the provider's shots. Every job is compiled and bound before the
    first is submitted, and they are submitted one after the other; if a submission
    fails, its error notes the ids of the jobs submitted before it.

    The compilation is the provider's: on IBM devices,
    `QiskitRuntimeConfig(initial_layout=..., scheduling_method="alap",
    primitive_options=...)` places the qubits, makes the idle periods explicit and
    sets the options of the sampler, such as turning off dynamical decoupling. The
    device is looked up once, when `circuit` is compiled, and every job of the run
    goes to it: with `backend_name="least_busy"`, the service is not asked again
    for each job.

    `DeviceRun.to_json()` keeps the job ids, and `DeviceRun.from_json()` attaches to
    them again later; `DeviceRun.result()` waits for the jobs and collects the
    clicks.

    Args:
        circuit (Circuit): The reservoir step circuit, on a provider that submits
            jobs of recorded bits, such as `QiskitRuntimeConfig(...)`.
        inputs (np.ndarray): One input series, of shape `(n_steps,)` or
            `(n_steps, n_inputs)`.
        readout (WeakReadout): The weak readout.
        weights (np.ndarray | None): The weights of the reservoir. Default: `None`,
            no weights.
        window (int | None): The largest number of steps in one circuit.
            Default: `None`, the whole series in one circuit.
        overlap (int): The steps that a window shares with the one before.
            Default: `0`.
        calibrate (bool): Whether to submit the two readout calibration jobs.
            Default: `True`.
        tags (Mapping[str, str] | None): Tags put on every IBM job, as for
            `submit()` of the provider. Default: `None`.

    Returns:
        The submitted run.

    Raises:
        TypeError: If `readout` is not a `WeakReadout`, or `window` or `overlap` is
            not an integer.
        ValueError: If the provider does not submit jobs of recorded bits, a
            subclass overrides `kraus()`, `inputs` has another shape, the circuit
            has no input qubit to reset or no hidden qubit, the windows are
            invalid, or the calibration jobs cannot be placed on the physical
            qubits that the series measures.

    Warns:
        RuntimeWarning: If the series jobs measure step 0 on different physical
            qubits, which happens without `seed_transpiler` or `initial_layout`.
    """
    _check_readout(readout)
    readout._check_ancilla_route()
    if "records" not in getattr(circuit.compiled, "submit_methods", ()):
        raise ValueError(
            f"submit_clicks submits jobs of recorded bits, which provider "
            f"{circuit.provider.name!r} does not; use QiskitRuntimeConfig(...)"
        )
    step = circuit.spec
    x, w, _ = _series(circuit, inputs, weights)
    if window is not None:
        window = _positive_int("window", window)
    jobs = _jobs_of(circuit, readout, x, window, overlap, calibrate)
    overlap = int(overlap)
    m = len(readout.read_qubits(step.n_qubits))
    run = DeviceRun(
        readout=readout,
        inputs=x,
        window=window,
        overlap=overlap,
        weights=[float(v) for v in w],
        circuit_digest=_spec_digest(step),
    )
    run._circuit = circuit
    provider = _pinned_provider(circuit)
    # Every job is compiled and bound before the first is submitted, so that an
    # error in any of them submits nothing. The series come first: the calibration
    # must measure the physical qubits that the series measures at step 0.
    compiled: list = [None] * len(jobs)
    series_measured = []
    for k, (entry, spec, _) in enumerate(jobs):
        if entry["kind"] == "series":
            compiled[k] = Circuit(spec, None, provider).compiled
            series_measured.append(_measured_qubits(compiled[k], m))
    run.measured_qubits = series_measured[0]
    if len(set(series_measured)) > 1:
        warnings.warn(
            f"the series jobs measure step 0 on different physical qubits "
            f"({sorted(set(series_measured), key=str)}); measured_qubits and the "
            "readout errors are those of the first. Set seed_transpiler or "
            "initial_layout in the provider to compile every job alike.",
            RuntimeWarning,
            stacklevel=2,
        )
    if calibrate:
        targets = _calibration_targets(step, readout)
        calibration = _calibration_provider(
            provider, jobs[0][1], targets, run.measured_qubits
        )
        for k, (entry, spec, _) in enumerate(jobs):
            if entry["kind"] == "calibration":
                compiled[k] = Circuit(spec, None, calibration).compiled
                if _measured_qubits(compiled[k], m) != run.measured_qubits:
                    raise ValueError(
                        "the calibration jobs would measure the physical qubits "
                        f"{_measured_qubits(compiled[k], m)}, not the "
                        f"{run.measured_qubits} that the series measures, so their "
                        "readout errors would belong to other qubits. Set "
                        "initial_layout in the provider, or calibrate=False."
                    )
    bound = []
    for (entry, spec, part), one in zip(jobs, compiled):
        # The values the gates read: the inputs through the input maps of the spec.
        angles = apply_input_maps(spec, part[None])[0] if len(part) else part
        values = w if entry["kind"] == "series" else np.zeros(0)
        bound.append((values, angles, one.bound_circuit(values, angles)))
    for (entry, _, _), one, (values, angles, circuit_k) in zip(jobs, compiled, bound):
        try:
            handle = one.submit(values, angles, method="records", tags=tags)
        except Exception as error:
            if run.entries:
                error.add_note(
                    f"submit_clicks: {len(run.entries)} of {len(jobs)} jobs were "
                    f"submitted before this error: {run.job_ids()}"
                )
            raise
        run.circuits.append(circuit_k)
        run._handles.append(handle)
        run.entries.append(dict(entry, job_id=handle.job_id()))
    return run
