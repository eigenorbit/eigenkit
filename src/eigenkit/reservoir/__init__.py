r"""Quantum reservoir computing (QRC).

A circuit with fixed weights, usually random, is driven over input sequences.
The quantum state is carried from one timestep to the next, and classical
features are read out from it.

The reservoir circuit is never trained; only a classical readout is. The
driver, the policies, the feature extractors and the ridge-regression readout
use only NumPy. Like `optimization` and `chemistry`, this package belongs to the
core of the library, so it needs neither PyTorch nor a backend package.

Two policies cover the common variants of QRC:

- [`Rolling`][eigenkit.reservoir.Rolling] runs the step circuit over the last
  `window` inputs at every step, or over every past input with `window=None` (the
  default), so that the state carries the history. With `input_reset=True` (the
  default) the input qubits are reset before each input, which gives the
  input-reset reservoir of Fujii and Nakajima; with `virtual_nodes`, the circuit
  after the inputs is applied several times between two inputs.
- [`Stateless`][eigenkit.reservoir.Stateless] starts every step from the start
  state and encodes a sliding window of inputs. All timesteps run in parallel, in
  one batched evaluation.

[`measure_reservoir`][eigenkit.reservoir.measure_reservoir] runs both and picks how.
For `Rolling(window=None)` on a simulator without shots, one pass carries the
state from step to step: a statevector without input reset or noise, and
otherwise a density matrix, which NumPy,
`QiskitAerConfig(method="density_matrix")` and
`PennyLaneConfig(device_name="default.mixed")` give, and
`QiskitAerConfig(method="density_matrix", backend_instance=...)` with the noise of a
device. Elsewhere each step runs one
circuit over the inputs of its window, with a `Reset` where the provider runs one
and with fresh qubits elsewhere.
[`run_reservoir`][eigenkit.reservoir.run_reservoir] returns the statevectors of
`Stateless` and of `Rolling(window=None, input_reset=False)`.
[`Carry`][eigenkit.reservoir.Carry] and
[`LeakyCarry`][eigenkit.reservoir.LeakyCarry], the earlier statevector policies, are
deprecated and will be removed in the next major release.

The start state is \(|0 \cdots 0\rangle\) unless `start_state` of
[`run_reservoir`][eigenkit.reservoir.run_reservoir] and
[`measure_reservoir`][eigenkit.reservoir.measure_reservoir] puts the hidden qubits,
those that no input-reading gate acts on, in another state.

[`fading_memory`][eigenkit.reservoir.fading_memory] and
[`input_separability`][eigenkit.reservoir.input_separability] check from the
features whether a reservoir forgets old inputs and still reacts to the last one.

With shots, `measure_reservoir` reads the features from counts and returns a
[`RunRecord`][eigenkit.reservoir.RunRecord] of shots, seeds and measurement bases.

The random families, for example [`RandomGates`][eigenkit.reservoir.RandomGates],
[`RandomHamiltonian`][eigenkit.reservoir.RandomHamiltonian] and
[`FieldEncoding`][eigenkit.reservoir.FieldEncoding], draw one circuit block with
`sample(random_state)`.

Example:
    ```python
    from eigenkit import Circuit
    from eigenkit.reservoir import LinearReadout, Rolling, measure_reservoir

    feats, record = measure_reservoir(circuit, Rolling(), sequences, weights)
    readout = LinearReadout(ridge=1e-4).fit(feats.reshape(B * T, -1), targets)
    ```
"""

from ._device_prediction import DeviceClickRates, device_click_rates
from ._device_run import DeviceClicks, DeviceRun, submit_clicks
from ._records import record_clicks, stitch_windows, window_starts
from .diagnostics import (
    Majorization,
    MemoryCheck,
    device_check,
    echo_state_distance,
    effective_rank,
    fading_memory,
    fourier_energy,
    information_processing_capacity,
    input_separability,
    kl_expressibility,
    krylov_complexity,
    level_spacing_ratio,
    majorization,
    memory_capacity,
    non_unitality,
    operator_transport,
    order_statistics_score,
    pauli_spreading,
    pauli_transfer_matrix,
    purity_trace,
    reservoir_report,
)
from .driver import RunRecord, measure_reservoir, run_reservoir
from .families import (
    FieldEncoding,
    Haar,
    RandomGates,
    RandomGraphPhases,
    RandomHamiltonian,
    RandomPhases,
    RandomRotations,
    RYRing,
)
from .features import (
    amplitude_features,
    expectation_features,
    pauli_strings,
    pauli_z_features,
    probability_features,
)
from .policies import (
    Carry,
    LeakyCarry,
    ReservoirPolicy,
    ReservoirState,
    Rolling,
    Stateless,
)
from .readout import LinearReadout
from .weak import WeakReadout, shot_noise


__all__ = [
    "run_reservoir",
    "measure_reservoir",
    "RunRecord",
    "ReservoirPolicy",
    "ReservoirState",
    "Stateless",
    "Rolling",
    "Carry",
    "LeakyCarry",
    "expectation_features",
    "probability_features",
    "pauli_z_features",
    "pauli_strings",
    "amplitude_features",
    "LinearReadout",
    "WeakReadout",
    "shot_noise",
    "record_clicks",
    "device_click_rates",
    "DeviceClickRates",
    "submit_clicks",
    "DeviceRun",
    "DeviceClicks",
    "stitch_windows",
    "window_starts",
    "MemoryCheck",
    "fading_memory",
    "input_separability",
    "RandomGates",
    "RandomHamiltonian",
    "FieldEncoding",
    "RandomPhases",
    "RandomGraphPhases",
    "RYRing",
    "RandomRotations",
    "Haar",
    "Majorization",
    "majorization",
    "order_statistics_score",
    "kl_expressibility",
    "level_spacing_ratio",
    "krylov_complexity",
    "effective_rank",
    "memory_capacity",
    "information_processing_capacity",
    "fourier_energy",
    "device_check",
    "reservoir_report",
    "pauli_transfer_matrix",
    "pauli_spreading",
    "operator_transport",
    "non_unitality",
    "purity_trace",
    "echo_state_distance",
]
