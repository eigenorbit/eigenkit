# Weak Readout and Back-Action

An online reservoir is read at every input step, while it keeps running. The readout
disturbs the state that the next step starts from, and how it disturbs it decides
what the reservoir remembers. A `WeakReadout` reads each qubit weakly through an
ancilla and lets you choose that disturbance, the measurement back-action.
Mujal et al. read online reservoirs with weak measurements, trading the information
each read extracts against the disturbance it leaves (npj Quantum Inf. 2023,
[doi:10.1038/s41534-023-00682-z](https://doi.org/10.1038/s41534-023-00682-z)), and
Franceschetto et al. show that choosing the measurement strength well makes the
back-action useful (Phys. Rev. X 2026,
[doi:10.1103/j7f9-hfsj](https://doi.org/10.1103/j7f9-hfsj)).

The weak readout runs with NumPy alone. Qiskit Aer, PennyLane and Braket run it too,
with the `qiskit`, `pennylane` and `braket` extras.

## The readout of one qubit

Each read qubit is coupled to a fresh ancilla by \(CR_y(\theta)\), and the ancilla is
measured. A click (the ancilla reads 1) happens with probability
\(\sin^2(\theta/2)\,P(1)\), and on the qubit the read is the pair of Kraus operators

\[
A_0 = |0\rangle\langle 0| + \cos(\theta/2)\,|1\rangle\langle 1|, \qquad
A_1 = \sin(\theta/2)\,|1\rangle\langle 1| .
\]

After a click, the qubit is rotated by \(V = R_y(\varphi)\), or with `axis="x"` by
\(V = R_x(\varphi)\). The rotation does not change the click probability, so it does
not change what is read; it changes only the state passed on:

\[
\rho \to A_0 \rho A_0^\dagger + V A_1 \rho A_1^\dagger V^\dagger .
\]

| \(\varphi\) | Back-action |
|---|---|
| \(0\) | Phase damping: the coherences shrink by \(\cos(\theta/2)\), the populations stay. |
| \(\pi\) | Amplitude damping with \(\gamma = \sin^2(\theta/2)\): a clicked qubit is reset to \(\lvert 0\rangle\). |
| in between | A tilted reset: a clicked qubit is reset towards a tilted state, towards the X axis of the Bloch sphere with \(R_y\) and towards the Y axis with \(R_x\). With either axis the population forgets at the rate \(\sin^2(\theta/2)\sin^2(\varphi/2)\) per read. |

\(\theta = \pi\) reads projectively, and a small \(\theta\) reads weakly and disturbs little.

## Reading a reservoir

`features=WeakReadout(...)` in
[`measure_reservoir()`][eigenkit.reservoir.measure_reservoir] reads the click rates at
every step. The block below reads a 4-qubit Ising reservoir with the population
encoding, which prepares the input qubit in \(\sqrt{1-s}\,\lvert 0\rangle +
\sqrt{s}\,\lvert 1\rangle\):

```python
import numpy as np
from eigenkit import AngleEncoding, Circuit
from eigenkit.reservoir import RandomHamiltonian, Rolling, WeakReadout, measure_reservoir

blocks = [
    AngleEncoding(1, "RY", angle="population"),
    RandomHamiltonian.preset("ising", 4, time=3.0).sample(random_state=1),
]
circuit = Circuit(blocks, provider="numpy")
readout = WeakReadout(theta=np.pi / 2, phi=np.pi / 2)
inputs = np.random.default_rng(0).uniform(size=(1, 50, 1))
features, record = measure_reservoir(
    circuit, Rolling(input_reset=True), inputs, np.zeros(0), features=readout
)
print(features.shape, record.bases)  # (1, 50, 30) ('Z', 'X', 'Y')
```

| Argument | Default | Description |
|---|---|---|
| `theta` | | The strength of the meter. |
| `phi` | `0.0` | The rotation after a click: `0` dephases, `pi` resets. |
| `axis` | `"y"` | The axis of that rotation, `"y"` or `"x"`. |
| `qubits` | `None` | The read qubits; `None` reads every qubit. |
| `measurement_bases` | `("Z", "X", "Y")` | The bases, each read in its own run of the reservoir. |
| `correlation_order` | `2` | The largest number of read qubits whose joint click rate is a feature. |
| `route` | `"auto"` | `"kraus"`, `"ancilla"` or `"auto"`; see [Where it runs](#where-it-runs). |
| `direct_qubits` | `()` | Read qubits read projectively, without the meter. |

### The features

For each measurement basis, the features are, in this order:

1. the click rate \(\sin^2(\theta/2)\,P(q = 1)\) of each read qubit, in increasing
   order;
2. up to `correlation_order`, the joint rate \(\sin^{2j}(\theta/2)\,P(q_1 = \dots = q_j
   = 1)\) of each group of \(j\) read qubits, pairs first, in the order of
   `itertools.combinations`.

The bases follow one another in the order of `measurement_bases`. Four read qubits with
the default order give \(4 + 6 = 10\) features per basis and 30 in all, which
`readout.n_features(4)` returns.

Each basis is a separate run of the reservoir, with its own state, as on a device,
where a run reads one basis: the qubits are turned into the basis before the meter and
back after it, so the back-action acts along that basis.

The qubits of `direct_qubits` are read projectively, with the channel of a measurement
of the qubit itself: \(\theta = \pi\) and no rotation after a click. Their click rate is \(P(q = 1)\),
and a group with one of them drops its factor \(\sin^2(\theta/2)\). This suits the input
qubit, which is written again at the next step, so that how it is read never reaches the
other qubits: `WeakReadout(theta, phi, direct_qubits=(0,))` reads the input as it is
and the hidden qubits weakly. On a device ([`record_clicks()`][eigenkit.reservoir.record_clicks],
[`device_click_rates()`][eigenkit.reservoir.device_click_rates]) such a qubit is
measured itself, without an ancilla; the ancilla route on a simulator reads it through
an ancilla with \(CR_y(\pi)\), which is the same channel. Reading the input qubit
directly and the other qubits through ancillas follows the online amplitude encoding
of Franceschetto et al. ([arXiv:2606.18991](https://arxiv.org/abs/2606.18991)).

## Finite shots

The click rates are exact. On a device each is estimated from \(N\) shots, and
[`shot_noise()`][eigenkit.reservoir.shot_noise] adds that noise: Gaussian noise of
variance \(f(1 - f)/N\) on each rate \(f\), or with `kind="binomial"` the count of clicks
in \(N\) shots. The reservoir estimators take `feature_shots=N`, which adds it to their
features, from `random_state`, with one draw for `fit` and one for the other calls.

The block below fits the last three inputs with each back-action at \(10^4\) shots and
prints the \(R^2\) on a held-out part of the series:

```python
from eigenkit import QuantumReservoirRegressor

series = np.random.default_rng(1).uniform(size=(1, 600, 1))
targets = np.stack([np.roll(series[..., 0], k, axis=1) for k in (1, 2, 3)], axis=-1)
for name, phi in [
    ("phase damping", 0.0),
    ("amplitude damping", np.pi),
    ("tilted reset", np.pi / 2),
]:
    model = QuantumReservoirRegressor(
        [
            AngleEncoding(1, "RY", angle="population"),
            RandomHamiltonian.preset("ising", 4, time=3.0),
        ],
        features=WeakReadout(np.pi / 2, phi),
        washout=20,
        feature_shots=10**4,
        random_state=0,
    )
    model.fit(series[:, :450], targets[:, :450])
    print(f"{name:18} {model.score(series[:, 450:], targets[:, 450:]):.3f}")
# phase damping      -0.028
# amplitude damping  0.439
# tilted reset       0.698
```

Phase damping drives the memory qubits towards the maximally mixed state, and at
\(10^4\) shots their signal sinks below the shot noise. A reset keeps the qubits
purer, and the tilted reset forgets the population more slowly than amplitude damping.

## Scoring on a task

`eigenkit.benchmark` has the tasks and the readout protocol for features of one
series:

- [`short_term_memory_task()`][eigenkit.benchmark.short_term_memory_task] recalls the
  input \(u_{t-k}\) for the delays \(k = 1, \dots, 12\);
  [`narma_task()`][eigenkit.benchmark.narma_task] predicts the next output of
  NARMA-10; [`forecast_task()`][eigenkit.benchmark.forecast_task] predicts a series
  1 to 6 steps ahead, for example `load_dataset("santafe_laser")`. Each returns the
  input series scaled to \([0, 1]\) and a target matrix with one column per delay or
  horizon.
- [`BlockedValidation`][eigenkit.benchmark.BlockedValidation] splits the steps into
  training, validation and test rows. The test rows are about the last quarter, and the
  validation rows are every fifth of 20 blocks of the rest, spread over the training
  period.
- [`standardize_fit()`][eigenkit.benchmark.standardize_fit] standardises the features
  on the training rows, leaves out the ones whose spread there is round-off (standard
  deviation below \(10^{-7}\)), chooses the ridge penalty of each target on the
  validation rows, refits on the training and validation rows, and scores the test
  rows.
- [`memory_capacity_r2()`][eigenkit.benchmark.memory_capacity_r2] sums the positive
  \(R^2\) of the delays, and
  [`mean_horizon_r2()`][eigenkit.benchmark.mean_horizon_r2] averages those of the
  horizons.

The block below scores the memory of the reservoir above with two back-actions at
\(10^4\) shots:

```python
from eigenkit.benchmark import (
    BlockedValidation,
    memory_capacity_r2,
    short_term_memory_task,
    standardize_fit,
)
from eigenkit.reservoir import shot_noise

inputs, targets = short_term_memory_task()  # 1,000 steps, delays 1 to 12
splitter = BlockedValidation(washout=100, drop_last=6)
for name, phi in [("amplitude damping", np.pi), ("tilted reset", np.pi / 2)]:
    features, _ = measure_reservoir(
        circuit,
        Rolling(input_reset=True),
        inputs[None, :, None],
        np.zeros(0),
        features=WeakReadout(np.pi / 2, phi),
    )
    noisy = shot_noise(features[0], 10**4, np.random.default_rng(0))
    fit = standardize_fit(noisy, targets, splitter)
    print(f"{name:18} {memory_capacity_r2(fit.test_r2):.2f}")
# amplitude damping  1.89
# tilted reset       2.75
```

For a classical reference,
[`EchoStateRegressor(init="mask")`][eigenkit.benchmark.EchoStateRegressor] draws its
weights from one mask per matrix, so that a network from another implementation that
uses the same draw can be rebuilt weight for weight.

## Where it runs

The readout needs `Rolling` with `virtual_nodes=1` and `input_reset=True`: the input
qubit is reset before each input is written. It has two routes, which
`WeakReadout(route=...)` picks:

- **Kraus** (`route="kraus"`) applies the channel of `kraus()` to the density matrix
  that `Rolling(window=None)` carries from step to step. It needs a provider that
  gives the density matrix (`"numpy"`, `QiskitAerConfig(method="density_matrix")` or
  `PennyLaneConfig(device_name="default.mixed")`) and no shots.
- **Ancilla** (`route="ancilla"`) runs the read as a circuit:
  [`ancilla_circuit()`][eigenkit.reservoir.WeakReadout.ancilla_circuit] adds one
  ancilla per read qubit, \(CR_y(\theta)\) from the qubit to its ancilla and the
  rotation after a click controlled by the ancilla, and the click rates are read
  from the ancillas.

  | Where | How |
  |---|---|
  | the carried density matrix (as above) | one pass; the ancillas are reset after each step |
  | a finite `window`, or `window=None` on a provider that does not carry the density matrix | each step is one circuit over the inputs of its window; the ancillas of the older steps are reset where the provider runs `Reset` (NumPy, Aer with shots or `density_matrix`, IBM devices); by a reset channel, \(\lvert 0\rangle\langle 0\rvert\) and \(\lvert 0\rangle\langle 1\rvert\), on a density-matrix simulator without `Reset` (PennyLane's `default.mixed`, Braket's `braket_dm`), which does not list `Reset` for the rest of `Rolling`; and fresh qubits otherwise (statevector simulators such as Aer, PennyLane's `default.qubit` and Braket's `braket_sv`) |
  | shots | the same circuits; the click rates are estimated from the counts of the ancillas |

`route="auto"`, the default, takes the Kraus route on the carried density matrix and
the ancilla route elsewhere. Averaged over the ancillas, both routes apply the same
channel, so they give the same click rates. A subclass that overrides `kraus()` runs
on the Kraus route only, and the ancilla route accepts only `start_state="zero"`: any
other start state raises `ValueError`.

To continue a series, `ReservoirState.vector` holds one density matrix per sequence and
measurement basis on the carried density matrix, of shape `(B, n_bases, 2**n, 2**n)`,
and `ReservoirState.history` the inputs before the series where the steps are
replayed. An estimator keeps either for `continue_series=True`.

## Recorded clicks

A device reads the whole series in one run: at each step the ancillas are measured in
the middle of the circuit and reset, and every shot gives the clicks of every step.
This single pass over the series, with the input qubit reset before each input, is the
scheme of Franceschetto et al. ([arXiv:2606.18991](https://arxiv.org/abs/2606.18991)).
[`record_clicks()`][eigenkit.reservoir.record_clicks] builds that circuit, one per
measurement basis, with `Measure` gates that write each ancilla to its own classical
bit, and returns the clicks of every shot, of shape `(n_bases, shots, n_steps, m)`.
Since the clicks of one shot come from one trajectory, the singles and the
correlations, between qubits and between steps, come from the same records.
[`click_frequencies()`][eigenkit.reservoir.WeakReadout.click_frequencies] turns them
into click rates.

It runs where a provider returns the bits of every shot: `QiskitAerConfig(shots=...)`
without `backend_instance`, `QiskitRuntimeConfig(...)` on an IBM device, or
`PennyLaneConfig(shots=...)` on `"default.qubit"`, which runs each shot on its own and
resets the ancillas and the input qubit by measuring them (`Measure` with
`data=(bit, True)`), since it has no `Reset`.
[`Circuit.records()`][eigenkit.core.circuit.Circuit.records] returns those bits for
any circuit with `Measure` gates. Each step ends with a `Barrier` on every qubit before
its measurements. It keeps the compiler from merging the rotations of one step with
those of the next, so that no qubit idles in a rotated basis, where a device's
dephasing would scramble its populations.

```python
from eigenkit import QiskitAerConfig
from eigenkit.reservoir import record_clicks

blocks = [
    AngleEncoding(1, "RY", angle="population"),
    RandomHamiltonian.preset("ising", 3, time=3.0).sample(random_state=1),
]
readout = WeakReadout(np.pi / 2, np.pi / 2, measurement_bases="Z")
inputs = np.random.default_rng(0).uniform(size=6)
device = Circuit(blocks, provider=QiskitAerConfig(shots=20_000, seed_simulator=1))
clicks = record_clicks(device, inputs, readout)
print(clicks.shape)  # (1, 20000, 6, 3): bases, shots, steps, read qubits
estimated = readout.click_frequencies(clicks, 3)
exact, _ = measure_reservoir(
    Circuit(blocks, provider="numpy"),
    Rolling(input_reset=True),
    inputs[None, :, None],
    np.zeros(0),
    features=readout,
)
print(np.abs(estimated - exact[0]).max().round(3))  # 0.005
```

Without a device, `"numpy"` records the same clicks from trajectories on the
statevector, with `shots` and `random_state`. Each shot is a pure state: at each step
but the first, the input qubit is measured and put back in \(|0\rangle\); the circuit
runs, and each
read qubit clicks at random with probability \(\sin^2(\theta/2)\,P(1)\), after which
the state is updated by the operator of the outcome. Averaged over the shots, this is
the channel of the read, so the frequencies tend to the exact features.

```python
simulated = Circuit(blocks, provider="numpy")
clicks = record_clicks(simulated, inputs, readout, shots=20_000, random_state=1)
estimated = readout.click_frequencies(clicks, 3)
print(np.abs(estimated - exact[0]).max().round(3))  # 0.006
```

[`bootstrap_frequencies()`][eigenkit.reservoir.WeakReadout.bootstrap_frequencies]
draws the shots again with replacement, each shot as a whole and each basis on its
own, and returns the click rates of every resample. Their spread is the uncertainty
that the number of shots gives the features, and whatever is computed from them, such
as a memory capacity.

```python
resampled = readout.bootstrap_frequencies(clicks, 3, 200, random_state=2)
print(resampled.shape)  # (200, 6, 6): resamples, steps, features
print(resampled.std(axis=0, ddof=1).max().round(4))  # 0.0035
```

A device runs a long series in windows from a fresh state, each one starting a few
steps before the end of the one before so that those steps can be dropped as a
washout. [`window_starts()`][eigenkit.reservoir.window_starts] gives the first step of
each window, and [`stitch_windows()`][eigenkit.reservoir.stitch_windows] joins their
features into one series, keeping all of the first window and dropping the overlap of
each later one. The hardware runs of Franceschetto et al.
([arXiv:2606.18991](https://arxiv.org/abs/2606.18991)) use windows of 368 steps that
overlap by 50.

```python
from eigenkit.reservoir import stitch_windows, window_starts

series = np.random.default_rng(3).uniform(size=40)
starts = window_starts(len(series), 16, 4)
print(starts)  # [0, 12, 24]
pieces = [
    readout.click_frequencies(
        record_clicks(simulated, series[s : s + 16], readout, shots=2000, random_state=k),
        3,
    )
    for k, s in enumerate(starts)
]
print(stitch_windows(pieces, starts, len(series), 4).shape)  # (40, 6)
```

## Predicting a device run

[`device_click_rates()`][eigenkit.reservoir.device_click_rates] gives the click
rates that a device would record, without the shot noise, from its noise model. For
each basis it compiles the circuit that `record_clicks()` runs, on the physical
qubits of `layout` and with a schedule whose idle periods are explicit, so that every
qubit decays as it idles. In the compiled circuit, each step's measurements become
idle periods of the same length and the joint probabilities of the read bits are
saved where the barrier before them stands; the circuit runs on the density matrix
with the noise model, and the readout error of each read qubit acts on the saved
probabilities.

```python
from qiskit_ibm_runtime.fake_provider import FakeMarrakesh

from eigenkit.reservoir import device_click_rates

readout = WeakReadout(np.pi / 2, np.pi / 2, direct_qubits=(0,), measurement_bases="Z")
# layout= would place qubits 0, 1, 2, then the ancillas of 1 and 2; here the
# compiler chooses
predicted = device_click_rates(simulated, inputs, readout, FakeMarrakesh())
print(predicted.features.shape)  # (6, 6)
versions = sorted(predicted.versions)
print(versions)  # ['numpy', 'qiskit', 'qiskit-aer', 'qiskit-ibm-runtime']
```

The compilation, and with it the noisy click rates, can change with the version of
Qiskit. The result keeps `versions`, `circuits` (a SHA-256 of each compiled circuit)
and `compiled`, the circuits themselves, so a different compilation can be told
apart. `to_qpy()` saves `compiled` as a QPY file, and
`device_click_rates(..., compiled=...)` predicts the clicks of given compiled circuits
again, without compiling anything.

The noise model is, by default, the one the device simulates with. A fake IBM device
builds it from the properties it ships with, not from its `target`: if you edit the
target, for example with a day's calibration, pass
`noise_model=NoiseModel.from_backend(device)` so that the prediction uses the edited
numbers.

## Running on a device

[`submit_clicks()`][eigenkit.reservoir.submit_clicks] submits the run itself on an
IBM device through `QiskitRuntimeConfig`, and returns without waiting. Each
measurement basis and each window of the series is one job of `record_clicks()`'s
circuit; with `calibrate=True`, the default, two jobs come first, which prepare the
measured qubits in \(|0\rangle\) and \(|1\rangle\) and measure them, for the readout
errors of the day. The configuration places the qubits, makes the idle periods
explicit and sets the options of the sampler:

```python
from eigenkit import QiskitRuntimeConfig
from eigenkit.reservoir import DeviceRun, submit_clicks

config = QiskitRuntimeConfig(
    backend_name="ibm_marrakesh",
    shots=10_000,
    optimization_level=2,
    seed_transpiler=1,
    initial_layout=(12, 11, 18, 10, 31),  # qubits 0, 1, 2, then the ancillas of 1 and 2
    scheduling_method="alap",
    primitive_options={"dynamical_decoupling": {"enable": False}},
)
run = submit_clicks(
    Circuit(blocks, provider=config), series, readout, window=16, overlap=4
)
saved = run.to_json()  # the inputs, the windows, the job ids and the circuits
```

What the run gives:

- `run.circuits`: the circuit each job ran, compiled for the device and with the values
  of its parameters, as sent (before any dynamical decoupling or twirling that
  `primitive_options` turns on in the service). `to_json()` saves them as one QPY file.
- `DeviceRun.from_json(saved, circuit)`: attaches to the jobs again later, in another
  process, with the saved circuits, and compiles nothing. It refuses a `circuit` other
  than the step circuit of the run.
- `run.compiled_circuits(start)`: the circuits of the window that starts at `start`.
  `device_click_rates(..., compiled=run.compiled_circuits(start))` predicts the clicks
  of exactly these circuits; pass the inputs of that window.
- `run.result()`: waits for the jobs. Its `features()` stitches the windows into the
  click rates of the series; `clicks` keeps the clicks of every shot for
  [`bootstrap_frequencies()`][eigenkit.reservoir.WeakReadout.bootstrap_frequencies];
  `readout_errors` holds \(P(1|0)\) and \(P(0|1)\) of each read qubit, and
  `readout_error_map()` gives them by physical qubit, as
  `device_click_rates(..., readout_errors=...)` takes them.

## Another channel

A subclass can read with another one-qubit channel by overriding `kraus()`, which
returns the Kraus operators of one read. The operators that click must keep the meter,
so that the features stay click rates. For example, a control that applies the rotation
after every read, click or not:

```python
class UnconditionalRy(WeakReadout):
    def kraus(self):
        a0, a1 = WeakReadout(self.theta).kraus()
        c, s = np.cos(self.phi / 2), np.sin(self.phi / 2)
        ry = np.array([[c, -s], [s, c]])
        return [ry @ a0, ry @ a1]

    def clicking_operators(self):
        return (False, True)  # ry @ a1 clicks, ry @ a0 does not
```

Such a readout runs on the Kraus route, and `record_clicks` records its clicks as
trajectories on the statevector of `"numpy"`: at each read, a trajectory takes one
operator \(K\) of `kraus()` with its probability \(\lVert K \psi \rVert^2\) and clicks
when `clicking_operators()` flags it. A device cannot run it, since its circuit
follows `theta`, `phi` and `axis` only, so the ancilla route, `record_clicks` on a
provider that measures, `device_click_rates` and `submit_clicks` refuse it. A model
that reads with such a subclass cannot be saved either: `save()` raises `TypeError`,
since the saved file holds the fields of a readout, not its code.

## API reference

::: eigenkit.reservoir.WeakReadout

::: eigenkit.reservoir.shot_noise

::: eigenkit.reservoir.record_clicks

::: eigenkit.reservoir.device_click_rates

::: eigenkit.reservoir.DeviceClickRates

::: eigenkit.reservoir.submit_clicks

::: eigenkit.reservoir.DeviceRun

::: eigenkit.reservoir.DeviceClicks

::: eigenkit.reservoir.window_starts

::: eigenkit.reservoir.stitch_windows
