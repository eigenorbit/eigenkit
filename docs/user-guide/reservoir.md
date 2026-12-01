# Quantum Reservoir Computing

Quantum reservoir computing (QRC) uses a quantum circuit as a fixed dynamical
system, called the **reservoir**. A classical model on top of the features it
produces, called the **readout**, is the trained part, and it is inexpensive to
train. The weights of the reservoir are sampled once and then frozen, so all of
the learning happens in the readout.

This page covers `eigenkit.reservoir`, which needs NumPy and SciPy. `reservoir_report`
and `device_check` also need pandas, from the `benchmark` extra. It contains the driver, the state policies, the random circuit families,
the feature extractors, the diagnostics and a ridge-regression readout. Use these
building blocks when you want full control, for example to process the features in
your own way or to use your own readout from scikit-learn or PyTorch.

The scikit-learn-style estimators built on them, `QuantumReservoirClassifier` and
`QuantumReservoirRegressor`, are described on the
[quantum machine learning (QML)](qml.md) page. The
[diagnostics guide](reservoir-diagnostics.md) covers the metrics of a reservoir, and
the [noise guide](reservoir-noise.md) covers gate noise and `Reset`.

The reservoir keeps its memory in its quantum state. On a simulator that gives the
state the run needs, eigenkit carries that state from one timestep to the next. The
state is a statevector for a noiseless run with `input_reset=False` and a density
matrix for every other run. NumPy gives both, and Aer's density-matrix method gives a
density matrix.

With a finite window, with shots, on a device, or on any other simulator,
each timestep runs one circuit over the inputs that it needs.

## The driver

`measure_reservoir(circuit, policy, sequences, weights)` runs the circuit over a
batch of sequences under a policy. It returns the features, the values of the
circuit's observables at every timestep, with a `RunRecord` of how they were
obtained: the provider, the shots, the seeds and the number of circuits. The
driver returns features, and you add the readout of your choice after it.

```python
import numpy as np
from eigenkit import Circuit, Encoding, all_z
from eigenkit.reservoir import (
    LinearReadout,
    RandomHamiltonian,
    Rolling,
    measure_reservoir,
)

circuit = Circuit(
    blocks=[
        Encoding(in_features=1, rotation="RY"),
        RandomHamiltonian.preset("ising", 4).sample(random_state=0),
    ],
    observables=all_z(4),
    provider="numpy",
)
weights = np.zeros(circuit.spec.n_weights)  # the Ising block has no weights
sequences = np.random.default_rng(1).uniform(-1, 1, size=(8, 40, 1))
targets = np.roll(sequences[..., 0], 1, axis=1)  # the previous input

feats, record = measure_reservoir(circuit, Rolling(), sequences, weights)  # (8, 40, 4)
readout = LinearReadout(ridge=1e-4).fit(
    feats[:, 5:].reshape(-1, 4), targets[:, 5:].reshape(-1)
)
```

The encoding writes the input on qubit `0`, and the Ising block acts on all four
qubits, so the other three qubits hold the memory. `Rolling()` takes every
past input (`window=None`) and resets qubit `0` before each new one
(`input_reset=True`), and NumPy carries the density matrix from step to step.

`run_reservoir(circuit, policy, sequences, weights)` returns the trajectory of
statevectors, a complex array of shape `(B, T, 2**n)`, for `Stateless` and
for `Rolling(window=None, input_reset=False, virtual_nodes=1)` on a noiseless
simulator that gives a statevector. The [feature extractors](#feature-extractors)
turn it into features, so one run can give several kinds.

## State policies

A *policy* decides, at each timestep, which state the circuit starts from and
which inputs drive it.

| Policy | Constructor | What it does | Memory |
|---|---|---|---|
| `Rolling` | `Rolling(window=None, input_reset=True, virtual_nodes=1)` | Runs the step circuit over the last `window` inputs at every step, or over every past input with `window=None`. With `input_reset=True`, the qubits that read an input are reset before each new input. | quantum: the hidden qubits |
| `Stateless` | `Stateless(window=1)` | Starts each step from the start state and encodes the last `window` inputs as rotation angles. All timesteps run in one batched evaluation. | classical: the window |

With `Rolling`, the circuit takes `n_inputs = F` inputs per step, where `F` is the
number of features per step. With `input_reset=True`, at least one qubit must be
hidden, which a reservoir block wider than the encoding gives. With `Stateless`,
the circuit encodes the whole window, `n_inputs = window * F`. The driver checks
both and names the problem in its error.

`Rolling()` is the input-reset reservoir (Fujii and Nakajima, Phys. Rev. Applied 2017):
each input applies
\(\rho \to U (|e(x)\rangle\langle e(x)| \otimes \mathrm{Tr}_\mathrm{in}\, \rho)\, U^\dagger\).
The reset discards part of the state, so old inputs fade, and the recent ones stay in
a form that a linear readout can recover. With `input_reset=False`, each input rotates
the state that holds the whole history, \(\psi_t = U(x_t)\, \psi_{t-1}\), and its
memory capacity is about `0`. `Noise(amplitude_damping=...)` on the provider lowers the
memory capacity of the input-reset reservoir, and gives memory to the unitary one: the
[hardware example](../examples/reservoir-hardware.md) measures both.

With `virtual_nodes=N`, the part of the step circuit after its last input gate is
applied \(N\) times between two inputs, with features after each. The features then
have \(n_\mathrm{obs} \cdot N\) columns, node by node: the columns
\(v \cdot n_\mathrm{obs}\) to \((v + 1) \cdot n_\mathrm{obs} - 1\) hold the features
after application \(v + 1\). The step circuit needs a gate after the last gate that
reads an input, and `RunRecord.circuits` counts the circuits of every node.

```python
two_nodes, record = measure_reservoir(
    circuit, Rolling(virtual_nodes=2), sequences, weights
)
print(two_nodes.shape, record.circuits)  # (8, 40, 8) 640
```

### How eigenkit runs `Rolling`

`measure_reservoir` picks how to run it, from the window and the provider:

| `window` | Provider | How it runs |
|---|---|---|
| `None` | a simulator with exact values that gives the state the run needs | One pass that carries the state from step to step: a statevector for a noiseless run with `input_reset=False`, and a density matrix for every other run. NumPy gives both. `QiskitAerConfig(method="density_matrix")` and `PennyLaneConfig(device_name="default.mixed")` give a density matrix, and so does `QiskitAerConfig(method="density_matrix", backend_instance=...)`, with the noise of a device ([Noise and Reset](reservoir-noise.md#the-noise-of-a-device)). |
| `None` | shots, a device, or any other simulator | One circuit per step over every input so far, with a `UserWarning` that gives the number of circuits and the qubits and depth of the largest. |
| an integer | any | One circuit per step over the last `window` inputs. |

In these circuits, the input reset is a `Reset` where the provider runs one: NumPy
(on the density matrix), Aer with `method="density_matrix"` or with shots, and IBM
devices. Elsewhere each older input is written on fresh qubits that stay outside the
observables: \(n + (k - 1) m\) qubits for \(k\) inputs and \(m\) input qubits. These
circuits take up to 24 qubits on a statevector simulator, fresh qubits included,
and up to 12 on a density matrix, which also limits the one pass. Aer's matrix
product state method takes up to 63 qubits.

A density matrix holds \(4^n\) numbers for \(n\) qubits, where a statevector holds
\(2^n\), and its memory and time grow the same way. On NumPy, one step of one
sequence of a circuit with one input qubit and \(10 n\) gates takes about 1 ms at 6
qubits, 10 ms at 8, 0.4 s at 10 and 6 s at 12. Without noise, NumPy applies the
reservoir block, whose gates do not change from step to step, as one matrix, which is
about 10 times faster than gate by gate from 8 qubits up. A fitted estimator keeps the last
state of each training sequence for `continue_series`, and saves it with the
model: on a density matrix, \(16 \cdot 4^n\) bytes per sequence.

### Start state

The **hidden qubits** are the qubits that the gates reading an input leave alone. A
step that starts fresh puts the hidden qubits in `start_state` and the other qubits
in \(|0\rangle\). That is every step of `Stateless`, every window of a replayed
`Rolling`, and the first step of a series that `Rolling` runs in one pass. A `state`
that you pass to continue a series takes precedence.

| `start_state` | The hidden qubits start in |
|---|---|
| `"zero"` (default) | \(|0 \cdots 0\rangle\). |
| `"plus"` | \(|+ \cdots +\rangle\), made by `H` gates, which carry a `Noise` like any one-qubit gate. |
| an array | The \(2^h\) amplitudes of a normalised state of the `h` hidden qubits. The first hidden qubit is the most significant bit, and the provider must run `AmplitudeEncoding`. |

`measure_reservoir` and `run_reservoir` take `start_state`, and so do the estimators.
`start_state` acts on circuits that have hidden qubits.

```python
plus, _ = measure_reservoir(circuit, Rolling(), sequences, weights, start_state="plus")
```

### Deprecated policies

`Carry` and `LeakyCarry`, and `state_policy="carry"`, `"leaky"` and `leak` in the
estimators, emit a `FutureWarning` and will be removed in the next major release.
`Carry()` gives the features of `Rolling(window=None, input_reset=False)`, and runs
as that. `LeakyCarry` renormalises a mix of statevectors. The mix depends on their
global phase, so only a simulator can run it. Use `Rolling` with `input_reset=True` for
a reservoir that forgets.

## Encodings

The first block of a reservoir writes the input into the circuit. The qubits that
its gates act on are the **input qubits**, and `input_reset=True` resets them before
each new input. A reservoir block on more qubits leaves the others hidden, and they
keep the memory.

| Block | Input qubits | What it does |
|---|---|---|
| [`AngleEncoding`][eigenkit.core.blocks.AngleEncoding] (`Encoding`) | `in_features` | One rotation `RX`, `RY` or `RZ` per feature, on qubit `i` for feature `i`. |
| [`PauliEncoding`][eigenkit.core.blocks.PauliEncoding] | `in_features * copies` | Each feature on `copies` qubits, with `H` and `RZ(-scale * x)` on each. The frequencies of \(\mathrm{scale} \cdot x\) are 1 to `copies`. |
| [`ExponentialEncoding`][eigenkit.core.blocks.ExponentialEncoding] | `in_features * copies` | The same layout, with the angle of copy \(l\) multiplied by \(3^l\). The frequencies are 1 to \((3^{\mathrm{copies}} - 1)/2\). |
| [`FieldEncoding`][eigenkit.reservoir.FieldEncoding] | `in_features * copies` | A family. The input sets the field of a random Hamiltonian, and the block evolves under it in Trotter steps. |

Copy \(l\) of feature \(j\) is on qubit \(j \cdot \mathrm{copies} + l\). The
[encoding guide](encoding.md) describes the first three blocks, and the
[families](#families) below describe `FieldEncoding`.

## Families

A family holds the recipe of a random circuit. `family.sample(random_state)` draws
one block on the qubits `0` to `n_qubits - 1` with `np.random.default_rng(random_state)`,
so the same `random_state` gives the same block, and `random_state` is `42` by
default. A block is a `CustomBlock`, a `QubitUnitary` or a `TrotterBlock`, so a model
that holds a sample saves and loads like any other model.

| Family | What one draw is | Presets | Source |
|---|---|---|---|
| `RandomGates` | `n_gates` gates, each drawn from a pool (`"H"`, `"X"`, `"S"`, `"T"`, `"CNOT"`, `"MG"` or a unitary) on random qubits. | `preset(name, n_qubits=, n_gates=)` with `"G1"` (`CNOT`, `H`, `X`), `"G2"` (`CNOT`, `H`, `S`), `"G3"` (`CNOT`, `H`, `T`) and `"MG"` (matchgates) | Vallejos et al., Phys. Rev. A 2021 |
| `RandomHamiltonian` | \(\exp(-iHt)\) for \(H = \sum_k c_k P_k\) with random coefficients, exact or in `steps` Trotter steps. | `preset(name, n_qubits)` with `"ising"` and `"ising_one_step"` | Domingo, arXiv 2023, Eq. 5.4; Domingo et al., Phys. Rev. E 2022, Eq. 2 |
| `FieldEncoding` | \(\exp(-iH(x)t)\) with \(H(x) = H_0 + \sum_q w_q x_{j(q)} P_q\) in Trotter steps, where the input sets the field. |  | Simen et al., arXiv 2025, Eq. 1 |
| `RandomPhases` | An `H` layer, a diagonal gate with \(2^k\) random phases on every subset of `k` qubits, and an `H` layer. `k=2` is D2, `k=3` is D3 and `k=n_qubits` is Dn. |  | Vallejos et al., Phys. Rev. A 2021 |
| `RandomGraphPhases` | Layers of `H`, \(\exp(-i\varphi P)\) on every qubit, \(\exp(-i\varphi P \otimes P)\) on every edge of a random graph, and `H`. | `bases="Z"` (D2), `"ZX"` (D2,XZ), `"YZX"` (D2,XZY) | Domingo et al., arXiv 2026, Eq. 18 |
| `RYRing` | An `RY` layer with angles uniform in \([0, 1)\), and the ring `CNOT(i, (i + 1) mod n)`. |  |  |
| `RandomRotations` | `n_layers` layers of random `U3` rotations on every qubit and the ladder `CNOT(q, q + 1)`. |  | Xiong et al., Quantum Mach. Intell. 2025, Sec. III B |
| `Haar` | A unitary drawn from the Haar measure, as a dense `QubitUnitary`. |  |  |

The preset `"ising"` of `RandomHamiltonian` has `ZZ` couplings uniform in
\([-0.5, 0.5]\) on all pairs, an `X` field of `0.1` and the time `10`, evolved
exactly. The preset `"ising_one_step"` draws the `ZZ` couplings from a normal law
with mean `0.75` and the `X` fields from one with mean `1.0`, both with a standard
deviation of `0.1`, and applies one second-order Trotter step of time `10`.

The families build their circuits from the gates `H`, `X`, `RX`, `RY`, `RZ` and
`CNOT`, which every provider runs. The dense matrices of `Haar` and of the exact
evolution of `RandomHamiltonian` run on simulators.

### A family in an estimator

An estimator takes a family in its `blocks` list, and `fit` draws it. The first
family is drawn with `random_state`, so `[encoding, family]` gives the same circuit
as `[encoding, family.sample(random_state)]`. Family \(i\) after it, counting
families only, is drawn with the seed `SeedSequence((random_state, i)).generate_state(1)[0]`,
so two equal families give two different circuits. With `random_state=None`, every
`fit` draws a new reservoir. The frozen weights of blocks that have weights come from
`default_rng(random_state)`. A fitted model keeps the drawn blocks and saves them, so
a loaded model holds them in `blocks`, and `fit` on it reuses them.

```python
from eigenkit import PauliEncoding, QuantumReservoirRegressor
from eigenkit.reservoir import RandomGates

X = np.random.default_rng(0).uniform(0, 1, size=(2, 40, 1))
y = np.zeros((2, 40))
y[:, 1:] = X[:, :-1, 0]

family = RandomGates.preset("G3", n_qubits=5, n_gates=40)
encoding = PauliEncoding(in_features=1, copies=1)
drawn = QuantumReservoirRegressor(
    [encoding, family], features="probabilities", washout=10
).fit(X, y)
given = QuantumReservoirRegressor(
    [encoding, family.sample(random_state=42)], features="probabilities", washout=10
).fit(X, y)
print(np.allclose(drawn.predict(X), given.predict(X)))  # True
```

## Feature extractors

`measure_reservoir` reads the circuit's observables, from the statevector, the
density matrix or measured counts. The extractors below read the trajectory of
statevectors that `run_reservoir` returns, and give real-valued features for each
timestep.

| Extractor | Features per step | Notes |
|---|---|---|
| `pauli_z_features(states)` | \(n\) | The expectation value of \(Z\) on each qubit. This is the usual default in QRC; it is inexpensive and can be measured on hardware. |
| `probability_features(states)` | \(2^n\) | The measurement distribution over all basis states. It carries more information, and it is quadratic in the amplitudes. |
| `amplitude_features(states)` | \(2 \cdot 2^n\) | The real and imaginary parts of the state. Only a simulator provides them. |
| `expectation_features(states, observables)` | one per observable | The expectation values of any Pauli observables. Pass the same `Observable` or `PauliExpr` objects, or Hamiltonian strings, that the rest of the library uses. A single Hamiltonian string is one observable. |
| `pauli_strings(qubits, k, paulis="XYZ")` | one per string | The Pauli strings of locality 1 to `k` on `qubits`, such as `"X0 Z1"`. Pass the list as `features=` of an estimator, or to `expectation_features`. |

## Readout

`LinearReadout(ridge=1e-06)` performs ridge regression in closed form, with a
bias term. The features are a plain NumPy array, so any scikit-learn or PyTorch
model can replace it.

## With shots

A provider whose configuration sets `shots`, such as `QiskitAerConfig(shots=1000)`,
measures the observables. `measure_reservoir` runs every circuit once for each group
of qubit-wise commuting Pauli terms. It turns the counts into expectation values. A
run costs \(B \cdot T \cdot \mathrm{groups}\) provider jobs for every virtual node. The observables must be Pauli strings, so an estimator takes `features="z"` or
a list of Pauli strings. `Rolling(window=None)` runs one circuit per step and warns
with the number of circuits and the size of the largest.

```python
from eigenkit import QiskitAerConfig

shots_circuit = Circuit(
    blocks=[
        Encoding(in_features=1, rotation="RY"),
        RandomHamiltonian.preset("ising", 3).sample(random_state=0),
    ],
    observables=all_z(3),
    provider=QiskitAerConfig(shots=1000, seed_simulator=7),
)
shots_weights = np.zeros(shots_circuit.spec.n_weights)
feats, record = measure_reservoir(
    shots_circuit, Rolling(), sequences[:2, :5], shots_weights
)  # UserWarning: 5 circuits, one per step
print(feats.shape, record.circuits, record.bases, record.seeds)
# (2, 5, 3) 10 ('ZZZ',) (('seed_simulator', 7),)
```

`record.circuits` is `10`: `5` circuits for each of the `2` sequences.

The `RunRecord` that every run returns says how the features were obtained:

| Field | Content |
|---|---|
| `provider` | The name of the provider that ran the circuits. |
| `shots` | The number of shots of each circuit, or `None` for exact values. |
| `seeds` | The `(name, value)` pairs of the provider configuration fields whose name starts with `seed`, such as `seed_simulator`. `None` means unseeded. An empty tuple appears for providers such as Braket. |
| `qubit_order` | `"qubit 0 first"`, the order of the letters of `bases` and of the measured bitstrings. |
| `circuits` | The number of circuits that were run. |
| `bases` | One string for each measurement group, with one letter `X`, `Y`, `Z` or `I` for each qubit. It is empty for exact values. |
| `seconds` | The wall time of the run. |

`seed_simulator` makes the counts repeat. On an IBM or IQM configuration with
`seed_transpiler` unset, the estimator uses `random_state` as the transpiler seed.
`fit`, `predict` and a loaded model then use the same device qubits. The [noise guide](reservoir-noise.md) covers
`Noise` and `Reset` on each provider, and the
[diagnostics guide](reservoir-diagnostics.md) shows what a given number of shots can
resolve.

## Backends and limits

- `Rolling` and `Stateless` run on every provider. The default `provider="numpy"`
  runs on the base install and gives both a statevector and a density matrix.
  The table below gives how the default `Rolling()` runs on each provider.
- The reservoir is **frozen**, and the classical readout is the trained part.
- `reservoir_report` computes its feature rows on a NumPy copy of the model, with
  the model's noise, on the density matrix up to 10 qubits and on the statevector
  up to 24.

| Provider | The default `Rolling()` | An exact `RandomHamiltonian` (`QubitUnitary`) | Precision |
|---|---|---|---|
| `"numpy"`, `NumpyConfig(noise=...)` | One pass on the density matrix. | Runs. | Double. |
| `QiskitAerConfig(method="density_matrix")` | One pass on the density matrix. | Runs. | Double. |
| `QiskitAerConfig(method="density_matrix", backend_instance=...)` | One pass, with the noise and the readout errors of the device. | Refused: build the reservoir from gates. | Double. |
| `PennyLaneConfig(device_name="default.mixed")` | One pass on the density matrix. | Runs. | Double. |
| Aer `statevector` and `matrix_product_state`, `QiskitConfig`, PennyLane `default.qubit`, `BraketConfig(local_backend="braket_sv")`, `QulacsConfig`, `TensorCircuitConfig` | Replays every input at every step: a statevector cannot hold the state that the input reset leaves. | Runs. | Double. |
| `BraketConfig(local_backend="braket_dm")` | Replays every input at every step: Braket starts no circuit from a given density matrix. | Runs. | Double. |
| `QsimConfig` | Replays every input at every step. | Runs on up to 6 qubits. | Single, about `1e-5`. |
| Shots, devices (`QiskitRuntimeConfig`, `IQMConfig`) | Replays every input at every step, from counts. | Refused on devices: build the reservoir from gates. | Shot noise. |

A replay writes each older input on a fresh qubit where the provider runs no `Reset`,
so the circuit grows with the number of steps, up to 24 qubits on a statevector. A
finite `window` bounds it. On the providers that refuse a dense matrix,
`RandomHamiltonian.preset("ising", n, steps=k)` builds the same Ising model from gates,
as `k` second-order Trotter steps. It is an approximation: about 20 steps keep the
features within `1e-2` of the exact evolution on 4 to 8 qubits.

Four examples explain how a reservoir works, with the theory behind each
result:

- [Memory and nonlinearity](../examples/reservoir-capacity.md) measures the
  information processing capacity, and shows how the hidden qubits, the input scale
  and the evolution time trade memory for nonlinearity.
- [Forecasting a chaotic series](../examples/reservoir-chaos.md) runs the regressor
  in a closed loop on the Mackey-Glass series, and compares it with an echo state
  network.
- [A quantum reservoir on real hardware](../examples/reservoir-hardware.md) shows
  what noise, measurement and shots do to the memory of a reservoir.
- [Data encoding and the Fourier spectrum](../examples/reservoir-encoding.md) shows
  which frequencies of the input each encoding gives the features, how many
  observables a readout needs to use them, and compares a quantum extreme learning
  machine with a reservoir that has memory.

Two examples test the estimators on a full task against tuned classical models, with a
validation set and a separate test:

- [Forecasting a real laser](../examples/reservoir-laser.md) predicts the Santa Fe
  laser series, and reads more features from the same qubits with Pauli strings and
  virtual nodes.
- [Predicting a molecular energy gap](../examples/reservoir-lih.md) trains a quantum
  extreme learning machine on the ground states of LiH, and compares it with kernel ridge
  and other classical models of the same states.

## API reference

::: eigenkit.reservoir
