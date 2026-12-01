# Reservoir Diagnostics

The diagnostics in `eigenkit.reservoir` measure a reservoir through its features and
through the circuit behind them. They show how many directions the features hold, how
many past inputs they recall, whether old inputs fade, and how close a family of random
circuits comes to Haar-random states and unitaries.

The metric functions need NumPy and SciPy. `reservoir_report` and `device_check`
return pandas tables and need the `benchmark` extra: `pip install "eigenkit[benchmark]"`.
The `device_check` block with `FakeFez` also needs the `qiskit` extra:
`pip install "eigenkit[benchmark,qiskit]"`.
The page uses the driver, policies and feature extractors of the
[reservoir guide](reservoir.md).

## What each diagnostic answers

| Function | What it answers | What it takes |
|---|---|---|
| [`effective_rank`][eigenkit.reservoir.effective_rank] | How many feature directions carry information about the input. | Features `(N, K)`, or counts with `shots`. |
| [`memory_capacity`][eigenkit.reservoir.memory_capacity] | How well the features recall the inputs up to `max_delay` steps back. | A function of the inputs, or features `(T, d)` with their inputs `(T,)`. |
| [`information_processing_capacity`][eigenkit.reservoir.information_processing_capacity] | How well the features compute polynomials of past inputs, for each degree. | The same. |
| [`fading_memory`][eigenkit.reservoir.fading_memory] | Whether the features forget the inputs that are more than `steps` back. | A function of the inputs, and one series `(T, F)`. |
| [`input_separability`][eigenkit.reservoir.input_separability] | Whether the features at the last step depend on the last input. | The same. |
| [`fourier_energy`][eigenkit.reservoir.fourier_energy] | Which frequencies of one scalar input the features hold. | Features `(M, K)` on `M` equal steps of one period. |
| [`majorization`][eigenkit.reservoir.majorization] | How the spread of the sorted output probabilities compares with Haar. | Probabilities `(M, D)` of `M` circuits. |
| [`order_statistics_score`][eigenkit.reservoir.order_statistics_score] | How the largest output probabilities compare with those of Haar-random states. | Probabilities `(M, D)`, or `(B, M, D)` for `B` bases. |
| [`kl_expressibility`][eigenkit.reservoir.kl_expressibility] | How far the fidelities between pairs of states are from those of Haar-random states. | Statevectors `(M, D)`. |
| [`level_spacing_ratio`][eigenkit.reservoir.level_spacing_ratio] | What kind of level statistics the spectrum of a circuit has. | A unitary `(D, D)`. |
| [`krylov_complexity`][eigenkit.reservoir.krylov_complexity] | How far a circuit spreads the state \(\lvert 0 \cdots 0\rangle\) over its Krylov basis. | A unitary `(D, D)`. |
| [`device_check`][eigenkit.reservoir.device_check] | Which providers run a circuit, and what it costs on each. | A circuit and a list of providers. |
| [`reservoir_report`][eigenkit.reservoir.reservoir_report] | The metrics above for one fitted model, in two tables. | A fitted model and input sequences. |
| [`pauli_transfer_matrix`][eigenkit.reservoir.pauli_transfer_matrix] | How a channel maps each Pauli string. | Kraus operators, or a function on matrices and the number of qubits. |
| [`pauli_spreading`][eigenkit.reservoir.pauli_spreading] | How far a channel branches Pauli strings into several. | A Pauli transfer matrix `(4**n, 4**n)`. |
| [`operator_transport`][eigenkit.reservoir.operator_transport] | How much a channel moves operators off the qubits they act on. | The same. |
| [`non_unitality`][eigenkit.reservoir.non_unitality] | How far a channel moves the maximally mixed state. | The same. |
| [`purity_trace`][eigenkit.reservoir.purity_trace] | How pure the memory qubits stay under a weak readout, step by step. | A circuit, one input series and a `WeakReadout`. |
| [`echo_state_distance`][eigenkit.reservoir.echo_state_distance] | How fast a reservoir with a weak readout forgets its start state. | The same, and two start states or a seed. |

The first six read the features of one reservoir. The next three read the output of
many circuits of one random family, and the next two read one unitary.
`device_check` and `reservoir_report` check where a circuit runs and gather the metrics
of a fitted model. The last six read a channel, or the state that a weak readout
carries.

## The features of a reservoir

The capacities and the memory checks take a function that maps input sequences
`(B, T, 1)` to features `(B, T, d)`. The block builds two of them from one circuit of
`4` qubits. `reset_features` runs `Rolling()`, which resets qubit `0` before each input,
and reads `Z` on each qubit and `ZZ` on each pair, `10` features. `carried_features`
runs `Rolling(input_reset=False)`, which carries the pure state from step to step, and
reads the `16` outcome probabilities.

```python
from itertools import combinations

import numpy as np
from eigenkit import Circuit, Encoding, Z
from eigenkit.reservoir import (
    RandomGates,
    Rolling,
    measure_reservoir,
    probability_features,
    run_reservoir,
)

N_QUBITS = 4
family = RandomGates.preset("G3", n_qubits=N_QUBITS, n_gates=30)
observables = [Z(i) for i in range(N_QUBITS)]
observables += [Z(i) * Z(j) for i, j in combinations(range(N_QUBITS), 2)]
circuit = Circuit(
    [Encoding(in_features=1, rotation="RY"), family.sample(random_state=0)], observables
)
weights = np.zeros(circuit.spec.n_weights)


def reset_features(u):
    return measure_reservoir(circuit, Rolling(), u, weights)[0]


def carried_features(u):
    states = run_reservoir(circuit, Rolling(input_reset=False), u, weights)
    return probability_features(states)


u = np.random.default_rng(0).uniform(-1, 1, size=(1, 600, 1))
print("reset features  :", reset_features(u).shape)
print("carried features:", carried_features(u).shape)
# reset features  : (1, 600, 10)
# carried features: (1, 600, 16)
```

## Effective rank

`effective_rank(features)` centres the columns of the features and returns the
participation ratio of their singular values \(s_k\) (Domingo et al., arXiv 2026,
Eq. 16):

\[
\frac{\left(\sum_k s_k\right)^2}{\sum_k s_k^2}
\]

It counts the feature directions that carry information about the input. Pass the rows
after the washout. The value lies between `0` and `K`, the number of features.

With `shots=S`, at least `2`, the function returns the resolvable capacity (Hu et al.,
Phys. Rev. X 2023, Eq. 7),

\[
\mathrm{Tr}\left[(C + V / S)^{+} C\right],
\]

with \(C\) the covariance of the rows and \(V\) the covariance of the outcome of one
shot. It counts the directions that stand out of the noise of `S` shots. The rows are
counts of the `K` outcomes, integers that sum to `S`, and the function needs at least
`10 K` rows.

The block counts the outcomes of the carried reservoir at `10`, `100` and `1000` shots.
The `16` probabilities sum to `1`, so their centred features have at most `15`
directions.

```python
from eigenkit.reservoir import effective_rank

p = carried_features(u)[0, 100:]
print("effective rank:", round(effective_rank(p), 2))
rng = np.random.default_rng(1)
for shots in (10, 100, 1000):
    counts = rng.multinomial(shots, p / p.sum(axis=1, keepdims=True))
    print(
        f"resolvable at {shots:>4} shots:", round(effective_rank(counts, shots=shots), 2)
    )
# effective rank: 14.85
# resolvable at   10 shots: 5.67
# resolvable at  100 shots: 12.93
# resolvable at 1000 shots: 14.76
```

At `10` shots the counts resolve `5.67` of the `14.85` directions, and at `1000` shots
they resolve `14.76`.

## Capacities

`memory_capacity` and `information_processing_capacity` follow Dambre et al. (Sci. Rep.
2012). The inputs \(u(t)\) are independent and uniform on `input_range`. A target \(z\)
is a product of normalised Legendre polynomials \(P_c\) of delayed inputs,

\[
z(t) = \prod_i \sqrt{2 c_i + 1}\, P_{c_i}\bigl(u(t - i)\bigr),
\]

where \(i\) runs over the delays `0` to `max_delay` and \(c_i\) counts how often the
delay \(i\) appears. The degree of the target is \(\sum_i c_i\). The **capacity** of
\(z\) is the share of the variance of \(z\) that a linear readout of the features
recovers, a number between `0` and `1`.

`information_processing_capacity` returns the total capacity of the targets of each
degree `1` to `max_degree`, as an array. `memory_capacity` is the degree-1 entry, and
features that hold the last `n` inputs give `n`. Their defaults are `max_delay=20` for
`memory_capacity`, and `max_degree=3` with `max_delay=10` for the other.

A capacity takes one of two kinds of input:

- **A function** from inputs `(B, T, 1)` to features `(B, T, d)`. The capacity draws
  `washout + n_steps` inputs from `random_state`, uniform on `input_range`, and drops
  the first `washout` steps. The defaults are `n_steps=1000` and `washout=100`.
- **Recorded features** `(T, d)` with their inputs `(T,)`. The inputs lie in
  `input_range` and are independent and uniform. The function tests this at
  \(p = 10^{-6}\) and raises `ValueError` when a test fails.

The block measures both reservoirs with `n_steps=500`:

```python
from eigenkit.reservoir import information_processing_capacity, memory_capacity

for name, features in (("reset", reset_features), ("carried", carried_features)):
    mc = memory_capacity(features, n_steps=500)
    ipc = information_processing_capacity(features, n_steps=500)
    print(f"{name:>7}: memory capacity {mc:.2f}, IPC by degree {np.round(ipc, 2)}")
#   reset: memory capacity 4.39, IPC by degree [4.39 2.94 0.53]
# carried: memory capacity 0.00, IPC by degree [0. 0. 0.]
```

The reset reservoir has a memory capacity of `4.39`. The carried reservoir gives `0` at
every degree.

## Memory checks

`fading_memory` and `input_separability` take a function from sequences `(B, T, F)` to
features `(B, T, d)`, and one example series `(T, F)`. Both run two series and compare
the features of their last step. They return a `MemoryCheck` with the fields `passed`
and `difference`, the largest absolute difference between the two feature vectors.

`fading_memory` builds a second series that shares the last `steps` inputs of the
example. The reservoir forgets old inputs when the features differ by less than
`tolerance`. `input_separability` replaces the last input by the input of the series
that is farthest from it. The reservoir separates inputs when the features differ by
more than `tolerance`. The defaults are `tolerance=1e-3` and `steps=50`. Pass exact
feature values, since shot noise of about \(1 / \sqrt{S}\) hides a difference of this
size.

```python
from eigenkit.reservoir import fading_memory, input_separability

series = u[0, :200]
for name, features in (("reset", reset_features), ("carried", carried_features)):
    for label, check in (
        ("fading memory", fading_memory(features, series, steps=50)),
        ("input separability", input_separability(features, series)),
    ):
        print(
            f"{name:>7} {label}: passed={check.passed}, difference={check.difference:.1e}"
        )
#   reset fading memory: passed=True, difference=4.0e-09
#   reset input separability: passed=True, difference=1.8e-01
# carried fading memory: passed=False, difference=1.7e-01
# carried input separability: passed=True, difference=1.1e-01
```

With the input reset, inputs `50` steps back move the features by `4.0e-09`. With the
carried pure state, the same inputs move them by `0.17`.

## Fourier energy

`fourier_energy` reads the features of a map of one scalar input. Evaluate the features
at `M` equally spaced points of one period of the input, leaving out the end point, and
pass them as a matrix `(M, K)`. With \(a\) the discrete Fourier transform of the rows
divided by `M`, the function returns

\[
\sqrt{\sum_k \lvert a[m, k] \rvert^2}
\]

for each integer frequency \(m\) from `0` to `M // 2`, in units of the base frequency
(Xiong et al., Quantum Mach. Intell. 2025, Eqs. 12 to 14). The result is exact when the
features hold frequencies up to \((M - 1) / 2\).

`PauliEncoding(copies=k)` gives the frequencies `1` to `k` of its angle, and
`ExponentialEncoding(copies=k)` gives `1` to \((3^k - 1) / 2\). The block reads a
reservoir with each encoding, `2` copies and `9` points:

```python
from eigenkit import ExponentialEncoding, PauliEncoding
from eigenkit.reservoir import Haar, Stateless, fourier_energy

M = 9
x = 2 * np.pi * np.arange(M) / M
block = Haar(N_QUBITS).sample(random_state=0)
for encoding in (PauliEncoding, ExponentialEncoding):
    reservoir = Circuit(
        [encoding(in_features=1, copies=2, scale=1.0), block], observables
    )
    features, _ = measure_reservoir(
        reservoir, Stateless(), x.reshape(M, 1, 1), np.zeros(0)
    )
    print(f"{encoding.__name__:>19}:", np.round(fourier_energy(features[:, 0]), 3))
#       PauliEncoding: [0.199 0.293 0.191 0.    0.   ]
# ExponentialEncoding: [0.247 0.214 0.248 0.25  0.191]
```

The `PauliEncoding` features hold the frequencies `0` to `2`, and the
`ExponentialEncoding` features hold `0` to `4`.

## Family metrics

These metrics compare a family of random circuits with Haar-random states and
unitaries. The block draws `30` instances of the `G3` family
above and reads their states. The columns of the unitary of one instance are the states
that it gives from the basis states.

```python
from eigenkit.reservoir import (
    kl_expressibility,
    krylov_complexity,
    level_spacing_ratio,
    majorization,
    order_statistics_score,
)

N_INSTANCES = 30
states = np.array(
    [
        Circuit([family.sample(random_state=i)], None).statevector(np.zeros(0))
        for i in range(N_INSTANCES)
    ]
)
probabilities = np.abs(states) ** 2
found = majorization(probabilities)
print(f"majorization gap: {found.gap:.3f} (bootstrap error {found.std_error.max():.3f})")
print(f"ORS gap, K = 4: {order_statistics_score(probabilities, K=4):.2f}")
print(f"KL expressibility: {kl_expressibility(states):.3f}")

one = Circuit([family.sample(random_state=0)], None)
unitary = one.statevector(np.zeros(0), np.zeros((2**N_QUBITS, 0)), np.eye(2**N_QUBITS)).T
print(f"level spacing ratio: {level_spacing_ratio(unitary):.3f}")
print(f"Krylov complexity: {krylov_complexity(unitary):.2f}")
# majorization gap: 0.159 (bootstrap error 0.045)
# ORS gap, K = 4: -1.41
# KL expressibility: 0.073
# level spacing ratio: 0.632
# Krylov complexity: 4.75
```

- **Majorisation gap.** `majorization` compares the spread over the instances of the
  sum of the \(k\) largest probabilities with the exact Haar value (Vallejos et al.,
  Phys. Rev. A 2021, Fig. 3). It returns the `gap` with its bootstrap error `std_error`.
- **ORS gap.** The order-statistics score rates the `K` largest probabilities of each
  instance against those of a Haar-random state (Domingo et al., arXiv 2026, Eqs. 3 to
  5). Probabilities `(B, M, D)` for `B` bases give the mean gap over the bases.
- **KL expressibility.** `kl_expressibility` returns the Kullback-Leibler divergence,
  in nats, of the fidelities of all pairs of states from the Haar fidelities (Sim et
  al., Adv. Quantum Technol. 2019, Eq. 17). A perfect match gives `0`.
- **Level spacing ratio.** `level_spacing_ratio` returns the mean of \(\min(r, 1/r)\)
  for the ratios \(r\) of consecutive eigenphase spacings (Atas et al., Phys. Rev. Lett.
  2013). Independent levels give `0.386`, and a Haar-random unitary about `0.60`.
- **Krylov complexity.** `krylov_complexity` evolves \(|0 \cdots 0\rangle\) in the
  Krylov basis of the generator \(H = -i \log U\) (Domingo et al., Phys. Rev. A 2024,
  Eqs. 1 and 11). Compare values at the same `t_max` and \(D\). A Haar-random unitary
  gives about `24.7` at \(D = 64\).

## Providers

`device_check(circuit, providers)` takes a `CircuitSpec` or a list of blocks, and
returns one row for each provider, with the columns `provider`, `gates`, `qubits`,
`two_qubit_gates`, `depth` and `estimated_success`. `gates` reads `"pass"` when the
provider covers the circuit. Otherwise it reads `"missing: ..."` with the missing gates
or qubits, or `"cannot compile: ..."` with the reason.

A device (IBM through Qiskit Runtime, or IQM) gives the cost of one transpile: the
two-qubit gates and the depth after routing, and the success probability that the error
rates of the device predict. The other providers report the two-qubit gates and the
depth of the circuit itself, and leave `estimated_success` empty.

```python
from eigenkit import QiskitRuntimeConfig
from qiskit_ibm_runtime.fake_provider import FakeFez
from eigenkit.reservoir import device_check

blocks = [PauliEncoding(in_features=1, copies=2), family.sample(random_state=0)]
table = device_check(blocks, ["numpy", QiskitRuntimeConfig(backend_instance=FakeFez())])
print(table.round(2).to_string(index=False))
# provider gates  qubits  two_qubit_gates  depth  estimated_success
#    numpy  pass       4                7     17                NaN
# fake_fez  pass       4               13     45               0.94
```

## Reservoir report

`reservoir_report(model, X, family=None, providers=(), n_instances=200, n_steps=1000,
random_state=42)` gathers the diagnostics of a fitted `QuantumReservoirRegressor` or
`QuantumReservoirClassifier` in two pandas tables. `X` holds input sequences
`(B, T, F)` with `T` above the washout of the model. `family` is the family that the
reservoir comes from, or a function from a seed to a fixed block, and the family rows
need it. `providers` lists the providers of the second table. `n_instances` is at least
`2` and `n_steps` at least `22`. `random_state` seeds the Haar references, the bootstrap
and the inputs of the capacities.

```python
import pandas as pd
from eigenkit import QuantumReservoirRegressor
from eigenkit.reservoir import reservoir_report

X = np.random.default_rng(0).uniform(0, 1, size=(1, 600, 1))
y = np.roll(X[..., 0], 1, axis=1)
model = QuantumReservoirRegressor(
    [Encoding(in_features=1, rotation="RY"), family],
    features="probabilities",
    washout=100,
    random_state=0,
).fit(X, y)
metrics, providers = reservoir_report(
    model, X, family=family, providers=["numpy"], n_instances=30, n_steps=300
)
pd.set_option("display.precision", 3)
rows = metrics[metrics.metric != "Fourier energy"]
print(rows[["metric", "value"]].to_string(index=False))
print(providers.to_string(index=False))
#              metric  value
#    majorization gap  0.159
#      ORS gap, K = 4 -1.412
#      ORS gap, K = 8 -2.166
#   KL expressibility  0.073
# level spacing ratio  0.632
#   Krylov complexity  4.754
#      effective rank  5.128
#       fading memory   pass
#  input separability   pass
#     memory capacity   6.31
#       IPC, degree 2  5.861
#       IPC, degree 3    0.0
# provider gates  qubits  two_qubit_gates  depth estimated_success
#    numpy  pass       4                7     16              None
```

The first table has the columns `metric`, `value` and `reference`. The `reference`
holds the mean and spread of the same metric over `10` Haar ensembles of the same size.
For the level spacing ratio it lists `0.386` for independent levels, about `0.53` for
GOE-like unitaries and `0.60` for GUE-like ones, such as Haar-random unitaries. The rows
come in four groups:

- **Family rows** (need `family`) give the majorisation gap, the ORS gap for `K = 4` and
  `K = 8`, and the KL expressibility of `n_instances` instances.
- **Spectral rows** give the level spacing ratio and the Krylov complexity of the fixed
  blocks of the model, taken as one unitary, for up to `10` qubits.
- **Feature rows** give the `effective rank`, `fading memory` and `input separability`,
  and, when `X` has one feature, `memory capacity` and `IPC, degree 2` and `3`.
- **Fourier row** gives the energies at the frequencies `1` up to the highest one that
  the encoding allows, as a tuple in `value`.

A row reads `"n/a"` in `value`, with its reason in `reference`, where a metric needs
more steps, more distinct values in `X` or a smaller circuit.

The feature rows run on a NumPy copy of the model that keeps its `Noise`. A model with
noise, or with an input reset over more than one input, runs on the density matrix up to
`10` qubits. Other models run on the statevector up to `24` qubits.

The second table is `device_check` of the widest circuit that each provider runs over
`X`. Where the circuit needs more qubits than the provider allows, `gates` reads
`"too wide: "` and the reason that `fit` gives.

## Channels and the weak readout

A channel is described by its Pauli transfer matrix
\(R_{ij} = 2^{-n} \operatorname{Tr}[P_i\, \mathcal{E}(P_j)]\):
[`pauli_transfer_matrix()`][eigenkit.reservoir.pauli_transfer_matrix] takes its Kraus
operators, or a function on matrices such as the back-action of a
[`WeakReadout`][eigenkit.reservoir.WeakReadout]. Three numbers read it:

- [`pauli_spreading()`][eigenkit.reservoir.pauli_spreading], \(G_P\), the effective
  number of Pauli strings in the image of each string, less one, averaged (Domingo
  et al., Phys. Rev. E 2023): 0 when each string goes to one string;
- [`operator_transport()`][eigenkit.reservoir.operator_transport], the share of each
  image on strings that leave a qubit of the input string: 0 for every product of
  one-qubit channels;
- [`non_unitality()`][eigenkit.reservoir.non_unitality], how far the channel moves
  the maximally mixed state: 0 for a unital channel.

[`purity_trace()`][eigenkit.reservoir.purity_trace] gives the purity of the memory
qubits after each read of a weak readout, and
[`echo_state_distance()`][eigenkit.reservoir.echo_state_distance] the distance between
the features of two runs from different start states, which falls to 0 when the
reservoir forgets its start.

```python
import numpy as np
from eigenkit import AngleEncoding, Circuit
from eigenkit.reservoir import (
    RandomHamiltonian,
    WeakReadout,
    echo_state_distance,
    non_unitality,
    operator_transport,
    pauli_spreading,
    pauli_transfer_matrix,
    purity_trace,
)

for name, phi in [
    ("phase damping", 0.0),
    ("amplitude damping", np.pi),
    ("tilted reset", np.pi / 2),
]:
    readout = WeakReadout(np.pi / 2, phi, measurement_bases="Z")
    R = pauli_transfer_matrix(lambda m: readout.back_act(m[None], "Z")[0], n_qubits=2)
    print(
        f"{name:18} G_P {pauli_spreading(R):.3f}  transport {operator_transport(R):.1f}"
        f"  non-unitality {non_unitality(R):.3f}"
    )
# phase damping      G_P 0.000  transport 0.0  non-unitality 0.000
# amplitude damping  G_P 0.249  transport 0.0  non-unitality 0.750
# tilted reset       G_P 0.252  transport 0.0  non-unitality 0.515

blocks = [
    AngleEncoding(1, "RY", angle="population"),
    RandomHamiltonian.preset("ising", 4, time=3.0).sample(random_state=1),
]
circuit = Circuit(blocks, provider="numpy")
inputs = np.random.default_rng(0).uniform(size=60)
for name, phi in [("phase damping", 0.0), ("tilted reset", np.pi / 2)]:
    readout = WeakReadout(np.pi / 2, phi)
    purity = purity_trace(circuit, inputs, readout)[:, -10:].mean()
    echo = echo_state_distance(circuit, inputs, readout)
    print(f"{name:13} purity {purity:.3f}  echo distance at step 60 {echo[-1]:.1e}")
# phase damping purity 0.501  echo distance at step 60 7.0e-04
# tilted reset  purity 0.777  echo distance at step 60 1.2e-08
```

The read of each qubit is a one-qubit channel, so the transport of the back-action is
0; the spreading and the shift of the maximally mixed state come from the reset.
Phase damping leaves the memory qubits nearly maximally mixed (purity 1/2) and forgets
the start slowly; the tilted reset keeps them purer and forgets it faster.

## API reference

::: eigenkit.reservoir.fading_memory

::: eigenkit.reservoir.input_separability

::: eigenkit.reservoir.MemoryCheck

::: eigenkit.reservoir.effective_rank

::: eigenkit.reservoir.memory_capacity

::: eigenkit.reservoir.information_processing_capacity

::: eigenkit.reservoir.fourier_energy

::: eigenkit.reservoir.majorization

::: eigenkit.reservoir.Majorization

::: eigenkit.reservoir.order_statistics_score

::: eigenkit.reservoir.kl_expressibility

::: eigenkit.reservoir.level_spacing_ratio

::: eigenkit.reservoir.krylov_complexity

::: eigenkit.reservoir.device_check

::: eigenkit.reservoir.reservoir_report

::: eigenkit.reservoir.pauli_transfer_matrix

::: eigenkit.reservoir.pauli_spreading

::: eigenkit.reservoir.operator_transport

::: eigenkit.reservoir.non_unitality

::: eigenkit.reservoir.purity_trace

::: eigenkit.reservoir.echo_state_distance
