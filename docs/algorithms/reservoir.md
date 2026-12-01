# QRC: learning on a circuit nobody trains

## The problem

Given a sequence of inputs \(u_1, u_2, \dots\), predict a target \(y_t\) at every step,
where \(y_t\) can depend on the current input and on earlier ones: the next value of
a series, a delayed copy of the input, or a nonlinear function of the recent past.
The model needs a memory of the past inputs and a nonlinear mix of them.

Training a quantum circuit for this is expensive. Every parameter needs a gradient,
every gradient needs extra evaluations of the circuit, and deep circuits run into
barren plateaus, where the gradients vanish altogether.

Reservoir computing avoids this problem. You drive a **fixed, random** system with
the input sequence, observe how its state evolves, and fit an ordinary linear model to
what comes out. The readout is the only trained part, and it has a closed-form
solution. The idea comes from classical echo state networks and liquid state
machines, and [Fujii and Nakajima](https://arxiv.org/abs/1602.08159) carried it over
to quantum dynamics, which gives the method its name: quantum reservoir computing
(QRC). The circuit mixes the history of the input into a state with many dimensions,
and a linear readout fits the task on that state.

In eigenkit, QRC is two scikit-learn estimators, `QuantumReservoirRegressor` and
`QuantumReservoirClassifier`, built on the parts in `eigenkit.reservoir`. They run on
any provider: exactly on a simulator, or from shots on a simulator or a device.

## Input and output

The estimators take `X`, the drive \(u(t)\) that the reservoir reads, of shape
`(n_sequences, n_timesteps, n_features)`, and `y`, of shape
`(n_sequences, n_timesteps)`, with one target per timestep. A 2-D `X` raises an error.
The main settings are:

- `blocks` is the circuit of one step: an encoding of the inputs and a reservoir
  block, or a family that draws one.
- `features` sets what is read from the state at each step (see
  [Features](#features)).
- `state_policy`, `window` and `input_reset` set how the state passes from one step
  to the next. The default is the input-reset reservoir over every past input.
- `washout` is the number of first timesteps that the readout leaves out.
- `ridge` is the penalty of the regressor's linear readout, which can also be any
  scikit-learn regressor given as `readout`. The classifier fits a logistic
  regression, whose regularisation is set by `C`.
- `input_mode` and `feedback` let the regressor read its own series and forecast it in
  a closed loop.

`predict` returns one prediction for every timestep of every sequence, and `score`
leaves out the `washout` steps, as `fit` does.

## How it works

The reservoir is a circuit \(U\) on \(n\) qubits with fixed random weights. Some of its
qubits read the input, and the others, the **hidden qubits**, carry the memory. At each
timestep \(t\), it works in four steps:

1. It encodes the input \(u_t\) into a state \(|e(u_t)\rangle\) of the input qubits,
   for example with one rotation per feature.
2. It resets the input qubits, writes the encoded input on them and applies the
   reservoir \(U\).
3. It reads features from the state: the expectation values
   \(f_{t,k} = \mathrm{Tr}(\rho_t O_k)\) of a set of observables \(O_k\), such as
   \(Z\) on each qubit.
4. A linear readout maps the features to the prediction, \(\hat y_t = W f_t\).

Steps 1 and 2 are the input-reset reservoir of Fujii and Nakajima (Eq. 7):

\[
\rho_t = U \bigl(|e(u_t)\rangle\langle e(u_t)| \otimes
\mathrm{Tr}_\mathrm{in}\, \rho_{t-1}\bigr)\, U^\dagger .
\]

The hidden qubits keep what \(U\) mixed into them from the earlier inputs, and the
reset is dissipative, so old inputs fade.

Only \(W\) is trained. With the features of every step in the rows of a matrix \(F\)
(after the washout, with a column of ones for the bias), the readout is a ridge
regression with one closed-form solve,

\[
W = (F^\top F + \lambda I)^{-1} F^\top Y ,
\]

where the bias stays out of the penalty and \(\lambda\) is the `ridge` argument. The
weights of \(U\) are drawn once and never change.

## How eigenkit runs it

### Policies

The policy decides what carries over between timesteps, and it is the one choice that
decides whether the reservoir remembers anything:

- **`Rolling`**, the default, runs the step circuit over the last `window` inputs at
  every step, or over every past input with `window=None`. With `input_reset=True`,
  the default, it is the input-reset reservoir of the previous section. With
  `input_reset=False`, the evolution is unitary, \(\psi_t = U(u_t)\, \psi_{t-1}\): the
  norm stays at `1`, and every input stays in the state.
- **`Stateless`** starts every step from the start state, \(|0 \cdots 0\rangle\) by
  default, and encodes a sliding window of the last `window` inputs. The memory is
  classical and sits in the window. Each step starts from the same state, so the
  driver evaluates all the timesteps in one batched run.

eigenkit picks how to run `Rolling`. With `window=None` on a simulator with exact
values, one pass carries the state from step to step. The state is a statevector for
a noiseless run with `input_reset=False` and a density matrix for every other run,
which NumPy, `QiskitAerConfig(method="density_matrix")` and
`PennyLaneConfig(device_name="default.mixed")` give, and Aer also with the noise of a
device (`backend_instance=FakeFez()`, for example). In the other cases,
each step runs one circuit over the inputs of its window. These cases are shots, a
device, any other simulator, and a finite window. The circuit has a `Reset` on
providers that run one. The deprecated `Carry` runs as
`Rolling(window=None, input_reset=False)`. The deprecated `LeakyCarry` renormalises a
mix of statevectors, so only a simulator can run it.

### Encoding, family and noise

The rest of the step is set by three choices.

- **The encoding** writes the input on the input qubits. `Encoding` rotates one qubit
  for each feature. `PauliEncoding` and `ExponentialEncoding` put each feature on
  `copies` qubits, and their expectation values hold the frequencies 1 to `copies`
  and 1 to \((3^\mathrm{copies} - 1)/2\) of \(\mathrm{scale} \cdot x\), as in
  [Schuld et al.](https://arxiv.org/abs/2008.08605) (Eq. 25) and
  [Shin et al.](https://arxiv.org/abs/2206.12105) (Eq. 2). The qubits that the
  encoding gates leave alone keep the memory.
- **The family** draws the frozen circuit. A family such as `RandomHamiltonian`,
  `RandomGates` or `RandomGraphPhases` holds the recipe of a random circuit, and
  `sample(random_state)` draws one. The estimators draw a family that you give in
  `blocks` when they fit.
- **The noise** of the provider acts after every gate on one or two qubits. Matrix
  gates such as `QubitUnitary` are exact. `Noise` sets amplitude damping, phase damping
  or depolarising channels.

The [reservoir guide](../user-guide/reservoir.md) lists the encodings and families,
and the [noise guide](../user-guide/reservoir-noise.md) describes `Noise` and
`Reset`.

### Features

The state at each timestep becomes a classical matrix of features, with one row
per timestep and one column per number that the extractor produces.

| `features` | What it takes from the state |
|---|---|
| `"z"` | It takes \(\langle Z_q \rangle\) on each qubit, which gives \(n\) values. |
| `"probabilities"` | It takes \(\lvert \psi \rvert^2\), or the diagonal of \(\rho\), over all the basis states, which gives \(2^n\) values. |
| `"amplitudes"` | It takes the real and imaginary parts of \(\psi\), which gives \(2 \cdot 2^n\) values. A statevector gives amplitudes. |
| a Hamiltonian string, or a list of them | It takes \(\langle \psi \rvert H_k \lvert \psi \rangle\), or \(\mathrm{Tr}(\rho H_k)\), which gives one value per string. |

More numbers give the linear readout more to fit on. The `"probabilities"` and
`"amplitudes"` features grow as \(2^n\), so a wide reservoir costs more on the
classical side.

### An example

```python
import numpy as np
from eigenkit import Encoding, QuantumReservoirRegressor
from eigenkit.reservoir import RandomHamiltonian

rng = np.random.default_rng(0)
X = rng.uniform(-1, 1, size=(20, 40, 2))
y = np.zeros((20, 40))
y[:, 1:] = X[:, :-1, 0]  # predict the first feature of the previous step

blocks = [
    Encoding(in_features=2, rotation="RY"),  # the inputs on qubits 0 and 1
    RandomHamiltonian.preset("ising", 5).sample(random_state=0),  # 5 qubits
]

model = QuantumReservoirRegressor(blocks, features="probabilities", washout=10)
model.fit(X, y)  # X is (n_sequences, n_timesteps, n_features)
```

The reservoir block, a transverse-field Ising model with random couplings
([Domingo](https://arxiv.org/abs/2310.07455), Eq. 5.4), acts on five qubits, so the
other three qubits hold the memory, which the default input reset needs.
`QuantumReservoirClassifier` is the same estimator with a logistic readout.

With `input_mode="autoregressive"`, the regressor reads the series itself: step \(t\)
reads the previous value \(y_{t-1}\), and `fit(y=s)` takes the series alone.
`"hybrid"` reads both, \([X_t, y_{t-1}]\). Training always reads the true previous
values. With `feedback="closed_loop"`, `predict` runs freely: it continues from the
state at the end of `fit`, which has read every training target except the last, then
reads that last target and each prediction that it makes.

Underneath, `eigenkit.reservoir` holds the parts separately. `measure_reservoir`
drives the circuit and reads its observables, the policies decide what carries over
between timesteps, and `LinearReadout` fits the ridge regression. All of it runs on
NumPy and SciPy.

## Guarantees and limits

A reservoir is judged on its **memory capacity**: how far back it reproduces its
own input. `eigenkit.reservoir.memory_capacity` computes it from the features of a
run, and `information_processing_capacity` does the same for polynomials of the past
inputs. The [diagnostics guide](../user-guide/reservoir-diagnostics.md) covers these
and the other metrics of a reservoir.

Dissipation gives the reservoir this memory. The default input reset gives a curve of
fading memory. `Stateless` remembers the inputs of its window, which is one input by
default. The unitary `input_reset=False` scores about `0` on the delay task. The
[hardware example](../examples/reservoir-hardware.md) measures the first and the last,
and shows how gate noise gives memory to the unitary one.

The density matrix of the input reset holds \(4^n\) numbers, so its memory and time
grow as \(4^n\). On NumPy, one step of one sequence of a circuit of 100 gates takes
about 0.4 s at 10 qubits, and the one pass carries at most 12 qubits.

The readout is linear, so the dynamics of the reservoir supply the nonlinear part of
the model. The frozen weights are one random draw, so the result depends on
`random_state`. Vary the seed to see how much.

## Next

The interface is in the [QRC reference](../api/qml/qrc.md) and the [reservoir
reference](../api/reservoir.md). The estimators are covered in the [quantum machine
learning (QML) guide](../user-guide/qml.md), and the parts in [Reservoir
Computing](../user-guide/reservoir.md). The
[diagnostics](../user-guide/reservoir-diagnostics.md) and
[noise](../user-guide/reservoir-noise.md) guides cover the metrics of a reservoir and
gate noise, and the [weak readout](../user-guide/reservoir-weak-readout.md) guide
reads the reservoir at every step with a weak measurement and keeps its back-action.
The [encoding guide](../user-guide/encoding.md#frequencies) gives the frequencies of
each encoding.

Four examples explain the method with its theory: [memory and
nonlinearity](../examples/reservoir-capacity.md), [forecasting a chaotic
series](../examples/reservoir-chaos.md), [a reservoir on real
hardware](../examples/reservoir-hardware.md) and [data encoding and the Fourier
spectrum](../examples/reservoir-encoding.md). Two others test it against classical models:
on a measured series, [forecasting a real laser](../examples/reservoir-laser.md), and on
quantum data, [predicting the energy gap of LiH](../examples/reservoir-lih.md).
The papers are listed in
[References](references.md#quantum-reservoir-computing).

The EigenOrbit Library
[tests a quantum reservoir on volatility forecasting](https://eigenorbit.com/library/finance/market-volatility-forecasting-qrc/)
against a classical baseline, and shows how to test one on your own series.
