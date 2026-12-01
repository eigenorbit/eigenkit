# QML

The `qml` package is the scikit-learn side of the library for quantum machine
learning (QML). It holds kernel support vector machines (SVMs) and quantum reservoir
estimators. Everything here follows the scikit-learn interface, with `fit(X, y)`,
`predict(X)` and `score(X, y)`.

**Install:** the `qml` extra (`pip install eigenkit[qml]`) installs scikit-learn. The
estimators run on the built-in NumPy simulator. To run them on another backend,
install its extra and pass `provider=`, for example `eigenkit[pennylane]` and
`provider="pennylane"`.

## QSVC

`QSVC` is the quantum support vector classifier. It passes the quantum kernel matrix
to scikit-learn's `SVC(kernel="precomputed")`.

```python
from eigenkit import QSVC
from eigenkit.datasets import load_dataset

data = load_dataset("iris")
X_train, y_train = data["X_train"], data["y_train"]
X_test, y_test = data["X_test"], data["y_test"]

model = QSVC(feature_map="AngleCNOT", reps=2, C=1.0)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
```

The accepted `feature_map` values, what `reps` does, and how the kernel value is
computed are explained in [Quantum Kernels](kernels.md). The defaults of `QSVC`,
`feature_map="Angle"` and `reps=1`, differ from those of `QuantumKernel`
(`"AngleCNOT"` and `reps=2`).

Any other kernel, such as a custom map, a trained map, or a kernel on hardware, is
passed whole with `kernel=`. `feature_map`, `reps` and `provider` are then ignored,
and the fitted copy of the kernel is `model.kernel_`. `scale` multiplies the inputs
before they are encoded, so this bandwidth can be tuned like `C`:

```python
from eigenkit import QuantumKernel

kernel = QuantumKernel(n_features=X_train.shape[1], feature_map="AngleCNOT", reps=2)
model = QSVC(kernel=kernel, scale=0.5).fit(X_train, y_train)
margins = model.decision_function(X_test)
```

`decision_function(X)` returns the margins of the SVM. `probability=True` enables
`predict_proba` through a sigmoid calibration, as in
`CalibratedClassifierCV(SVC(), ensemble=False)`. The predictions still come from the
plain `SVC`.

## QSVR

`QSVR` is the quantum support vector regressor. It works like `QSVC`, but it passes
the kernel matrix to scikit-learn's `SVR(kernel="precomputed")`.

```python
from eigenkit import QSVR
from eigenkit.datasets import load_dataset

data = load_dataset("concrete")
X_reg, y_reg = data["X_train"][:100], data["y_train"][:100]

model = QSVR(feature_map="Angle", reps=1, C=1.0, epsilon=0.1)
model.fit(X_reg, y_reg)
```

## Use inside a scikit-learn Pipeline

The kernel estimators can also be the last step of a scikit-learn `Pipeline`. When
you tune them with `GridSearchCV`, prefix each parameter with the name of the step,
including the bandwidth `scale`:

```python
from sklearn.datasets import make_moons
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from eigenkit import QSVC

X, y = make_moons(n_samples=40, noise=0.1, random_state=0)

search = GridSearchCV(
    Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "qsvc",
                QSVC(
                    feature_map="Angle",
                    reps=1,
                    C=1.0,
                    probability=False,
                ),
            ),
        ]
    ),
    param_grid={
        "qsvc__C": [0.1, 1.0, 10.0],
        "qsvc__feature_map": ["Angle", "AngleCNOT"],
        "qsvc__scale": [0.5, 1.0],
    },
    scoring="accuracy",
    cv=3,
)

search.fit(X, y)
predictions = search.predict(X[:5])
```

## Quantum reservoir computing

`QuantumReservoirClassifier` and `QuantumReservoirRegressor` use a quantum circuit as
a fixed dynamical system, called the **reservoir**. They train a cheap linear
**readout** on the features that the reservoir produces. The weights of the circuit
are drawn once from `random_state` and then frozen.

Fitting solves a ridge regression in closed form for the regressor. When `readout` is
set, the regressor fits that estimator as the readout. The classifier fits a scikit-learn
logistic regression.

The data is a batch of sequences. `X`, the drive \(u(t)\) that the reservoir reads, has
shape `(n_sequences, n_timesteps, n_features)`, and `y` has shape
`(n_sequences, n_timesteps)`, with one target per time step, or
`(n_sequences, n_timesteps, n_outputs)` for several outputs of the regressor.

```python
import numpy as np
from eigenkit import Encoding, QuantumReservoirRegressor
from eigenkit.reservoir import RandomHamiltonian

rng = np.random.default_rng(0)
X = rng.uniform(-1, 1, size=(40, 50, 3))
y = np.zeros((40, 50))
y[:, 1:] = X[:, :-1, 0]  # predict the previous step's first channel

reservoir = QuantumReservoirRegressor(
    blocks=[
        Encoding(in_features=3, rotation="RY"),  # qubits 0 to 2
        RandomHamiltonian.preset("ising", 5).sample(random_state=0),  # all 5 qubits
    ],
    features="probabilities",
    washout=5,
)
reservoir.fit(X, y)
print(reservoir.predict(X).shape)  # (40, 50)
```

By default (`state_policy="rolling"`, `window=None`, `input_reset=True`), the
reservoir is the input-reset reservoir over every past input (Fujii and Nakajima,
Phys. Rev. Applied 2017).
The qubits that read an input are reset before each new input. The hidden qubits,
which the input gates leave alone (here qubits `3` and `4`), hold the memory. So the
reservoir block spans more qubits than the encoding, and a circuit that writes inputs
on every qubit takes `input_reset=False`.

NumPy carries the density matrix of the reservoir from step to step, at a cost of
order \(4^n\) for \(n\) qubits (see
[how eigenkit runs `Rolling`](reservoir.md#how-eigenkit-runs-rolling)).

`QuantumReservoirClassifier` takes the same arguments, with these differences:

- It reads `X` alone, and `input_mode` and `feedback` belong to the regressor.
- The readout is a scikit-learn `LogisticRegression`.
- `C` (`float`, default `1.0`) replaces `ridge` (`float`, default `1e-06`). `C` is the
  inverse of the regularisation strength, so a larger `C` means less regularisation.
- `y` holds integer or label targets, and `score` returns the accuracy.
- `predict_proba` returns an array of shape `(n_sequences, n_timesteps, n_classes)`,
  with the last axis in the order of `classes_`.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `blocks` | `list[Block]` | Required | The reservoir circuit. An element can be a family from `eigenkit.reservoir`, which `fit` draws. |
| `state_policy` | `str` | `"rolling"` | `"rolling"` runs the circuit over the last `window` inputs at every step, and `"stateless"` encodes the last `window` inputs at each step. `"carry"` and `"leaky"` are deprecated. |
| `window` | `int \| None` | `None` | For `"rolling"`, the inputs that each step runs over, with `None` for every past input. For `"stateless"`, the inputs encoded per step, with `None` for one; the circuit must then encode `window` times the values that a step reads. |
| `input_reset` | `bool` | `True` | Whether `"rolling"` resets the qubits that read an input before each new input. At least one qubit must be hidden. |
| `start_state` | `str \| np.ndarray` | `"zero"` | The state of the hidden qubits, which the gates reading an input leave alone, at each step that starts fresh: `"zero"`, `"plus"`, or the `2**h` amplitudes of a state of the `h` hidden qubits. |
| `virtual_nodes` | `int` | `1` | How many times the part of the circuit after its last input-reading gate runs between two inputs, with the features read after each. Above `1`, it needs `"rolling"`, and the features have `virtual_nodes` times as many columns. |
| `scale_inputs` | `bool` | `False` | Whether to map each value that the reservoir reads to \((x - \min) / \mathrm{span}\), with the range that `fit` sees. Values outside that range map outside \([0, 1]\). The regressor takes the range over the values of `X` and `y` that it reads. |
| `leak` | `float` | `1.0` | The mixing rate of the deprecated `"leaky"`. |
| `features` | `str \| list[str] \| WeakReadout` | `"z"` | One of `"z"`, `"probabilities"` or `"amplitudes"`, a Hamiltonian string such as `"0.5 Z0 X1 - 0.3 Y0"`, a list of such strings, for example from `pauli_strings`, or a [`WeakReadout`](reservoir-weak-readout.md), which reads the click rates of a weak measurement at every step. |
| `feature_shots` | `int \| None` | `None` | The shots behind each feature: each feature \(f\) gets Gaussian noise of variance \(f(1 - f)/N\), drawn from `random_state`. It needs features that are probabilities, a `WeakReadout` or `"probabilities"`. `None` gives exact features. |
| `ridge` | `float` | `1e-06` | The regularisation of the linear readout. Used by the regressor. |
| `C` | `float` | `1.0` | The inverse of the regularisation strength of the logistic readout. Used by the classifier. |
| `readout` | estimator \| `None` | `None` | A scikit-learn regressor that `fit` clones and uses as the readout, for example `SVR(kernel="rbf")`. For several outputs, use a regressor that supports them or a `MultiOutputRegressor`. Used by the regressor. |
| `washout` | `int` | `0` | The number of first time steps dropped when the readout is fitted and when `score` is computed. Predictions are still produced for every time step. |
| `weight_scale` | `float` | `1.0` | The scale of the frozen weights that are drawn. Larger values give more energetic dynamics. |
| `provider` | `ProviderSpec` | `"numpy"` | The backend, with the same options as `Circuit(provider=...)`. |
| `random_state` | `int \| None` | `42` | The seed of the frozen weights and of the families in `blocks`. An IBM or IQM provider that leaves `seed_transpiler` unset compiles with it. The reservoir is random and fixed. |
| `input_mode` | `str` | `"exogenous"` | What the reservoir reads at each step: the drive \(X_t\) (`"exogenous"`), the previous value of the series \(y_{t-1}\) (`"autoregressive"`), or both (`"hybrid"`). Used by the regressor. |
| `feedback` | `str` | `"teacher"` | Where `predict` takes the previous value from: the true one in `y` (`"teacher"`), or its own prediction (`"closed_loop"`). Used by the regressor. |

!!! note "Fading memory matters"
    The input reset discards part of the state at every step, so old inputs fade and
    a linear readout recovers the recent ones. With `input_reset=False`, each input
    rotates the state that holds the whole history, and the readout scores about `0`
    on the delay task of the [hardware example](../examples/reservoir-hardware.md).

    `state_policy="carry"` runs as `"rolling"` with `input_reset=False`. `"leaky"`
    renormalises a mix of statevectors, so only a simulator can run it. Both emit a
    `FutureWarning` and will be removed in the next major release.

The layers under these wrappers, which are the driver, the policy classes, the
feature extractors and the readout, are documented in
[Reservoir Computing](reservoir.md).

### Several outputs, ridge and continuation

A `y` of shape `(n_sequences, n_timesteps, n_outputs)` gives the regressor one
output for each last-axis entry, and `predict` returns the same shape. The ridge
readout fits all outputs at once, and `score` returns the mean \(R^2\) of the outputs.
`washout` drops the first time steps from the fit and from `score`.

`tune_ridge(X, y, ridges, cv=None)` picks the penalty of the ridge readout by
validation over the time axis. It runs the reservoir over the inputs and scores each penalty by its mean
\(R^2\) over the folds of `cv`. `cv` is a scikit-learn splitter such as
`TimeSeriesSplit(n_splits=3)`, or a number `k` for `TimeSeriesSplit(k)`.
It returns the first penalty with the highest score. The model stays as it is, so
you pass the result to `set_params(ridge=...)` and call `fit`. `tune_ridge` raises an
error when `readout` is set.

`predict` and `score` take `continue_series=True` to continue the sequences of `fit`.
The reservoir keeps what it needs from the end of the
training sequences, so pass the next steps of those sequences, in the same number and
order. With `continue_series=True`, `score` counts
every time step. The fitted model saves this end state, so a loaded model can
continue too.

`run_record_` holds the `RunRecord` of the last call of `fit` or `predict`: the
provider, the shots, the seeds, the number of circuits and the time.

```python
best = reservoir.tune_ridge(X, y, ridges=[1e-8, 1e-6, 1e-4, 1e-2], cv=3)
print(best)  # 0.0001
reservoir.set_params(ridge=best).fit(X, y)
print(reservoir.run_record_.circuits)  # 2000, one for each time step of each sequence

y_two = np.stack([y, y**2], axis=-1)  # (40, 50, 2)
two = QuantumReservoirRegressor(reservoir.blocks, features="probabilities", washout=5)
print(two.fit(X, y_two).predict(X).shape)  # (40, 50, 2)

head = QuantumReservoirRegressor(reservoir.blocks, features="probabilities", washout=5)
head.fit(X[:, :35], y[:, :35])
tail = head.predict(X[:, 35:], continue_series=True)
print(np.allclose(tail, head.predict(X)[:, 35:]))  # True
```

The last line shows that the continued run gives the predictions that one run over
the whole series gives.

### Input modes and feedback

`QuantumReservoirRegressor` can also read the series that it predicts. `input_mode`
sets what the reservoir reads at step \(t\):

- `"exogenous"`, the default: the drive \(X_t\), as above.
- `"autoregressive"`: the previous value of the series, \(y_{t-1}\). `fit(y=s)` takes
  the series alone, and learns each value from the one before.
- `"hybrid"`: both, \([X_t, y_{t-1}]\), with `fit(X, y)`, so the encoding reads
  \(F + k\) values per step: the \(F\) features of `X` and the \(k\) outputs of `y`.

Before the first step of a new series, the previous value is `0`. `fit` always reads
the true previous values (teacher forcing). `feedback` sets where `predict` takes
them from.

With `"teacher"`, the default, `predict` reads the true values that you pass as `y`
(`predict(y=s)`, or `predict(X, y=y)` for `"hybrid"`), and predicts one step ahead at
each step. It starts new sequences, or continues those of `fit` with
`continue_series=True`.

With `"closed_loop"`, `predict` reads its own predictions. The loop continues the
sequences of `fit` from the state at their end and reads their last target first. It
runs for `k` steps with `predict(n_steps=k)`, or, with `"hybrid"`, for the timesteps
of `X` with `predict(X)`. `set_params(feedback=...)` switches between the two on the
fitted model.

```python
s = np.sin(0.3 * np.arange(200))[None]  # one sequence of 200 steps
blocks = [
    Encoding(in_features=1, rotation="RY"),  # the previous value on qubit 0
    RandomHamiltonian.preset("ising", 5).sample(random_state=0),
]
model = QuantumReservoirRegressor(
    blocks, features="probabilities", washout=10, input_mode="autoregressive"
)
model.fit(y=s[:, :150])  # each value from the one before
path = model.set_params(feedback="closed_loop").predict(n_steps=50)
print(f"{np.abs(path - s[:, 150:]).max():.2f}")  # 0.36, the largest error
```

## API reference

::: eigenkit.qml.QSVC

::: eigenkit.qml.QSVR

::: eigenkit.qml.QuantumReservoirClassifier

::: eigenkit.qml.QuantumReservoirRegressor
