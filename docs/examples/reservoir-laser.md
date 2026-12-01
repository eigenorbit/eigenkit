---
extras: [qml, benchmark, datasets]
---

# Forecasting a Real Laser with a Quantum Reservoir

## Forecasting a measured series

The Santa Fe laser series is the intensity of a far-infrared laser, measured in a physics
laboratory. Since the Santa Fe time series competition of 1991, it has been a standard
benchmark for forecasting. The laser pulses irregularly: the oscillations grow for a while,
and then collapse suddenly, at irregular intervals. To forecast it, a model has to learn
both the fast oscillation and when it breaks down, from the data alone.

The goal of this example is twofold.

**First, to compare a quantum reservoir with the models that a practitioner would try**, on
one-step prediction of a real series:

- persistence, which predicts that nothing changes;
- linear and quadratic autoregression on the last values;
- a classical reservoir, the echo state network (ESN).

**Second, to show how to get more out of a quantum reservoir of a fixed size.** A reservoir
of \(n\) qubits gives at most \(2^n - 1\) independent products of \(Z\). We test two ways of
reading more features from the same qubits: measuring \(X\) and \(Y\) as well as \(Z\), and
**virtual nodes**, which read the reservoir several times between two inputs.

To produce a fair comparison, we will:

- **split the series into training/validation/test sets**;
- **tune the hyperparameters of every model** on the validation set;
- **evaluate the selected models once on the test set**, with new random draws of the
  reservoirs.

For simplicity, we simulate the quantum reservoir with `provider="numpy"`, with exact
expectation values (no shot noise). To run this example, run
`pip install "eigenkit[qml,benchmark,datasets]"`. The series, about 50 kB, is downloaded
once and cached. Most of the run time is the search of the hyperparameters, which runs in
parallel on every CPU core: the whole page takes 20 to 30 minutes on 20 cores. Every random
draw has a fixed seed, so a run gives the numbers on this page, whatever the number of
cores.

## The series

`load_dataset("santafe_laser")` returns the 10,093 values of the series, integers from 0 to
255, as pairs of a value and the next one. In the cell below, we divide them by 255 and keep
the first 3,500 steps: 2,000 for training, 500 for validation and 1,000 for testing. The
task is one-step prediction: at step \(t\), the model reads \(s_t\) and predicts
\(s_{t+1}\). To evaluate the performance, we use the normalised root mean squared error
(NRMSE): the error divided by the standard deviation of the target. Naively predicting the
mean gives a score of 1, and lower scores indicate better performance.

```python
import itertools
import warnings

import matplotlib.pyplot as plt
import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures

from eigenkit import AngleEncoding, QuantumReservoirRegressor
from eigenkit.benchmark import EchoStateRegressor
from eigenkit.datasets import STYLE_COLORS, load_dataset, rc_params
from eigenkit.reservoir import RandomHamiltonian, pauli_strings

warnings.filterwarnings("ignore", category=UserWarning)

data = load_dataset("santafe_laser")
values = np.r_[data["X_train"][:, 0], data["X_test"][:, 0]] / 255
targets = np.r_[data["y_train"], data["y_test"]] / 255
n_train, n_val, n_test = 2000, 500, 1000
u, y = values[: n_train + n_val + n_test], targets[: n_train + n_val + n_test]
train = slice(0, n_train)
val = slice(n_train, n_train + n_val)
test = slice(n_train + n_val, n_train + n_val + n_test)


def nrmse(prediction, truth):
    return np.sqrt(np.mean((prediction - truth) ** 2)) / np.std(truth)


print("steps:", len(u), " values from", u.min(), "to", u.max())

with plt.rc_context(rc_params(theme="light")):
    fig, ax = plt.subplots(figsize=(12, 3))
    for k, (part, name) in enumerate(
        zip((train, val, test), ("train", "validation", "test"))
    ):
        steps = np.arange(len(u))[part]
        ax.plot(steps, u[part], color=STYLE_COLORS[(0, 2, 3)[k]], lw=0.6, label=name)
    ax.set_xlabel("step")
    ax.set_ylabel("intensity / 255")
    ax.legend(fontsize=9, loc="upper left", ncols=3)
    fig.tight_layout()
    plt.show()
```

```text
steps: 3500  values from 0.00784313725490196 to 1.0
```

![png](reservoir_laser_files/reservoir_laser_0_0_light.png){ .theme-image-light }
![png](reservoir_laser_files/reservoir_laser_0_0_dark.png){ .theme-image-dark }

Notice that the oscillation grows over a few hundred steps, collapses within a few steps,
and starts again. The collapses are what makes this series hard to forecast: they are rare,
and the oscillation before a collapse gives little warning.

## Models without a reservoir

We start with three models that do not use a reservoir:

- **Persistence** predicts that the next value equals the current one. Any useful model has
  to beat it.
- **Linear autoregression** (AR) is a ridge regression on the last \(k\) values.
- **Quadratic autoregression** is a ridge regression on the last \(k\) values and all their
  products and squares, \(k(k+3)/2\) features. It is a simple way to give a linear
  regression the nonlinearity that the laser needs.

We choose the window \(k\) and the ridge penalty on the validation set.

```python
def lagged(k):
    """The last k values at every step: column i holds u[t - i]."""
    return np.stack([np.roll(u, i) for i in range(k)], axis=1)


def tune_ridge(make_features, windows):
    """The window and penalty with the best validation error, and the test error."""
    scores = {}
    for k, alpha in itertools.product(windows, (1e-8, 1e-6, 1e-4, 1e-2)):
        F = make_features(k)
        model = Ridge(alpha=alpha).fit(F[20:n_train], y[20:n_train])
        scores[k, alpha] = nrmse(model.predict(F[val]), y[val])
    k, alpha = min(scores, key=scores.get)
    F = make_features(k)
    fit = slice(20, n_train + n_val)
    model = Ridge(alpha=alpha).fit(F[fit], y[fit])
    return (
        (k, alpha),
        F.shape[1],
        scores[k, alpha],
        nrmse(model.predict(F[test]), y[test]),
    )


quadratic = lambda k: PolynomialFeatures(2, include_bias=False).fit_transform(lagged(k))  # noqa: E731
simple = {
    "persistence": (None, 0, nrmse(u[val], y[val]), nrmse(u[test], y[test])),
    "linear AR": tune_ridge(lagged, (5, 10, 20)),
    "quadratic AR": tune_ridge(quadratic, (5, 10, 20)),
}
print("model           (k, ridge)     features   validation    test")
for name, (setting, n_features, v, t) in simple.items():
    print(f"{name:15s} {str(setting):14s} {n_features:8d}   {v:10.3f}   {t:.3f}")
```

```text
model           (k, ridge)     features   validation    test
persistence     None                  0        0.957   0.969
linear AR       (20, 0.01)           20        0.384   0.401
quadratic AR    (20, 0.01)          230        0.090   0.106
```

Persistence scores close to 1: in one step, the laser moves about as much as it varies
overall. Linear autoregression cuts this error by more than half, and quadratic
autoregression cuts it much further. This shows that a large part of the series is a
nonlinear function of its recent values.

## Reservoirs, and more features from the same qubits

Unlike autoregression, the reservoirs do not need the last \(k\) values as inputs: they read only \(s_t\) at every step, and their state keeps a memory of the earlier values. Notice that we simulate the reservoir and read its features at every step without disturbing it. Both reservoirs use a ridge regression as the readout, and discard the first 50 steps as washout steps.

- The **echo state network** has two sizes, 63 and 189 nodes: the numbers of features of
  the smallest and the largest quantum reservoir below. We tune its spectral radius, input
  scale, leak and ridge penalty, 448 settings for each size.
- The **quantum reservoir** has 6 qubits. `AngleEncoding` embeds each value on qubit 0, and
  the reservoir spreads it over the 5 hidden qubits: an evolution for a time
  \(t_\mathrm{evo}\) under a transverse-field Ising Hamiltonian,
  \(H = \sum_{i<j} J_{ij} Z_i Z_j + h \sum_i X_i\), with random couplings
  \(J_{ij} \sim U[-0.5, 0.5]\). We tune the scale of the encoding, the evolution time, the
  field \(h\) and the ridge penalty, 144 settings for each of three sets of features:

| Features | What the reservoir reads | Count |
|---|---|---|
| \(Z\) products | every product of \(Z\) operators, which one measurement in the computational basis gives | 63 |
| Pauli strings, up to 2 qubits | every \(X\), \(Y\) and \(Z\) on one qubit, and every product of two of them on two qubits; on a device, they need at least 12 measurement bases | 153 |
| \(Z\) products, 3 virtual nodes | the \(Z\) products, read three times between two inputs: after the reservoir block, and after each of two more applications of it | 189 |

Notice that the \(Z\) products only read the diagonal of the density matrix, the
probabilities of the bitstrings. The Pauli strings with \(X\) and \(Y\) also read the
coherences, and the virtual nodes read the state at three moments of its evolution. Both
are ways to read more of a state of \(4^n\) numbers without adding a qubit. The
[capacity example](reservoir-capacity.md#qubits-or-measurements) shows with the information
processing capacity why reading more observables helps; this example shows it on a
measured series.

```python
def classical(nodes, spectral_radius, input_scale, leak, ridge, seed=0):
    return EchoStateRegressor(
        n_nodes=nodes,
        spectral_radius=spectral_radius,
        input_scale=input_scale,
        leak=leak,
        ridge=ridge,
        washout=50,
        random_state=seed,
    )


FEATURES = {
    "Z products": dict(features=pauli_strings(range(6), k=6, paulis="Z")),
    "Pauli strings": dict(features=pauli_strings(range(6), k=2)),
    "Z products, 3 virtual nodes": dict(
        features=pauli_strings(range(6), k=6, paulis="Z"), virtual_nodes=3
    ),
}
COUNTS = {
    "Z products": 63,
    "Pauli strings": 153,
    "Z products, 3 virtual nodes": 189,
    "echo state network, 63 nodes": 63,
    "echo state network, 189 nodes": 189,
}


def quantum(features, scale, ridge, time, field, seed=0):
    ising = RandomHamiltonian({"ZZ": (-0.5, 0.5), "X": field}, time, 6)
    return QuantumReservoirRegressor(
        [AngleEncoding(in_features=1, scale=scale), ising],
        washout=50,
        ridge=ridge,
        random_state=seed,
        **FEATURES[features],
    )


def run(make, setting, seed, n_fit, part):
    """Fit on the first n_fit steps; the NRMSE on `part`, and the prediction."""
    warnings.filterwarnings("ignore", category=UserWarning)
    model = make(*setting, seed=seed)
    model.fit(u[None, :n_fit, None], y[None, :n_fit])
    prediction = model.predict(u[None, :, None])[0]
    return nrmse(prediction[part], y[part]), prediction
```

## Choosing the hyperparameters on the validation set

We train every setting on the training set, with one draw of the reservoir (seed 0), and
score it on the validation set. The quantum reservoir has 432 settings and the echo state
network 896, and they are independent, so the cell below runs them in parallel on every CPU
core with `joblib`. To check that tuning the dynamics of the quantum reservoir helps, we also
keep, for each set of features, the best setting at the dynamics of the preset
`RandomHamiltonian.preset("ising", 6)`, \(t_\mathrm{evo} = 10\) and \(h = 0.1\).

```python
def search(make, grid):
    """The validation NRMSE of every setting of the grid."""
    scores = Parallel(n_jobs=-1)(
        delayed(run)(make, setting, 0, n_train, val) for setting in grid
    )
    return {setting: e for setting, (e, _) in zip(grid, scores)}


esn_grid = list(
    itertools.product(
        (0.5, 0.9, 1.2, 1.5),
        (0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0),
        (0.1, 0.3, 0.6, 1.0),
        (1e-12, 1e-10, 1e-8, 1e-6),
    )
)
quantum_grid = list(
    itertools.product(
        (1.0, 2.0, 3.0), (1e-10, 1e-8, 1e-6), (1.0, 3.0, 10.0, 30.0), (0.1, 0.3, 1.0, 3.0)
    )
)
scores, makers = {}, {}
for nodes in (63, 189):
    name = f"echo state network, {nodes} nodes"
    scores[name] = search(classical, [(nodes, *s) for s in esn_grid])
    makers[name] = classical
for features in FEATURES:
    scores[features] = search(quantum, [(features, *s) for s in quantum_grid])
    makers[features] = quantum
best = {name: min(grid, key=grid.get) for name, grid in scores.items()}
for features in FEATURES:
    at_preset = [s for s in scores[features] if s[3:] == (10.0, 0.1)]
    name = f"{features}, preset dynamics"
    best[name] = min(at_preset, key=scores[features].get)
    scores[name], makers[name] = scores[features], quantum

print("model                                         validation   chosen setting")
for name, setting in best.items():
    print(f"{name:45s} {scores[name][setting]:10.3f}   {setting[1:]}")
```

```text
model                                         validation   chosen setting
echo state network, 63 nodes                       0.086   (0.9, 0.2, 0.6, 1e-12)
echo state network, 189 nodes                      0.039   (0.5, 0.5, 0.6, 1e-12)
Z products                                         0.109   (2.0, 1e-10, 30.0, 0.3)
Pauli strings                                      0.056   (1.0, 1e-08, 3.0, 3.0)
Z products, 3 virtual nodes                        0.048   (2.0, 1e-06, 3.0, 1.0)
Z products, preset dynamics                        0.155   (2.0, 1e-06, 10.0, 0.1)
Pauli strings, preset dynamics                     0.076   (3.0, 1e-06, 10.0, 0.1)
Z products, 3 virtual nodes, preset dynamics       0.078   (3.0, 1e-06, 10.0, 0.1)
```

The quantum settings read (scale, ridge, \(t_\mathrm{evo}\), \(h\)), and the classical ones
(spectral radius, input scale, leak, ridge).

## The test

The selected models are trained again on the training and validation sets together, and
predict the test set. So that we test the design choices rather than a single instance, we
repeat this with five new random draws of each reservoir, seeds 100 to 104.

```python
test_seeds = range(100, 105)
results, predictions = {}, {}
for name, setting in best.items():
    runs = Parallel(n_jobs=-1)(
        delayed(run)(makers[name], setting, s, n_train + n_val, test) for s in test_seeds
    )
    results[name] = np.array([e for e, _ in runs])
    predictions[name] = runs[0][1]

print("model                                         features   test NRMSE")
for name, (_, n_features, _, t) in simple.items():
    print(f"{name:45s} {n_features:8d}   {t:.3f}")
for name, values in results.items():
    n_features = COUNTS[name.replace(", preset dynamics", "")]
    print(
        f"{name:45s} {n_features:8d}   {values.mean():.3f} ± {values.std(ddof=1):.3f}"
        f"   draws {np.round(values, 3).tolist()}"
    )

with plt.rc_context(rc_params(theme="light")):
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for k, features in enumerate(FEATURES):
        for dx, name, filled in (
            (-0.15, f"{features}, preset dynamics", False),
            (0.15, features, True),
        ):
            values = results[name]
            ax.scatter(
                np.full(len(values), k + dx),
                values,
                s=28,
                color=STYLE_COLORS[0] if filled else "none",
                edgecolors=STYLE_COLORS[0],
                label=("tuned dynamics" if filled else "preset dynamics")
                if k == 0
                else None,
                zorder=3,
            )
    lines = {
        "quadratic AR": simple["quadratic AR"][3],
        "echo state network, 63 nodes": results["echo state network, 63 nodes"].mean(),
        "echo state network, 189 nodes": results["echo state network, 189 nodes"].mean(),
    }
    for j, (name, level) in enumerate(lines.items()):
        ax.axhline(level, color=STYLE_COLORS[(7, 2, 3)[j]], ls="--", lw=1, label=name)
    labels = [f.replace(", ", "\n") + f"\n({COUNTS[f]} features)" for f in FEATURES]
    ax.set_xticks(range(len(FEATURES)), labels, fontsize=9)
    ax.set_xlim(-0.6, len(FEATURES) - 0.4)
    ax.set_ylim(0, None)
    ax.set_ylabel("test NRMSE")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    plt.show()
```

```text
model                                         features   test NRMSE
persistence                                          0   0.969
linear AR                                           20   0.401
quadratic AR                                       230   0.106
echo state network, 63 nodes                        63   0.098 ± 0.010   draws [0.098, 0.093, 0.093, 0.09, 0.114]
echo state network, 189 nodes                      189   0.057 ± 0.004   draws [0.055, 0.063, 0.058, 0.054, 0.058]
Z products                                          63   0.109 ± 0.006   draws [0.112, 0.107, 0.108, 0.117, 0.102]
Pauli strings                                      153   0.083 ± 0.005   draws [0.076, 0.085, 0.083, 0.085, 0.089]
Z products, 3 virtual nodes                        189   0.067 ± 0.002   draws [0.068, 0.068, 0.07, 0.065, 0.064]
Z products, preset dynamics                         63   0.149 ± 0.032   draws [0.12, 0.203, 0.135, 0.15, 0.138]
Pauli strings, preset dynamics                     153   0.113 ± 0.013   draws [0.106, 0.133, 0.1, 0.116, 0.109]
Z products, 3 virtual nodes, preset dynamics       189   0.093 ± 0.013   draws [0.092, 0.114, 0.091, 0.081, 0.085]
```

![png](reservoir_laser_files/reservoir_laser_4_0_light.png){ .theme-image-light }
![png](reservoir_laser_files/reservoir_laser_4_0_dark.png){ .theme-image-dark }

**Tuning the dynamics pays off on the test.** For every set of features, the setting
chosen with a tuned evolution time and field has a lower test error than the best setting
at the preset dynamics, by about 27%: 0.109 against 0.149 for the \(Z\) products, 0.083
against 0.113 for the Pauli strings, and 0.067 against 0.093 for the virtual nodes. The
spread over the draws shrinks too. So the winners on validation hold on the test. The
best dynamics depend on the features: \(t_\mathrm{evo} = 30\) and \(h = 0.3\) for the
\(Z\) products, and a shorter evolution in a stronger field for the other two.

**Reading more of the state helps on the test too.** With tuned dynamics, the Pauli
strings lower the test error of the \(Z\) products by about a quarter, and the virtual
nodes by about 40%, with the same 6 qubits.

**The quantum reservoir forecasts the laser, but does not beat a classical reservoir of
its size.** With the virtual nodes, its test error, 0.067, is about a fourteenth of the
error of persistence, a sixth of that of linear autoregression, and lower than that of
quadratic autoregression, 0.106, which reads more features. But the echo state networks
with the same numbers of features do better: 0.098 against 0.109 at 63 features, about
one standard deviation of the draws, and 0.057 against 0.067 at 189, more than the spread
of either model. So, on this series and at these sizes, the quantum reservoir is behind an echo
state network of the same size.

## Where the errors are

The last cell plots the test set around its largest collapse, with the predictions of the
best quantum reservoir, the \(Z\) products with 3 virtual nodes, and of the larger echo
state network (seed 100), and their errors.

```python
truth = y[test]
centre = n_train + n_val + int(np.argmax(np.abs(np.diff(truth))))
window = slice(centre - 120, centre + 60)
steps = np.arange(len(u))[window]
shown = {
    "Z products, 3 virtual nodes": "quantum reservoir, 3 virtual nodes",
    "echo state network, 189 nodes": "echo state network, 189 nodes",
}

with plt.rc_context(rc_params(theme="light")):
    fig, axes = plt.subplots(2, 1, figsize=(11, 5), sharex=True, height_ratios=(2, 1))
    axes[0].plot(steps, y[window], color=STYLE_COLORS[7], lw=2, label="true")
    for k, (name, label) in enumerate(shown.items()):
        color = STYLE_COLORS[(0, 3)[k]]
        axes[0].plot(steps, predictions[name][window], color=color, lw=1, label=label)
        axes[1].plot(
            steps, np.abs(predictions[name][window] - y[window]), color=color, lw=1
        )
    axes[0].set_ylabel("intensity / 255")
    axes[0].legend(fontsize=9, loc="upper left")
    axes[1].set_ylabel("absolute error")
    axes[1].set_xlabel("step")
    fig.tight_layout()
    plt.show()

for name, label in shown.items():
    error = np.abs(predictions[name][test] - truth)
    worst = np.sort(error)[-len(error) // 20 :].sum() / error.sum()
    print(f"{label:35s} the worst 5% of the steps hold {worst:.0%} of the absolute error")
```

```text
quantum reservoir, 3 virtual nodes  the worst 5% of the steps hold 36% of the absolute error
echo state network, 189 nodes       the worst 5% of the steps hold 33% of the absolute error
```

![png](reservoir_laser_files/reservoir_laser_5_0_light.png){ .theme-image-light }
![png](reservoir_laser_files/reservoir_laser_5_0_dark.png){ .theme-image-dark }

Away from the collapse, both models follow the oscillation closely, including its peaks.
The errors concentrate at the collapse and in the first oscillations after it: the worst 5%
of the test steps hold about a third of the absolute error of either model. Notice that
both models predict the collapse only once it has begun. The oscillation before a collapse
looks much like one that continues, so these one-step models have little to go on.

## Takeaways

- A 6-qubit `QuantumReservoirRegressor` predicts the next value of the Santa Fe laser with
  an NRMSE of 0.067, about fourteen times better than persistence, six times better than
  linear autoregression, and better than quadratic autoregression.
- Tune the dynamics of the quantum reservoir, not only its input scale and penalty: on
  the test, a tuned evolution time and field lower the error of every set of features by
  about 27%, compared with the preset dynamics.
- Reading more of the state improves a reservoir without adding qubits: on the same 6
  qubits, Pauli strings with \(X\) and \(Y\), or virtual nodes, lower the test error of the
  \(Z\) products by a quarter and by 40%. On a device, the Pauli strings need more
  measurement bases, and the virtual nodes need deeper circuits.
- With the same protocol, an echo state network with as many features as the quantum
  reservoir does as well or better: about the same at 63 features, and better at 189.
  These results hold for this series and these sizes.
- The errors of both reservoirs concentrate at the collapses of the laser, which these
  one-step models follow but do not foresee.

All the results on this page use exact expectation values, as if every observable were
measured with infinite shots. On a device, shot noise adds an error to every feature, and
the Pauli strings need several measurement bases, each with its own shots.
[A Quantum Reservoir on Real Hardware](reservoir-hardware.md) shows what shots do to the
memory of a reservoir.


## Next

- [Memory and Nonlinearity of a Quantum Reservoir](reservoir-capacity.md) explains
  what the input scale and the number of qubits change.
- [Forecasting a Chaotic Series](reservoir-chaos.md) runs a reservoir in a closed
  loop, on its own predictions.
- [Data Encoding and the Fourier Spectrum](reservoir-encoding.md) shows why the
  encoding and the number of observables set what a readout can fit.
- The [reservoir guide](../user-guide/reservoir.md) describes virtual nodes and the
  features of a reservoir.
