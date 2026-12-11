---
extras: [qml, datasets, viz]
# The pipeline reads statevector(), which no QPU provides.
qpu_pointer: false
---

# Predicting a Molecular Energy Gap with a Quantum Extreme Learning Machine

## Quantum machine learning on quantum data

In most examples, a quantum reservoir processes classical data, which we first embed in a
quantum state. In this example, the input data is itself a quantum state: the ground state of
the lithium hydride (LiH) molecule, for 300 bond lengths. The task is to predict, from the
ground state alone, the gap \(\Delta E_1 = E_1 - E_0\) between the energies of the first
excited state and of the ground state, in hartree (Domingo, Carlo and Borondo, Sci. Rep. 13,
8790, 2023).

We use a **quantum extreme learning machine** (QELM), a quantum reservoir without memory: a
fixed random circuit transforms the input state, we measure a few expectation values, and only
a linear regression is trained.

The goal of this example is twofold:

1. **to show that a QELM can learn from quantum chemistry data**, by predicting the energy
   gap of a molecule from its ground state;
2. **to compare it with classical models** that read the same states, each tuned on the same
   validation data.

For simplicity, we simulate the reservoirs with `provider="numpy"`, with exact expectation
values (no gate noise and no shot noise). To run this example, run
`pip install "eigenkit[qml,datasets,viz]"`. The dataset is downloaded once and cached.

## The data

`load_dataset("lih_ground_states")` returns the 256 real amplitudes of each ground state, on 8
qubits, and its gap. The bond lengths go from 0.50 to 3.49 in steps of 0.01. Rows 60
to 149 are the test set, and the other 210 rows are the training set. In the cell
below, we load the data and plot the target.

```python
import itertools
import warnings

import matplotlib.pyplot as plt
import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

from eigenkit import Circuit, NumpyConfig, from_string
from eigenkit.datasets import STYLE_COLORS, load_dataset, rc_params
from eigenkit.reservoir import RandomGates, expectation_features, pauli_strings

warnings.filterwarnings("ignore")

data = load_dataset("lih_ground_states", split=False)
states, gap = data["X"], data["y"]
bond = 0.5 + 0.01 * np.arange(len(gap))
test = np.arange(60, 150)
train = np.r_[0:60, 150:300]
print("states:", states.shape, " gap from", gap.min().round(4), "to", gap.max().round(4))
print("variance of the test targets:", f"{gap[test].var():.2e}")

with plt.rc_context(rc_params(theme="light")):
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(bond[train], gap[train], ".", ms=3, color=STYLE_COLORS[0], label="train")
    ax.plot(bond[test], gap[test], ".", ms=3, color=STYLE_COLORS[3], label="test")
    ax.set_xlabel("bond length R")
    ax.set_ylabel(r"$\Delta E_1$ (Ha)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    plt.show()
```

```text
states: (300, 256)  gap from 0.0069 to 0.079
variance of the test targets: 2.89e-06
```

![png](reservoir_lih_files/reservoir_lih_0_0_light.png){ .theme-image-light }
![png](reservoir_lih_files/reservoir_lih_0_0_dark.png){ .theme-image-dark }

Notice that the test set is the **peak of the curve**: the gap there lies between 0.0735 and
0.079, while the training rows lie on both slopes. So the model has to extrapolate to a
maximum that it never sees during training. To evaluate the performance, we use the
**relative test MSE**: the test mean squared error divided by the variance of the test
targets, `2.89e-06`. Naively predicting the mean of the test targets gives a score of 1, and
lower scores indicate better performance. Notice that this is a strict scale: predicting the
mean of the *training* targets gives 437.

## The QELM

The reservoir is a random circuit of the family `G3`, made of CNOT, H and T gates (Domingo et
al., Phys. Rev. E 106, L043301, 2022, [arXiv:2205.10107](https://arxiv.org/abs/2205.10107)),
on the 8 qubits of the state. The input state is the initial state of the circuit, so there
is no data encoding. The features are the expectation values \(\langle X\rangle\),
\(\langle Y\rangle\) and \(\langle Z\rangle\) of each qubit, 24 in total, and a ridge
regression with a penalty \(\alpha = 10^{-9}\) reads them.

In the cell below, we draw five reservoirs for each number of gates, and print the test MSE in
\(\mathrm{Ha}^2\) and its relative value.

```python
observables = [from_string(s) for s in pauli_strings(range(8), k=1)]
no_inputs = np.zeros((len(states), 0))
_cache = {}


def qelm_features(n_gates, seed):
    """<X>, <Y>, <Z> on each qubit after a G3 block, for all 300 states (exact)."""
    if (n_gates, seed) not in _cache:
        block = RandomGates.preset("G3", n_qubits=8, n_gates=n_gates).sample(
            random_state=seed
        )
        psi = Circuit([block], observables, NumpyConfig()).statevector(
            np.empty(0), no_inputs, initial_state=states.astype(complex)
        )
        _cache[n_gates, seed] = expectation_features(psi[:, None], observables)[:, 0]
    return _cache[n_gates, seed]


def test_mse(features, model):
    model.fit(features[train], gap[train])
    return np.mean((model.predict(features[test]) - gap[test]) ** 2)


gate_counts = (25, 65, 105, 145, 205)
mse_by_gates = {
    g: [test_mse(qelm_features(g, s), Ridge(alpha=1e-9)) for s in range(5)]
    for g in gate_counts
}
print("gates  mean MSE (Ha^2)  median   median relative")
for g, mse in mse_by_gates.items():
    print(
        f"{g:5d}  {np.mean(mse):15.2e}  {np.median(mse):.2e}"
        f"  {np.median(mse) / gap[test].var():8.2f}"
    )

with plt.rc_context(rc_params(theme="light")):
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for g, mse in mse_by_gates.items():
        ax.plot(
            [g] * len(mse),
            np.array(mse) / gap[test].var(),
            "o",
            ms=4,
            color=STYLE_COLORS[0],
            alpha=0.7,
        )
    ax.axhline(1, color="gray", lw=0.8, ls="--")
    ax.set_yscale("log")
    ax.set_xlabel("gates in the G3 block")
    ax.set_ylabel("test MSE / variance")
    fig.tight_layout()
    plt.show()
```

```text
gates  mean MSE (Ha^2)  median   median relative
   25         1.81e-05  1.87e-05      6.47
   65         8.19e-05  4.81e-05     16.64
  105         1.42e-05  9.59e-06      3.32
  145         1.72e-06  1.28e-06      0.44
  205         1.27e-06  1.02e-06      0.35
```

![png](reservoir_lih_files/reservoir_lih_1_0_light.png){ .theme-image-light }
![png](reservoir_lih_files/reservoir_lih_1_0_dark.png){ .theme-image-dark }

Notice that the QELM only captures the peak from about 145 gates on. With 205 gates, the
median test MSE, `1.02e-06` \(\mathrm{Ha}^2\), is about a third of the variance of the test set. With fewer
gates, the error is several times the variance of the test set, and it
varies a lot from one reservoir to the next.

## A fair comparison with classical models

To compare models fairly, we will:

- **tune the hyperparameters of every model on the same validation data**: three blocks held
  out inside the training rows, rows 15 to 44, 170 to 199 and 220 to 249;
- **train the selected models again on all 210 training rows**, and evaluate them once on the
  test set.

We compare the following models:

- the **QELM**: we choose the number of gates (105, 145 or 205) and the ridge penalty on the
  reservoir drawn with seed 0, and then test this setting on five new reservoirs, seeds 100
  to 104;
- **classical models** that read the 256 amplitudes: kernel ridge regression with a quadratic
  kernel \((1 + x\cdot x')^2\) or a Gaussian (RBF) kernel, linear ridge regression, and a
  small neural network (MLP).

The cell below prints the relative test MSE of each model, and plots the predictions of three
of the QELM reservoirs and of the quadratic kernel on the test set.

```python
gaps = [np.arange(15, 45), np.arange(170, 200), np.arange(220, 250)]


def validation(features, make_model):
    """Mean relative MSE on three blocks held out inside the training rows."""
    scores = []
    for block in gaps:
        fit = np.setdiff1d(train, block)
        model = make_model().fit(features[fit], gap[fit])
        scores.append(
            np.mean((model.predict(features[block]) - gap[block]) ** 2) / gap[block].var()
        )
    return np.mean(scores)


def tune(features, candidates):
    """The candidate with the best validation score."""
    return min(candidates, key=lambda make: validation(features, make))


alphas = 10.0 ** np.arange(-12, -3)
grid = list(itertools.product((105, 145, 205), alphas))
n_gates, alpha = min(
    grid, key=lambda ga: validation(qelm_features(ga[0], 0), lambda: Ridge(alpha=ga[1]))
)
print(f"QELM chosen on the validation blocks: {n_gates} gates, alpha {alpha:.0e}")
qelm = [
    test_mse(qelm_features(n_gates, s), Ridge(alpha=alpha)) / gap[test].var()
    for s in range(100, 105)
]

classical = {
    "kernel ridge, quadratic": [
        lambda a=a: KernelRidge(alpha=a, kernel="poly", degree=2, coef0=1)
        for a in 10.0 ** np.arange(-12, 2)
    ],
    "kernel ridge, RBF": [
        lambda a=a, g=g: KernelRidge(alpha=a, kernel="rbf", gamma=g)
        for a in 10.0 ** np.arange(-12, 0, 2)
        for g in (0.01, 0.1, 1, 10, 100)
    ],
    "ridge, linear": [lambda a=a: Ridge(alpha=a) for a in 10.0 ** np.arange(-12, 2)],
    "MLP, 64 units": [
        lambda a=a: MLPRegressor(
            hidden_layer_sizes=(64,), alpha=a, max_iter=5000, random_state=0
        )
        for a in (1e-4, 1e-2, 1)
    ],
}
results = {"QELM, 5 new reservoirs": qelm}
fitted = {}
for name, candidates in classical.items():
    make = tune(states, candidates)
    fitted[name] = make().fit(states[train], gap[train])
    results[name] = [test_mse(states, make()) / gap[test].var()]

print("model                       relative test MSE")
for name, scores in results.items():
    print(f"{name:27s} " + ", ".join(f"{s:.2f}" for s in scores))

with plt.rc_context(rc_params(theme="light")):
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.plot(bond[test], gap[test], color="gray", lw=2, label="exact")
    for k, s in enumerate(range(100, 103)):
        readout = Ridge(alpha=alpha).fit(qelm_features(n_gates, s)[train], gap[train])
        ax.plot(
            bond[test],
            readout.predict(qelm_features(n_gates, s)[test]),
            color=STYLE_COLORS[0],
            lw=1,
            alpha=0.8,
            label="QELM, 3 reservoirs" if k == 0 else None,
        )
    ax.plot(
        bond[test],
        fitted["kernel ridge, quadratic"].predict(states[test]),
        color=STYLE_COLORS[3],
        lw=1,
        ls="--",
        label="kernel ridge, quadratic",
    )
    ax.set_xlabel("bond length R")
    ax.set_ylabel(r"$\Delta E_1$ (Ha)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    plt.show()
```

```text
QELM chosen on the validation blocks: 205 gates, alpha 1e-09
model                       relative test MSE
QELM, 5 new reservoirs      0.25, 0.20, 0.28, 0.28, 1.60
kernel ridge, quadratic     0.26
kernel ridge, RBF           1.87
ridge, linear               437.32
MLP, 64 units               217.86
```

![png](reservoir_lih_files/reservoir_lih_2_0_light.png){ .theme-image-light }
![png](reservoir_lih_files/reservoir_lih_2_0_dark.png){ .theme-image-dark }

Notice that the linear models of the amplitudes fail, and so does the MLP. Both the QELM and
the quadratic kernel are quadratic models of the state: each QELM feature
\(\langle\psi|U^\dagger P U|\psi\rangle\) is a quadratic form of the amplitudes \(\psi\), and
the quadratic kernel fits a polynomial of degree 2 in the amplitudes. On these bond lengths,
both capture most of the variation of the gap on the test set, which the linear models
cannot.

The QELM selects 205 gates and \(\alpha = 10^{-9}\). Four of its five new reservoirs reach
`0.20` to `0.28`, against `0.26` for the quadratic kernel, while the fifth gives `1.60`. So,
on these five reservoirs, the two models are close, but the result of the QELM depends on the
reservoir.

## Takeaways

- **A QELM can learn from quantum chemistry data.** From the ground state of LiH alone, a
  QELM with 205 gates of `G3` predicts the energy gap with a test MSE of about \(10^{-6}\)
  \(\mathrm{Ha}^2\), below the variance of the test set.
- **A tuned classical model does as well.** On these data, the quadratic kernel on the
  amplitudes matches the good QELM reservoirs. Both are quadratic models of the state.
- **The result depends on the reservoir.** One of the five reservoirs drawn with the selected
  setting gives a test error several times larger than the others.

All the results on this page use exact expectation values, without gate noise or shot noise.
On this task, noise does not always hurt: some noise channels, such as amplitude damping, can
improve the QELM (Domingo, Carlo and Borondo, Sci. Rep. 13, 8790, 2023). [A Quantum
Reservoir on Real
Hardware](reservoir-hardware.md) shows what noise and shots do to a reservoir.

## Next

- [The QRC page](../algorithms/reservoir.md) explains quantum reservoir computing and its
  estimators.
- [Quantum reservoir computing](../user-guide/reservoir.md) describes the reservoir
  families, the features and the readout.
- [Forecasting a real laser](reservoir-laser.md) compares a quantum reservoir with tuned
  classical models on a measured time series.
