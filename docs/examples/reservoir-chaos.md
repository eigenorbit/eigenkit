---
extras: [qml, benchmark]
---

# Forecasting a Chaotic Series with a Quantum Reservoir

## Time series forecasting with quantum reservoirs

In time series forecasting, the quantum reservoir makes autonomous predictions by feeding back its own predicted output. That is, it predicts \(s_{t+1}\) from \(s_t\), then reads
that prediction to predict \(s_{t+2}\), and so on. This is called a **closed loop**. It
turns a trained reservoir into an autonomous dynamical system, and it is much more
demanding than predicting one step at a time.

In this example, we illustrate time series forecasting with a chaotic series. In a chaotic system, two trajectories that start
close together can separate exponentially fast, so every forecast eventually fails, no matter
how good the model is. The goal of this example is twofold.

**First, to show how to design a quantum reservoir to forecast a chaotic series.** We will see three things,
which also apply to most other forecasting models:

1. to evaluate the performance of the closed loop, we need to look beyond the error of a single prediction step;
2. the dynamics of the reservoir and the regularisation of the classical linear regression
   decide whether the predictions stay stable, so we tune both on closed-loop forecasts;
3. even after a forecast has lost the true trajectory, it can still reproduce the
   *attractor*, the long-term behaviour of the system.

**Second, to show how to compare a quantum reservoir with a classical one fairly.** The natural
classical reference is a classical reservoir, also known as an echo state network (ESN). To produce a fair comparison, we will:

- **split the series into training/validation/test sets**: the models are trained on the training set, their hyperparameters and architecture are chosen based on validation performance, and the test set is used to evaluate the final performance of the selected models;
- **optimise the hyperparameters of both models**, to maximise the length
  of the closed-loop forecast;
- **select new random draws of the reservoirs for the test**, so that we validate the reservoir design choices, not an individual instance;
- **report the variance over the different reservoir instances**, to assess both performance and robustness.

Forecasting of chaotic series is a classic example of the success of classical reservoirs
(see, for example, [Jaeger and Haas](https://doi.org/10.1126/science.1091277) and [Pathak et al.](https://doi.org/10.1063/1.5010300)). For simplicity, in this example we simulate
everything with `provider="numpy"`, with exact expectation values (no shot noise). To run this example, run `pip install "eigenkit[qml,benchmark]"`.
Most of its run time is the search of the settings, 3,240 closed-loop forecasts, which
run in parallel on every CPU core: the whole page takes about nine minutes on 20 cores,
and the search alone would take about three hours on one. Every random draw has a fixed
seed, so a run gives the numbers on this page, whatever the number of cores.

## The Mackey-Glass series

The Mackey-Glass equation is a model of blood-cell production with a delay \(\tau\):

\[
\frac{dx}{dt} = \beta \frac{x(t - \tau)}{1 + x(t - \tau)^{10}} - \gamma\, x(t),
\qquad \beta = 0.2,\ \gamma = 0.1,\ \tau = 17.
\]

With \(\tau = 17\), the series is chaotic. `generate_mackey_glass` integrates the equation
and returns \(\tanh(x - 1)\) with one value per time unit (see Wringe et al., arXiv:2405.06561). In
the cell below, we keep one value every 3 time units, so the delay of 17 corresponds to
about 6 steps, and we split the series into three segments: 600 steps for training, 200
for validation and 200 for testing.

A forecast starts where the training ends. So, while we explore the reservoir settings, each model
is trained on the training segment and forecasts the validation segment. For the test, the
chosen model is trained again on the training and validation segments together, and
forecasts the test segment. The test values never influence any algorithm choice.

The right panel plots each value of the training segment against the value 6 steps
earlier. This **delay embedding** shows the attractor: the series never repeats itself, but
it always stays on this curled band. A model that has learned the dynamics should stay on
it too.

```python
import itertools

import matplotlib.pyplot as plt
import numpy as np
from joblib import Parallel, delayed

from eigenkit import AngleEncoding, QuantumReservoirRegressor
from eigenkit.benchmark import EchoStateRegressor
from eigenkit.datasets import STYLE_COLORS, generate_mackey_glass, rc_params
from eigenkit.reservoir import RandomHamiltonian, pauli_strings

x, _ = generate_mackey_glass(n_samples=6000, horizon=1, random_state=0)
series = x[::3, 0]
n_train, n_val, n_test = 600, 200, 200
train = series[:n_train]
validation = series[n_train : n_train + n_val]
test = series[n_train + n_val : n_train + n_val + n_test]
lag = 6


def embedding(ax, s, color):
    ax.plot(s[lag:], s[:-lag], color=color, lw=0.6)
    ax.set_xlabel(r"$s_t$")
    ax.set_ylabel(r"$s_{t-6}$")
    ax.set_xlim(-0.6, 0.4)
    ax.set_ylim(-0.6, 0.4)


with plt.rc_context(rc_params(theme="light")):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.4), width_ratios=(2.6, 1))
    edges = np.cumsum([0, n_train, n_val, n_test])
    names = ("train", "validation", "test")
    for k, (start, stop, name) in enumerate(zip(edges[:-1], edges[1:], names)):
        axes[0].plot(
            np.arange(start, stop),
            series[start:stop],
            color=STYLE_COLORS[(0, 2, 3)[k]],
            lw=1,
            label=name,
        )
    axes[0].set_xlabel("step (3 time units)")
    axes[0].legend(fontsize=9, loc="lower left", ncols=3)
    embedding(axes[1], train, STYLE_COLORS[0])
    fig.tight_layout()
    plt.show()
```

![png](reservoir_chaos_files/reservoir_chaos_0_0_light.png){ .theme-image-light }
![png](reservoir_chaos_files/reservoir_chaos_0_0_dark.png){ .theme-image-dark }

## Classical vs quantum reservoirs

Both models read the previous value of the series at each step
(`input_mode="autoregressive"`), and `fit(y=series)` trains them to predict \(s_t\) from
the state after reading \(s_{t-1}\). Both rescale the series to \([0, 1]\) first
(`scale_inputs=True`), and discard the first 50 steps of the training as washout steps, so
that the initial state does not affect the fit.

- The **quantum reservoir** has 6 qubits. `AngleEncoding` embeds each value on qubit 0 as
  an angle of up to `scale` radians, and the reservoir spreads it over the 5 hidden
  qubits: an evolution for a time \(t_\mathrm{evo}\) under a transverse-field Ising
  Hamiltonian, \(H = \sum_{i<j} J_{ij} Z_i Z_j + h \sum_i X_i\), with random couplings
  \(J_{ij} \sim U[-0.5, 0.5]\). The features are the 63 products of \(Z\) operators, and
  the readout is a ridge regression. We tune four settings: the scale of the encoding; the
  evolution time and the field \(h\), which set how far and how fast an input spreads over
  the qubits; and the ridge penalty. The preset `RandomHamiltonian.preset("ising", 6)` uses
  \(t_\mathrm{evo} = 10\) and \(h = 0.1\).
- The **echo state network** has 63 nodes, the same number as the features of the quantum
  reservoir. We tune four settings that shape its dynamics: the spectral radius of the
  recurrent matrix, which sets how long the network remembers; the scale of the input
  weights, which sets how nonlinear its response is; the leak, which sets how fast its
  state follows the input; and the ridge penalty.

The cell below defines both models, and the two measures of a forecast that we use in this
example.

```python
def quantum(scale, ridge, time=10.0, field=0.1):
    def make(seed):
        ising = RandomHamiltonian({"ZZ": (-0.5, 0.5), "X": field}, time, 6)
        return QuantumReservoirRegressor(
            [AngleEncoding(in_features=1, scale=scale), ising],
            features=pauli_strings(range(6), k=6, paulis="Z"),
            washout=50,
            ridge=ridge,
            scale_inputs=True,
            input_mode="autoregressive",
            random_state=seed,
        )

    return make


def classical(spectral_radius, input_scale, leak, ridge):
    def make(seed):
        return EchoStateRegressor(
            n_nodes=63,
            spectral_radius=spectral_radius,
            input_scale=input_scale,
            leak=leak,
            washout=50,
            ridge=ridge,
            scale_inputs=True,
            input_mode="autoregressive",
            random_state=seed,
        )

    return make


def nrmse(prediction, truth):
    return np.sqrt(np.mean((prediction - truth) ** 2)) / np.std(truth)


def one_step(model, truth):
    """Teacher forcing: each step reads the true previous value."""
    model.set_params(feedback="teacher")
    # Step t reads truth[t - 1]; the first step reads the last value of the fit.
    return model.predict(y=truth[None], continue_series=True)[0]


def closed_loop(model, n_steps):
    """The model reads its own predictions, from the end of the fit."""
    return model.set_params(feedback="closed_loop").predict(n_steps=n_steps)[0]


def valid_steps(forecast, truth):
    """Steps until the error first exceeds 0.3 standard deviations of the series."""
    wrong = np.abs(forecast - truth) > 0.3 * series.std()
    return int(np.argmax(wrong)) if wrong.any() else len(truth)
```

## One-step-ahead forecast

We start with the usual evaluation, **teacher forcing**: at every step of the validation
segment, the model reads the *true* previous value and predicts only one step ahead. Here,
the quantum reservoir is the preset, \(t_\mathrm{evo} = 10\) and \(h = 0.1\), with a
scale of 2 and a ridge penalty of \(10^{-6}\); the search
further down compares these settings with others.

```python
model = quantum(2.0, 1e-6)(0).fit(y=train[None])
teacher = one_step(model, validation)
print(f"teacher forcing on validation: NRMSE {nrmse(teacher, validation):.3f}")
```

```text
teacher forcing on validation: NRMSE 0.014
```

The error is only a small fraction of the spread of the series. If we looked only at this
number, we would conclude that the model has learned the dynamics.

## Closing the loop

With `set_params(feedback="closed_loop")`, `predict` reads the model's own predictions
instead of the true values, starting from the end of training. Nothing is trained again.
Now an error made at one step is read back at the next step, so the errors accumulate.

We call the forecast valid until its error first exceeds 0.3 standard deviations of the
series. The right panel plots the error on a log scale.

```python
forecast = closed_loop(model, n_val)
valid = valid_steps(forecast, validation)
print(f"closed loop on validation: valid for {valid} steps ({3 * valid} time units)")

with plt.rc_context(rc_params(theme="light")):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), width_ratios=(1.6, 1))
    steps = np.arange(n_val)
    axes[0].plot(steps, validation, color=STYLE_COLORS[7], lw=1.5, label="true")
    axes[0].plot(steps, forecast, color=STYLE_COLORS[0], lw=1.2, label="closed loop")
    axes[0].axvline(valid, color=STYLE_COLORS[3], ls="--", lw=1)
    axes[0].set_xlabel("steps after training")
    axes[0].legend(fontsize=9, loc="lower left")
    axes[1].semilogy(
        steps,
        np.abs(forecast - validation),
        color=STYLE_COLORS[0],
        lw=1,
        label="closed loop",
    )
    axes[1].semilogy(
        steps,
        np.abs(teacher - validation),
        color=STYLE_COLORS[2],
        lw=1,
        label="teacher forcing",
    )
    axes[1].axhline(0.3 * series.std(), color=STYLE_COLORS[3], ls="--", lw=1)
    axes[1].set_xlabel("steps after training")
    axes[1].set_ylabel("absolute error")
    axes[1].legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    plt.show()
```

```text
closed loop on validation: valid for 74 steps (222 time units)
```

![png](reservoir_chaos_files/reservoir_chaos_3_0_light.png){ .theme-image-light }
![png](reservoir_chaos_files/reservoir_chaos_3_0_dark.png){ .theme-image-dark }

The closed loop follows the true series for several oscillations, and then drifts away.
Notice that, on the log scale, the error of the closed loop grows roughly along a straight
line, which means that it grows exponentially. This is the signature of chaos: the
dynamics amplify the small one-step errors of the model, in the same way as they would
amplify small differences in the initial condition of the true system. The teacher-forced
error does not grow at all, because the true value resets it at every step. This is why
the teacher-forced error cannot tell us how long a forecast lasts.

## After the forecast fails: the attractor

Once the forecast has lost the true trajectory, it can still behave like the system: it
can oscillate with the right amplitude and shape, on the same attractor, without following
the exact path. Pathak et al. call this reproducing the **climate** of the system, as
opposed to its weather. A model that has not learned the dynamics usually does not: its
forecast decays to a constant, or grows without bound.

The cell below runs the closed loop for 1,500 steps, far beyond the valid time, and
compares the delay embedding and the distribution of the values with those of the training
segment.

```python
long_run = closed_loop(model, 1500)[100:]
print(f"training segment: mean {train.mean():+.3f}, std {train.std():.3f}")
print(f"closed loop     : mean {long_run.mean():+.3f}, std {long_run.std():.3f}")

with plt.rc_context(rc_params(theme="light")):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    embedding(axes[0], train, STYLE_COLORS[7])
    axes[0].set_title("training segment", fontsize=10)
    embedding(axes[1], long_run, STYLE_COLORS[0])
    axes[1].set_title("closed loop, steps 100 to 1,500", fontsize=10)
    bins = np.linspace(-0.6, 0.4, 41)
    axes[2].hist(
        train, bins, density=True, color=STYLE_COLORS[7], alpha=0.6, label="training"
    )
    axes[2].hist(
        long_run,
        bins,
        density=True,
        histtype="step",
        color=STYLE_COLORS[0],
        lw=1.5,
        label="closed loop",
    )
    axes[2].set_xlabel(r"$s_t$")
    axes[2].set_title("distribution of the values", fontsize=10)
    axes[2].legend(fontsize=9)
    fig.tight_layout()
    plt.show()
```

```text
training segment: mean -0.065, std 0.216
closed loop     : mean -0.066, std 0.216
```

![png](reservoir_chaos_files/reservoir_chaos_4_0_light.png){ .theme-image-light }
![png](reservoir_chaos_files/reservoir_chaos_4_0_dark.png){ .theme-image-dark }

Long after it has lost the trajectory, the closed loop still oscillates on a band with the
same shape as the attractor of the training segment, with the same mean and spread of
values. So this quantum reservoir has learned more than a path through the training data:
its forecast is wrong in phase, but right in kind. Notice that we only compare the shape,
the mean and the spread here, which is a first check, not a full test of the attractor.

## Choosing the settings on the validation segment

The readout weights are the only trained part of the model, and in a closed loop they
become part of the dynamics. A readout trained with almost no regularisation penalty fits the training
data closely, but it can put large weights of opposite sign on nearly collinear features.
Once the model reads its own slightly wrong outputs, those weights amplify the errors. A
stronger penalty gives smaller weights and a worse one-step fit, and sometimes a more
stable loop. The other settings change the dynamics of the reservoir itself. None of this
can be seen in the one-step error, so we choose the settings on the length of the
closed-loop forecast of the validation segment.

Both searches tune the dynamics of the reservoir and its readout. The quantum reservoir
has 108 settings: scales 1, 2 and 3, ridge penalties \(10^{-8}\), \(10^{-6}\) and
\(10^{-4}\), evolution times 1, 3, 10 and 30, and fields 0.1, 0.3 and 1. The echo state
network has 54: spectral radii 0.5, 0.9 and 1.2, input scales 0.1, 0.5 and 1, leaks 0.3
and 1, and the same three penalties.

The forecast of one draw of the reservoir is a noisy score: the valid steps of one setting
can vary by a factor of two or more from one draw of the random weights to the next. So we
score each setting on twenty draws, seeds 0 to 19, and compare their means, with the
standard error of each mean. The 3,240 forecasts are independent, so the cell below runs
them in parallel on every CPU core with `joblib`.

```python
def horizon(make, n_fit, truth, seed):
    """Valid steps of the closed loop that continues a fit on the first n_fit steps."""
    model = make(seed).fit(y=series[None, :n_fit])
    return valid_steps(closed_loop(model, len(truth)), truth)


def search(model, grid, seeds):
    """The valid steps on validation of every setting of the grid, one per seed."""
    jobs = [(setting, seed) for setting in grid for seed in seeds]
    steps = Parallel(n_jobs=-1)(
        delayed(horizon)(model(*setting), n_train, validation, seed)
        for setting, seed in jobs
    )
    steps = np.array(steps).reshape(len(grid), len(seeds))
    return dict(zip(grid, steps))


def show(grid, header, row):
    """The five best and the five worst settings, by mean valid steps."""
    ranked = sorted(grid, key=lambda s: grid[s].mean(), reverse=True)
    print(header + "   mean ± standard error")
    for setting in ranked[:5] + ranked[-5:]:
        steps = grid[setting]
        se = steps.std(ddof=1) / np.sqrt(len(steps))
        print(row(*setting) + f"   {steps.mean():5.1f} ± {se:4.1f}")
    return ranked[0]


search_seeds = range(20)
times, fields = (1.0, 3.0, 10.0, 30.0), (0.1, 0.3, 1.0)
quantum_grid = search(
    quantum,
    list(itertools.product((1.0, 2.0, 3.0), (1e-8, 1e-6, 1e-4), times, fields)),
    search_seeds,
)
classical_grid = search(
    classical,
    list(
        itertools.product(
            (0.5, 0.9, 1.2), (0.1, 0.5, 1.0), (0.3, 1.0), (1e-8, 1e-6, 1e-4)
        )
    ),
    search_seeds,
)

print("quantum reservoir, best mean valid steps over the scales and penalties")
print("time    field 0.1    0.3    1.0")
for time in times:
    row = [
        max(v.mean() for s, v in quantum_grid.items() if s[2:] == (time, field))
        for field in fields
    ]
    print(f"{time:4.0f}  " + "".join(f"{v:11.1f}" for v in row))

print("\nquantum reservoir, the five best and the five worst of 108 settings")
best_quantum = show(
    quantum_grid,
    "scale   ridge  time  field",
    lambda scale, ridge, time, field: (
        f"{scale:5.1f}  {ridge:6.0e}  {time:4.0f}  {field:5.1f}"
    ),
)
print("\necho state network, the five best and the five worst of 54 settings")
best_classical = show(
    classical_grid,
    "radius  input scale  leak   ridge",
    lambda radius, scale, leak, ridge: (
        f"{radius:6.1f}  {scale:11.1f}  {leak:4.1f}  {ridge:6.0e}"
    ),
)
print("\nchosen quantum setting  :", best_quantum)
print("chosen classical setting:", best_classical)

print("\nhad the search used only the first five draws, seeds 0 to 4:")
for name, grid in (("quantum", quantum_grid), ("classical", classical_grid)):
    by_five = max(grid, key=lambda s: grid[s][:5].mean())
    rank = sorted(grid, key=lambda s: grid[s].mean(), reverse=True).index(by_five) + 1
    print(
        f"{name:9s} {by_five}: {grid[by_five][:5].mean():5.1f} on five draws,"
        f" {grid[by_five].mean():5.1f} on twenty, rank {rank}"
    )
```

```text
quantum reservoir, best mean valid steps over the scales and penalties
time    field 0.1    0.3    1.0
   1          6.8       46.1       34.5
   3         45.5       73.2       78.7
  10         63.6       77.0       74.0
  30         81.8       96.4       57.8

quantum reservoir, the five best and the five worst of 108 settings
scale   ridge  time  field   mean ± standard error
  1.0   1e-06    30    0.3    96.4 ±  9.7
  2.0   1e-06    30    0.1    81.8 ±  8.2
  2.0   1e-08    30    0.3    81.3 ± 10.6
  1.0   1e-06     3    1.0    78.7 ±  9.0
  1.0   1e-06    10    0.3    77.0 ±  6.6
  1.0   1e-08     1    0.1     3.3 ±  0.7
  3.0   1e-06     1    0.1     3.3 ±  0.8
  1.0   1e-04     1    0.1     1.0 ±  0.4
  2.0   1e-04     1    0.1     0.3 ±  0.2
  3.0   1e-04     1    0.1     0.1 ±  0.1

echo state network, the five best and the five worst of 54 settings
radius  input scale  leak   ridge   mean ± standard error
   0.9          1.0   0.3   1e-08   103.2 ±  7.5
   0.9          0.5   0.3   1e-08    91.9 ±  6.3
   1.2          1.0   0.3   1e-06    80.3 ±  8.5
   1.2          1.0   0.3   1e-08    75.1 ±  7.6
   0.9          1.0   0.3   1e-06    69.5 ±  5.5
   1.2          0.1   1.0   1e-04     6.0 ±  1.8
   1.2          0.1   1.0   1e-08     5.2 ±  1.7
   0.5          0.1   0.3   1e-04     4.0 ±  0.2
   0.5          0.1   1.0   1e-06     2.5 ±  0.4
   0.5          0.1   1.0   1e-04     1.9 ±  0.1

chosen quantum setting  : (1.0, 1e-06, 30.0, 0.3)
chosen classical setting: (0.9, 1.0, 0.3, 1e-08)

had the search used only the first five draws, seeds 0 to 4:
quantum   (1.0, 1e-06, 3.0, 1.0):  92.6 on five draws,  78.7 on twenty, rank 4
classical (0.9, 0.5, 0.3, 1e-08): 109.2 on five draws,  91.9 on twenty, rank 2
```

**The dynamics of the quantum reservoir matter as much as its readout.** The first table
gives, for each evolution time and field, the best score over the scales and penalties. At
\(t_\mathrm{evo} = 1\), the couplings barely spread an input over the qubits, and the
forecast fails within 7 to 46 steps; all of the five worst settings have
\(t_\mathrm{evo} = 1\) and \(h = 0.1\). From \(t_\mathrm{evo} = 3\) on, the best scores
reach 46 to 96 steps. The preset, \(t_\mathrm{evo} = 10\) and \(h = 0.1\), which we used in
the sections above, scores 63.6 at best. The best setting of the grid,
\(t_\mathrm{evo} = 30\) and \(h = 0.3\) with a scale of 1 and a penalty of \(10^{-6}\),
scores 96.4. So a search over the scale and the penalty alone would have left a third of
the horizon unused. Four of the five best settings use the penalty \(10^{-6}\): a weaker
one lets the readout use large weights, and a stronger one no longer fits the dynamics.

**The echo state network depends as much on its settings.** Its 54 scores range from 1.9
to 103.2 steps. All of its five best settings use a leak of 0.3, which means a state that
follows the input slowly. All of its five worst settings have an input scale of 0.1. With
such a small scale, the \(\tanh\) nodes stay in their linear range, so the network cannot
reproduce the nonlinear dynamics, and its forecasts fail within a few steps. Notice that
an untuned reservoir, quantum or classical, can be far from its best, so a comparison
against one says little about the method.

**Twenty draws are needed to rank the settings.** The standard errors of the means, 6 to
11 steps for the best settings, are as large as the gaps between them. With five draws
they would be about twice as large, and the last lines of the output show what that does:
the first five draws alone would choose another setting for both models, one that ranks
fourth (quantum) or second (classical) over twenty draws, and scores 18 or 11 steps less
there. Even with twenty draws, the five best quantum settings, from 77 to 96 steps, are
within about two standard errors of each other: the search finds a good region more
reliably than a single best point.

## The test

The chosen settings are trained again on the training and validation segments together,
and forecast the test segment. For the test, we use new draws of the reservoirs: seeds 100
to 109, which the search never saw. We also score each draw one step ahead, with teacher
forcing, to check the first lesson on data that no choice has touched.

```python
test_seeds = range(100, 110)
chosen = {
    "quantum reservoir": (quantum(*best_quantum), quantum_grid[best_quantum]),
    "echo state network": (classical(*best_classical), classical_grid[best_classical]),
}
results, errors = {}, {}
for name, (make, _) in chosen.items():
    horizon, error = [], []
    for seed in test_seeds:
        fitted = make(seed).fit(y=series[None, : n_train + n_val])
        error.append(nrmse(one_step(fitted, test), test))
        horizon.append(valid_steps(closed_loop(fitted, n_test), test))
    results[name], errors[name] = np.array(horizon), np.array(error)

print("model               one-step NRMSE   validation   test valid steps      std")
for name, values in results.items():
    se = values.std(ddof=1) / np.sqrt(len(values))
    print(
        f"{name:18s} {errors[name].mean():15.3f} {chosen[name][1].mean():12.1f}"
        f"   {values.mean():6.1f} ± {se:4.1f}  {values.std(ddof=1):9.1f}"
    )
for name, values in results.items():
    print(f"{name:18s} test draws: {values.tolist()}")

with plt.rc_context(rc_params(theme="light")):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), width_ratios=(1, 1.1))
    for k, (name, values) in enumerate(results.items()):
        color = STYLE_COLORS[2 * k]
        jitter = np.random.default_rng(k).uniform(-0.12, 0.12, len(values))
        axes[0].scatter(k + jitter, values, color=color, s=30, alpha=0.8)
        se = values.std(ddof=1) / np.sqrt(len(values))
        axes[0].errorbar(
            k + 0.3, values.mean(), yerr=se, fmt="o", color=color, capsize=4, ms=7
        )
        axes[0].plot(
            [k - 0.2, k + 0.2],
            [chosen[name][1].mean()] * 2,
            color=STYLE_COLORS[7],
            ls="--",
            lw=1,
        )
        axes[1].scatter(errors[name], values, color=color, s=30, label=name)
    axes[0].set_xticks([0, 1], list(results))
    axes[0].set_xlim(-0.5, 1.6)
    axes[0].set_ylabel("valid steps on the test")
    axes[0].set_title(
        "dots: draws · marker: mean ± standard error · dashed: validation", fontsize=9
    )
    axes[1].set_xlabel("one-step NRMSE on the test")
    axes[1].set_ylabel("valid steps on the test")
    axes[1].legend(fontsize=9)
    fig.tight_layout()
    plt.show()
```

```text
model               one-step NRMSE   validation   test valid steps      std
quantum reservoir            0.021         96.4     84.3 ± 14.2       45.0
echo state network           0.021        103.2     94.3 ± 11.0       34.8
quantum reservoir  test draws: [125, 86, 24, 92, 100, 59, 125, 10, 70, 152]
echo state network test draws: [152, 86, 70, 68, 153, 92, 107, 85, 85, 45]
```

![png](reservoir_chaos_files/reservoir_chaos_6_0_light.png){ .theme-image-light }
![png](reservoir_chaos_files/reservoir_chaos_6_0_dark.png){ .theme-image-dark }

## Reading the result

**Neither model wins.** On the test, the echo state network forecasts 94.3 valid steps on
average, and the quantum reservoir 84.3. The difference, 10 steps, is smaller than either
standard error, 11.0 and 14.2 steps. With ten draws each, the data cannot tell the two
models apart on this task, so the honest conclusion is a tie. If we had chosen the
settings on the test segment, or left one model at its default settings, we could have
made either model look better: at its preset dynamics, the quantum reservoir scored a
third less on validation.

**The one-step error does not predict how long the forecast lasts.** The two models have
the same mean one-step error, 0.021. Within each model, the relation is weak too (right
panel). The two quantum draws with the largest one-step errors are also its two shortest
forecasts, 24 and 10 steps, but a third draw with nearly the same error forecasts 125
steps, and the draws with the smallest errors range from 59 to 152 steps.

**The validation score is optimistic for the winner of a large search.** Each model was
chosen as the best of many settings, 108 and 54, so its validation score partly reflects
that it was the luckiest of many noisy estimates. On new draws and a new segment, both
fall: the quantum reservoir from 96.4 to 84.3 steps, and the echo state network from 103.2
to 94.3. This is known as the *winner's curse* of model selection. Twenty draws per
setting make it smaller than five would, but do not remove it. It grows with the size of
the search, and it is why the test has to be separate from the validation.

**The spread is large for both models.** The forecasts of the quantum reservoir range from
10 to 152 steps, with a standard deviation of 45, and those of the echo state network from
45 to 153, with 35. Two draws of the quantum reservoir fail within 25 steps, while every
draw of the network lasts at least 45. One series and ten draws are not enough to show
that this holds in general, but it is the kind of difference that a mean hides, and the
reason to plot every draw.

## Takeaways

- With `input_mode="autoregressive"` and `feedback="closed_loop"`,
  `QuantumReservoirRegressor` becomes a forecaster that runs on its own predictions, with
  no new training between the two modes.
- On a chaotic series, every forecast fails after a while, and its error grows
  exponentially. What matters is how long it lasts before it fails, and the one-step
  (teacher-forced) error does not predict it.
- The design of the reservoir and of the readout determines the closed-loop dynamics: for
  the quantum reservoir, the evolution time and the field matter as much as the input
  scale and the penalty. Choose them on closed-loop forecasts averaged over many draws
  (twenty here), on a validation segment.
- A good reservoir forecaster keeps the attractor after it loses the trajectory. Check the
  long-run statistics, not only the first steps.
- A comparison between models is only as fair as its protocol: train, choose and test on
  separate segments, search the settings of every model, test on new draws, and report the
  spread. With this protocol, on the Mackey-Glass series, a 6-qubit quantum reservoir and a
  63-node echo state network forecast equally far.

All the results on this page use exact expectation values, as if every observable were
measured with infinite shots. On a device, shot noise adds an error to every feature, and
in a closed loop the model reads these errors back at every step, so the forecasts may
fail sooner. [A Quantum Reservoir on Real Hardware](reservoir-hardware.md) shows what shots
do to the memory of a reservoir.

## Next

- [Memory and Nonlinearity of a Quantum Reservoir](reservoir-capacity.md) explains
  what the input scale of the quantum reservoir changes.
- [Forecasting a Real Laser](reservoir-laser.md) compares the quantum reservoir
  with classical models on a measured series.
- The [QML guide](../user-guide/qml.md#quantum-reservoir-computing) describes
  `input_mode` and `feedback` of `QuantumReservoirRegressor`.
- The [benchmark guide](../user-guide/benchmark.md#time-series) describes `compare()`,
  which runs several models over several seeds.
