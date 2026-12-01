---
extras: [qml, viz]
---

# Memory and Nonlinearity of a Quantum Reservoir

## Information Processing Capacity

The core idea of a quantum reservoir is to process data
with the dynamics of a fixed quantum system. Each
data point is embedded into the reservoir state, evolved
through the quantum dynamics, and represented by measured observables. Then, a linear regression layer takes these observed measurements to predict the outputs. Therefore, everything a reservoir can learn has to be in its features already. This example asks *which* functions of the input
history a quantum reservoir puts into its features, and how the circuit decides that.

For this purpose, we measure the **information processing capacity** (IPC) of Dambre et al. (Sci.
Rep. 2, 514, 2012). To calculate it, we feed the reservoir an input \(u_t\) drawn independently
and uniformly from \([-1, 1]\), and ask the readout to rebuild a target \(z_t\), a
function of the past inputs. The IPC for that target is the fraction of its
variance that the best linear readout recovers:

\[
C[z] = 1 - \frac{\min_W \langle (z_t - W f_t)^2 \rangle}{\langle z_t^2 \rangle},
\]

which is `0` when the features know nothing about \(z\) and `1` when they hold it
exactly. The targets are products of Legendre polynomials of the delayed inputs,
such as \(u_{t-3}\) (degree 1), \(u_{t-1} u_{t-4}\) or \(P_2(u_{t-2})\) (degree 2). These
products are orthogonal to each other, so their capacities add up, and Dambre et al.
prove a budget for the sum:

\[
\sum_z C[z] \le N,
\]

the number of linearly independent features. The sum over the targets of degree 1
is the **memory capacity**: how much of the raw past input the features hold. The
higher degrees measure **nonlinearity**: products and powers of past inputs. Every reservoir has to spread its information into a fixed budget, so the choice of reservoir determines the balance between linear and nonlinear memory capacity.

The goal of this example is to measure the reservoir memory on small instances, showing how the number of
hidden qubits, the input encoding and the evolution time of the
reservoir affect it, and how this memory relates to the performance on three different tasks. For simplicity, we simulate everything with
`provider="numpy"`, with exact expectation values (no shot noise), and the page needs
`pip install "eigenkit[qml,viz]"`. See [QRC](../algorithms/reservoir.md) for the
algorithm and the [diagnostics guide](../user-guide/reservoir-diagnostics.md) for every diagnostic used here.
The page runs in about 25 minutes, most of them on the 8-qubit reservoir of the first
sections. Every random draw has a fixed seed, so a run gives the numbers on this page.

## The reservoir

Consider a reservoir with \(n\) qubits. In this example, we will use `AngleEncoding`, which embeds the input data on qubit 0 as the
angle of an `RY` rotation, \(\mathrm{scale} \cdot u_t\). The quantum reservoir corresponds to the
evolution for a time \(t_\mathrm{evo}\) under a transverse-field Ising Hamiltonian
with random couplings:

\[
H = \sum_{i<j} J_{ij} Z_i Z_j + h \sum_i X_i, \qquad J_{ij} \sim U[-0.5, 0.5],
\quad h = 0.1.
\]

We use the default policy `Rolling()`, which resets qubit 0 before each new input is encoded on it, as Fujii and Nakajima do. The other \(n - 1\) qubits, the **hidden qubits**, are never reset, so they carry the memory of the reservoir. The features we extract are the expectation values of every product of \(Z\) operators,
\(\langle Z_0 \rangle, \langle Z_0 Z_1 \rangle, \dots\): \(2^n - 1\) numbers, which
together hold the whole measured distribution of the qubits.

```python
import matplotlib.pyplot as plt
import numpy as np

from eigenkit import AngleEncoding, Circuit, QuantumReservoirRegressor, from_string
from eigenkit.datasets import STYLE_COLORS, rc_params
from eigenkit.reservoir import (
    RandomHamiltonian,
    Rolling,
    information_processing_capacity,
    measure_reservoir,
    pauli_strings,
)


def ising(n_qubits, time=10.0, seed=0):
    """One draw of the transverse-field Ising reservoir."""
    terms = {"ZZ": (-0.5, 0.5), "X": 0.1}
    return RandomHamiltonian(terms, time, n_qubits).sample(random_state=seed)


def reservoir(n_qubits, scale=1.0, time=10.0, paulis="Z"):
    """A function from inputs (B, T, 1) to the features (B, T, n_features).

    The features are every product of the `paulis` on the qubits: the 2**n - 1
    products of Z by default, and the 4**n - 1 Pauli strings with "XYZ".
    """
    observables = [
        from_string(s) for s in pauli_strings(range(n_qubits), k=n_qubits, paulis=paulis)
    ]
    circuit = Circuit(
        [AngleEncoding(in_features=1, scale=scale), ising(n_qubits, time)], observables
    )
    weights = np.zeros(circuit.spec.n_weights)
    return lambda u: measure_reservoir(circuit, Rolling(), u, weights)[0]


u = np.random.default_rng(0).uniform(-1, 1, size=(1, 1100, 1))
features = reservoir(5)(u)
print("inputs  ", u.shape)
print("features", features.shape)
```

```text
inputs   (1, 1100, 1)
features (1, 1100, 31)
```

## Reservoir memory at each delay

Before looking at the total IPC, we analyse how much the reservoir remembers each time-delayed input. For each delay \(\tau\), the cell below fits a
linear regression from the features extracted at step \(t\) to the input \(u_{t-\tau}\) and
records its capacity \(m(\tau)\), the coefficient of determination \(R^2\) of that
fit. The memory capacity is the sum \(\sum_\tau m(\tau)\). The first 100 steps are
discarded (the washout), so that the initial state of the reservoir does not affect the result.

We test reservoirs with 3 to 8 qubits, so 2 to 7 hidden qubits, on a long input
series of 15,000 steps, and follow the delays up to 40. Both choices matter for the
larger reservoirs. A fit on many features recovers part of any target by chance, and
the chance part shrinks as the series grows (see the next section). And the delays
must reach past the memory of the reservoir: with delays up to 15, the memory capacity
could never exceed 16. The cell records the features of every reservoir once, and the
next sections reuse them. The 8-qubit reservoir takes most of the run time.

```python
N_STEPS, WASHOUT, MAX_DELAY = 15_000, 100, 40


def delay_capacity(features, u, max_delay=MAX_DELAY, washout=WASHOUT):
    """R^2 of the best linear readout of u(t - tau), for tau = 0 .. max_delay."""
    F = features[0, washout:]
    F = np.column_stack([F - F.mean(axis=0), np.ones(len(F))])
    capacities = []
    for tau in range(max_delay + 1):
        target = np.roll(u[0, :, 0], tau)[washout:]
        fit = F @ np.linalg.lstsq(F, target, rcond=None)[0]
        capacities.append(1 - np.var(target - fit) / np.var(target))
    return np.array(capacities)


u = np.random.default_rng(0).uniform(-1, 1, size=(1, WASHOUT + N_STEPS, 1))
sizes = (3, 4, 5, 6, 7, 8)
recorded = {n: reservoir(n)(u) for n in sizes}
curves = {n: delay_capacity(recorded[n], u) for n in sizes}
shown = [0, 5, 10, 20, 30, 40]
print(f"memory capacity   m(tau) at tau = {shown}")
for n, m in curves.items():
    print(f"{n} qubits: {m.sum():6.2f}   ", np.round(m[shown], 2))

with plt.rc_context(rc_params(theme="light")):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for k, (n, m) in enumerate(curves.items()):
        ax.plot(
            m, marker="o", ms=3, color=STYLE_COLORS[k], label=f"{n - 1} hidden qubits"
        )
    ax.set_xticks(range(0, MAX_DELAY + 1, 5))
    ax.set_xlabel(r"delay $\tau$")
    ax.set_ylabel(r"capacity $m(\tau)$")
    ax.set_ylim(-0.03, 1.03)
    ax.legend(fontsize=9)
    fig.tight_layout()
    plt.show()
```

```text
memory capacity   m(tau) at tau = [0, 5, 10, 20, 30, 40]
3 qubits:   2.21    [1.   0.07 0.02 0.   0.   0.  ]
4 qubits:   3.75    [1.   0.19 0.09 0.02 0.01 0.01]
5 qubits:   8.05    [0.99 0.49 0.3  0.06 0.03 0.01]
6 qubits:  12.82    [1.   0.92 0.56 0.11 0.03 0.02]
7 qubits:  16.62    [1.   0.92 0.79 0.3  0.08 0.04]
8 qubits:  23.05    [1.   0.98 0.92 0.62 0.21 0.07]
```

![png](reservoir_capacity_files/reservoir_capacity_1_0_light.png){ .theme-image-light }
![png](reservoir_capacity_files/reservoir_capacity_1_0_dark.png){ .theme-image-dark }

Notice that each curve starts near 1 and progressively falls to 0: the reservoir has a
**fading memory**. Every new input is written on qubit 0, which the reset has just
cleared, and the Ising evolution spreads it into the hidden qubits, where the next
inputs overwrite it little by little. In this reservoir, more hidden qubits keep more of
the past: from 3 to 8 qubits the curve reaches further, and the memory capacity grows
from 2.2 to 23.1, with no sign of levelling off at 8 qubits. It grows by a few units for
each added qubit, while the number of features doubles. Whether it keeps growing beyond
8 qubits, or in other reservoirs, is not tested here.

Fading memory is not a flaw. It is what makes the readout reproducible: the features
at step \(t\) depend on the recent inputs and not on where the reservoir started, which is known as the
**echo state property** of classical reservoirs. A reservoir that never forgets would
give different features for the same recent inputs, and a linear readout could not
rely on them. It also makes the reservoir weigh recent inputs more than old ones, which is what most prediction tasks need. How much memory is enough depends on the task, as the last section shows.

## The memory budget

The memory capacity is only the degree-1 part of the budget. The function
`information_processing_capacity` sums the capacities of every Legendre product, by
degree, up to a maximum degree and delay (degree 3 and delay 40 in this example). The total IPC is bounded by \(N\), the number of
features extracted from the reservoir. In this way, the IPC shows how a reservoir spreads its budget between linear and nonlinear memory capacity.

```python
def capacity(features):
    """The IPC of degrees 1 to 3 of features recorded on the inputs u."""
    return information_processing_capacity(
        features[0, WASHOUT:], u[0, WASHOUT:, 0], max_degree=3, max_delay=MAX_DELAY
    )


print("qubits  features   degree 1  degree 2  degree 3     total")
budget = {}
for n in sizes:
    ipc = capacity(recorded[n])
    budget[n] = ipc
    print(
        f"{n:6d} {2**n - 1:9d}   "
        + "".join(f"{c:8.2f}  " for c in ipc)
        + f"{ipc.sum():8.2f}"
    )
```

```text
qubits  features   degree 1  degree 2  degree 3     total
     3         7       2.18      2.54      0.52      5.25
     4        15       3.79      4.52      2.00     10.31
     5        31       8.06     12.20      6.28     26.54
     6        63      12.82     22.21     14.27     49.30
     7       127      16.64     39.86     32.65     89.15
     8       255      23.08     71.98     75.32    170.38
```

The total IPC grows with the number of qubits, from 5.3 at 3 qubits to 170 at 8, and
it stays below the bound of \(2^n - 1\), at two thirds to 86% of it. The memory capacity
grows more slowly than the bound: its share of the bound falls from 31% at 3 qubits
to 9% at 8, and the extra features of a larger reservoir go mostly to products of
inputs. At every size, the degree-2 capacity is larger than the linear memory
itself, and from 6 qubits on the degree-3 capacity is too: the reservoir computes products
of past inputs on its own, which is the nonlinearity that the linear readout cannot
supply.

The rest of the budget is missing for three reasons. Part is spent on targets of
degree 4 and more, or on delays beyond 40, which the sum leaves out; part is lost
because the \(2^n - 1\) features are not all independent functions of the inputs; and
part is cut by the estimate itself. A linear regression on \(N\) features recovers
part of any target by chance, so `information_processing_capacity` sets to zero every
capacity smaller than what chance alone could give (Dambre et al.). That level grows
with the number of features and falls with the length of the series: on 15,000 steps
it is 0.004 at 3 qubits and 0.05 at 8. On the default 1,000 steps, it would be 0.06
and 0.71, and at 8 qubits it would discard almost every capacity. Larger reservoirs
need longer series.

## Qubits or measurements?

Adding a qubit does two things at once: it adds a hidden qubit that can hold memory,
and it doubles the number of \(Z\) products that are read. The larger capacity of a
larger reservoir could come from either. To separate them, the cell below compares
two reservoirs with the same 255 features:

- 4 qubits, read through all their \(4^4 - 1 = 255\) Pauli strings, the products of
  \(X\), \(Y\) and \(Z\). These are the whole density matrix of the 4 qubits, so
  nothing more can be read from them;
- 8 qubits, read through their \(2^8 - 1 = 255\) products of \(Z\), from the table
  above.

```python
paulis_4 = capacity(reservoir(4, paulis="XYZ")(u))
rows = {
    "4 qubits, products of Z": (15, budget[4]),
    "4 qubits, Pauli strings": (255, paulis_4),
    "8 qubits, products of Z": (255, budget[8]),
}
print(f"{'':25s} features   degree 1  degree 2  degree 3     total")
for name, (n_features, ipc) in rows.items():
    print(
        f"{name:25s} {n_features:8d}   "
        + "".join(f"{c:8.2f}  " for c in ipc)
        + f"{ipc.sum():8.2f}"
    )
```

```text
                          features   degree 1  degree 2  degree 3     total
4 qubits, products of Z         15       3.79      4.52      2.00     10.31
4 qubits, Pauli strings        255      15.44     37.64     49.07    102.16
8 qubits, products of Z        255      23.08     71.98     75.32    170.38
```

Reading every Pauli string of the 4 qubits multiplies their total capacity by ten,
from 10.3 to 102, and their memory capacity by four, from 3.8 to 15.4: through the
\(Z\) products alone, most of what the 4-qubit state holds was never read. But the
8-qubit reservoir, with the same 255 features, holds two thirds more: 170 in total and
23.1 of memory. The 4 qubits are read completely, so this gap comes from the qubits
themselves: a larger state keeps more of the past, and more products of it. In this
reservoir both matter. The measurements limit a small reservoir read through \(Z\)
alone, and the number of qubits limits what any measurement can recover. On a device
they cost different things: the Pauli strings need measurements in several bases, and
the larger reservoir needs more qubits.

## Trading memory for nonlinearity

The data encoding sets how strongly an input acts on the state. With a small `scale`, the
rotation \(R_Y(\mathrm{scale} \cdot u)\) is nearly linear in \(u\), and the features
are nearly linear functions of the past inputs. With a large `scale`, the rotation
wraps around: \(\cos\) and \(\sin\) of a large angle are strongly nonlinear in \(u\),
and the products of several inputs grow. The memory budget is fixed, so the nonlinearity comes
at the expense of the linear memory.

The cell below measures the capacity up to degree 4 for five scales, on the reservoir
of 5 qubits and 31 features. This section and the next compare settings of this one
reservoir, so they keep the default series of `information_processing_capacity`,
1,000 steps with delays up to 15, which runs in seconds. Its capacities are lower than
on the long series (19.7 against 26.5 at a scale of 1, up to degree 3), and we use them
only to compare the settings with each other.

```python
scales = (0.1, 0.3, 1.0, 2.0, 3.0)
by_scale = np.array(
    [
        information_processing_capacity(reservoir(5, scale=s), max_degree=4, max_delay=15)
        for s in scales
    ]
)
for s, ipc in zip(scales, by_scale):
    print(f"scale {s:3.1f}:", np.round(ipc, 2), f"total {ipc.sum():5.2f}")

with plt.rc_context(rc_params(theme="light")):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    positions = np.arange(len(scales))
    bottom = np.zeros(len(scales))
    for degree in range(4):
        ax.bar(
            positions,
            by_scale[:, degree],
            0.6,
            bottom=bottom,
            color=STYLE_COLORS[degree],
            label=f"degree {degree + 1}",
        )
        bottom += by_scale[:, degree]
    ax.axhline(31, color=STYLE_COLORS[7], linestyle="--", lw=1)
    ax.text(-0.4, 30, "bound N = 31", va="top", fontsize=9)
    ax.set_xticks(positions, [str(s) for s in scales])
    ax.set_xlabel("input scale")
    ax.set_ylabel("capacity")
    ax.set_ylim(0, 33)
    ax.legend(fontsize=9, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    plt.show()
```

```text
scale 0.1: [10.44  3.75  0.    0.  ] total 14.19
scale 0.3: [9.45 6.93 0.   0.  ] total 16.38
scale 1.0: [7.26 8.92 3.55 0.17] total 19.90
scale 2.0: [4.81 6.24 5.06 1.8 ] total 17.91
scale 3.0: [2.55 3.76 3.95 2.06] total 12.33
```

![png](reservoir_capacity_files/reservoir_capacity_4_0_light.png){ .theme-image-light }
![png](reservoir_capacity_files/reservoir_capacity_4_0_dark.png){ .theme-image-dark }

At a scale of 0.1, the linear memory dominates: most of the capacity is in degree 1, and
nothing is above degree 2. As the scale grows, the degree-1 part shrinks and degrees
3 and 4 appear. This is the **memory–nonlinearity trade-off** that Dambre et al. found in classical reservoirs.

The total peaks at a scale of 1, and drops at 3, where the rotation turns many times
over the range of the input, so neighbouring inputs give nearly unrelated states and
part of the budget goes to degrees above 4.

## The choice of the reservoir

The memory is held by the hidden qubits of the reservoir, and only the dynamics of the reservoir carry the information from the input qubit to them. In our example, the Ising evolution time \(t_\mathrm{evo}\) sets how much of it reaches them.

```python
print("evolution time   degree 1  degree 2  degree 3     total")
for t in (0.3, 1.0, 3.0, 10.0, 30.0, 100.0):
    ipc = information_processing_capacity(reservoir(5, time=t), max_delay=15)
    print(f"{t:14.1f}   " + "".join(f"{c:8.2f}  " for c in ipc) + f"{ipc.sum():8.2f}")
```

```text
evolution time   degree 1  degree 2  degree 3     total
           0.3       0.91      1.00      0.00      1.91
           1.0       1.00      3.38      0.00      4.38
           3.0       7.15      4.16      2.35     13.66
          10.0       7.26      8.92      3.55     19.73
          30.0       6.46      9.78      3.23     19.48
         100.0       6.08     10.12      3.30     19.50
```

With \(t_\mathrm{evo} = 0.3\), the couplings of the Hamiltonian barely have an effect: the input data stays encoded on qubit 0,
the reset erases it at the next step, and the memory capacity is below 1, remembering only the
present input. From \(t_\mathrm{evo} = 3\) on, the couplings spread each input over
the register. The total capacity hardly changes between \(t_\mathrm{evo} = 10\), 30 and
100 (19.73, 19.48 and 19.50), but its split keeps moving: the memory capacity falls
from 7.26 to 6.08, and the degree-2 capacity grows from 8.92 to 10.12. A longer
evolution moves part of the memory into products of inputs. Notice that these results are specific to this reservoir choice. For example, a reservoir whose
dynamics do not connect the input qubit to the hidden ones will never have memory, whatever its number of qubits or evolution time.

## Tuning the reservoir to its memory needs

Depending on the task you want to perform, you will have different memory needs. Calculating the IPC for different targets allows you to tune the reservoir design to fit your task, before training the readout. For example, these three targets need different parts of the memory budget:

- \(u_{t-5}\), a pure **memory** task of degree 1, should prefer a small scale;
- \(u_{t-1}^2\), a **nonlinear** task with a short memory, should prefer a large
  scale;
- \(u_t\, u_{t-3}\) needs **both** a product and a memory of three steps, and should
  prefer the middle.

In the following cell, `QuantumReservoirRegressor` is trained to fit all three targets at the same time with one linear regression. We use 1,000 steps for training and 500 steps for testing the model. To evaluate the performance, we use the normalised root mean
squared error (NRMSE): the error divided by the standard deviation of the target. Naively predicting the mean gives a score of 1, and lower scores indicate better performance.

```python
rng = np.random.default_rng(1)
u = rng.uniform(-1, 1, size=(1, 1600, 1))
x = u[0, :, 0]
targets = {
    "memory: u(t-5)": np.roll(x, 5),
    "nonlinear: u(t-1)^2": np.roll(x, 1) ** 2,
    "both: u(t) u(t-3)": x * np.roll(x, 3),
}
Y = np.stack(list(targets.values()), axis=-1)[None]  # (1, 1600, 3)
train, test = slice(0, 1100), slice(1100, None)

errors = []
for s in scales:
    model = QuantumReservoirRegressor(
        [AngleEncoding(in_features=1, scale=s), ising(5)],
        features=pauli_strings(range(5), k=5, paulis="Z"),
        washout=100,
        ridge=1e-8,
    )
    model.fit(u[:, train], Y[:, train])
    prediction = model.predict(u)[0, test]
    truth = Y[0, test]
    errors.append(np.sqrt(((prediction - truth) ** 2).mean(axis=0)) / truth.std(axis=0))
errors = np.array(errors)

print("scale  " + "  ".join(f"{name:>20s}" for name in targets))
for s, row in zip(scales, errors):
    print(f"{s:5.1f}  " + "  ".join(f"{e:20.3f}" for e in row))

with plt.rc_context(rc_params(theme="light")):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for k, name in enumerate(targets):
        ax.plot(scales, errors[:, k], marker="o", color=STYLE_COLORS[k], label=name)
    ax.set_xscale("log")
    ax.set_xticks(scales, [str(s) for s in scales])
    ax.set_xlabel("input scale")
    ax.set_ylabel("test NRMSE")
    ax.legend(fontsize=9)
    fig.tight_layout()
    plt.show()
```

```text
scale        memory: u(t-5)   nonlinear: u(t-1)^2     both: u(t) u(t-3)
  0.1                 0.606                 1.052                 0.949
  0.3                 0.642                 0.861                 0.681
  1.0                 0.737                 0.689                 0.548
  2.0                 0.878                 0.586                 0.789
  3.0                 0.984                 0.516                 0.938
```

![png](reservoir_capacity_files/reservoir_capacity_6_0_light.png){ .theme-image-light }
![png](reservoir_capacity_files/reservoir_capacity_6_0_dark.png){ .theme-image-dark }

The three tasks need three different scales to achieve optimal performance, as the capacities predicted. The memory
task gives the best results when using the smallest scale and worsens steadily, as the degree-1 capacity
shrinks. The square of the previous input improves all the way to the largest scale.
The product \(u_t\, u_{t-3}\) is best at a scale of 1, where the budget still holds a
memory of three steps and already holds products. Notice also that none of the errors is near 0: a
reservoir of 5 qubits has a budget of 31, spread over hundreds of targets, and each target gets only its share. The best linear readout of a target with capacity \(C\) leaves an NRMSE of about \(\sqrt{1 - C}\).

## Takeaways

A quantum reservoir processes and stores information
from previous inputs, while a trained linear model
uses the resulting features to make predictions.
However, the linear model can only use information
that the reservoir makes accessible.
Information processing capacity measures which functions
of the past inputs the features hold, and how well, and its
total capacity is limited by the number of independent
features. This means that a reservoir cannot perform
equally well on every task:

- the **hidden qubits** hold the memory of the past: in this reservoir it grows from
  3 to 8 qubits, and reading more observables of the same qubits raises it too; how
  much memory you need depends on the task;
- the **input scale** moves the budget between memory (small scale) and
  nonlinearity (large scale);
- the **dynamics** must mix the input into the hidden qubits, or the reservoir
  remembers nothing;
- the **information processing capacities** tell which reservoir suits a
  task before the task is fitted.

All the results on this page use exact expectation values, as if every observable were
measured with infinite shots. On a device, each expectation value comes from a finite number
of shots, which adds noise to the features. This noise can lower the memory capacity, and how
much depends on the size of the reservoir. [A Quantum Reservoir on Real
Hardware](reservoir-hardware.md) shows what shots do to the memory of a reservoir.

## Next

- [Forecasting a Chaotic Series](reservoir-chaos.md) uses a reservoir with feedback
  to forecast a chaotic system.
- [A Quantum Reservoir on Real Hardware](reservoir-hardware.md) shows what noise,
  measurement and shots do to the budget.
- The [diagnostics guide](../user-guide/reservoir-diagnostics.md) describes
  `information_processing_capacity` and the other measures of a reservoir.
