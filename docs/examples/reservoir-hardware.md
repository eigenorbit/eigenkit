---
extras: [viz]
---

# A Quantum Reservoir on Real Hardware

## From a simulation to a device

Most simulations of quantum reservoirs make three assumptions that a real device does not
satisfy:

1. the gates are exact, with no noise;
2. we can read the state at every step without disturbing it;
3. every expectation value is known exactly, as if measured with infinite shots.

The goal of this example is to drop these assumptions one at a time, and to measure how
much each one costs in memory capacity: the number of past inputs that a linear regression
can recover from the features (see [Memory and Nonlinearity of a Quantum
Reservoir](reservoir-capacity.md)). Notice that everything on this page is still a
simulation. We model the noise, the measurements and the shots of a device, so that you can
estimate these costs before running on one.

We will see three things:

1. **noise is not always harmful.** A reservoir needs dissipation to forget its past, and
   some kinds of noise provide it. Whether a noise channel helps depends on whether it is
   *unital*;
2. **measuring destroys the state**, so a device that measures the observables cannot
   read the reservoir at every step and carry on. Instead, it reruns the circuit for
   every step, and the fading memory of
   the reservoir keeps this affordable;
3. **expectation values come from shots**, and the memory of the reservoir lies in small
   differences between them. In this example, a thousand shots per step lose more than
   half of the memory.

We use a reservoir of 4 qubits. `Encoding` embeds each input on qubit 0 with an `RY`
rotation, and 20 random gates of the family `G3` mix the qubits (Domingo et al., Phys.
Rev. E 106, L043301, 2022, [arXiv:2205.10107](https://arxiv.org/abs/2205.10107)). The features are the 15 products of \(Z\) operators. We simulate the density
matrix, including the noise, with `provider="numpy"`. To run this example, run
`pip install "eigenkit[viz]"`.

```python
import matplotlib.pyplot as plt
import numpy as np

from eigenkit import Circuit, Encoding, Noise, NumpyConfig, from_string
from eigenkit.datasets import STYLE_COLORS, rc_params
from eigenkit.reservoir import (
    RandomGates,
    Rolling,
    information_processing_capacity,
    measure_reservoir,
    memory_capacity,
    pauli_strings,
)

n = 4
blocks = [
    Encoding(in_features=1, rotation="RY"),
    RandomGates.preset("G3", n_qubits=n, n_gates=20).sample(random_state=0),
]
strings = pauli_strings(range(n), k=n, paulis="Z")


def reservoir(policy=Rolling(), noise=None):
    """A function from inputs (B, T, 1) to the 15 Z-product features."""
    circuit = Circuit(blocks, [from_string(s) for s in strings], NumpyConfig(noise=noise))
    weights = np.zeros(circuit.spec.n_weights)
    return lambda u: measure_reservoir(circuit, policy, u, weights)[0]


print("features:", strings)
print(f"memory capacity, exact and noiseless: {memory_capacity(reservoir()):.2f}")
```

```text
features: ['Z0', 'Z1', 'Z2', 'Z3', 'Z0 Z1', 'Z0 Z2', 'Z0 Z3', 'Z1 Z2', 'Z1 Z3', 'Z2 Z3', 'Z0 Z1 Z2', 'Z0 Z1 Z3', 'Z0 Z2 Z3', 'Z1 Z2 Z3', 'Z0 Z1 Z2 Z3']
memory capacity, exact and noiseless: 5.75
```

## 1. Dissipation: noise that helps and noise that does not

### Why a unitary reservoir has no memory

Consider a reservoir without the input reset. At every step, it applies a unitary that
depends on the input, \(\rho_t = U(u_t)\, \rho_{t-1}\, U(u_t)^\dagger\). A unitary
preserves the distance between states, so two histories that differ in an input long ago
stay exactly as far apart as they were then. This means that the reservoir never forgets:
the features at step \(t\) depend on every input since the start, all with the same weight.
A linear regression cannot pick out the recent past from such a mixture, so the memory
capacity goes to zero (Mujal et al., Adv. Quantum Technol. 2021,
[arXiv:2102.11831](https://arxiv.org/abs/2102.11831)).

A useful reservoir needs a **contraction**: a map that brings any two states closer
together at every step, so that old differences fade and recent inputs dominate. Applying an input
reset is one option: it discards the input qubit and writes a fresh state. A
noise channel \(\mathcal{E}\) after the gates is another, since
\(\rho_t = \mathcal{E}\bigl(U(u_t)\, \rho_{t-1}\, U(u_t)^\dagger\bigr)\) contracts too. However, contracting the channel alone does not give new information to the reservoir. Therefore, the type of noise channel applied to the reservoir matters. Let's look at two typical noise models:

- **Depolarising noise is unital**, \(\mathcal{E}(I) = I\). It shrinks every state towards
  the maximally mixed state \(I/2^n\), and this state does not change at any step, whatever
  the input, because \(U I U^\dagger = I\). So the reservoir forgets where it started, but
  then drifts to \(I/2^n\) and stays there. Its features become constant, and it remembers
  nothing.
- **Amplitude damping is not unital**: it pushes the Z component of every qubit towards +1, that is,
  every qubit towards \(|0\rangle\). This state *does* change under the next input rotation, so at every step the noise prepares a
  state that the next input moves. The result is a contraction plus a fresh dependence on
  the input, which is exactly what a fading memory needs. This is known as *dissipation as
  a resource* (Domingo et al., *Sci. Rep.* 13, 8790, 2023,
  [arXiv:2301.06814](https://arxiv.org/abs/2301.06814); Sannia et al., *Quantum* 8, 1291,
  2024, [arXiv:2212.12078](https://arxiv.org/abs/2212.12078)).

### The experiment

The cell below measures the capacities of degree 1 (linear memory) and degree 2 (products
of two inputs) for both channels, at five noise strengths, with and without the input
reset.

```python
strengths = (0.0, 0.01, 0.03, 0.1, 0.3)
channels = ("amplitude_damping", "depolarizing")
capacity = {}
for channel in channels:
    for reset in (False, True):
        for p in strengths:
            noise = Noise(**{channel: p}) if p else None
            features = reservoir(Rolling(input_reset=reset), noise)
            capacity[channel, reset, p] = information_processing_capacity(
                features, max_degree=2, max_delay=15
            )

print("channel            input reset " + "".join(f"{p:>12g}" for p in strengths))
for channel in channels:
    for reset in (False, True):
        cells = [capacity[channel, reset, p] for p in strengths]
        row = "".join(f"{c[0]:6.2f} /{c[1]:5.2f}" for c in cells)
        print(f"{channel:18s} {str(reset):11s} {row}")

with plt.rc_context(rc_params(theme="light")):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    x = np.arange(len(strengths))
    for ax, channel in zip(axes, channels):
        for k, reset in enumerate((False, True)):
            memory = [capacity[channel, reset, p][0] for p in strengths]
            label = "input reset" if reset else "no reset (unitary + noise)"
            ax.plot(x, memory, marker="o", color=STYLE_COLORS[2 * k], label=label)
        ax.set_xticks(x, [str(p) for p in strengths])
        ax.set_xlabel(f"{channel.replace('_', ' ')} strength p")
        ax.set_title(channel.replace("_", " "), fontsize=10)
    axes[0].set_ylabel("memory capacity")
    axes[1].legend(fontsize=9, loc="center right")
    fig.tight_layout()
    plt.show()
```

```text
channel            input reset            0        0.01        0.03         0.1         0.3
amplitude_damping  False         0.00 / 0.00  4.54 / 4.94  4.75 / 6.53  4.06 / 6.83  3.54 / 6.66
amplitude_damping  True          5.76 / 4.58  5.54 / 4.80  4.92 / 5.41  4.05 / 6.35  3.13 / 6.29
depolarizing       False         0.00 / 0.00  0.00 / 0.00  0.00 / 0.00  0.00 / 0.00  0.00 / 0.00
depolarizing       True          5.76 / 4.58  5.65 / 4.74  5.39 / 4.96  5.07 / 4.80  2.89 / 1.01
```

![png](reservoir_hardware_files/reservoir_hardware_1_0_light.png){ .theme-image-light }
![png](reservoir_hardware_files/reservoir_hardware_1_0_dark.png){ .theme-image-dark }

Each cell of the table shows the capacity of degree 1 / degree 2.

Without the reset and without noise, the capacity is zero, as expected from the argument
above. Notice that a little amplitude damping changes this completely. At \(p = 0.01\) per
gate, the reservoir without the reset already has a memory capacity of 4.54, against 5.54
with the reset, and at every strength we tested it computes more products of two inputs
than the reservoir with the reset. Depolarising noise, on the other hand, leaves the
capacity at zero at every strength, because it only drives the state to the maximally mixed
one.

With the input reset, the reservoir already has its contraction, and both channels lower
the memory as they grow stronger, but in different ways. Amplitude damping lowers the
memory sooner, but turns it into products: at \(p = 0.1\), the degree-2 capacity rises from
4.58 to 6.35. Depolarising noise keeps the memory longer, and then destroys both: at
\(p = 0.3\), only 2.89 and 1.01 are left. So, in this reservoir, the noise of a device is
not simply an error to minimise. Its *type* matters, and the right kind of dissipation can
replace an engineered reset.

## 2. Measurement: the state cannot be carried over

In a simulation, we can read the expectation values at every step and let the state continue.
On a real quantum device this is not possible, because measuring the qubits collapses their state. To
get the features of step \(t\), the device prepares the initial state, applies the steps of
the inputs \(u_1, \dots, u_t\), and measures at the end. Then it starts over for step \(t + 1\).
Replaying every past input costs \(t\) circuit steps for step \(t\), so \(T^2/2\) circuit
steps for a series of \(T\) inputs.

The fading memory of the reservoir makes this affordable. If the reservoir forgets the
inputs older than about \(w\) steps, the circuit of step \(t\) only needs the last \(w\)
inputs. `Rolling(window=w)` does exactly this: each step replays the last `w` inputs from
the initial state, so a series costs \(w\, T\) circuit steps, and each circuit is \(w\)
steps deep. Notice that this is an **offline** protocol: the device reruns the circuit for
every step, and the reservoir never runs continuously. Online protocols, which read the
reservoir with weak measurements while it keeps running, are the subject of the
[weak readout](../user-guide/reservoir-weak-readout.md), and are outside the scope of this
example. Mujal et al. compare the three protocols: replaying the full history
(restarting), replaying a window (rewinding) and reading online (npj Quantum Inf. 2023,
[doi:10.1038/s41534-023-00682-z](https://doi.org/10.1038/s41534-023-00682-z)).
The cell below measures the memory capacity as the window grows, and compares it
with the capacity of the full history.

```python
step_gates = len(Circuit(blocks, [from_string("Z0")]).spec.gates)
full = memory_capacity(reservoir(Rolling()))
windows = (2, 3, 4, 6, 8, 10, 12, 16)
by_window = [memory_capacity(reservoir(Rolling(window=w))) for w in windows]

print(f"full history: memory capacity {full:.2f}")
print("window  memory capacity  gates per circuit")
for w, mc in zip(windows, by_window):
    print(f"{w:6d}  {mc:15.2f}  {w * step_gates:17d}")

with plt.rc_context(rc_params(theme="light")):
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.plot(
        windows, by_window, marker="o", color=STYLE_COLORS[0], label="window of w inputs"
    )
    ax.axhline(full, color=STYLE_COLORS[7], ls="--", lw=1, label="full history")
    ax.set_xlabel("window w (inputs replayed per step)")
    ax.set_ylabel("memory capacity")
    ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    plt.show()
```

```text
full history: memory capacity 5.75
window  memory capacity  gates per circuit
     2             1.00                 42
     3             1.96                 63
     4             2.87                 84
     6             3.78                126
     8             4.70                168
    10             5.23                210
    12             5.76                252
    16             5.70                336
```

![png](reservoir_hardware_files/reservoir_hardware_2_0_light.png){ .theme-image-light }
![png](reservoir_hardware_files/reservoir_hardware_2_0_dark.png){ .theme-image-dark }

Up to a window of 4, each extra input in the window adds about one unit of memory capacity.
After that, each input adds less, and at a window of 12 the capacity matches the full
history: the older inputs had already faded from the state. So the window is set by the
memory of the reservoir, not by the length of the series. With this window, a series of
1,000 steps costs 12,000 circuit steps, against about 500,000 for the full replay, and each
circuit stays 12 steps deep, which matters on a device with limited coherence.

The less a reservoir remembers, the shorter the window and the cheaper the run. So, on a
device, the trade-off between memory and cost is set by the same fading memory that makes a
reservoir work.

## 3. Shots: the memory lies in small differences

A device estimates every expectation value from a finite number of shots. All the \(Z\)
products commute, so a single measurement in the computational basis gives all of them.
Each shot returns a bitstring \(b\), and the estimate of \(\langle Z_S \rangle\), the
product of \(Z\) on the set of qubits \(S\), is the average of \((-1)^{\sum_{q \in S} b_q}\)
over the shots. With \(M\) shots, the counts of the \(2^n\) bitstrings follow a multinomial
distribution with the probabilities of the state. This is how the cell below samples them,
from the exact probabilities of the simulation.

The probabilities and the \(Z\) products hold the same information, related by a sign
matrix:

\[
p_b = \frac{1}{2^n}\Bigl(1 + \sum_S (-1)^{\sum_{q \in S} b_q} \langle Z_S \rangle\Bigr).
\]

```python
bits = np.array([[int(c) for c in f"{b:0{n}b}"] for b in range(2**n)])
qubits = [[int(term[1:]) for term in s.split()] for s in strings]
signs = np.array([[(-1) ** bits[b, q].sum() for q in qubits] for b in range(2**n)])

rng = np.random.default_rng(0)
u = rng.uniform(-1, 1, size=1100)
z = reservoir()(u[None, :, None])[0]  # exact <Z_S>, shape (1100, 15)
p = np.clip((1 + z @ signs.T) / 2**n, 0, None)
p /= p.sum(axis=1, keepdims=True)

shot_counts = (100, 1_000, 10_000, 100_000, 1_000_000)
sampled = []
for shots in shot_counts:
    counts = rng.multinomial(shots, p)  # one batch of shots at every step
    z_hat = counts @ signs / shots
    sampled.append(memory_capacity(z_hat[100:], u[100:]))
exact = memory_capacity(z[100:], u[100:])

print(f"exact: memory capacity {exact:.2f}")
for shots, mc in zip(shot_counts, sampled):
    print(f"{shots:>9,} shots per step: memory capacity {mc:.2f}")
print(
    f"typical variation of a feature over the steps: {np.std(z[100:], axis=0).mean():.3f}"
)

with plt.rc_context(rc_params(theme="light")):
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.plot(shot_counts, sampled, marker="o", color=STYLE_COLORS[0], label="sampled")
    ax.axhline(exact, color=STYLE_COLORS[7], ls="--", lw=1, label="exact")
    ax.set_xscale("log")
    ax.set_xlabel("shots per step")
    ax.set_ylabel("memory capacity")
    ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    plt.show()
```

```text
exact: memory capacity 5.91
      100 shots per step: memory capacity 0.98
    1,000 shots per step: memory capacity 2.41
   10,000 shots per step: memory capacity 4.28
  100,000 shots per step: memory capacity 5.51
1,000,000 shots per step: memory capacity 5.78
typical variation of a feature over the steps: 0.029
```

![png](reservoir_hardware_files/reservoir_hardware_3_0_light.png){ .theme-image-light }
![png](reservoir_hardware_files/reservoir_hardware_3_0_dark.png){ .theme-image-dark }

The exact capacity, 5.91, differs a little from the 5.75 above, because these are different
random inputs. With a thousand shots per step, a common default, the reservoir keeps 2.41
of it, less than half. Even \(10^5\) shots do not recover all of it. The reason is in the
last line of the output. The features vary from step to step by about 0.03, and the memory
of the older inputs lies in the smallest part of this variation, while the noise of \(M\)
shots is of order \(1/\sqrt{M}\), which is also 0.03 at a thousand shots. The older the
input, the weaker its trace in the features, and the more shots we need to see it. Hu et al.
(Phys. Rev. X 13, 2023, [arXiv:2307.16083](https://arxiv.org/abs/2307.16083)) make this
precise. From the counts of the bitstrings, `effective_rank(counts, shots=...)` estimates
how many directions of the features stand out from the shot noise.

The shots multiply the costs of section 2: 1,000 steps with a window of 12 and \(10^4\)
shots per step take \(10^7\) shots, each of a circuit 12 steps deep.

## Takeaways

What a device costs this 4-qubit reservoir:

| Assumption dropped | What happens | What to do |
|---|---|---|
| exact gates | Unital noise (depolarising) only lowers the memory. Non-unital noise (amplitude damping) can *create* memory in a reservoir without the reset. | Know the noise channels of the device, and use dissipation instead of fighting it. |
| reading without disturbing | Each step must replay its inputs, and replaying the full history costs \(T^2/2\) circuit steps. | Replay a window as long as the memory of the reservoir, with `Rolling(window=w)`. |
| exact expectation values | The memory lies in small differences between the features, and \(10^3\) shots per step lose more than half of it. | Choose the number of shots per step from the memory you need, and check it on sampled features. |

These numbers are specific to this reservoir: a reservoir with a longer memory needs a
longer window and more shots. But the same simulation predicts all three effects before any
time is spent on a device, so we recommend running them first.

## Next

- [Noise and Reset](../user-guide/reservoir-noise.md) describes `Noise`, its two
  conventions and `Reset`.
- The [diagnostics guide](../user-guide/reservoir-diagnostics.md#effective-rank)
  describes `effective_rank` with shots and `device_check`, which estimates what a
  circuit costs on a given device.
