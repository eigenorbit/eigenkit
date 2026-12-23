---
extras: [viz]
packages: [undoket]
# In its default mode IQAE reads the exact probability from the simulator.
qpu_pointer: false
---

# Tail Risk with IQAE

Iterative quantum amplitude estimation (IQAE) estimates the probability that a circuit
marks its last qubit. The circuit is called the oracle, and somebody has to write it.
This example estimates the probability that a small portfolio loses `28` units or more,
and builds the oracle in two ways:

- **with the answer loaded in advance**: numpy decides which outcomes are bad, and the
  circuit only loads the result;
- **with the answer computed by the circuit**: the circuit itself adds up the loss and
  compares it with the limit.

Both give the same probability. The second one shows what an oracle costs when the
circuit does the work.

The arithmetic circuit comes from [undoket](https://github.com/eigenorbit/undoket), a small
language that compiles an ordinary function to a circuit. Install it next to `eigenkit`:

```bash
pip install "eigenkit[viz]" undoket
```

!!! note "undoket is an experiment"

    It is not part of `eigenkit`, and it is not actively maintained. The numbers of the
    portfolio are made up.

This example runs on `provider="numpy"`, the default of `IQAE`. The figure needs
`matplotlib`. The whole page runs in about five seconds. See the [IQAE chapter](../algorithms/iqae.md) for the algorithm, and
the [Algorithms guide](../user-guide/algorithms.md) for the interface.

## The portfolio, and the answer we are looking for

The portfolio holds three, two and one units of three assets. Each asset has eight levels
of loss, from `0` to `7`, and the three losses are correlated. This gives `512` outcomes,
which is few enough to add up the probability of a bad one directly.

```python
import numpy as np

WEIGHTS = [3, 2, 1]
LIMIT = 28

levels = np.stack(np.meshgrid(*[np.arange(8)] * 3, indexing="ij"), axis=-1)
z = (levels - [2.5, 3.0, 3.5]) / [1.5, 1.8, 2.0]
correlation = 0.6 * np.eye(3) + 0.4
density = np.exp(-0.5 * np.einsum("...i,ij,...j", z, np.linalg.inv(correlation), z))
joint = density / density.sum()

loss = levels @ WEIGHTS
truth = joint[loss >= LIMIT].sum()

print("outcomes      ", joint.size)
print("largest loss  ", loss.max())
print("P(loss >= 28) ", round(truth, 6))
```

```text
outcomes       512
largest loss   42
P(loss >= 28)  0.081762
```

## The shortcut: load the answer

The smallest oracle has one qubit more than the register of the outcomes. numpy
evaluates `loss >= LIMIT` for every outcome, and `AmplitudeEncoding` loads the
probabilities together with the result of the comparison.

```python
from eigenkit import Circuit, assemble
from eigenkit.core.blocks import AmplitudeEncoding

split = np.stack([joint * (loss < LIMIT), joint * (loss >= LIMIT)], axis=-1)
loaded = assemble([AmplitudeEncoding(np.sqrt(split.ravel()))])

print("qubits", loaded.n_qubits)
```

```text
qubits 10
```

This is a good way to test `IQAE`, and `PortfolioRiskEstimator` builds its oracle in the
same way. But the circuit learns nothing about the portfolio: the question was answered
before it ran.

## An oracle that computes the loss

An undoket program is an ordinary function on numbers with a fixed width. `u3` is an
unsigned number with three bits, and `u6` has six, which is enough for the largest loss.

```python
import undoket

SOURCE = """
const LIMIT: u6 = 28;

fn loss(x1: u3, x2: u3, x3: u3) -> u6 {
    3 * (x1 as u6) + 2 * (x2 as u6) + (x3 as u6)
}

fn tail(x1: u3, x2: u3, x3: u3) -> bit {
    loss(x1, x2, x3) >= LIMIT
}
"""

compiled = undoket.compile(SOURCE, target="eigenkit")
computed = assemble([AmplitudeEncoding(np.sqrt(joint.ravel())), compiled.circuit])

print("inputs ", compiled.inputs)
print("output ", compiled.output)
print("qubits ", computed.n_qubits)
print("gates  ", len(computed.gates))
```

```text
inputs  (('x1', (2, 1, 0)), ('x2', (5, 4, 3)), ('x3', (8, 7, 6)))
output  (14,)
qubits  15
gates   101
```

`compiled.circuit` is a `CircuitBuilder`, so `assemble` puts it after the encoding like any
other block. The two parts share their first nine qubits. `AmplitudeEncoding` loads only
the probabilities of the losses, and the compiled circuit writes the comparison to its
last qubit, where `IQAE` expects it.

The five qubits in between hold the bits of the loss while it is compared, and undoket
returns them to \(|0\rangle\) before the circuit ends. `IQAE` would also accept an oracle
that leaves them dirty, because every Grover step runs the oracle backwards as well.
Algorithms that go on using the input register after the comparison need them clean.

## Inside a compiled circuit

The circuit of the portfolio has `100` gates, which is too many to follow in a drawing. A
smaller program compiles to the same three steps. It adds two numbers of two bits, and
asks whether the sum is at least `4`.

```python
from dataclasses import replace

import matplotlib.pyplot as plt
from eigenkit.core.draw_mpl import draw_mpl

small = undoket.compile(
    "fn tail(x1: u2, x2: u2) -> bit { (x1 as u3) + (x2 as u3) >= 4 }",
    target="eigenkit",
)
spec = small.circuit.build()
steps = {"add": spec.gates[:5], "compare": spec.gates[5:6], "undo": spec.gates[6:]}
names = ["x1, high bit", "x1, low bit", "x2, high bit", "x2, low bit", "carry", "result"]

fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), width_ratios=(8, 2.05, 8))
for ax, (step, gates) in zip(axes, steps.items()):
    draw_mpl(replace(spec, gates=gates), style="eigen", ax=ax)
    ax.set_title(step)
for qubit, name in enumerate(names):
    axes[0].text(-1.3, qubit, name, ha="right", va="center")
plt.show()
```

![The compiled circuit in three steps: add, compare and undo (light theme)](iqae_tail_risk_files/compiled_circuit_light.png){ .theme-image-light }
![The compiled circuit in three steps: add, compare and undo (dark theme)](iqae_tail_risk_files/compiled_circuit_dark.png){ .theme-image-dark }

A gate flips the qubit with the circled plus when all the qubits with a dot are \(1\).

| Step | Gates | What they do |
|---|---|---|
| add | 1 to 3 | Add the low bit of `x2` to `x1`. If both bits of `x1` are already \(1\), the carry goes to qubit `4`. |
| add | 4 and 5 | Add the high bit of `x2`, which is worth `2`, in the same way. Qubits `4`, `0` and `1` now hold the three bits of the sum. |
| compare | 6 | A sum of at least `4` is one whose highest bit is \(1\), so one gate copies qubit `4` to the result. |
| undo | 7 to 11 | Repeat the first five gates in reverse order. `x1` has its old value again, and qubit `4` is back in \(\lvert 0\rangle\). |

Only the result is left. The circuit of the portfolio has the same shape: `37` gates add
up the loss, `26` compare it with the limit, and the first `37` come back in reverse
order.

## Check both oracles

Without shots, the simulator gives the exact probability that the last qubit reads \(1\).

```python
def marked(oracle):
    """The exact probability that the last qubit of the oracle reads 1."""
    return Circuit(oracle).probabilities(np.zeros(0))[1::2].sum()


for name, oracle in (("loaded", loaded), ("computed", computed)):
    error = abs(marked(oracle) - truth)
    print(f"{name:9s} {marked(oracle):.6f}  matches the sum: {error < 1e-12}")
```

```text
loaded    0.081762  matches the sum: True
computed  0.081762  matches the sum: True
```

## Estimate the tail

```python
from eigenkit import IQAE

print("oracle     estimate  interval          calls")
for name, oracle in (("loaded", loaded), ("computed", computed)):
    solver = IQAE(epsilon=0.01, alpha=0.05, n_qubits=oracle.n_qubits, random_state=0)
    result = solver.solve(oracle)
    low, high = result.confidence_interval
    print(
        f"{name:9s} {result.estimation:9.4f}  [{low:.4f}, {high:.4f}] {result.n_oracle_calls:6d}"
    )
```

```text
oracle     estimate  interval          calls
loaded       0.0882  [0.0795, 0.0968]   1300
computed     0.0882  [0.0795, 0.0968]   1300
```

The interval contains the true value, `0.0818`. The two rows are equal, because `IQAE`
sees only the probability of the marked qubit, and both runs use the same seed.

## What the oracle costs

On a fault-tolerant quantum computer, the expensive gate of an arithmetic circuit is the
Toffoli gate. undoket has a second target for this question. It compiles the same
source to a circuit that erases its temporary qubits by measuring them, and reports the
cost of every line.

```python
cost = undoket.compile(SOURCE, target="kickmix").cost
lines = SOURCE.split("\n")

print("qubits  Toffoli  line")
for number, line in cost.items():
    print(f"{line.qubits:6d}  {line.toffoli:7g}  {lines[number - 1].strip()}")
print(
    f"{max(c.qubits for c in cost.values()):6d}  {sum(c.toffoli for c in cost.values()):7g}  total"
)
```

```text
qubits  Toffoli  line
    25       12  3 * (x1 as u6) + 2 * (x2 as u6) + (x3 as u6)
    10        0  fn tail(x1: u3, x2: u3, x3: u3) -> bit {
    27        3  loss(x1, x2, x3) >= LIMIT
    27       15  total
```

The sum of the three losses costs `12` Toffoli gates and the comparison costs `3`. The
nine qubits of the inputs and the qubit of the result are always there, and the other
`17` are temporary. The two targets need a different number of qubits, because they save
different things: a simulator pays for every qubit, and a fault-tolerant computer pays
for every Toffoli gate.

## What this does not show

There is no speedup here. The distribution of the losses is still prepared classically:
numpy computes all `512` probabilities, and at that point their sum is one more line. A
useful advantage needs a circuit that prepares the distribution without listing the
outcomes, and enough outcomes to make the list impossible.

The table of costs covers only the arithmetic of one use of the oracle. It leaves out the
encoding of the distribution, and `IQAE` calls the oracle and its inverse as many times as
the last column of the estimate shows.

## Next

- The [IQAE chapter](../algorithms/iqae.md) explains the amplification and the confidence
  interval.
- The [Algorithms guide](../user-guide/algorithms.md) covers `IQAE` and
  `PortfolioRiskEstimator`, which fits a loss distribution to a price history.
- [Linear Systems with HHL](hhl-honest.md) makes the same kind of comparison for another
  algorithm: a fast shortcut, and a circuit that could be built.
- [How undoket works](https://github.com/eigenorbit/undoket/blob/main/docs/how-it-works.md)
  follows this program from its text to the gates.
