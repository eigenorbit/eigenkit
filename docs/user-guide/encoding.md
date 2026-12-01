# Encoding

The `Encoding` block maps classical features to quantum states, with one
single-qubit rotation per feature. `PauliEncoding` and `ExponentialEncoding` write
each feature on several qubits.

```python
from eigenkit import Encoding

encoding = Encoding(in_features=4, rotation="RX")
```

## Parameters

| Parameter | Type | Default | Description |
|---|---|---|---|
| `in_features` | `int` | Required | The number of features to encode, one per qubit. It must be positive. |
| `rotation` | `"RX"` \| `"RY"` \| `"RZ"` | `"RY"` | The rotation gate applied for each feature. |
| `scale` | `float` | `1.0` | A factor that multiplies every input angle. It is useful when the data is normalised to \([0, 1]\) and you want angles in \([0, 2\pi]\). It must be finite. |

!!! note "The arguments are checked when the block is created"

    `Encoding(in_features=0)` raises
    `ValueError: in_features must be positive, got 0` as soon as you create it. The
    same check covers `rotation`, which takes `RX`, `RY` or `RZ`, and `scale`, which
    takes a finite number. Every block in the library checks its arguments like this.

`Encoding` and [`AngleEncoding`][eigenkit.core.blocks.AngleEncoding] are the same
class. Both names are exported from the top level and from `eigenkit.configs`, and
`AngleEncoding` is the name that appears in tracebacks.

## Methods

| Method | What it does |
|---|---|
| `required_qubits()` | Returns the number of qubits that the block needs, which is `in_features`, or `in_features * copies` for `PauliEncoding` and `ExponentialEncoding`. |
| `build(n_qubits)` | Builds the gates of the block for a circuit with `n_qubits` qubits, as an `IRFragment`. `assemble()` calls it, so you rarely call it yourself. |
| `to_dict()` | Returns a description of the block that can be saved as JSON, including a `type` field. |
| `from_dict(d)` | A class method that rebuilds the block from the output of `to_dict()`. |

The `.eigenkit` bundle format relies on `to_dict()` and `from_dict()` to save and
load blocks. See [Model persistence](model-persistence.md).

## How the number of qubits is found

The number of qubits comes from `Encoding.in_features`. Every block reports the
number of qubits that it needs through `required_qubits()`. `assemble()` combines a
list of blocks into one `CircuitSpec`: it takes the largest of these numbers, and it
concatenates the weights and the inputs of the blocks in the order of the blocks.
`Circuit` calls `assemble()` for you when you pass `blocks=[...]`. See
[Circuit Builder](circuit-builder.md) to work with a `CircuitSpec` directly.

```python
encoding = Encoding(in_features=6, rotation="RZ")
# This circuit uses 6 qubits.
```

## Rotation gates

- `"RX"` applies `RX(feature_value)` to each qubit.
- `"RY"` applies `RY(feature_value)` to each qubit.
- `"RZ"` applies `RZ(feature_value)` to each qubit.

For data in a bounded range narrower than \([0, 2\pi]\), use the `scale` argument,
or normalise the data first with `MinMaxNorm`:

```python
from eigenkit import MinMaxNorm
import torch

norm = MinMaxNorm(feature_dim=4, min_val=0.0, max_val=torch.pi)
```

## Several qubits for each feature

`PauliEncoding` and `ExponentialEncoding` put each feature on `copies` qubits. On
every qubit, they apply `H` and then an `RZ` rotation whose angle is a multiple of
\(x\), given [below](#frequencies). The more copies a feature has, the more
frequencies of \(\mathrm{scale} \cdot x\) the circuit can produce.

```python
from eigenkit import Circuit, ExponentialEncoding, PauliEncoding, X

pauli = PauliEncoding(in_features=1, copies=2, scale=1.0)
circuit = Circuit(blocks=[pauli], observables=[X(0), X(1)])
print(circuit([], [0.3]).round(4))  # [0.9553 0.9553], cos(0.3) on both qubits

exponential = ExponentialEncoding(in_features=1, copies=2, scale=1.0)
circuit = Circuit(blocks=[exponential], observables=[X(0), X(1)])
print(circuit([], [0.3]).round(4))  # [0.9553 0.6216], cos(0.3) and cos(0.9)
```

### Parameters

| Parameter | Type | Default | Description |
|---|---|---|---|
| `in_features` | `int` | Required | The number of input features. It must be positive. |
| `copies` | `int` | `1` | The number of qubits that carry each feature. It must be positive. |
| `scale` | `float` | `math.pi` | The factor of every angle, which is \(\pi\) by default. It must be finite. |

The block needs `in_features * copies` qubits. Copy \(l\) of feature \(j\) is on
qubit \(j \cdot \mathrm{copies} + l\), so `PauliEncoding(in_features=2, copies=3)`
uses the qubits `0` to `2` for the first feature and `3` to `5` for the second. As
with `Encoding`, the block takes `in_features` inputs and holds `0` weights, and the
qubits above its own stay unchanged. Estimators that infer the number of input
features from the first encoding, such as `CustomQuantumClassifier`, take both
blocks as that encoding.

### Frequencies

The angle of copy \(l\) is \(-\mathrm{scale} \cdot b^l \cdot x\), with \(b = 1\) for
`PauliEncoding` and \(b = 3\) for `ExponentialEncoding`. Right after the block, the
expectation values of Pauli observables are sums of \(\cos(\omega \cdot \mathrm{scale}
\cdot x)\) and \(\sin(\omega \cdot \mathrm{scale} \cdot x)\), where \(\omega\) is a
whole number:

| Block | Frequencies \(\omega\) with `copies = k` | `copies = 2` | `copies = 3` |
|---|---|---|---|
| `PauliEncoding` | 1 to \(k\) (Schuld et al., Phys. Rev. A 2021, Eq. 25) | 1 to 2 | 1 to 3 |
| `ExponentialEncoding` | 1 to \((3^k - 1)/2\) (Shin et al., Phys. Rev. A 2023, Eq. 2) | 1 to 4 | 1 to 13 |

With the same number of copies, `ExponentialEncoding` covers more frequencies.

## API reference

::: eigenkit.configs.Encoding
::: eigenkit.configs.PauliEncoding
::: eigenkit.configs.ExponentialEncoding
