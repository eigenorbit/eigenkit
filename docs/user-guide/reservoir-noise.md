# Noise and Reset

A `Noise` describes quantum channels that act after every gate on one or two
qubits: amplitude damping, phase damping and depolarising noise. A `Reset` puts a
qubit in \(|0\rangle\). A `KrausChannel` applies any channel once, at a chosen place
in the circuit. The NumPy simulator, Qiskit Aer and Braket run a `Noise`, and a
reservoir uses `Reset` for its input reset.

```python
from eigenkit import Noise, NumpyConfig

noise = Noise(amplitude_damping=1e-3, depolarizing=(1e-3, 1e-2))
provider = NumpyConfig(noise=noise)
```

`Noise` runs with NumPy alone. Qiskit Aer needs the `qiskit` extra, Braket needs the
`braket` extra, and the estimator in the last section needs the `qml` extra:
`pip install eigenkit[qiskit]`, `pip install eigenkit[braket]` or
`pip install eigenkit[qml]`.

## Parameters

| Parameter | Type | Default | Description |
|---|---|---|---|
| `amplitude_damping` | `float` \| `(float, float)` \| `None` | `None` | The strength of amplitude damping, which takes \(\lvert 1\rangle\) to \(\lvert 0\rangle\). `None` turns the channel off. |
| `phase_damping` | `float` \| `(float, float)` \| `None` | `None` | The strength of phase damping. |
| `depolarizing` | `float` \| `(float, float)` \| `None` | `None` | The strength of depolarising noise. On a gate on two qubits it acts on the pair as one channel. |
| `convention` | `"aer"` \| `"kraus"` | `"aer"` | How a strength maps to a channel. See [the two conventions](#the-two-conventions). |

A strength is a number \(p\) in \([0, 1]\), or a pair `(p_one, p_two)` for gates on
one qubit and gates on two qubits.

!!! note "The arguments are checked when the object is created"

    `Noise` takes at least one channel, a strength in \([0, 1]\) given as a number or
    a pair of numbers, and a `convention` of `"aer"` or `"kraus"`. Any other value
    raises `ValueError`.

`Noise.kraus(n_qubits)` returns the Kraus operators of the channels for a gate on
`1` or `2` qubits, one list for each channel that is set, in the order amplitude
damping, phase damping, depolarising. NumPy and Qiskit Aer build their channels from
these lists. Braket sends each channel as the named noise channel it has for it:
`AmplitudeDamping`, `GeneralizedAmplitudeDamping`, `PauliChannel`,
`TwoQubitDepolarizing`, `TwoQubitDephasing`, or one of the one-qubit ones on each
qubit of a pair. A channel with no such name, such as two-qubit depolarising past
Braket's bound of \(15/16\), is sent as `Kraus`. Either way it is the same channel,
so one `Noise` gives the same channel on each provider.

## The two conventions

Write a one-qubit state as \(\rho = \tfrac{1}{2}(I + xX + yY + zZ)\). The
convention `"aer"` follows the errors of Qiskit Aer. The convention `"kraus"` takes
\(p\) as the probability of the error in the Kraus form of each channel
(Domingo, arXiv 2023, Eqs. 2.60, 2.63 and 2.65): phase damping keeps the state with
probability \(1 - p\) and measures it in \(Z\) with probability \(p\), and
depolarising noise applies \(X\), \(Y\) or \(Z\), each with probability \(p/3\).
Amplitude damping is the same in both conventions.

The table gives what each channel does to the components of the state.

| Channel | Convention | \(x\) and \(y\) become | \(z\) becomes |
|---|---|---|---|
| Amplitude damping | both | \(\sqrt{1 - p}\,x\) and \(\sqrt{1 - p}\,y\) | \((1 - p)\,z + p\) |
| Phase damping | `"aer"` | \(\sqrt{1 - p}\,x\) and \(\sqrt{1 - p}\,y\) | \(z\) |
| Phase damping | `"kraus"` | \((1 - p)\,x\) and \((1 - p)\,y\) | \(z\) |
| Depolarising | `"aer"` | \((1 - p)\,x\) and \((1 - p)\,y\) | \((1 - p)\,z\) |
| Depolarising | `"kraus"` | \((1 - 4p/3)\,x\) and \((1 - 4p/3)\,y\) | \((1 - 4p/3)\,z\) |

On a gate on two qubits, a damping channel acts on each of the two qubits with the
two-qubit strength, and depolarising noise is one channel on the pair. With
`"aer"` it maps \(\rho\) to \((1 - p)\rho + pI/4\), so each of the 15 Pauli
components other than the identity is multiplied by \(1 - p\). With `"kraus"`, an
error occurs with probability \(p\), and it is one of the 15 Paulis other than the
identity, each with probability \(p/15\), as in Braket's `TwoQubitDepolarizing(p)`.
Each of those components is then multiplied by \(1 - 16p/15\).

The state \(|+\rangle\) has \(\langle X\rangle = 1\), and an `H` gate prepares it.
After the `H` gate, depolarising noise of `p = 0.1` multiplies \(\langle X\rangle\) by the
factor of the table:

```python
import numpy as np
from eigenkit import Circuit, CircuitBuilder, Noise, NumpyConfig, X

plus = CircuitBuilder(n_qubits=1)
plus.h(0)
for convention in ("aer", "kraus"):
    noise = Noise(depolarizing=0.1, convention=convention)
    circuit = Circuit(plus.build(), [X(0)], NumpyConfig(noise=noise))
    value = circuit(np.zeros(0), np.zeros(0))[0]
    print(f"{convention:5} <X> = {value:.4f}")
# aer   <X> = 0.9000
# kraus <X> = 0.8667
```

Qiskit Aer with `method="density_matrix"` and Braket with `local_backend="braket_dm"`
give the same two values, `0.9000` and `0.8667`. Replace the `NumpyConfig` with
`QiskitAerConfig(method="density_matrix", noise=noise)` or
`BraketConfig(local_backend="braket_dm", noise=noise)` to run them.

The table converts a strength between the conventions. On one qubit, depolarising
noise of `p = 0.1` with `"aer"` is the same channel as `p = 0.075` with `"kraus"`,
because \(1 - 4 \cdot 0.075/3 = 0.9\).

## Which gates carry noise

- Every gate on one or two qubits carries the channels after it. A gate that a
  simulator splits into several gates, such as `CRY`, gets the channels after each
  part.
- The gates that write the inputs carry the noise too: an `Encoding` does, and so do
  the `H` gates that prepare `start_state="plus"`.
- The matrix gates `QubitUnitary` and `AmplitudeEncoding`, and `Reset`, are exact.
- A noisy circuit takes multi-controlled gates built from `CNOT` and one-qubit
  gates, or given as the matrix of a `QubitUnitary`. `MCX`, `MCZ` and
  `ControlledQubitUnitary` raise `ValueError` when the circuit is compiled.
- With shots, Aer and Braket measure an `X` or `Y` term through the gates that
  rotate it into the `Z` basis. These gates carry the noise, as on a device. After an
  `H` gate with depolarising noise of `p = 0.1`, \(\langle X\rangle\) is `0.9` from the
  density matrix and \(0.9^2 = 0.81\) in expectation from shots.

## Where it runs

`Noise` runs on `NumpyConfig`, on `QiskitAerConfig` with `method="density_matrix"` or
with `shots`, and on `BraketConfig` with `local_backend="braket_dm"` or the DM1
device. The table gives the values each one returns:

| Configuration | Values |
|---|---|
| `NumpyConfig(noise=...)` | Exact, from the density matrix. |
| `QiskitAerConfig(method="density_matrix", noise=...)` | Exact, from the density matrix. With `shots`, they are estimated from counts. |
| `QiskitAerConfig(method="statevector", shots=..., noise=...)` | Estimated from counts, where each shot is one noisy trajectory. |
| `BraketConfig(local_backend="braket_dm", noise=...)` | Exact with `shots=0`, estimated from counts with `shots > 0`. |
| `BraketConfig(device_arn=<DM1 device>, noise=...)` | The noise runs on the DM1 density-matrix simulator of Braket. |
| `QiskitAerConfig(method="density_matrix", backend_instance=...)` | Exact, from the density matrix, with the noise of a device instead of a `Noise` ([below](#the-noise-of-a-device)). |

DM1 runs Braket's named noise channels. At the time of writing it fails to compile
every `kraus` pragma, an error on the side of AWS that comes after the task has been
created and billed. So on DM1, a channel that would be sent as `Kraus` raises
`ValueError` when the circuit is compiled, before any task. A `Noise` is sent as
named channels, except two-qubit depolarising with `"kraus"` and \(p > 15/16\). A
`Channel` with Kraus operators that are not one of Braket's named channels, such as
the tilted reset of a [weak readout](reservoir-weak-readout.md), is refused on DM1
and runs on `local_backend="braket_dm"`.

A density matrix holds \(4^n\) numbers for \(n\) qubits, which are \(16 \cdot 4^n\)
bytes in double precision. The [reservoir guide](reservoir.md#how-eigenkit-runs-rolling) gives
the qubit limits of a reservoir run.

## Reset

`Reset` is the channel with the Kraus operators \(|0\rangle\langle 0|\) and
\(|0\rangle\langle 1|\). It takes one qubit to \(|0\rangle\) from any state, and
the other qubits keep their reduced state. Add it to a `CircuitSpec` as
`Gate("Reset", (qubit,))`:

```python
import numpy as np
from eigenkit import Circuit, Z
from eigenkit.core.ir import CircuitSpec, Gate

gates = (Gate("H", (0,)), Gate("CNOT", (0, 1)), Gate("Reset", (0,)))
spec = CircuitSpec(n_qubits=2, n_weights=0, n_inputs=0, gates=gates)
circuit = Circuit(spec, [Z(0), Z(1), Z(0) * Z(1)], provider="numpy")
print(circuit(np.zeros(0), np.zeros(0)))  # [1. 0. 0.]
print("Reset" in circuit.provider.capabilities.supported_gates)  # True
```

A provider that runs `Reset` lists it in the `supported_gates` of its
[`Capabilities`][eigenkit.core.provider.Capabilities]:

| Provider | Runs `Reset` |
|---|---|
| NumPy | Always, on the density matrix. |
| Qiskit Aer | With `method="density_matrix"` or with `shots`. |
| Qiskit Runtime | Always. |

Run a circuit with a `Reset` on one of these providers. On other providers, the circuit
raises an error before compilation that names the gate.

### The input reset of a reservoir

`Rolling(input_reset=True)` resets the qubits that read an input before each new
input, so that old inputs fade. [How eigenkit runs `Rolling`](reservoir.md#how-eigenkit-runs-rolling)
gives how the driver does this on each provider, and the qubit limits.

## A channel at a chosen place

A `Noise` acts after every gate. A channel acts once, where it is placed: for
example on the memory qubits once per time step of a reservoir, or as the
back-action of a readout. `KrausChannel(kraus, wires)` is a block, and
`CircuitBuilder.channel(kraus, *qubits)` adds the same gate, named `Channel`, to a
circuit built gate by gate. The channel maps the density matrix as

\[
\rho \to \sum_i K_i \rho K_i^\dagger ,
\]

where the \(K_i\) are its Kraus operators. Each operator is a \(2^k \times 2^k\) matrix
on the \(k\) qubits of the channel, in their order, with the first qubit as the most
significant bit. The operators must satisfy \(\sum_i K_i^\dagger K_i = I\) to within
\(10^{-10}\), and a set that does not raises `ValueError`.

`eigenkit.core.channels` gives the operators of the channels of `Noise`, in the same
conventions:

| Function | Channel |
|---|---|
| `amplitude_damping(p)` | Amplitude damping on one qubit. |
| `phase_damping(p, convention="aer")` | Phase damping on one qubit. |
| `depolarizing(p, n_qubits=1, convention="aer")` | Depolarising noise on one qubit, or one channel on a pair. |

The block below makes a Bell pair and damps qubit 1 with `p = 0.5`. Of the two
outcomes \(|00\rangle\) and \(|11\rangle\), half of \(|11\rangle\) decays to
\(|10\rangle\), so \(\langle Z_1\rangle = p\) and \(\langle Z_0 Z_1\rangle = 1 - p\),
while \(\langle Z_0\rangle\) stays `0`:

```python
import numpy as np
from eigenkit import Circuit, CircuitBuilder, Z
from eigenkit.core.channels import amplitude_damping

bell = CircuitBuilder(n_qubits=2)
bell.h(0).cnot(0, 1)
bell.channel(amplitude_damping(0.5), 1)
circuit = Circuit(bell.build(), [Z(1), Z(0) * Z(1)], provider="numpy")
print(circuit(np.zeros(0), np.zeros(0)))  # [0.5 0.5]
```

A `Noise` after a gate is the same as these channels after it. On a gate on two
qubits, `Noise(amplitude_damping=p)` and `Noise(phase_damping=p)` are one
`amplitude_damping(p)` or `phase_damping(p)` on each of its qubits, and
`Noise(depolarizing=p)` is one `depolarizing(p, n_qubits=2)` on the pair.

- A channel reads no weight and no input, so the gradients of the gates around it
  are exact: NumPy, Aer and Braket use the parameter-shift rule, and PennyLane
  differentiates the circuit itself.
- A channel carries no `Noise` after it, and it has no adjoint: `adjoint` raises
  `ValueError`.
- A circuit with a channel has no statevector. On NumPy it runs on the density matrix,
  and `statevector()` raises `NotImplementedError`.

A channel needs a density-matrix simulator. The providers that run it list `Channel` in
the `supported_gates` of their [`Capabilities`][eigenkit.core.provider.Capabilities]:

| Provider | Runs `Channel` |
|---|---|
| NumPy | Always, on the density matrix. |
| Qiskit Aer | With `method="density_matrix"`, or with `method="statevector"` and `shots`, where each shot follows one Kraus operator. Not with `method="matrix_product_state"`, whose shots are wrong for a channel on qubits that are not adjacent, and not with `backend_instance`, since a Kraus instruction does not transpile to a device. |
| PennyLane | With `device_name="default.mixed"`. |
| Braket | With `local_backend="braket_dm"` or the DM1 device, on at most two qubits, the limit of Braket's `Kraus`. On DM1, only a channel that is one of Braket's named noise channels runs at the time of writing ([where it runs](#where-it-runs)). |

On other providers, the circuit raises `ValueError` before compilation. Every provider
also checks the operators of a `Channel` written by hand as a `Gate`, or loaded from
JSON.

## A noisy reservoir

Pass the `NumpyConfig` as `provider=`. With the default `window=None` and
`input_reset=True`, the estimator carries the density matrix from step to step. The
reservoir below is `20` random gates of the family `G3`, so the noise acts on each of
them. The block prints the \(R^2\) score on 10 held-out sequences, first for the exact
reservoir and then for the noisy one:

```python
import numpy as np
from eigenkit import Encoding, Noise, NumpyConfig, QuantumReservoirRegressor
from eigenkit.reservoir import RandomGates

blocks = [
    Encoding(in_features=1, rotation="RY"),
    RandomGates.preset("G3", n_qubits=4, n_gates=20).sample(random_state=0),
]
rng = np.random.default_rng(0)
X = rng.uniform(-1, 1, size=(40, 80, 1))
y = np.roll(X[..., 0], 1, axis=1)  # the input of the previous step
noise = Noise(depolarizing=(1e-2, 1e-1))
for provider in ("numpy", NumpyConfig(noise=noise)):
    model = QuantumReservoirRegressor(
        blocks, features="probabilities", washout=10, provider=provider
    )
    model.fit(X[:30], y[:30])
    print(round(model.score(X[30:], y[30:]), 3))
# 0.964
# 0.974
```

Both reservoirs reach an \(R^2\) near `0.97` on this task.

## The noise of a device

`QiskitAerConfig(method="density_matrix", backend_instance=...)` takes the noise of a
device instead of a `Noise`: its gate errors, its relaxation and its readout errors.
`backend_instance` is a Qiskit backend, such as IBM's `FakeFez()` or IQM's
`IQMFakeGarnet()`. Each circuit is transpiled to the device's native gates and
connectivity, moved onto the physical qubits it uses, and simulated on Aer's density
matrix with the noise model that the device simulates with. A reservoir with the input
reset carries this density matrix from step to step in one pass, as it does with a
`Noise`.

The block runs the reservoir of the previous section on the noise of `FakeFez`, which
the `qiskit` extra installs:

```python
from qiskit_ibm_runtime.fake_provider import FakeFez

from eigenkit import QiskitAerConfig

device = QiskitAerConfig(method="density_matrix", backend_instance=FakeFez())
model = QuantumReservoirRegressor(
    blocks, features="probabilities", washout=10, provider=device
)
model.fit(X[:30], y[:30])
print(round(model.score(X[30:], y[30:]), 3))
# 0.968
```

It takes about half a minute. The same run on `FakeFez` with shots replays every input
at every step and takes far longer: 16 steps of a 4-qubit reservoir take 794 s with
20,000 shots and 11 s in one pass.

- The values are exact: the expectation values from the density matrix, with the
  readout errors of the measured qubits. The gates that would rotate an `X` or `Y`
  measurement into the `Z` basis stay noiseless.
- The input reset between the steps of a reservoir is exact.
- The reservoir must be built from gates, since a device runs no dense matrix: an
  exact `RandomHamiltonian` is refused, and
  `RandomHamiltonian.preset("ising", n, steps=k)` gives the Ising model as Trotter
  steps.
- The qubits that the transpiled circuit uses must fit in 12, the size of the density
  matrix.
- `seed_transpiler` fixes the physical qubits. An estimator sets it from its
  `random_state` when the configuration leaves it at `None`, so a fit repeats.

The [hardware example](../examples/reservoir-hardware.md) measures the memory
capacity of a reservoir against the strength of amplitude damping and of depolarising
noise, and the [diagnostics guide](reservoir-diagnostics.md) defines the capacity.

## API reference

::: eigenkit.core.noise.Noise

::: eigenkit.core.blocks.KrausChannel

::: eigenkit.core.channels
