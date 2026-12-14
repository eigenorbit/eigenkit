# Bring a Circuit from Qiskit or OpenQASM

If you have a circuit in Qiskit, in PennyLane or in an OpenQASM 2.0 file, you do not
have to write it again by hand. eigenkit converts it to Python source that builds the
same circuit with [`CircuitBuilder`](circuit-builder.md): one line for each gate of
your circuit, with your names for the registers, the gate definitions and the
parameters. The result is a file that you keep and go on working in.

No gate is approximated. A gate that eigenkit has no gate of its own for is built
from the gates it has, and the product is the gate exactly.

## From an OpenQASM file

```bash
eigenkit-convert circuit.qasm -o circuit.py
```

Without `-o`, the command prints the source. It needs nothing but eigenkit: the
OpenQASM reader is part of the library. `python -m eigenkit.convert` is the same
command, for an environment whose scripts are not on the path. For this file:

```
OPENQASM 2.0;
include "qelib1.inc";

gate entangle(theta) a, b {
  cx a, b;
  rz(theta) b;
  cx a, b;
}

qreg data[2];
qreg anc[1];
creg c[2];

h data[0];
entangle(pi/4) data[0], data[1];
cz data[1], anc[0];
y anc[0];
measure data -> c;
```

the command writes:

```python
# Converted to eigenkit from OpenQASM 2.0.

import math

import numpy as np

from eigenkit import Circuit, CircuitBuilder


def entangle(qc, theta, a, b):
    qc.cnot(a, b)
    qc.rz(theta, b)
    qc.cnot(a, b)


data = [0, 1]
anc = [2]

qc = CircuitBuilder(n_qubits=3)
qc.h(data[0])
entangle(qc, math.pi / 4, data[0], data[1])
qc.cz(data[1], anc[0])
qc.y(anc[0])
# The measurements at the end are left out: eigenkit measures every qubit at the end of
# a circuit.

if __name__ == "__main__":
    weights = np.zeros(0)
    # The built-in simulator. `provider=` selects another simulator or a
    # quantum computer: https://docs.kit.eigenorbit.com/user-guide/providers/
    circuit = Circuit(qc)
    probabilities = circuit.probabilities(weights)
    # The ten most likely outcomes. Qubit 0 is the first character.
    for outcome in np.argsort(probabilities)[::-1][:10]:
        print(f"{outcome:0{qc.n_qubits}b}  {probabilities[outcome]:.4f}")
```

Run the file and it prints the most likely outcomes on the built-in simulator. To
run the circuit on another simulator or on a quantum computer, change the
`provider=` argument of `Circuit`: see [Providers](providers.md) and
[QPU and Cloud](qpu.md).

A circuit of more than 25 qubits has too many outcomes to print them all, so its
file only builds the circuit. Run it on a provider that samples, and read the
counts with `Circuit.sample()`.

## From a Qiskit circuit

Call [`to_code`][eigenkit.interop.to_code] on the circuit, in the session or the
script that builds it:

```python
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterVector

from eigenkit.interop import to_code

gamma = Parameter("gamma")
beta = ParameterVector("beta", 2)
circuit = QuantumCircuit(2, name="qaoa")
circuit.h([0, 1])
circuit.rzz(2 * gamma, 0, 1)
circuit.rx(2 * beta[0], 0)
circuit.rx(2 * beta[1], 1)
circuit.measure_all()

print(to_code(circuit))
```

The source that it prints starts with:

```python
qaoa = CircuitBuilder(n_qubits=2)
beta = qaoa.add_weights(2)
gamma = qaoa.add_weights(1)[0]
qaoa.h(0)
qaoa.h(1)
qaoa.rzz(2 * gamma, 0, 1)
qaoa.rx(2 * beta[0], 0)
qaoa.rx(2 * beta[1], 1)
```

The parameters of the Qiskit circuit are the weights of the eigenkit circuit, in the
order of `circuit.parameters`, which is the order by name. An angle can be a
parameter or a linear expression of parameters, such as `2 * gamma` or
`theta / 2 + math.pi`. For any other expression, give the parameters their values
first with `circuit.assign_parameters(...)`.

## From PennyLane

PennyLane writes OpenQASM 2.0, and `to_code` reads it:

```python
import pennylane as qml

from eigenkit.interop import to_code

text = qml.to_openqasm(qnode)(*arguments)
print(to_code(text))
```

## What the source keeps

| In your circuit | In the source |
|---|---|
| A quantum register | A list of qubit indices with the name of the register: `data = [0, 1]`. The registers follow one another in the order of their declaration. A single register named `q`, which is what Qiskit and PennyLane name a register by default, is written as plain indices. |
| A gate definition (`gate` in OpenQASM, a circuit turned into a gate in Qiskit) | A function with the name of the gate, which takes the builder, the angles and the qubits. |
| A parameter or a parameter vector of Qiskit | A weight or a list of weights with the same name. |
| The name of a Qiskit circuit | The name of the builder. Without one, the builder is `qc`. |
| An angle written with `pi` | The same expression with `math.pi`. |

A name that Python does not accept, such as `lambda`, gets an underscore after it.
So does a standard gate that the source builds as a function, such as `cp`, when
your circuit defines a gate of the same name: yours keeps the name.
The names of the Python variables of your script are not part of the circuit, so the
source cannot have them.

## How each gate is written

| OpenQASM and Qiskit | eigenkit |
|---|---|
| `x`, `y`, `z`, `h`, `s`, `sdg`, `t`, `tdg`, `sx`, `sxdg` | The method of the same name. |
| `rx`, `ry`, `rz` | The method of the same name. |
| `p`, `u1` | `phase_shift` |
| `u`, `u3`, `U` | `u` |
| `u2(phi, lambda)` | `u(math.pi / 2, phi, lambda)` |
| `cx`, `CX` | `cnot` |
| `cy`, `cz`, `ch`, `swap`, `cswap` | The method of the same name. |
| `crx`, `cry`, `crz`, `rxx`, `ryy`, `rzz` | The method of the same name. |
| `ccx`, `c3x`, `c4x`, `mcx` | `mcx` |
| `ccz` | `mcz` |
| `cp`, `cu1` | A function `cp` in the source, made of phase shifts and CNOT gates. |
| `cu`, `cu3`, `csx`, `rzx`, `iswap`, `dcx`, `r`, `rccx`, `rc3x`, `c3sqrtx` | A function of that name in the source, made of the gates above. |
| A matrix (`UnitaryGate`) | `unitary` |
| `id` | Nothing. |
| Any other gate of Qiskit | A function with the name of the gate, which follows the definition that Qiskit gives it. |

The controlled phase gate has a gate of its own in eigenkit, `cphase`, but Braket,
IBM and IQM devices do not take it. The converted circuit therefore builds it from
gates that every provider runs. To keep it as one `cphase` gate, pass
`portable=False` to `to_code`, or `--native-cphase` to the command.

## Measurements

eigenkit measures every qubit at the end of a circuit: `Circuit.sample()` and
`Circuit.probabilities()` need no measurement gate. The measurements at the end of
your circuit are therefore left out, and a comment in the source says so.

A measurement that a gate follows is kept, as `measure(qubit, bit)`, and so is a
`reset`. A circuit with such a measurement is read through its classical bits, so it
keeps every measurement, the last ones too. It needs a provider that returns the bits
of every shot; see `Circuit.records()`.

## The order of the qubits in a result

Qubit `k` of your circuit is qubit `k` of the eigenkit circuit. The two libraries
write a result differently: eigenkit writes qubit 0 first in a bitstring, and Qiskit
writes it last. For a circuit that puts qubit 0 in the state 1 and leaves two other
qubits in 0, eigenkit gives `"100"` and Qiskit gives `"001"`. To compare, reverse
the bitstring.

## What cannot be converted

Each of these raises a [`ConversionError`][eigenkit.interop.ConversionError], which
is a `ValueError`. For OpenQASM, the message gives the line.

- Classical control: `if` in OpenQASM, `if_test` and the other control flow of
  Qiskit. eigenkit has no gate that depends on a measured bit.
- A `delay`.
- An `opaque` gate, which has no definition.
- An `include` of a file other than `qelib1.inc`. Put its gate definitions in the
  program itself.
- OpenQASM 3. From Qiskit, export OpenQASM 2.0 with `qiskit.qasm2.dumps(circuit)`.
- An angle that is not a linear expression of the parameters of a Qiskit circuit.
- A gate that Qiskit gives no definition for, such as a `PermutationGate` or a gate
  with an annotated control. Rewrite the circuit in other gates first, for example
  with `qiskit.transpile(circuit, basis_gates=["u", "cx"])`.

The global phase of a Qiskit circuit is left out, because no measurement depends on
it. A comment in the source says so.

## The circuit without the source

[`from_qasm`][eigenkit.interop.from_qasm] and
[`from_qiskit`][eigenkit.interop.from_qiskit] return the circuit as a `CircuitSpec`,
for code that needs the circuit itself:

```python
from eigenkit import Circuit
from eigenkit.interop import from_qasm

spec = from_qasm(open("circuit.qasm").read())
circuit = Circuit(spec)
```

## Moving a script by hand

The converter sees the circuit that your script builds, not the script: a loop that
adds a hundred gates becomes a hundred lines. To keep the loops and the functions of
a Qiskit script, change the script itself. `CircuitBuilder` follows the style of
Qiskit, so most lines stay as they are.

| Qiskit | eigenkit |
|---|---|
| `qc = QuantumCircuit(3)` | `qc = CircuitBuilder(n_qubits=3)` |
| `qc.h(0)`, `qc.rx(theta, 0)`, `qc.cz(0, 1)`, `qc.rzz(theta, 0, 1)` | The same line. |
| `qc.cx(0, 1)` | `qc.cnot(0, 1)` |
| `qc.ccx(0, 1, 2)` | `qc.mcx(0, 1, 2)` |
| `qc.p(theta, 0)` | `qc.phase_shift(theta, 0)` |
| `qc.cp(theta, 0, 1)` | `qc.cphase(theta, 0, 1)` |
| `theta = Parameter("theta")` | `theta = qc.add_weights(1)[0]` |
| `theta = ParameterVector("theta", 4)` | `theta = qc.add_weights(4)` |
| `qc.measure_all()` | Nothing: every qubit is measured at the end. |
| `Statevector(qc).probabilities()` | `Circuit(qc).probabilities(weights)` |

## API reference

::: eigenkit.interop.to_code

::: eigenkit.interop.from_qasm

::: eigenkit.interop.from_qiskit

::: eigenkit.interop.ConversionError
