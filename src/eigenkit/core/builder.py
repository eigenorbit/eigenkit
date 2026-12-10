"""A builder that creates a `CircuitSpec` one gate at a time.

The style follows Qiskit, Amazon Braket and CUDA Quantum: `qc.rx(angle, qubit)`
adds a gate to `qc` itself and returns `qc`, so that calls can be chained.

`CircuitBuilder` sits between the ready-made blocks and writing the circuit data
by hand. You can write a circuit gate by gate when that is the natural way, and
then, if you want, call `.to_block()` to combine the result with other blocks.
"""

from __future__ import annotations

import math
import numbers
from typing import Sequence

from .ir import (
    CircuitSpec,
    Gate,
    GateName,
    InputRef,
    Parameter,
    ParameterLike,
    Scale,
    WeightRef,
    _coerce_parameter,
)


__all__ = ["CircuitBuilder", "ParameterLike"]


class CircuitBuilder:
    """Build a `CircuitSpec` one gate at a time.

    Example:
        ```python
        qc = CircuitBuilder(n_qubits=3)
        weights = qc.add_weights(6)
        inputs = qc.add_inputs(3)
        for qubit in range(3):
            qc.ry(inputs[qubit], qubit=qubit)
        for depth in range(2):
            for qubit in range(3):
                qc.ry(weights[depth * 3 + qubit], qubit=qubit)
            for qubit in range(2):
                qc.cnot(qubit, qubit + 1)
        spec = qc.build()
        ```

    Args:
        n_qubits: The number of qubits of the circuit being built. Every qubit
            index that a gate uses must be between `0` and `n_qubits - 1`.

    Raises:
        ValueError: If `n_qubits` is not positive.
    """

    def __init__(self, n_qubits: int):
        if n_qubits <= 0:
            raise ValueError(f"n_qubits must be positive, got {n_qubits}")
        self._n_qubits = n_qubits
        self._n_weights = 0
        self._n_inputs = 0
        self._gates: list[Gate] = []

    # ---- parameter-frame declaration ----

    def add_weights(self, count: int) -> list[WeightRef]:
        """Reserve `count` trainable weights and return references to them.

        Pass a returned `WeightRef` wherever a gate takes an angle. The indices
        are local to this builder and start at `0`. When the block is combined
        with others, `assemble` shifts them to their positions in the whole
        circuit.

        Args:
            count: The number of weights to reserve.

        Returns:
            One `WeightRef` for each reserved weight, in order.
        """
        base = self._n_weights
        self._n_weights += count
        return [WeightRef(index=i) for i in range(base, base + count)]

    def add_inputs(self, count: int) -> list[InputRef]:
        """Reserve `count` input features and return references to them.

        This is the counterpart of `add_weights()` for data instead of trainable
        parameters.

        Args:
            count: The number of input features to reserve.

        Returns:
            One `InputRef` for each reserved feature, in order.
        """
        base = self._n_inputs
        self._n_inputs += count
        return [InputRef(index=i) for i in range(base, base + count)]

    # ---- gate methods ----

    def rx(self, angle: ParameterLike, qubit: int) -> "CircuitBuilder":
        """Add a rotation about the `X` axis.

        Args:
            angle: The rotation angle. It can be a number, or a `WeightRef`, an
                `InputRef` or an expression, which is evaluated when the circuit
                is called.
            qubit: The target qubit.

        Returns:
            This builder, so that calls can be chained.
        """
        self._append("RX", (qubit,), (_coerce_parameter(angle),))
        return self

    def ry(self, angle: ParameterLike, qubit: int) -> "CircuitBuilder":
        """Add a rotation about the `Y` axis.

        Args:
            angle: The rotation angle. It can be a number, or a `WeightRef`, an
                `InputRef` or an expression.
            qubit: The target qubit.

        Returns:
            This builder, so that calls can be chained.
        """
        self._append("RY", (qubit,), (_coerce_parameter(angle),))
        return self

    def rz(self, angle: ParameterLike, qubit: int) -> "CircuitBuilder":
        """Add a rotation about the `Z` axis.

        Args:
            angle: The rotation angle. It can be a number, or a `WeightRef`, an
                `InputRef` or an expression.
            qubit: The target qubit.

        Returns:
            This builder, so that calls can be chained.
        """
        self._append("RZ", (qubit,), (_coerce_parameter(angle),))
        return self

    def h(self, qubit: int) -> "CircuitBuilder":
        """Add a Hadamard gate.

        Args:
            qubit: The target qubit.

        Returns:
            This builder, so that calls can be chained.
        """
        self._append("H", (qubit,), ())
        return self

    def cnot(self, control: int, target: int) -> "CircuitBuilder":
        """Add a controlled-NOT (CNOT) gate.

        Args:
            control: The qubit that controls the flip.
            target: The qubit that is flipped.

        Returns:
            This builder, so that calls can be chained.

        Raises:
            ValueError: If `control` and `target` are the same qubit.
        """
        if control == target:
            raise ValueError("CNOT control and target must differ")
        self._append("CNOT", (control, target), ())
        return self

    def x(self, qubit: int) -> "CircuitBuilder":
        """Add a Pauli `X` gate, which is a bit flip.

        Args:
            qubit: The target qubit.

        Returns:
            This builder, so that calls can be chained.
        """
        self._append("X", (qubit,), ())
        return self

    def s(self, qubit: int) -> "CircuitBuilder":
        """Add an `S` gate, which is a quarter turn about the `Z` axis.

        Its inverse is `sdg()`.

        Args:
            qubit: The target qubit.

        Returns:
            This builder, so that calls can be chained.
        """
        self._append("S", (qubit,), ())
        return self

    def sdg(self, qubit: int) -> "CircuitBuilder":
        """Add an S-dagger gate (`Sdg`), which is the inverse of `s()`.

        Args:
            qubit: The target qubit.

        Returns:
            This builder, so that calls can be chained.
        """
        self._append("Sdg", (qubit,), ())
        return self

    def z(self, qubit: int) -> "CircuitBuilder":
        """Add a Pauli `Z` gate, which is a phase flip.

        Args:
            qubit: The target qubit.

        Returns:
            This builder, so that calls can be chained.
        """
        self._append("Z", (qubit,), ())
        return self

    def mcz(self, *qubits: int) -> "CircuitBuilder":
        """Add a multi-controlled `Z` gate.

        All the qubits except the last one are controls.

        Args:
            *qubits: Two or more distinct qubits. The controls come first, and the
                target is the last one.

        Returns:
            This builder, so that calls can be chained.

        Raises:
            ValueError: If fewer than two qubits are given, or if a qubit is
                repeated.
        """
        if len(qubits) < 2:
            raise ValueError("MCZ requires at least 2 qubits (1 control + 1 target)")
        if len(set(qubits)) != len(qubits):
            raise ValueError("MCZ qubits must be distinct")
        self._append("MCZ", qubits, ())
        return self

    def mcx(self, *qubits: int) -> "CircuitBuilder":
        """Add a multi-controlled `X` gate.

        All the qubits except the last one are controls.

        Args:
            *qubits: Two or more distinct qubits. The controls come first, and the
                target is the last one.

        Returns:
            This builder, so that calls can be chained.

        Raises:
            ValueError: If fewer than two qubits are given, or if a qubit is
                repeated.
        """
        if len(qubits) < 2:
            raise ValueError("MCX requires at least 2 qubits (1 control + 1 target)")
        if len(set(qubits)) != len(qubits):
            raise ValueError("MCX qubits must be distinct")
        self._append("MCX", qubits, ())
        return self

    def phase_shift(self, angle: ParameterLike, qubit: int) -> "CircuitBuilder":
        r"""Add a phase shift gate \(R(\phi)\).

        The gate multiplies \(|1\rangle\) by \(e^{i\phi}\) and leaves \(|0\rangle\)
        unchanged.

        Args:
            angle: The phase \(\phi\). It can be a number or a symbolic reference.
            qubit: The target qubit.

        Returns:
            This builder, so that calls can be chained.
        """
        self._append("PhaseShift", (qubit,), (_coerce_parameter(angle),))
        return self

    def swap(self, qubit0: int, qubit1: int) -> "CircuitBuilder":
        """Add a `SWAP` gate, which exchanges the states of two qubits.

        Args:
            qubit0: The first qubit.
            qubit1: The second qubit.

        Returns:
            This builder, so that calls can be chained.
        """
        if qubit0 == qubit1:
            raise ValueError("SWAP qubits must differ")
        self._append("SWAP", (qubit0, qubit1), ())
        return self

    def cry(self, angle: ParameterLike, control: int, target: int) -> "CircuitBuilder":
        """Add a controlled `RY` gate.

        Args:
            angle: The rotation angle. It can be a number or a symbolic reference.
            control: The qubit that controls the rotation.
            target: The qubit that is rotated.

        Returns:
            This builder, so that calls can be chained.
        """
        if control == target:
            raise ValueError("CRY control and target must differ")
        self._append("CRY", (control, target), (_coerce_parameter(angle),))
        return self

    def cphase(self, angle: ParameterLike, control: int, target: int) -> "CircuitBuilder":
        """Add a controlled phase shift gate.

        The gate is symmetric: the control and the target play the same role.

        Args:
            angle: The phase. It can be a number or a symbolic reference.
            control: One of the two qubits.
            target: The other qubit. The gate acts in the same way if the two
                qubits are exchanged.

        Returns:
            This builder, so that calls can be chained.
        """
        if control == target:
            raise ValueError("CPHASE control and target must differ")
        self._append("CPHASE", (control, target), (_coerce_parameter(angle),))
        return self

    # ---- gates built from the gates above ----
    #
    # The intermediate representation has no gate of its own for these. Each
    # method adds a short sequence of the gates above whose product is the gate
    # exactly, global phase included, so every provider runs it.

    def y(self, qubit: int) -> "CircuitBuilder":
        r"""Add a Pauli `Y` gate, as \(S \cdot X \cdot S^\dagger\).

        Args:
            qubit: The target qubit.

        Returns:
            This builder, so that calls can be chained.
        """
        self._check_qubits("Y", (qubit,))
        return self.sdg(qubit).x(qubit).s(qubit)

    def t(self, qubit: int) -> "CircuitBuilder":
        r"""Add a `T` gate, which is a phase shift by \(\pi/4\).

        Its inverse is `tdg()`.

        Args:
            qubit: The target qubit.

        Returns:
            This builder, so that calls can be chained.
        """
        return self.phase_shift(math.pi / 4, qubit)

    def tdg(self, qubit: int) -> "CircuitBuilder":
        r"""Add a T-dagger gate, which is a phase shift by \(-\pi/4\).

        Args:
            qubit: The target qubit.

        Returns:
            This builder, so that calls can be chained.
        """
        return self.phase_shift(-math.pi / 4, qubit)

    def sx(self, qubit: int) -> "CircuitBuilder":
        r"""Add a \(\sqrt{X}\) gate, as \(H \cdot S \cdot H\).

        Its inverse is `sxdg()`.

        Args:
            qubit: The target qubit.

        Returns:
            This builder, so that calls can be chained.
        """
        self._check_qubits("SX", (qubit,))
        return self.h(qubit).s(qubit).h(qubit)

    def sxdg(self, qubit: int) -> "CircuitBuilder":
        r"""Add the inverse of the \(\sqrt{X}\) gate, as \(H \cdot S^\dagger \cdot H\).

        Args:
            qubit: The target qubit.

        Returns:
            This builder, so that calls can be chained.
        """
        self._check_qubits("SXdg", (qubit,))
        return self.h(qubit).sdg(qubit).h(qubit)

    def u(
        self,
        theta: ParameterLike,
        phi: ParameterLike,
        lam: ParameterLike,
        qubit: int,
    ) -> "CircuitBuilder":
        r"""Add the general one-qubit gate \(U(\theta, \phi, \lambda)\).

        Its matrix is the one that OpenQASM and Qiskit use:

        \[
        U(\theta, \phi, \lambda) = \begin{pmatrix}
        \cos\frac{\theta}{2} & -e^{i\lambda} \sin\frac{\theta}{2} \\
        e^{i\phi} \sin\frac{\theta}{2} & e^{i(\phi+\lambda)} \cos\frac{\theta}{2}
        \end{pmatrix}
        \]

        It is added as a phase shift by \(\lambda\), then \(RY(\theta)\), then a phase
        shift by \(\phi\).

        Args:
            theta: The angle \(\theta\). It can be a number or a symbolic reference.
            phi: The angle \(\phi\). It can be a number or a symbolic reference.
            lam: The angle \(\lambda\). It can be a number or a symbolic reference.
            qubit: The target qubit.

        Returns:
            This builder, so that calls can be chained.
        """
        self._check_qubits("U", (qubit,))
        return self.phase_shift(lam, qubit).ry(theta, qubit).phase_shift(phi, qubit)

    def cz(self, control: int, target: int) -> "CircuitBuilder":
        """Add a controlled-`Z` gate, as a CNOT between two Hadamard gates.

        The gate is symmetric: the control and the target play the same role.

        Args:
            control: One of the two qubits.
            target: The other qubit.

        Returns:
            This builder, so that calls can be chained.

        Raises:
            ValueError: If `control` and `target` are the same qubit.
        """
        self._check_qubits("CZ", (control, target))
        return self.h(target).cnot(control, target).h(target)

    def cy(self, control: int, target: int) -> "CircuitBuilder":
        """Add a controlled-`Y` gate.

        Args:
            control: The qubit that controls the gate.
            target: The qubit that `Y` is applied to.

        Returns:
            This builder, so that calls can be chained.

        Raises:
            ValueError: If `control` and `target` are the same qubit.
        """
        self._check_qubits("CY", (control, target))
        return self.sdg(target).cnot(control, target).s(target)

    def ch(self, control: int, target: int) -> "CircuitBuilder":
        """Add a controlled-Hadamard gate.

        Args:
            control: The qubit that controls the gate.
            target: The qubit that `H` is applied to.

        Returns:
            This builder, so that calls can be chained.

        Raises:
            ValueError: If `control` and `target` are the same qubit.
        """
        self._check_qubits("CH", (control, target))
        # H = RY(pi/4) Z RY(-pi/4), so the controlled H is a controlled Z between
        # the two rotations.
        self.ry(-math.pi / 4, target).cz(control, target)
        return self.ry(math.pi / 4, target)

    def crz(self, angle: ParameterLike, control: int, target: int) -> "CircuitBuilder":
        """Add a controlled `RZ` gate.

        Args:
            angle: The rotation angle. It can be a number or a symbolic reference.
            control: The qubit that controls the rotation.
            target: The qubit that is rotated.

        Returns:
            This builder, so that calls can be chained.

        Raises:
            ValueError: If `control` and `target` are the same qubit.
        """
        self._check_qubits("CRZ", (control, target))
        half = _coerce_parameter(angle) * 0.5
        self.rz(half, target).cnot(control, target)
        return self.rz(-half, target).cnot(control, target)

    def crx(self, angle: ParameterLike, control: int, target: int) -> "CircuitBuilder":
        """Add a controlled `RX` gate.

        Args:
            angle: The rotation angle. It can be a number or a symbolic reference.
            control: The qubit that controls the rotation.
            target: The qubit that is rotated.

        Returns:
            This builder, so that calls can be chained.

        Raises:
            ValueError: If `control` and `target` are the same qubit.
        """
        self._check_qubits("CRX", (control, target))
        return self.h(target).crz(angle, control, target).h(target)

    def rzz(self, angle: ParameterLike, qubit0: int, qubit1: int) -> "CircuitBuilder":
        r"""Add the two-qubit rotation \(\exp(-i \frac{\theta}{2} Z \otimes Z)\).

        Args:
            angle: The rotation angle \(\theta\). It can be a number or a symbolic
                reference.
            qubit0: The first qubit.
            qubit1: The second qubit.

        Returns:
            This builder, so that calls can be chained.

        Raises:
            ValueError: If the two qubits are the same.
        """
        self._check_qubits("RZZ", (qubit0, qubit1))
        return self.cnot(qubit0, qubit1).rz(angle, qubit1).cnot(qubit0, qubit1)

    def rxx(self, angle: ParameterLike, qubit0: int, qubit1: int) -> "CircuitBuilder":
        r"""Add the two-qubit rotation \(\exp(-i \frac{\theta}{2} X \otimes X)\).

        Args:
            angle: The rotation angle \(\theta\). It can be a number or a symbolic
                reference.
            qubit0: The first qubit.
            qubit1: The second qubit.

        Returns:
            This builder, so that calls can be chained.

        Raises:
            ValueError: If the two qubits are the same.
        """
        self._check_qubits("RXX", (qubit0, qubit1))
        self.h(qubit0).h(qubit1).rzz(angle, qubit0, qubit1)
        return self.h(qubit0).h(qubit1)

    def ryy(self, angle: ParameterLike, qubit0: int, qubit1: int) -> "CircuitBuilder":
        r"""Add the two-qubit rotation \(\exp(-i \frac{\theta}{2} Y \otimes Y)\).

        Args:
            angle: The rotation angle \(\theta\). It can be a number or a symbolic
                reference.
            qubit0: The first qubit.
            qubit1: The second qubit.

        Returns:
            This builder, so that calls can be chained.

        Raises:
            ValueError: If the two qubits are the same.
        """
        self._check_qubits("RYY", (qubit0, qubit1))
        # RX(-pi/2) Z RX(pi/2) = Y, as in `pauli_exponential`.
        self.rx(math.pi / 2, qubit0).rx(math.pi / 2, qubit1)
        self.rzz(angle, qubit0, qubit1)
        return self.rx(-math.pi / 2, qubit0).rx(-math.pi / 2, qubit1)

    def cswap(self, control: int, qubit0: int, qubit1: int) -> "CircuitBuilder":
        """Add a controlled `SWAP` gate (the Fredkin gate).

        Args:
            control: The qubit that controls the exchange.
            qubit0: The first qubit to exchange.
            qubit1: The second qubit to exchange.

        Returns:
            This builder, so that calls can be chained.

        Raises:
            ValueError: If a qubit is repeated.
        """
        self._check_qubits("CSWAP", (control, qubit0, qubit1))
        # Toffoli(control, qubit0 -> qubit1) from H, T and CNOT: exact, global phase
        # included, and free of MCX, which CUDA-Q does not declare.
        a, b, c = control, qubit0, qubit1
        self.cnot(c, b)
        self.h(c).cnot(b, c).tdg(c).cnot(a, c).t(c).cnot(b, c).tdg(c).cnot(a, c)
        self.t(b).t(c).h(c).cnot(a, b).t(a).tdg(b).cnot(a, b)
        return self.cnot(c, b)

    # ---- operations that are not unitary gates ----

    def measure(self, qubit: int, bit: int, reset: bool = False) -> "CircuitBuilder":
        """Measure one qubit in `Z` and write the outcome to a classical bit.

        Every qubit is measured at the end of a circuit without this gate:
        `Circuit.sample()` and `Circuit.probabilities()` need none. Add a `measure`
        to read a qubit in the middle of the circuit. `Circuit.records()` then
        returns the classical bits of every shot, on the providers that keep them
        (Qiskit Aer with shots, Qiskit Runtime and PennyLane `"default.qubit"` with
        shots).

        Args:
            qubit: The qubit to measure. It is left in the measured state.
            bit: The index of the classical bit that receives the outcome.
            reset: If True, the qubit is put back in the state 0 after the
                measurement. Default: `False`.

        Returns:
            This builder, so that calls can be chained.

        Raises:
            ValueError: If `bit` is not a non-negative integer.
        """
        if isinstance(bit, bool) or not isinstance(bit, numbers.Integral) or bit < 0:
            raise ValueError(
                f"the classical bit must be a non-negative integer, got {bit!r}"
            )
        data = (int(bit), True) if reset else (int(bit),)
        self._append("Measure", (qubit,), (), data)
        return self

    def reset(self, qubit: int) -> "CircuitBuilder":
        """Put one qubit back in the state 0, whatever its state was.

        A reset is not a unitary gate. A circuit with one needs a provider that
        lists `Reset`, such as `provider="numpy"`.

        Args:
            qubit: The qubit to reset.

        Returns:
            This builder, so that calls can be chained.
        """
        self._append("Reset", (qubit,), ())
        return self

    def barrier(self, *qubits: int) -> "CircuitBuilder":
        """Add a barrier, which does nothing to the state.

        It tells a compiler not to move or merge gates across it. A provider that
        does not compile barriers runs the circuit without them.

        Args:
            *qubits: The distinct qubits that the barrier spans. With no qubit, it
                spans the whole circuit.

        Returns:
            This builder, so that calls can be chained.

        Raises:
            ValueError: If a qubit is repeated.
        """
        if not qubits:
            qubits = tuple(range(self._n_qubits))
        self._check_qubits("Barrier", qubits)
        self._append("Barrier", tuple(qubits), ())
        return self

    def unitary(self, matrix: Sequence, *qubits: int) -> "CircuitBuilder":
        r"""Add a gate given by its unitary matrix.

        The gate is a `QubitUnitary`. The simulators run it; the providers for IBM
        and IQM devices do not, because a device has no gate for an arbitrary
        matrix.

        Args:
            matrix: A \(2^k \times 2^k\) unitary matrix, as an array-like, for
                \(k\) = `len(qubits)`. The first qubit is the most significant bit
                of its row and column indices.
            *qubits: The distinct qubits that the gate acts on.

        Returns:
            This builder, so that calls can be chained.

        Raises:
            ValueError: If no qubit is given, a qubit is repeated, or the matrix
                has the wrong shape or is not unitary.
        """
        from .blocks import _validate_unitary  # local import avoids a cycle

        if not qubits:
            raise ValueError("unitary needs at least one qubit")
        self._check_qubits("QubitUnitary", qubits)
        data = _validate_unitary(matrix, len(qubits), "unitary")
        self._append("QubitUnitary", tuple(qubits), (), (data,))
        return self

    def pauli_exponential(
        self,
        paulis: Sequence[tuple[str, int]],
        angle: ParameterLike,
        coefficient: float = 1.0,
    ) -> "CircuitBuilder":
        r"""Add the exponential of a product of Pauli operators.

        The gate is `exp(-i * coefficient * angle * P)`, where \(P\) is the product of
        `paulis`. Each element of `paulis` is a pair `(op, qubit)`, where `op` is
        `"X"`, `"Y"` or `"Z"`, and the qubits are distinct.

        This is the Trotter building block that the quantum approximate
        optimisation algorithm (QAOA) needs for its cost and mixer layers, and that
        the unitary coupled-cluster singles and doubles (UCCSD) ansatz needs for
        its excitation operators. It is built from the core gates only. First,
        `H` gates (for `X`) and \(RX(\pi/2)\) gates (for `Y`) change each factor to
        the `Z` basis. Then a ladder of controlled-NOT (CNOT) gates accumulates the
        parity on the last qubit, and a central `RZ(2 * coefficient * angle)` is
        applied (because \(RZ(\phi) = \exp(-i \phi Z / 2)\)). Finally, the inverse of the
        first steps is applied.

        Args:
            paulis: The Pauli product, as `(operator, qubit)` pairs, where the
                operator is `"X"`, `"Y"` or `"Z"` and the qubits are distinct. An
                empty sequence is the identity, and nothing is added.
            angle: The rotation angle. It can be a number or a symbolic reference.
            coefficient: A number that multiplies the angle. This is where the
                weight of a Hamiltonian term goes. Default: `1.0`.

        Returns:
            This builder, so that calls can be chained.
        """
        terms = list(paulis)
        if not terms:
            return self
        qubits = [qubit for _, qubit in terms]
        # Rotate each factor into the Z basis: H for X, RX(+pi/2) for Y
        # (RX(-pi/2) Z RX(+pi/2) = Y, so this maps Y -> Z).
        for op, qubit in terms:
            if op == "X":
                self.h(qubit)
            elif op == "Y":
                self.rx(math.pi / 2, qubit)
            elif op != "Z":
                raise ValueError(f"Pauli op must be 'X', 'Y', or 'Z', got {op!r}")
        # Accumulate parity onto the last qubit with a CNOT ladder.
        pairs = list(zip(qubits, qubits[1:]))
        for control, target in pairs:
            self.cnot(control, target)
        self.rz(Scale(_coerce_parameter(angle), 2.0 * coefficient), qubits[-1])
        for control, target in reversed(pairs):
            self.cnot(control, target)
        # Rotate back out of the Z basis (inverse of the in-rotations).
        for op, qubit in terms:
            if op == "X":
                self.h(qubit)
            elif op == "Y":
                self.rx(-math.pi / 2, qubit)
        return self

    def channel(self, kraus: Sequence, *qubits: int) -> "CircuitBuilder":
        r"""Add a quantum channel, given by its Kraus operators, on `qubits`.

        The channel maps the density matrix as \(\rho \to \sum_i K_i \rho K_i^\dagger\),
        once, at this place in the circuit. A circuit with a channel needs a
        density-matrix simulator: `provider="numpy"`,
        `QiskitAerConfig(method="density_matrix")` (or the statevector method with
        `shots`), `PennyLaneConfig(device_name="default.mixed")` or
        `BraketConfig(local_backend="braket_dm")`, which runs channels on at most two
        qubits. The module
        [`eigenkit.core.channels`][eigenkit.core.channels] has the Kraus operators of
        amplitude damping, phase damping and depolarizing noise.

        Args:
            kraus: The Kraus operators, each a \(2^k \times 2^k\) matrix for \(k\) =
                `len(qubits)`, in the order of `qubits` (the first qubit is the most
                significant bit). Their \(\sum_i K_i^\dagger K_i\) must be the identity
                to within \(10^{-10}\).
            *qubits: The distinct qubits that the channel acts on.

        Returns:
            This builder, so that calls can be chained.

        Raises:
            ValueError: If no qubit is given, the qubits repeat or are out of range,
                or the operators have the wrong shape or are not trace preserving.

        Example:
            ```python
            from eigenkit.core.channels import amplitude_damping

            qc = CircuitBuilder(2)
            qc.h(0).cnot(0, 1)
            qc.channel(amplitude_damping(0.1), 1)
            ```
        """
        from .channels import (
            _validate_kraus,  # local import: the builder stays numpy-free
        )

        if not qubits:
            raise ValueError("channel needs at least one qubit")
        if len(set(qubits)) != len(qubits):
            raise ValueError(f"channel qubits must be distinct, got {qubits}")
        data = _validate_kraus(kraus, len(qubits), "channel")
        self._append("Channel", tuple(qubits), (), data)
        return self

    def _check_qubits(self, name: str, qubits: Sequence[int]) -> None:
        """Raise before a gate made of several gates adds the first of them, so
        that a wrong qubit leaves the builder as it was."""
        if len(set(qubits)) != len(qubits):
            raise ValueError(f"{name} qubits must be distinct, got {tuple(qubits)}")
        for qubit in qubits:
            if not 0 <= qubit < self._n_qubits:
                raise ValueError(
                    f"gate {name}{tuple(qubits)} uses qubit {qubit}, which is out "
                    f"of range for a {self._n_qubits}-qubit circuit"
                )

    def _append(
        self,
        name: GateName,
        qubits: tuple[int, ...],
        params: tuple[Parameter, ...],
        data: tuple = (),
    ) -> None:
        for qubit in qubits:
            if not 0 <= qubit < self._n_qubits:
                raise ValueError(
                    f"gate {name}{qubits} uses qubit {qubit}, which is out of "
                    f"range for a {self._n_qubits}-qubit circuit"
                )
        self._gates.append(Gate(name=name, qubits=qubits, params=params, data=data))

    # ---- introspection ----

    @property
    def n_qubits(self) -> int:
        """The number of qubits of the circuit, as given to the constructor.

        Every qubit index that a gate uses must be smaller than this number, and the
        number never changes.
        """
        return self._n_qubits

    @property
    def n_weights(self) -> int:
        """The number of trainable weights that `add_weights()` has reserved so far.

        The built [`CircuitSpec`][eigenkit.core.ir.CircuitSpec] has the same number.
        """
        return self._n_weights

    @property
    def n_inputs(self) -> int:
        """The number of input features that `add_inputs()` has reserved so far.

        The built [`CircuitSpec`][eigenkit.core.ir.CircuitSpec] has the same number.
        """
        return self._n_inputs

    def __len__(self) -> int:
        return len(self._gates)

    # ---- finalize ----

    def build(self) -> CircuitSpec:
        """Return the current state of the builder as an immutable `CircuitSpec`."""
        return CircuitSpec(
            n_qubits=self._n_qubits,
            n_weights=self._n_weights,
            n_inputs=self._n_inputs,
            gates=tuple(self._gates),
        )

    def to_block(self):
        """Wrap the current state of the builder in a `CustomBlock`.

        This is useful to build a part of a circuit one gate at a time, and then to
        combine it with other blocks. When the blocks are assembled, the indices of
        the `WeightRef` and `InputRef` objects of this block are shifted to their
        positions in the whole circuit.
        """
        from .blocks import CustomBlock  # local import avoids a cycle

        return CustomBlock(
            n_qubits=self._n_qubits,
            gates=tuple(self._gates),
            n_weights=self._n_weights,
            n_inputs=self._n_inputs,
        )
