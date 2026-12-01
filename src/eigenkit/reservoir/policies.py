r"""Reservoir policies: how each timestep maps the input sequence and the state
before it to the circuit's ``(initial_state, gate_inputs)``.

- [`Rolling`][eigenkit.reservoir.policies.Rolling] runs the step circuit over the
  last `window` inputs at every step, or over every past input. The driver picks
  how, in [`measure_reservoir()`][eigenkit.reservoir.measure_reservoir]: one pass
  that carries the state from step to step where it can, and one circuit per step
  otherwise.
- [`Stateless`][eigenkit.reservoir.policies.Stateless] carries nothing between
  steps: each step's input is a pure function of the raw input sequence (a sliding
  window), exposed as ``expand_inputs(sequences)``, and the driver runs all
  \(B \cdot T\) evaluations in **one batched sweep**.
- [`Carry`][eigenkit.reservoir.policies.Carry] and
  [`LeakyCarry`][eigenkit.reservoir.policies.LeakyCarry], which are deprecated,
  implement ``initial`` / ``inject`` / ``advance`` on a statevector.

The driver prefers ``expand_inputs`` when a policy has it (idiomatic optional
method, like the backends' ``statevector`` / ``probabilities``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from .._deprecation import deprecated


@dataclass
class ReservoirState:
    r"""The state that a series continues from: a carried state or the earlier inputs.

    Attributes:
        vector: The state to carry into the next step: a statevector of shape
            `(B, 2**n)`, or the density matrices of shape `(B, 2**n, 2**n)` that
            `Rolling(window=None)` carries with an input reset or noise. `None`
            means that the step starts from the start state, \(|0 \cdots 0\rangle\) by
            default.
        history: The inputs before the series, of shape `(B, c, F)`, which
            `Stateless` and `Rolling` run over again. `None` starts a new series.
    """

    vector: np.ndarray | None = None
    history: np.ndarray | None = None


@runtime_checkable
class ReservoirPolicy(Protocol):
    """A reservoir policy that carries state from one timestep to the next.

    Parallel policies, which carry no state, do not implement this protocol. They
    provide `expand_inputs(sequences)`, which returns the inputs of every timestep
    with shape `(B, T, n_inputs)`, and the driver evaluates all timesteps at once.
    See [`Stateless`][eigenkit.reservoir.Stateless].
    """

    def initial(self, batch: int) -> ReservoirState:
        """Return the state carried into the first timestep.

        Args:
            batch (int): The number of sequences that run in parallel.

        Returns:
            The initial `ReservoirState`.
        """
        ...

    def inject(
        self, x_t: np.ndarray, state: ReservoirState
    ) -> tuple[np.ndarray | None, np.ndarray]:
        r"""Turn the input of this timestep into the arguments of the circuit call.

        Args:
            x_t (np.ndarray): The input of this timestep, of shape `(B, F)`.
            state (ReservoirState): The state carried over from the previous step.

        Returns:
            initial_state: The state to evaluate the circuit from, or `None` to start
                from the start state.
            gate_inputs: The values to pass to the gates of the circuit.
        """
        ...

    def advance(
        self, x_t: np.ndarray, evolved: np.ndarray, state: ReservoirState
    ) -> ReservoirState:
        """Build the state for the next timestep from the result of this step.

        Args:
            x_t (np.ndarray): The input of this timestep, of shape `(B, F)`.
            evolved (np.ndarray): The statevector that the circuit produced.
            state (ReservoirState): The state that went into this step.

        Returns:
            The state for the next timestep.
        """
        ...


@dataclass
class Stateless:
    r"""Parallel policy that carries no state.

    Every step starts from the start state, and the last `window` inputs are encoded as
    rotation angles of the circuit's gates. The memory is purely classical (the
    window), and the quantum state carries nothing from one step to the next.
    Every timestep is therefore independent, and the driver evaluates all of them
    in one batched run. With `window=1`, the policy has no memory: it encodes only
    the current input.

    The circuit's `n_inputs` must equal `window * F`, where `F` is the number of
    features per step, because each step passes the whole flattened window to the
    encoding gates.

    Attributes:
        window: The number of consecutive inputs to encode at each step. `1` means
            no memory: only the current input is encoded. Whatever the value, the
            circuit's `n_inputs` must equal `window * F`. The default is `1`.
    """

    window: int = 1

    def __post_init__(self) -> None:
        if self.window < 1:
            raise ValueError("window must be >= 1")

    def expand_inputs(self, sequences: np.ndarray) -> np.ndarray:
        """Return the gate inputs of every timestep, with shape `(B, T, window * F)`.

        Step `t` encodes the inputs `t - window + 1` to `t`. The first `window - 1`
        steps are padded with zeros at the front. No quantum state is involved, so this
        is only a reshaping of the input sequence.

        Args:
            sequences (np.ndarray): The whole input batch, of shape `(B, T, F)`.

        Returns:
            The gate inputs for every timestep, of shape `(B, T, window * F)`.
        """
        sequences = np.asarray(sequences, dtype=np.float64)
        B, T, F = sequences.shape
        if self.window == 1:
            return sequences
        pad = np.zeros((B, self.window - 1, F), dtype=np.float64)
        padded = np.concatenate([pad, sequences], axis=1)  # (B, T+window-1, F)
        windows = [padded[:, t : t + self.window, :].reshape(B, -1) for t in range(T)]
        return np.stack(windows, axis=1)  # (B, T, window*F)


@dataclass
class Rolling:
    r"""Policy that runs the step circuit over the last `window` inputs at every step.

    Step `t` applies the step circuit (the encoding and reservoir blocks) once for
    each of the last `window` inputs, oldest first, from the start state, and reads
    the features after the newest. All the copies share the weights of the step
    circuit. At the start of a series a step has fewer inputs behind it, and runs
    over those it has. `window=None`, the default, takes every past input, so the
    state carries the whole history, as in Fujii and Nakajima (arXiv:1602.08159).

    With `input_reset=True`, the default, every qubit that a gate reading an input
    acts on is reset before each new input (for a two-qubit input gate such as CRY,
    both qubits). Each input then applies

    \[
    \rho \to U \bigl(|e(x)\rangle\langle e(x)| \otimes \mathrm{Tr}_\mathrm{in}\,
    \rho\bigr)\, U^\dagger,
    \]

    the input injection of Fujii and Nakajima (Eq. 7) followed by the step unitary \(U\).
    At least one qubit must read no input, because the memory is kept in those hidden
    qubits. With `input_reset=False` each input is rotated onto the qubits that hold the
    earlier ones: \(\psi_t = U(x_t)\, \psi_{t-1}\).

    [`measure_reservoir()`][eigenkit.reservoir.measure_reservoir] picks how to run
    it. With `window=None`, on a simulator without shots that gives the state the
    run needs, one pass carries the state from step to step: a statevector, or a
    density matrix with `input_reset=True` or noise, which costs memory and time of
    order \(4^n\) for \(n\) qubits (a statevector costs \(2^n\)), up to 12 qubits.
    Elsewhere (shots, devices, a simulator without that state) each step runs one circuit
    over every input so far, with a warning. A finite `window` always runs one
    circuit per step. In these circuits the input reset is a `Reset` where the
    provider runs one (on NumPy, on the density matrix, at the same \(4^n\) cost),
    and elsewhere each older input is written on fresh qubits, numbered after the
    logical ones (a discarded fresh qubit has the effect of a reset):
    \(n + (k - 1) m\) qubits for \(k\) inputs and \(m\) reset qubits (17 for 6 qubits,
    one input qubit and `window=12`).

    With `virtual_nodes=N` above `1`, the part of the step circuit after its last
    gate that reads an input is applied \(N\) times between two inputs. The features
    are read after each application, which gives \(N\) sets of features per step.

    Attributes:
        window: The number of inputs that each step runs over, at least `1`, or
            `None` for every past input. The default is `None`.
        input_reset: Whether each input is written on reset qubits instead of
            being rotated onto the qubits that hold the earlier ones. The default
            is `True`.
        virtual_nodes: The number of times that the part of the circuit after its last
            input-reading gate is applied between two inputs. It must be at least `1`,
            and above `1` a gate must follow that gate. The default is `1`.
    """

    window: int | None = None
    input_reset: bool = True
    virtual_nodes: int = 1

    def __post_init__(self) -> None:
        if self.window is not None and self.window < 1:
            raise ValueError("window must be >= 1, or None for every past input")
        if self.virtual_nodes < 1:
            raise ValueError("virtual_nodes must be >= 1")


@dataclass
class Carry:
    r"""Policy that applies the circuit to the carried state:
    \(\psi_t = U(x_t)\, \psi_{t-1}\).

    It is deprecated and will be removed in the next major release; building one
    warns. `Rolling(window=None, input_reset=False)` gives the same features in
    [`measure_reservoir()`][eigenkit.reservoir.measure_reservoir], which runs `Carry`
    that way, and the same statevectors in
    [`run_reservoir()`][eigenkit.reservoir.run_reservoir].

    The quantum state is the memory of the reservoir, and the first step starts
    from the start state. This policy is equivalent to `LeakyCarry(alpha=1.0)`.
    """

    def __post_init__(self) -> None:
        deprecated(
            "Carry",
            "Use Rolling(window=None, input_reset=False): measure_reservoir gives it "
            "the same features, and run_reservoir the same statevectors.",
        )

    def initial(self, batch: int) -> ReservoirState:
        """Return the state carried into the first timestep.

        Args:
            batch (int): The number of sequences that run in parallel.

        Returns:
            The initial `ReservoirState`.
        """
        return ReservoirState(vector=None)

    def inject(
        self, x_t: np.ndarray, state: ReservoirState
    ) -> tuple[np.ndarray | None, np.ndarray]:
        r"""Turn the input of this timestep into the arguments of the circuit call.

        Args:
            x_t (np.ndarray): The input of this timestep, of shape `(B, F)`.
            state (ReservoirState): The state carried over from the previous step.

        Returns:
            initial_state: The state to evaluate the circuit from, or `None` to start
                from the start state.
            gate_inputs: The values to pass to the gates of the circuit.
        """
        return state.vector, x_t

    def advance(
        self, x_t: np.ndarray, evolved: np.ndarray, state: ReservoirState
    ) -> ReservoirState:
        """Build the state for the next timestep from the result of this step.

        Args:
            x_t (np.ndarray): The input of this timestep, of shape `(B, F)`.
            evolved (np.ndarray): The statevector that the circuit produced.
            state (ReservoirState): The state that went into this step.

        Returns:
            The state for the next timestep.
        """
        return ReservoirState(vector=evolved)


_NOT_PHYSICAL = (
    "It is not a physical operation: it renormalises a mix of statevectors, which "
    "depends on their global phase, so no device can run it. Use Rolling with "
    "input_reset=True (state_policy='rolling', input_reset=True), or "
    "Noise(amplitude_damping=...)."
)


@dataclass
class LeakyCarry:
    r"""Policy that mixes the carried state with a reset state and renormalises it.

    It is deprecated and will be removed in the next major release; building one
    warns. The renormalised mix of statevectors is not a physical operation: it
    depends on the global phase of the states, so no device can run it.
    [`Rolling`][eigenkit.reservoir.Rolling] with `input_reset=True`, or a provider
    with `Noise(amplitude_damping=...)`, makes a reservoir forget physically.

    It approximates a leaky, dissipative reservoir with pure states:

    \[
    \psi_t = \mathrm{normalise}\big(\alpha\, U(x_t)\, \psi_{t-1}
    + (1 - \alpha)\, \mathrm{reset}\big).
    \]

    `reset` defaults to \(|0 \cdots 0\rangle\) and should be a normalised statevector;
    this is not checked. With `alpha=1`, the policy is exactly
    [`Carry`][eigenkit.reservoir.policies.Carry]. This is not a true dissipative
    channel, which would need density matrices that the pure-state backends do not
    provide. It is an approximation that uses pure states only.

    Attributes:
        alpha: The mixing weight of the carried state, in \([0, 1]\). Lower values
            forget faster, and `1` keeps everything, which is exactly `Carry`.
        reset: The state that is mixed in, a normalised statevector. `None` means
            \(|0 \cdots 0\rangle\). The default is `None`.
    """

    alpha: float
    reset: np.ndarray | None = None

    def __post_init__(self) -> None:
        deprecated(
            "LeakyCarry (state_policy='leaky' and leak in the estimators)",
            _NOT_PHYSICAL,
        )
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")

    def initial(self, batch: int) -> ReservoirState:
        """Return the state carried into the first timestep.

        Args:
            batch (int): The number of sequences that run in parallel.

        Returns:
            The initial `ReservoirState`.
        """
        return ReservoirState(vector=None)

    def inject(
        self, x_t: np.ndarray, state: ReservoirState
    ) -> tuple[np.ndarray | None, np.ndarray]:
        r"""Turn the input of this timestep into the arguments of the circuit call.

        Args:
            x_t (np.ndarray): The input of this timestep, of shape `(B, F)`.
            state (ReservoirState): The state carried over from the previous step.

        Returns:
            initial_state: The state to evaluate the circuit from, or `None` to start
                from the start state.
            gate_inputs: The values to pass to the gates of the circuit.
        """
        return state.vector, x_t

    def advance(
        self, x_t: np.ndarray, evolved: np.ndarray, state: ReservoirState
    ) -> ReservoirState:
        """Build the state for the next timestep from the result of this step.

        Args:
            x_t (np.ndarray): The input of this timestep, of shape `(B, F)`.
            evolved (np.ndarray): The statevector that the circuit produced.
            state (ReservoirState): The state that went into this step.

        Returns:
            The state for the next timestep.
        """
        evolved = np.asarray(evolved, dtype=np.complex128)
        if self.reset is None:
            reset = np.zeros(evolved.shape[1], dtype=np.complex128)
            reset[0] = 1.0
        else:
            reset = np.asarray(self.reset, dtype=np.complex128).reshape(-1)
        mixed = self.alpha * evolved + (1.0 - self.alpha) * reset[None, :]
        norms = np.sqrt(np.sum(np.abs(mixed) ** 2, axis=1, keepdims=True))
        # Guard the degenerate case where the mix cancels to ~0.
        norms = np.where(norms < 1e-12, 1.0, norms)
        return ReservoirState(vector=mixed / norms)
