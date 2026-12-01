r"""The reservoir driver: run a frozen circuit over input sequences and return its
statevectors or its features. This is the forward pass that produces the features
a classical readout learns on.

[`measure_reservoir()`][eigenkit.reservoir.measure_reservoir] returns the features
together with a [`RunRecord`][eigenkit.reservoir.RunRecord] of how they were
obtained, and [`run_reservoir()`][eigenkit.reservoir.run_reservoir] returns the
statevectors.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, fields, is_dataclass, replace

import numpy as np

from .._deprecation import _PACKAGE
from ..core.backends._sampling import expectations_from_counts, plan_measurements
from ..core.blocks import _UNIT_NORM_TOLERANCE, _relocate_parameter
from ..core.circuit import Circuit
from ..core.ir import CircuitSpec, Gate, _array_to_data, collect_input_dependencies
from .features import _density_expectations, expectation_features
from .policies import Carry, ReservoirState, Rolling
from .weak import WeakReadout


@dataclass(frozen=True)
class RunRecord:
    """How a set of reservoir features was obtained.

    Attributes:
        provider: The name of the provider that ran the circuits.
        shots: The number of shots of each circuit, or `None` for exact values.
        seeds: The `(field name, value)` pairs of the provider configuration's
            fields whose name starts with `seed`. `seed_simulator` repeats a whole
            program run from a freshly built provider, not one call alone. `None`
            means unseeded. An empty tuple means the provider configuration has
            no seed option; Braket does not expose a sampling seed.
        qubit_order: How to read `bases` and measured bitstrings. It is always
            `"qubit 0 first"`.
        circuits: The number of circuits that were run.
        bases: One string for each measurement group, with one letter (`X`, `Y`,
            `Z` or `I`) per qubit, qubit 0 first. It is empty for exact values.
        seconds: The wall time of the run.
    """

    provider: str
    shots: int | None
    seeds: tuple[tuple[str, int | None], ...]
    qubit_order: str
    circuits: int
    bases: tuple[str, ...]
    seconds: float


def provider_shots(provider) -> int | None:
    """Return the configured shots, or `None` for exact values.

    Args:
        provider (Provider): The provider whose configuration to read.
    """
    return getattr(getattr(provider, "config", None), "shots", None) or None


def _without_transpiler(config) -> bool:
    """Whether `config` is Aer's without a device, whose `seed_transpiler` is unused."""
    return hasattr(config, "method") and getattr(config, "backend_instance", 0) is None


def with_transpiler_seed(provider, random_state):
    """Use `random_state` as the transpiler seed when none is configured.

    Args:
        provider (Provider): The provider to reuse, or rebuild with the seed.
        random_state (int | None): The fallback seed; `None` leaves it unset.
    """
    config = getattr(provider, "config", None)
    if (
        random_state is None
        or getattr(config, "seed_transpiler", 0) is not None
        or _without_transpiler(config)
    ):
        return provider
    return replace(config, seed_transpiler=random_state).make_backend()


def make_run_record(
    provider, circuits: int, bases: tuple[str, ...], seconds: float
) -> RunRecord:
    """Describe how a reservoir's features were obtained.

    Args:
        provider (Provider): The provider that ran the circuits.
        circuits (int): The total number of circuits evaluated.
        bases (tuple[str, ...]): The measurement groups, qubit 0 first.
        seconds (float): The elapsed wall time of the run.
    """
    config = getattr(provider, "config", None)
    seeds = tuple(
        (f.name, getattr(config, f.name))
        for f in (fields(config) if is_dataclass(config) else ())
        if f.name.startswith("seed")
        and not (f.name == "seed_transpiler" and _without_transpiler(config))
    )
    return RunRecord(
        provider=provider.name,
        shots=provider_shots(provider),
        seeds=seeds,
        qubit_order="qubit 0 first",
        circuits=circuits,
        bases=bases,
        seconds=seconds,
    )


def _noisy(provider) -> bool:
    """Whether the configuration of `provider` sets a `Noise`."""
    return getattr(getattr(provider, "config", None), "noise", None) is not None


def _gives_statevector(circuit) -> bool:
    """Whether `circuit` gives a statevector: it has `statevector()` and no noise, and
    it is not PennyLane's `default.mixed`, whose `statevector()` is a density matrix."""
    config = getattr(circuit.provider, "config", None)
    return (
        getattr(circuit.compiled, "statevector", None) is not None
        and not _noisy(circuit.provider)
        and getattr(config, "device_name", None) != "default.mixed"
    )


def _lacks_statevector(circuit, policy) -> bool:
    """Whether `policy` carries a statevector, as `LeakyCarry` does, that `circuit`
    does not give; `circuit` is `None` for a provider with shots."""
    if isinstance(policy, Rolling) or hasattr(policy, "expand_inputs"):
        return False
    return circuit is None or not _gives_statevector(circuit)


def _carried_state(circuit, policy) -> str | None:
    """The state that `policy` carries in one pass on `circuit`, or `None` to replay.

    Only `Rolling(window=None)` without shots carries one: a `"statevector"` without
    input reset or noise, and otherwise a `"density_matrix"`, if the provider gives it.
    """
    if (
        not isinstance(policy, Rolling)
        or policy.window is not None
        or provider_shots(circuit.provider) is not None
    ):
        return None
    if not policy.input_reset and _gives_statevector(circuit):
        return "statevector"
    if hasattr(circuit.compiled, "density_matrix"):
        return "density_matrix"
    return None


def _spec_cost(spec: CircuitSpec) -> tuple[int, int, int]:
    """The qubits, two-qubit gates and depth of `spec`."""
    level = [0] * spec.n_qubits
    for gate in spec.gates:
        top = 1 + max(level[q] for q in gate.qubits)
        for q in gate.qubits:
            level[q] = top
    two_qubit = sum(len(gate.qubits) >= 2 for gate in spec.gates)
    return spec.n_qubits, two_qubit, max(level, default=0)


def _require_n_inputs(got: int, circuit, *, timestep: int | None = None) -> None:
    expected = circuit.spec.n_inputs
    if got != expected:
        where = "" if timestep is None else f" at timestep {timestep}"
        raise ValueError(
            f"policy produced inputs with {got} feature(s){where} but the "
            f"circuit expects n_inputs={expected}: it must encode the {got} "
            f"value(s) of each step."
        )


def _sequences_3d(sequences) -> np.ndarray:
    sequences = np.asarray(sequences, dtype=np.float64)
    if sequences.ndim != 3:
        raise ValueError(f"sequences must be 3-D (B, T, F), got ndim={sequences.ndim}")
    return sequences


def _stateless_rows(circuit, expand, sequences: np.ndarray, skip: int = 0) -> np.ndarray:
    inputs = np.asarray(expand(sequences), dtype=np.float64)[:, skip:]
    _require_n_inputs(inputs.shape[-1], circuit)
    return inputs.reshape(-1, inputs.shape[-1])


def _with_history(
    sequences: np.ndarray, state: ReservoirState | None
) -> tuple[np.ndarray, int]:
    """Put the history of `state` before `sequences`; return them with its length."""
    history = None if state is None else state.history
    if history is None:
        return sequences, 0
    history = np.asarray(history, dtype=np.float64)
    if history.ndim != 3 or history.shape[::2] != sequences.shape[::2]:
        raise ValueError(
            f"state.history must have shape (B, c, F) = ({sequences.shape[0]}, c, "
            f"{sequences.shape[2]}), got {history.shape}"
        )
    return np.concatenate([history, sequences], axis=1), history.shape[1]


def _reads_input(gate: Gate) -> bool:
    return any(collect_input_dependencies(p) for p in gate.params)


def _input_qubits(spec: CircuitSpec) -> list[int]:
    """The qubits that a gate reading an input acts on, in increasing order."""
    return sorted({q for gate in spec.gates if _reads_input(gate) for q in gate.qubits})


def _resettable_qubits(spec: CircuitSpec) -> list[int]:
    """The input qubits of `spec`, for an `input_reset` that must leave a hidden one."""
    input_qubits = _input_qubits(spec)
    if not input_qubits:
        raise ValueError("input_reset needs a gate that reads an input, and none does")
    if len(input_qubits) == spec.n_qubits:
        raise ValueError(
            f"input_reset=True, the default, needs at least one hidden qubit, but the "
            f"inputs are written on all {spec.n_qubits} qubits. Use a reservoir block "
            f"wider than the encoding, so that some qubits read no input, or "
            f"input_reset=False."
        )
    return input_qubits


def _hidden_qubits(spec: CircuitSpec) -> list[int]:
    """The qubits that no gate reading an input acts on, in increasing order."""
    inputs = set(_input_qubits(spec))
    return [q for q in range(spec.n_qubits) if q not in inputs]


def _start_gates(spec: CircuitSpec, start_state) -> tuple[Gate, ...]:
    """The gates that prepare `start_state` on the hidden qubits of `spec`."""
    hidden = _hidden_qubits(spec)
    if isinstance(start_state, str):
        if start_state == "zero":
            return ()
        if start_state == "plus":
            return tuple(Gate(name="H", qubits=(q,)) for q in hidden)
        raise ValueError(
            f"start_state must be 'zero', 'plus' or an array of amplitudes, "
            f"got {start_state!r}"
        )
    amplitudes = np.asarray(start_state, dtype=np.complex128).reshape(-1)
    if len(amplitudes) != 2 ** len(hidden):
        raise ValueError(
            f"start_state has {len(amplitudes)} amplitude(s), but the "
            f"{len(hidden)} hidden qubit(s) of the circuit need {2 ** len(hidden)}"
        )
    norm = np.linalg.norm(amplitudes)
    if not abs(norm - 1.0) <= _UNIT_NORM_TOLERANCE:
        raise ValueError(f"start_state must have norm 1, got {norm!r}")
    if not hidden:
        return ()
    return (
        Gate(
            name="AmplitudeEncoding",
            qubits=tuple(hidden),
            data=(_array_to_data(amplitudes),),
        ),
    )


def _prepend(spec: CircuitSpec, gates: tuple[Gate, ...]) -> CircuitSpec:
    return replace(spec, gates=gates + spec.gates) if gates else spec


def _started(circuit, start: tuple[Gate, ...]):
    """`circuit` with the gates `start` in front of it."""
    if not start:
        return circuit
    return Circuit(_prepend(circuit.spec, start), circuit.observables, circuit.provider)


def _runs_reset(provider) -> bool:
    """Whether `provider` runs a `Reset`, which `"rolling"` then uses for its input reset."""
    return "Reset" in provider.capabilities.supported_gates


def _resets_by_channel(provider) -> bool:
    """Whether `provider` resets the ancillas of a weak readout with a `Channel`: it
    runs a `Channel` but no `Reset`."""
    gates = provider.capabilities.supported_gates
    return "Reset" not in gates and "Channel" in gates


#: The Kraus operators of a reset to |0>: |0><0| and |0><1|.
_RESET_KRAUS = (((1.0, 0.0), (0.0, 0.0)), ((0.0, 1.0), (0.0, 0.0)))


def _split(spec: CircuitSpec, virtual_nodes: int) -> int:
    """The index after the last gate that reads an input, checked for `virtual_nodes`."""
    split = 1 + max(
        (i for i, gate in enumerate(spec.gates) if _reads_input(gate)), default=-1
    )
    if virtual_nodes > 1 and not 0 < split < len(spec.gates):
        raise ValueError(
            "virtual_nodes above 1 needs a gate that reads an input and a gate "
            "after the last one that does"
        )
    return split


def _window_spec(
    spec: CircuitSpec,
    length: int,
    input_reset: bool,
    virtual_nodes: int = 1,
    node: int | None = None,
    reset: bool = False,
    ancillas: tuple[int, ...] = (),
    ancilla_channel: bool = False,
) -> CircuitSpec:
    """Repeat the step circuit `spec` for `length` inputs, oldest first.

    Copy `k` reads the inputs `k*F` to `k*F + F - 1` and shares the weights. With
    `input_reset`, every copy but the newest writes its input on fresh qubits
    numbered after the logical ones, or, with `reset`, a `Reset` of the input qubits
    comes before every copy but the oldest. The qubits `ancillas` (those of a weak
    readout) are treated like the input qubits, whatever `input_reset` is, except
    that with `ancilla_channel` (and no `reset`) they are reset by a `Channel` with
    the Kraus operators of a reset before every copy but the oldest, and so need no
    fresh qubits.

    With `virtual_nodes`, the gates after the last gate that reads an input are
    applied `virtual_nodes` times in every copy but the newest, and `node` times in
    the newest (`virtual_nodes` when `node` is `None`).
    """
    n_inputs = spec.n_inputs
    by_channel = list(ancillas) if ancilla_channel and not reset else []
    input_qubits = (_resettable_qubits(spec) if input_reset else []) + [
        q for q in ancillas if q not in by_channel
    ]
    split = _split(spec, virtual_nodes)
    node = virtual_nodes if node is None else node
    m = len(input_qubits)
    gates = []
    for k in range(length):
        if reset and k > 0:
            gates.extend(Gate(name="Reset", qubits=(q,)) for q in input_qubits)
        if k > 0:
            gates.extend(
                Gate(name="Channel", qubits=(q,), data=_RESET_KRAUS) for q in by_channel
            )
        fresh = (
            {q: spec.n_qubits + k * m + j for j, q in enumerate(input_qubits)}
            if k < length - 1 and not reset
            else {}
        )
        repeats = virtual_nodes if k < length - 1 else node
        for gate in spec.gates[:split] + spec.gates[split:] * repeats:
            gates.append(
                replace(
                    gate,
                    qubits=tuple(fresh.get(q, q) for q in gate.qubits),
                    params=tuple(
                        _relocate_parameter(p, 0, k * n_inputs) for p in gate.params
                    ),
                )
            )
    return CircuitSpec(
        n_qubits=spec.n_qubits + (0 if reset else (length - 1) * m),
        n_weights=spec.n_weights,
        n_inputs=length * n_inputs,
        gates=tuple(gates),
        input_maps=spec.input_maps * length,
    )


def _density(circuit, spec: CircuitSpec) -> bool:
    """Whether the provider of `circuit` simulates `spec` on a density matrix."""
    config = getattr(circuit.provider, "config", None)
    # A provider with both states (NumPy) runs a Reset, a Channel or noise on the
    # density matrix.
    mixed = hasattr(circuit.compiled, "density_matrix") and (
        _noisy(circuit.provider)
        or any(gate.name in ("Reset", "Channel") for gate in spec.gates)
    )
    return (
        mixed
        or getattr(config, "method", None) == "density_matrix"
        or getattr(config, "local_backend", None) == "braket_dm"
        or getattr(config, "device_name", None) == "default.mixed"
    )


def _replay_width(
    circuit,
    policy: Rolling,
    longest: int,
    start: tuple[Gate, ...] = (),
    ancillas: tuple[int, ...] = (),
) -> CircuitSpec:
    """The widest circuit of the replay over windows of up to `longest` inputs, with
    `start` first; raise if it has more qubits than the provider of `circuit` allows."""
    reset = policy.input_reset and _runs_reset(circuit.provider)
    largest = _prepend(
        _window_spec(
            circuit.spec,
            longest,
            policy.input_reset,
            policy.virtual_nodes,
            reset=reset,
            ancillas=ancillas,
            ancilla_channel=_resets_by_channel(circuit.provider),
        ),
        start,
    )
    width = largest.n_qubits
    # Bound fresh-qubit simulation before compiling any of the window circuits.
    config = getattr(circuit.provider, "config", None)
    device = getattr(config, "backend_instance", None)
    method = getattr(config, "method", None)
    density = _density(circuit, largest)
    # 4**n density entries or 2**n amplitudes: at most 256 MiB for one state.
    simulation_limit = _DENSITY_QUBITS if density else 24
    if method == "matrix_product_state":  # Aer's own limit for this method
        simulation_limit = 63
    limit = (
        circuit.provider.capabilities.max_qubits
        or getattr(device, "num_qubits", None)
        or simulation_limit
    )
    if "fake" in type(device).__module__.lower():
        limit = min(limit, simulation_limit)
    if limit is None or width <= limit:
        return largest
    name = circuit.provider.name
    # With window=None the fresh qubits of the older inputs make a step circuit that
    # fits too wide, and the ways out are those of the replay.
    if (
        density
        and limit == _DENSITY_QUBITS
        and (policy.window is not None or circuit.spec.n_qubits > limit)
    ):
        what = (
            "Rolling(window=None)"
            if policy.window is None
            else f"rolling window={longest} with input_reset={policy.input_reset}"
        )
        raise ValueError(
            f"{what} requires {width} qubits on a density matrix on {name!r}, and "
            f"the limit for a density matrix is {limit} qubits. Use fewer qubits, or "
            f"a statevector: input_reset=False without noise on 'numpy', or a "
            f"simulator that writes the older inputs on fresh qubits, such as "
            f"QiskitAerConfig()."
        )
    if policy.window is None:
        on = " on a density matrix" if density else ""
        noise = ", with the same Noise" if _noisy(circuit.provider) else ""
        raise ValueError(
            f"Rolling(window=None) replays every input so far at every step on "
            f"{name!r}: {longest} inputs with input_reset={policy.input_reset} "
            f"require {width} qubits{on}, and the limit is {limit}. Use a finite "
            f"window, a provider that carries the state ('numpy' or "
            f"QiskitAerConfig(method='density_matrix'){noise}), or input_reset=False."
        )
    raise ValueError(
        f"rolling window={longest} with input_reset={policy.input_reset} "
        f"requires {width} qubits; the limit for {name!r} "
        f"is {limit}. Reduce the window or the number of input qubits."
    )


def _warn_replay(circuit, policy: Rolling, largest: CircuitSpec, n_circuits: int) -> None:
    """Warn that `window=None` runs `n_circuits` circuits, up to `largest`, one per step."""
    if provider_shots(circuit.provider) is not None:
        reason = "it measures with shots"
    elif _density(circuit, largest):
        reason = "eigenkit cannot start a circuit on it from a carried density matrix"
    elif policy.input_reset or _noisy(circuit.provider):
        reason = "the input reset or the noise needs a density matrix, which it lacks"
    else:
        reason = "it gives no statevector or density matrix"
    per = "step" if policy.virtual_nodes == 1 else "step and virtual node"
    warnings.warn(
        f"Rolling(window=None) cannot carry the state on {circuit.provider.name!r} "
        f"({reason}), so each step runs one circuit over every input so far: "
        f"{n_circuits} circuits, one per {per}, the largest on {largest.n_qubits} "
        f"qubits with depth {_spec_cost(largest)[2]}. A finite window bounds them.",
        skip_file_prefixes=(_PACKAGE,),  # the caller's code, not eigenkit's
    )


def _rolling_jobs(
    circuit,
    policy: Rolling,
    full: np.ndarray,
    c: int,
    start: tuple[Gate, ...] = (),
    ancillas: tuple[int, ...] = (),
):
    """Group the steps by window length and node: `(circuit, rows, steps, node)`.

    The jobs run from the shortest window to the longest, and from node `1` to the
    last node. The gates `start` come first in every circuit. The width is checked
    before the first job is built, and `window=None` warns there. `ancillas` are
    reset (by a `Reset`, or by a `Channel` on a provider without one) or fresh
    between the copies of the step, as `_window_spec` says.
    """
    B, _, F = full.shape
    _require_n_inputs(F, circuit)
    window = policy.window or full.shape[1]  # None: every input so far
    lengths = [min(window, c + t + 1) for t in range(full.shape[1] - c)]
    if not lengths:
        return
    largest = _replay_width(circuit, policy, max(lengths), start, ancillas)
    reset = policy.input_reset and _runs_reset(circuit.provider)
    if policy.window is None:
        _warn_replay(circuit, policy, largest, len(set(lengths)) * policy.virtual_nodes)
    for length in sorted(set(lengths)):
        steps = [t for t, n in enumerate(lengths) if n == length]
        rows = np.stack(
            [full[:, c + t - length + 1 : c + t + 1].reshape(B, -1) for t in steps],
            axis=1,
        ).reshape(B * len(steps), -1)
        for node in range(1, policy.virtual_nodes + 1):
            window = _window_spec(
                circuit.spec,
                length,
                policy.input_reset,
                policy.virtual_nodes,
                node,
                reset,
                ancillas,
                _resets_by_channel(circuit.provider),
            )
            yield (
                Circuit(_prepend(window, start), circuit.observables, circuit.provider),
                rows,
                steps,
                node,
            )


_STATEVECTOR_BATCH = 2**22  # state entries per batch, which bounds the memory of a call
_DENSITY_QUBITS = 12  # the widest density matrix simulated: 4**12 entries, 256 MiB


def _exact_values(circuit, weights, rows: np.ndarray) -> np.ndarray:
    """The values of `circuit` on `rows`, in calls of at most `2**22` state entries."""
    base = 4 if _density(circuit, circuit.spec) else 2
    chunk = max(1, _STATEVECTOR_BATCH // base**circuit.spec.n_qubits)
    return np.concatenate(
        [
            np.asarray(circuit(weights, rows[i : i + chunk]), dtype=np.float64)
            for i in range(0, len(rows), chunk)
        ]
    )


def run_reservoir(
    circuit, policy, sequences, weights, state=None, start_state="zero"
) -> np.ndarray:
    r"""Evolve `circuit` over `sequences` under `policy`, with frozen `weights`.

    It returns statevectors, so the feature extractors can read expectation,
    probability or amplitude features from one run without evolving the circuit
    again. [`measure_reservoir()`][eigenkit.reservoir.measure_reservoir] runs the
    reservoirs that need shots, noise, a window or an input reset.

    Args:
        circuit (Circuit): The reservoir circuit, run with frozen weights.
        policy (Policy): [`Stateless`][eigenkit.reservoir.Stateless],
            [`Rolling`][eigenkit.reservoir.Rolling] with `window=None`,
            `input_reset=False` and one virtual node, which carries the
            statevector, or any
            [`ReservoirPolicy`][eigenkit.reservoir.ReservoirPolicy].
        sequences (np.ndarray): The inputs, of shape `(B, T, F)`: `B` independent
            series of `T` timesteps with `F` features each.
        weights (np.ndarray): The frozen 1-D weights of the reservoir, shared by
            every series.
        state (ReservoirState | None): Continues an earlier series, and the result
            covers `sequences` only. A policy that carries the state starts from
            `vector`: from a trajectory `traj`, that is
            `ReservoirState(vector=traj[:, -1])` for `Rolling`, and
            `policy.advance(sequences[:, -1], traj[:, -1], policy.initial(B))` for
            another `ReservoirPolicy`, because the trajectory holds each state
            before the policy mixes it. `Stateless` reads `history`, the inputs
            before the series, of shape `(B, c, F)`. `None` starts a new series.
            Default: `None`.
        start_state (str | np.ndarray): The state of the hidden qubits, those that no
            gate reading an input acts on, at each step with no state to continue
            from: `"zero"` for \(|0 \cdots 0\rangle\), `"plus"` for
            \(|+ \cdots +\rangle\), made by `H` gates, which carry a `Noise` like any
            one-qubit gate, or the \(2^h\) amplitudes of a normalised state, for which the
            provider must support `AmplitudeEncoding`. A `state` with a vector takes
            precedence. Default: `"zero"`.

    Returns:
        The trajectory of statevectors, of shape `(B, T, 2**n)`.

    Raises:
        ValueError: If `sequences` is not 3-D, `state.history` does not fit
            `sequences`, `start_state` is not `"zero"`, `"plus"` or a normalised
            state of the hidden qubits, or `policy` is a `Rolling` with a finite
            window, an input reset, several virtual nodes or a `state.history`.
            `measure_reservoir` runs those.
        NotImplementedError: If the provider gives no statevector, for example
            because of noise. `measure_reservoir` runs it.
    """
    sequences = _sequences_3d(sequences)
    weights = np.asarray(weights, dtype=np.float64)
    B, T, _ = sequences.shape
    rolling = isinstance(policy, Rolling)
    if rolling and (
        policy.window is not None or policy.input_reset or policy.virtual_nodes != 1
    ):
        raise ValueError(
            f"run_reservoir returns statevectors, so it runs Rolling only with "
            f"window=None, input_reset=False and virtual_nodes=1, got {policy}. "
            f"Use measure_reservoir, which runs every Rolling."
        )
    if rolling and state is not None and state.history is not None:
        raise ValueError(
            "run_reservoir continues Rolling from state.vector. Use measure_reservoir "
            "to continue it from state.history."
        )
    if not _gives_statevector(circuit):
        why = (
            "has noise, so its state is a density matrix"
            if _noisy(circuit.provider)
            else "gives no statevector"
        )
        raise NotImplementedError(
            f"provider {circuit.provider.name!r} {why}, and run_reservoir returns "
            f"statevectors. Use measure_reservoir."
        )
    if rolling:  # the statevectors of the one pass
        vector = None if state is None else state.vector
        traj, _ = _carry_reservoir(
            circuit, sequences, weights, vector, start_state, read=lambda s: s
        )
        return traj

    started = _started(circuit, _start_gates(circuit.spec, start_state))
    expand = getattr(policy, "expand_inputs", None)
    if expand is not None:
        # Stateless / parallel: one batched sweep over all B*T samples.
        full, c = _with_history(sequences, state)
        flat = _stateless_rows(circuit, expand, full, c)
        states = started.statevector(weights, flat)  # (B*T, 2**n)
        return states.reshape(B, T, -1)

    # Sequential: fold over time, carrying quantum state.
    state = policy.initial(batch=B) if state is None else state
    first = started if state.vector is None else circuit
    traj = []
    for t in range(T):
        x_t = sequences[:, t, :]
        init, inputs = policy.inject(x_t, state)
        inputs = np.asarray(inputs, dtype=np.float64)
        _require_n_inputs(inputs.shape[-1], circuit, timestep=t)
        step = first if t == 0 else circuit
        evolved = step.statevector(weights, inputs, initial_state=init)  # (B, 2**n)
        traj.append(evolved)
        state = policy.advance(x_t, evolved, state)
    return np.stack(traj, axis=1)  # (B, T, 2**n)


def _reset_qubits(rho: np.ndarray, qubits: list[int]) -> np.ndarray:
    r"""Trace out `qubits` of the density matrices `rho` and put them back in
    \(|0\rangle\).

    `rho` has shape `(B, 2**n, 2**n)`, with qubit 0 as the most significant bit.
    """
    B, dim, _ = rho.shape
    n = dim.bit_length() - 1
    tensor = rho.reshape(B, *([2] * (2 * n)))
    for q in qubits:
        rows, cols = 1 + q, 1 + n + q
        zero = [slice(None)] * tensor.ndim
        zero[rows] = zero[cols] = 0
        one = list(zero)
        one[rows] = one[cols] = 1
        reset = np.zeros_like(tensor)
        reset[tuple(zero)] = tensor[tuple(zero)] + tensor[tuple(one)]
        tensor = reset
    return tensor.reshape(B, dim, dim)


def _check_carry_width(circuit, density: bool) -> None:
    """Raise if the one pass carries a density matrix wider than the limit."""
    n = circuit.spec.n_qubits
    if density and n > _DENSITY_QUBITS:
        raise ValueError(
            f"Rolling(window=None) carries a density matrix of {n} qubits on "
            f"{circuit.provider.name!r}, {16 * 4**n / 2**30:g} GiB for each sequence, "
            f"and the limit is {_DENSITY_QUBITS} qubits. Use fewer qubits, or "
            f"input_reset=False without noise on a provider with a statevector, such "
            f"as 'numpy'."
        )


def _carry_reservoir(
    circuit,
    sequences,
    weights,
    initial=None,
    start_state="zero",
    input_reset=False,
    virtual_nodes=1,
    read=None,
    density=False,
    act=None,
) -> tuple[np.ndarray, ReservoirState]:
    """Run `Rolling(window=None)` in one pass; return its features and last state.

    The state, a statevector or with `density` a density matrix, starts from
    `initial` (one per sequence) or else from `start_state`. Each step applies the
    step circuit, then `virtual_nodes - 1` times its gates after the last
    input-reading gate, with `read(states)` (by default the observables) after each
    and then `act(states)`, which returns the states that go on (a readout's
    back-action), and then resets the input qubits. The sequences run in chunks of at most `2**22`
    state entries, so the whole batch is held only in its last states.
    """
    _require_n_inputs(sequences.shape[-1], circuit)
    spec = circuit.spec
    _check_carry_width(circuit, density)
    reset = _resettable_qubits(spec) if input_reset else []
    after = None
    if virtual_nodes > 1:  # the gates after the last input gate, given the inputs
        gates = spec.gates[_split(spec, virtual_nodes) :]
        after = Circuit(replace(spec, gates=gates), circuit.observables, circuit.provider)
    given = read

    def read_step(states, step):
        """The features of `states`, which `step` gave: `read`, or else the
        observables, measured as the provider of `step` measures them (a device
        adds its readout errors)."""
        if given is not None:
            return given(states)
        if density:
            measured = getattr(step.compiled, "density_features", None)
            if measured is not None:
                return measured(states)
            return _density_expectations(states, circuit.observables)
        return expectation_features(states[:, None], circuit.observables)[:, 0]

    started = _started(circuit, _start_gates(spec, start_state))
    B, T, _ = sequences.shape
    if initial is not None and len(initial) != B:
        raise ValueError(
            f"state.vector holds {len(initial)} states, one for each of the {B} sequences"
        )
    dim = 2**spec.n_qubits
    chunk = max(1, _STATEVECTOR_BATCH // (dim * dim if density else dim))
    features = end = None
    for i in range(0, B, chunk):
        state = None if initial is None else initial[i : i + chunk]
        columns = []
        for t in range(T):
            for node in range(virtual_nodes):
                step = after if node else started if state is None else circuit
                evolve = step.density_matrix if density else step.statevector
                state = evolve(weights, sequences[i : i + chunk, t], initial_state=state)
                columns.append(read_step(state, step))
                if act is not None:
                    state = act(state)
            if reset:
                state = _reset_qubits(state, reset)
        part = np.stack(columns, axis=1).reshape(len(state), T, -1)
        if end is None:  # filled in place, so the batch is never held twice
            features = np.empty((B, *part.shape[1:]), dtype=part.dtype)
            end = np.empty((B, *state.shape[1:]), dtype=state.dtype)
        features[i : i + chunk] = part
        end[i : i + chunk] = state
    return features, ReservoirState(vector=end)


def _weak_policy(policy) -> None:
    """Raise unless `policy` suits a weak readout on either route."""
    if not isinstance(policy, Rolling):
        raise ValueError(f"a WeakReadout runs with Rolling; got {policy!r}")
    if policy.virtual_nodes != 1:
        raise ValueError(
            f"a WeakReadout reads once per step; got virtual_nodes={policy.virtual_nodes}"
        )
    if not policy.input_reset:
        raise ValueError(
            "a WeakReadout resets the input qubit before it writes each input; use "
            "Rolling(input_reset=True), or input_reset=True in the estimators"
        )


def _kraus_requirements(circuit, policy) -> None:
    """Raise unless the Kraus route can run: on the carried density matrix."""
    if policy.window is not None:
        raise ValueError(
            "the Kraus route of a WeakReadout reads the state that "
            f"Rolling(window=None) carries from step to step; got {policy!r}. "
            "route='ancilla' (or 'auto') replays the window with ancillas."
        )
    if provider_shots(circuit.provider) is not None:
        raise ValueError(
            "the Kraus route of a WeakReadout gives exact click rates and needs a "
            "provider without shots; route='ancilla' (or 'auto') samples the "
            "ancillas, and shot_noise() adds the noise of shots to exact rates"
        )
    if not hasattr(circuit.compiled, "density_matrix"):
        raise ValueError(
            f"the Kraus route of a WeakReadout runs on the density matrix, which "
            f"provider {circuit.provider.name!r} does not give. Use 'numpy', "
            "QiskitAerConfig(method='density_matrix') or "
            "PennyLaneConfig(device_name='default.mixed'), or route='ancilla'."
        )


def _weak_replay(circuit, policy, weak, sequences, weights, state, start_state):
    """The ancilla route of a weak readout, replayed: each step is one circuit per
    basis over the inputs of its window, the ancillas of the older copies reset (or
    fresh), and the click rates read from the ancillas of the newest copy, exactly
    or from counts."""
    weak._check_ancilla_route()
    if not (isinstance(start_state, str) and start_state == "zero"):
        raise ValueError(
            "the ancilla route of a WeakReadout starts from start_state='zero'; "
            f"got {start_state!r}"
        )
    if state is not None and state.vector is not None:
        raise ValueError(
            "the ancilla route of a WeakReadout replays the inputs of each window "
            "here (a finite window, shots, or a provider without a carried density "
            "matrix); pass the inputs before the series in state.history"
        )
    B, T, _ = sequences.shape
    full, c = _with_history(sequences, state)
    n = circuit.spec.n_qubits
    weak.n_features(n)  # checks the read qubits and the order first
    ancillas = tuple(range(n, n + len(weak.read_qubits(n))))
    observables = weak.ancilla_observables(n)
    start = time.perf_counter()
    parts, bases, circuits = [], (), 0
    for basis in weak.measurement_bases:
        wide = weak.ancilla_circuit(circuit, basis)
        wide = Circuit(wide.spec, observables, circuit.provider)
        jobs = _rolling_jobs(wide, policy, full, c, (), ancillas)
        z, groups, k = _run_jobs(wide, jobs, weights, B, T, len(observables), 1)
        parts.append(weak.click_rates(z, n))
        bases, circuits = bases + groups, circuits + k
    record = make_run_record(
        circuit.provider, circuits, bases, time.perf_counter() - start
    )
    window = policy.window or full.shape[1] + 1
    end = ReservoirState(history=full[:, max(0, full.shape[1] - window + 1) :].copy())
    return np.concatenate(parts, axis=-1), record, end


def _carry_weak(circuit, weak, sequences, weights, initial, start_state, input_reset):
    """Run a weak readout: one carried run per measurement basis.

    `initial`, when set, holds one density matrix per sequence and basis, of shape
    `(B, n_bases, 2**n, 2**n)`, and so does the state returned.
    """
    n_bases = len(weak.measurement_bases)
    weak.n_features(circuit.spec.n_qubits)  # checks the read qubits and the order first
    if initial is not None and (np.ndim(initial) != 4 or initial.shape[1] != n_bases):
        raise ValueError(
            f"state.vector of a WeakReadout holds one density matrix per sequence and "
            f"measurement basis, of shape (B, {n_bases}, 2**n, 2**n); got shape "
            f"{np.shape(initial)}"
        )
    if weak.route == "ancilla":
        return _carry_weak_ancilla(
            circuit, weak, sequences, weights, initial, start_state, input_reset
        )
    parts, ends = [], []
    for k, basis in enumerate(weak.measurement_bases):
        values, end = _carry_reservoir(
            circuit,
            sequences,
            weights,
            None if initial is None else initial[:, k],
            start_state,
            input_reset,
            1,
            read=lambda rho, b=basis: weak.read(rho, b),
            density=True,
            act=lambda rho, b=basis: weak.back_act(rho, b),
        )
        parts.append(values)
        ends.append(end.vector)
    return np.concatenate(parts, axis=-1), ReservoirState(vector=np.stack(ends, axis=1))


def _carry_weak_ancilla(
    circuit, weak, sequences, weights, initial, start_state, input_reset
):
    """`_carry_weak` on the ancilla route: each basis runs `weak.ancilla_circuit`,
    reads the click rates from the ancillas and resets them after every step.

    The state passed in and out is the one without the ancillas, as on the Kraus
    route: they are in |0> between steps, so they are added and dropped as |0>.
    """
    weak._check_ancilla_route()
    if not (isinstance(start_state, str) and start_state == "zero"):
        raise ValueError(
            "the ancilla route of a WeakReadout starts from start_state='zero'; "
            f"got {start_state!r}"
        )
    n = circuit.spec.n_qubits
    m = len(weak.read_qubits(n))
    ancillas = list(range(n, n + m))
    zero = np.zeros((2**m, 2**m), dtype=np.complex128)
    zero[0, 0] = 1.0
    parts, ends = [], []
    for k, basis in enumerate(weak.measurement_bases):
        start = None
        if initial is not None:
            start = np.einsum("bij,kl->bikjl", initial[:, k], zero).reshape(
                len(initial), 2 ** (n + m), 2 ** (n + m)
            )
        values, end = _carry_reservoir(
            weak.ancilla_circuit(circuit, basis),
            sequences,
            weights,
            start,
            start_state,
            input_reset,
            1,
            read=lambda rho: weak.read_ancillas(rho, n),
            density=True,
            act=lambda rho: _reset_qubits(rho, ancillas),
        )
        parts.append(values)
        wide = end.vector.reshape(-1, 2**n, 2**m, 2**n, 2**m)
        ends.append(wide[:, :, 0, :, 0])
    return np.concatenate(parts, axis=-1), ReservoirState(vector=np.stack(ends, axis=1))


def measure_reservoir(
    circuit, policy, sequences, weights, state=None, start_state="zero", features=None
) -> tuple[np.ndarray, RunRecord]:
    r"""Run a reservoir and return its features, the values of `circuit.observables`.

    With `features=WeakReadout(...)`, the features are instead the click rates of a
    weak readout, which reads the state at every step and acts back on it; see
    [`WeakReadout`][eigenkit.reservoir.WeakReadout].

    The function picks how to run [`Rolling`][eigenkit.reservoir.Rolling]: one pass
    that carries the state from step to step, or one circuit per step over the inputs
    of its window; the policy's page gives the rules. With `shots` in the provider's
    configuration the features come from counts, and every circuit runs once for
    every measurement group, so a run costs \(B \cdot T \cdot \mathrm{groups}\)
    provider jobs for every virtual node. Without shots the values are exact.

    Args:
        circuit (Circuit): The reservoir circuit, with the observables to measure.
        policy (Policy): [`Rolling`][eigenkit.reservoir.Rolling], or a policy with
            an `expand_inputs` method.
        sequences (np.ndarray): The inputs, of shape `(B, T, F)`.
        weights (np.ndarray): The frozen weights of the reservoir.
        state (ReservoirState | None): Continues an earlier series, and the result
            covers `sequences` only. `history` holds the inputs before the series, of
            shape `(B, c, F)`: `window - 1` inputs, or every earlier input for
            `window=None`, give every step its full window. On the one-pass path
            `vector` holds the carried state instead. `None` starts a new series.
            Default: `None`.
        start_state (str | np.ndarray): The state of the hidden qubits at the start,
            as for [`run_reservoir()`][eigenkit.reservoir.run_reservoir].
            Default: `"zero"`.
        features (WeakReadout | None): `None` reads `circuit.observables`; a
            [`WeakReadout`][eigenkit.reservoir.WeakReadout] reads its click rates,
            of shape `(B, T, WeakReadout.n_features(n_qubits))`, on the route its
            `route` picks. It needs `Rolling(input_reset=True)` with
            `virtual_nodes=1`. On the carried density matrix, the state to continue
            a series from holds one density matrix per measurement basis; when the
            steps are replayed, it holds `history`. Default: `None`.

    Returns:
        The features, of shape `(B, T, n_obs * virtual_nodes)` in the order of
            `circuit.observables`, with node `v` (counted from `0`) in the columns
            `v * n_obs` to `(v + 1) * n_obs - 1`, and the
            [`RunRecord`][eigenkit.reservoir.RunRecord] of the run, which counts the
            circuits of every node. `virtual_nodes` is that of a
            [`Rolling`][eigenkit.reservoir.Rolling] policy, and `1` for any other. For
            `Rolling`, `bases` are those of the longest window.

    Raises:
        TypeError: If `features` is neither `None` nor a `WeakReadout`.
        ValueError: If `sequences` is not 3-D, `policy` is neither `Rolling`,
            `Carry` nor a policy with `expand_inputs` (for example `LeakyCarry`),
            `state` sets both `vector` and `history`, `state.history` does not fit
            `sequences`, `state.vector` is set and the steps are replayed or it does
            not hold one state for each sequence, the inputs of `policy` do not
            match `circuit.spec.n_inputs`, the provider has shots but cannot sample
            (for example CUDA-Q), `start_state` is not `"zero"`, `"plus"` or a
            normalised state of the hidden qubits, `Rolling` has `input_reset` and
            the circuit has no gate that reads an input or writes the input on every
            qubit, `Rolling` has `virtual_nodes` above 1 and no gate follows the last
            gate that reads an input, a window needs more qubits than the provider
            has, the one pass carries a density matrix of more than 12 qubits, or a
            `WeakReadout` cannot run with this policy, provider or route.

    Example:
        ```python
        features, record = measure_reservoir(circuit, Rolling(), sequences, weights)
        record.shots, record.bases
        ```
    """
    values, record, _ = _measure(
        circuit, policy, sequences, weights, state, start_state, features=features
    )
    return values, record


def _measure(
    circuit,
    policy,
    sequences,
    weights,
    state=None,
    start_state="zero",
    read=None,
    features=None,
) -> tuple[np.ndarray, RunRecord, ReservoirState]:
    """`measure_reservoir`, which also returns the state to continue from.

    `read(states)` replaces the observables on the one-pass path, and a
    `WeakReadout` in `features` replaces them with its click rates.
    """
    sequences = _sequences_3d(sequences)
    if isinstance(policy, Carry):  # deprecated, and the same reservoir
        policy = Rolling(input_reset=False)
    if features is not None:
        if not isinstance(features, WeakReadout):
            raise TypeError(
                f"features must be None or a WeakReadout, got {type(features).__name__}"
            )
        _weak_policy(policy)
        weights = np.asarray(weights, dtype=np.float64)
        # The Kraus route needs the carried density matrix. Where there is none
        # (a window, shots, a statevector provider), "auto" and "ancilla" replay.
        if features.route == "kraus":
            _kraus_requirements(circuit, policy)
        elif _carried_state(circuit, policy) != "density_matrix":
            return _weak_replay(
                circuit, policy, features, sequences, weights, state, start_state
            )
        if state is not None and state.history is not None:
            raise ValueError(
                "a WeakReadout continues from the carried density matrices in "
                "state.vector, not from state.history"
            )
        start = time.perf_counter()
        values, end = _carry_weak(
            circuit,
            features,
            sequences,
            weights,
            None if state is None else state.vector,
            start_state,
            policy.input_reset,
        )
        B, T, _ = sequences.shape
        record = make_run_record(
            circuit.provider,
            B * T * len(features.measurement_bases),
            tuple(features.measurement_bases),
            time.perf_counter() - start,
        )
        return values, record, end
    expand = getattr(policy, "expand_inputs", None)
    if expand is None and not isinstance(policy, Rolling):
        raise ValueError(
            f"measure_reservoir needs Rolling or a policy with expand_inputs; "
            f"{type(policy).__name__} carries a statevector: use run_reservoir."
        )
    vector = None if state is None else state.vector
    if vector is not None and state.history is not None:
        raise ValueError(
            "state sets both vector and history; continue either from the carried "
            "state or from the inputs before the series"
        )
    weights = np.asarray(weights, dtype=np.float64)
    B, T, _ = sequences.shape
    full, c = _with_history(sequences, state)
    start = time.perf_counter()
    carried = _carried_state(circuit, policy)
    if carried is not None:
        values, end = _carry_reservoir(
            circuit,
            full,
            weights,
            vector,
            start_state,
            policy.input_reset,
            policy.virtual_nodes,
            read,
            density=carried == "density_matrix",
        )
        circuits = B * full.shape[1] * policy.virtual_nodes
        record = make_run_record(
            circuit.provider, circuits, (), time.perf_counter() - start
        )
        return values[:, c:], record, end
    if vector is not None:
        raise ValueError(
            "state.vector holds a carried state, but these steps run one circuit "
            "each (a finite window, shots, or a provider without the state that "
            "the run needs); pass the inputs before the series in state.history"
        )
    n_obs = len(circuit.observables)
    n_nodes = policy.virtual_nodes if isinstance(policy, Rolling) else 1
    start_gates = _start_gates(circuit.spec, start_state)
    if isinstance(policy, Rolling):
        jobs = _rolling_jobs(circuit, policy, full, c, start_gates)
    else:
        rows = _stateless_rows(circuit, expand, full, c)
        jobs = [(_started(circuit, start_gates), rows, list(range(T)), 1)]
    values, bases, circuits = _run_jobs(circuit, jobs, weights, B, T, n_obs, n_nodes)
    record = make_run_record(
        circuit.provider, circuits, bases, time.perf_counter() - start
    )
    # None, or a parallel policy without a window, keeps every input.
    window = getattr(policy, "window", None) or full.shape[1] + 1
    end = ReservoirState(history=full[:, max(0, full.shape[1] - window + 1) :].copy())
    return values, record, end


def _run_jobs(circuit, jobs, weights, B: int, T: int, n_obs: int, n_nodes: int):
    """Run the replay `jobs` of `circuit`'s provider: exact values, or estimates from
    counts with shots. Returns the values `(B, T, n_obs * n_nodes)`, the measurement
    bases and the number of circuits run."""
    sampling = provider_shots(circuit.provider) is not None
    if sampling and not hasattr(circuit.compiled, "sample"):
        raise ValueError(
            f"provider {circuit.provider.name!r} is configured with shots but "
            f"cannot sample, so measure_reservoir cannot read counts from it."
        )
    config = getattr(circuit.provider, "config", None)
    values = np.empty((B, T, n_obs * n_nodes))
    bases: tuple[str, ...] = ()
    circuits = 0
    for job, rows, steps, node in jobs:
        if sampling:
            n_qubits = job.spec.n_qubits
            groups = plan_measurements(
                job.observables,
                n_qubits,
                group_commuting=getattr(config, "group_commuting", True),
            )
            out = np.stack(
                [
                    expectations_from_counts(
                        groups,
                        [
                            job.sample(
                                weights, row, basis=None if g.is_z_basis else g.basis
                            )
                            for g in groups
                        ],
                        n_obs,
                        n_qubits,
                    )
                    for row in rows
                ]
            )
            bases = tuple("".join(g.basis) for g in groups)
            circuits += len(rows) * len(groups)
        else:
            out = _exact_values(job, weights, rows)
            circuits += len(rows)
        values[:, steps, (node - 1) * n_obs : node * n_obs] = out.reshape(
            B, len(steps), n_obs
        )
    return values, bases, circuits
