"""Clicks of a weak readout recorded shot by shot: with mid-circuit measurements,
or as trajectories on the statevector."""

from __future__ import annotations

import numbers
from dataclasses import replace
from functools import reduce
from typing import Sequence

import numpy as np

from eigenkit.core.blocks import _relocate_parameter
from eigenkit.core.circuit import Circuit
from eigenkit.core.ir import CircuitSpec, Constant, Gate

from .driver import _noisy, _resettable_qubits
from .weak import (
    _FROM_BASIS,
    _INTO_BASIS,
    _TO_Z,
    WeakReadout,
    _positive_int,
    _rotation_after_click,
)


#: The smallest norm a state is divided by, so that a branch of probability 0
#: gives a zero state instead of NaN.
_TINY = 1e-300
#: The tolerance of the checks on the operators of a subclass's `kraus()`.
_KRAUS_TOLERANCE = 1e-10


def _check_readout(readout) -> None:
    if not isinstance(readout, WeakReadout):
        raise TypeError(f"readout must be a WeakReadout, got {type(readout).__name__}")


def _series(
    circuit: Circuit, inputs, weights
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """One input series as `(n_steps, n_inputs)`, the weights, and the input qubits
    that each step resets, checked against `circuit`."""
    step = circuit.spec
    x = np.asarray(inputs, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or not len(x) or x.shape[1] != step.n_inputs:
        raise ValueError(
            f"inputs must have shape (n_steps,) or (n_steps, n_inputs) with "
            f"n_inputs = {step.n_inputs}, got {x.shape}"
        )
    w = (
        np.zeros(step.n_weights)
        if weights is None
        else np.asarray(weights, dtype=np.float64)
    )
    return x, w, _resettable_qubits(step)


def _on(psi: np.ndarray, M: np.ndarray, q: int, n: int) -> np.ndarray:
    """The states `psi`, of shape `(S, 2**n)`, with the 2 x 2 matrix `M` applied to
    qubit `q` (qubit 0 the most significant)."""
    t = psi.reshape(len(psi), 2**q, 2, 2 ** (n - q - 1))
    return np.einsum("ij,sajb->saib", M, t).reshape(len(psi), -1)


def _p1(psi: np.ndarray, q: int, n: int) -> np.ndarray:
    """The probability that qubit `q` is in |1>, for each state of `psi`."""
    t = psi.reshape(len(psi), 2**q, 2, 2 ** (n - q - 1))
    return (np.abs(t[:, :, 1, :]) ** 2).sum((1, 2))


def _clicking_kraus(readout: WeakReadout) -> tuple[list[np.ndarray], np.ndarray]:
    """The operators of a subclass's `kraus()` and its `clicking_operators()`,
    checked: a flag per operator, a trace-preserving channel, and clicking operators
    that keep the meter."""
    if type(readout).clicking_operators is WeakReadout.clicking_operators:
        raise ValueError(
            f"{type(readout).__name__} overrides kraus() but not "
            "clicking_operators(), so record_clicks cannot tell which of its "
            "operators record a click"
        )
    ops = [np.asarray(K, dtype=np.complex128) for K in readout.kraus()]
    flags = np.asarray(readout.clicking_operators(), dtype=bool)
    if len(flags) != len(ops):
        raise ValueError(
            f"clicking_operators() gives {len(flags)} flags for {len(ops)} Kraus "
            "operators"
        )
    total = sum(K.conj().T @ K for K in ops)
    clicked = sum((K.conj().T @ K for K, f in zip(ops, flags) if f), np.zeros((2, 2)))
    meter = np.diag([0.0, np.sin(readout.theta / 2) ** 2])
    if not np.allclose(total, np.eye(2), atol=_KRAUS_TOLERANCE):
        raise ValueError("the operators of kraus() are not a trace-preserving channel")
    if not np.allclose(clicked, meter, atol=_KRAUS_TOLERANCE):
        raise ValueError(
            "the clicking operators must keep the meter: the sum of K^dag K over them "
            "must be sin^2(theta/2) |1><1|"
        )
    return ops, flags


def _pick(psi: np.ndarray, ops: list[np.ndarray], q: int, n: int, rng):
    """One operator of `ops` on qubit `q` of each state of `psi`, drawn with its
    probability ||K psi||^2 from one uniform number per state: the states after it,
    normalised, and the index of the operator of each."""
    after = np.stack([_on(psi, K, q, n) for K in ops])
    p = (np.abs(after) ** 2).sum(-1)
    cumulative = np.cumsum(p, axis=0)
    # The draw is scaled to the total, 1 up to round-off, so that it never lands
    # past the last operator of nonzero probability.
    k = (rng.random(len(psi))[None] * cumulative[-1] >= cumulative).sum(0)
    k = np.minimum(k, len(ops) - 1)
    chosen = after[k, np.arange(len(psi))]
    norm = np.sqrt(p[k, np.arange(len(psi))])
    return chosen / np.maximum(norm, _TINY)[:, None], k


def _trajectories(
    circuit: Circuit, x: np.ndarray, readout: WeakReadout, w: np.ndarray, shots: int, rng
) -> np.ndarray:
    """The clicks of `shots` trajectories on the statevector, `(n_bases, shots,
    n_steps, m)`. In each basis and at each step but the first, every input qubit is
    measured in that basis (its outcome dropped) and put back in |0>; then the step
    circuit runs, every qubit is rotated into the basis, and each read qubit in
    increasing order clicks with probability sin^2(theta/2) P(1): a click leaves it
    in |1> and applies V, no click applies A0. The qubits are rotated back. The
    random numbers are drawn in that order, from one generator for all the bases.
    A subclass that overrides `kraus()` reads each qubit that it reads weakly with
    one operator of `kraus()` instead, drawn with its probability."""
    spec = circuit.spec
    n, dim = spec.n_qubits, 2**spec.n_qubits
    read = readout.read_qubits(n)
    resets = _resettable_qubits(spec)
    V = _rotation_after_click(readout.phi, readout.axis)
    direct = set(readout.direct_qubits)
    s2 = {q: 1.0 if q in direct else np.sin(readout.theta / 2) ** 2 for q in read}
    c = {q: 0.0 if q in direct else np.cos(readout.theta / 2) for q in read}
    tilt = {q: q not in direct and readout.phi != 0 for q in read}
    ops, flags = _clicking_kraus(readout) if readout._overrides_kraus() else (None, None)
    out = np.empty((len(readout.measurement_bases), shots, len(x), len(read)), np.uint8)
    for b, basis in enumerate(readout.measurement_bases):
        R = _TO_Z[basis]
        # Every qubit into the basis at once: psi @ Rn.T, and back with psi @ Rn.conj().
        Rn = None if basis == "Z" else reduce(np.kron, [R] * n)
        psi = np.zeros((shots, dim), dtype=np.complex128)
        psi[:, 0] = 1.0
        for t, x_t in enumerate(x):
            if t:
                for q in resets:  # measure in the basis, drop the outcome, back to |0>
                    psi = _on(psi, R, q, n)
                    m = rng.random(shots) < _p1(psi, q, n)
                    tq = psi.reshape(shots, 2**q, 2, -1)
                    rest = np.where(m[:, None, None], tq[:, :, 1, :], tq[:, :, 0, :])
                    norm = np.sqrt((np.abs(rest) ** 2).sum((1, 2)))
                    psi = np.zeros_like(tq)
                    psi[:, :, 0, :] = rest / norm[:, None, None]
                    psi = psi.reshape(shots, dim)
            psi = circuit.statevector(w, np.tile(x_t, (shots, 1)), initial_state=psi)
            if Rn is not None:
                psi = psi @ Rn.T
            for k, q in enumerate(read):
                if ops is not None and q not in direct:
                    psi, chosen = _pick(psi, ops, q, n, rng)
                    out[b, :, t, k] = flags[chosen]
                    continue
                p1 = _p1(psi, q, n)
                click = rng.random(shots) < s2[q] * p1
                out[b, :, t, k] = click
                tq = psi.reshape(shots, 2**q, 2, -1)
                t0 = tq[:, :, 0, :] * (~click)[:, None, None]
                t1 = tq[:, :, 1, :] * np.where(click, 1.0, c[q])[:, None, None]
                norm = np.sqrt(np.where(click, p1, 1 - s2[q] * p1))
                psi = np.stack([t0, t1], axis=2).reshape(shots, dim)
                psi = psi / np.maximum(norm, _TINY)[:, None]
                if tilt[q] and click.any():  # V after a weak click with phi != 0
                    psi[click] = _on(psi[click], V, q, n)
            if Rn is not None:
                psi = psi @ Rn.conj()
    return out


def _device_ancillas(step: CircuitSpec, readout: WeakReadout) -> dict[int, int]:
    """The ancilla of each read qubit that is not read directly, from `n` up."""
    n = step.n_qubits
    weak = [q for q in readout.read_qubits(n) if q not in readout.direct_qubits]
    return {q: n + k for k, q in enumerate(weak)}


def _series_spec(
    step: CircuitSpec,
    readout: WeakReadout,
    basis: str,
    n_steps: int,
    reset_by_measure: bool = False,
) -> CircuitSpec:
    r"""The read of `step` in `basis` for `n_steps` inputs in one circuit, as a device
    runs it. Each step: the input qubits and the ancillas are reset (but before the
    first step), the step circuit runs, the read qubits turn into `basis`, each read
    qubit not read directly writes its click into its ancilla through
    \(CR_y(\theta)\) and the rotation after a click follows, controlled by the
    ancilla; then a barrier on every qubit; then the `m` read qubits, in increasing
    order, are measured into the bits `t * m` to `t * m + m - 1`, each through its
    ancilla or, if read directly, itself; then the read qubits turn back, except
    an input qubit read directly, which the next step resets anyway. The barrier
    keeps a compiler from merging the rotations of one step with the next, so that
    on a device no qubit idles in a rotated basis. With `reset_by_measure`, for a
    provider that measures but has no `Reset`, each ancilla is reset by its own
    measurement, and the input qubits by a measurement into bits after the clicks
    (from `n_steps * m` on), whose outcomes are dropped."""
    n = step.n_qubits
    read = readout.read_qubits(n)
    ancilla = _device_ancillas(step, readout)
    inputs = _resettable_qubits(step)
    resets = inputs + ([] if reset_by_measure else list(ancilla.values()))
    width = n + len(ancilla)
    m, F = len(read), step.n_inputs
    scratch = n_steps * m
    gates: list[Gate] = []
    for t in range(n_steps):
        if t and reset_by_measure:
            for q in resets:
                gates.append(Gate(name="Measure", qubits=(q,), data=(scratch, True)))
                scratch += 1
        elif t:
            gates += [Gate(name="Reset", qubits=(q,)) for q in resets]
        gates += [
            replace(g, params=tuple(_relocate_parameter(p, 0, t * F) for p in g.params))
            for g in step.gates
        ]
        gates += [
            Gate(name=name, qubits=(q,)) for q in read for name in _INTO_BASIS[basis]
        ]
        gates += [
            Gate(name="CRY", qubits=(q, a), params=(Constant(readout.theta),))
            for q, a in ancilla.items()
        ]
        for q, a in ancilla.items():
            gates += readout._after_click(a, q)
        gates.append(Gate(name="Barrier", qubits=tuple(range(width))))
        gates += [
            Gate(
                name="Measure",
                qubits=(ancilla.get(q, q),),
                data=(t * m + k, True)
                if reset_by_measure and q in ancilla
                else (t * m + k,),
            )
            for k, q in enumerate(read)
        ]
        gates += [
            Gate(name=name, qubits=(q,))
            for q in read
            if not (q in readout.direct_qubits and q in inputs)
            for name in _FROM_BASIS[basis]
        ]
    return CircuitSpec(
        n_qubits=width,
        n_weights=step.n_weights,
        n_inputs=n_steps * F,
        gates=tuple(gates),
        input_maps=step.input_maps * n_steps,
    )


def record_clicks(
    circuit: Circuit,
    inputs: np.ndarray,
    readout: WeakReadout,
    weights: np.ndarray | None = None,
    *,
    shots: int | None = None,
    random_state: int | np.random.Generator | None = None,
) -> np.ndarray:
    r"""Record the clicks of a weak readout shot by shot, as on hardware.

    Each shot is one run of the whole series, so the clicks of one shot at
    different steps and on different qubits come from the same trajectory.
    [`WeakReadout.click_frequencies()`][eigenkit.reservoir.WeakReadout.click_frequencies]
    turns the records into click rates. The single pass over the series, with the
    input qubit reset at each step and read directly when it is in `direct_qubits`,
    follows the online scheme of Franceschetto et al. (arXiv:2606.18991). There are
    two ways to record them.

    - **Mid-circuit measurements**, on a provider that returns the classical bits
      of every shot: `QiskitAerConfig(shots=...)` without `backend_instance`,
      `QiskitRuntimeConfig(...)`, or `PennyLaneConfig(shots=...)` on
      `"default.qubit"`, which has no `Reset` and resets the ancillas and the input
      qubit by measuring them. For each measurement basis, the whole series is
      one circuit: at each step the input qubit is reset and the input written,
      the reservoir evolves, the read qubits turn into the basis, and each weakly
      read qubit writes its click into an ancilla as in
      [`ancilla_circuit()`][eigenkit.reservoir.WeakReadout.ancilla_circuit], with
      the rotation after a click; after a barrier, each ancilla, and each qubit
      of `direct_qubits` itself, is measured into its own classical bit, and the
      ancillas are reset before the next step. The number of shots is the
      provider's.
    - **Trajectories on the statevector**, on the `"numpy"` provider without
      noise, with `shots` and `random_state`. Each shot is a pure state. At each
      step but the first, the input qubit is measured in the basis of the run, its
      outcome dropped, and put back in \(|0\rangle\); the step circuit runs; every
      qubit is rotated into the basis; each read qubit, in increasing order, clicks
      with probability \(\sin^2(\theta/2)\,P(1)\), and the state is updated by
      \(A_1\) and the tilt after a click, or by \(A_0\); the qubits are rotated
      back. Averaged over the shots, this is the channel of the weak readout.
      A subclass that overrides `kraus()` records clicks this way only: each
      qubit that it reads weakly takes one operator \(K\) of `kraus()` with its
      probability \(\lVert K \psi \rVert^2\), drawn from one uniform number, and
      clicks when [`clicking_operators()`][eigenkit.reservoir.WeakReadout.clicking_operators]
      flags that operator.

    Args:
        circuit (Circuit): The reservoir step circuit, with one gate that reads an
            input and at least one qubit that none does.
        inputs (np.ndarray): One input series, of shape `(n_steps,)` or
            `(n_steps, n_inputs)`.
        readout (WeakReadout): The weak readout, whose `route` is not used.
        weights (np.ndarray | None): The weights of the reservoir. Default: `None`,
            no weights.
        shots (int | None): The number of trajectories, on `"numpy"` only.
            Default: `None`.
        random_state (int | np.random.Generator | None): The seed or generator of
            the trajectories, on `"numpy"` only. One generator serves all the
            bases, in their order. Default: `None`, a fresh generator.

    Returns:
        The clicks, of shape `(n_bases, shots, n_steps, m)` with `m` read qubits in
            increasing order, as `uint8` 0 or 1.

    Raises:
        TypeError: If `readout` is not a `WeakReadout`, or `shots` is not an
            integer.
        ValueError: If the provider neither returns the bits of each shot nor is
            `"numpy"` without noise, `shots` is missing on `"numpy"` or given on
            another provider, `inputs` has another shape (its width must be the
            number of inputs of `circuit`), the circuit has no input qubit to
            reset or no hidden qubit, or a subclass overrides `kraus()` and the
            provider measures mid-circuit, or it does not override
            `clicking_operators()`, gives a flag count other than the number of
            operators, gives operators that are not a trace-preserving channel, or
            clicking operators that do not keep the meter.

    Example:
        ```python
        import numpy as np
        from eigenkit import AngleEncoding, Circuit
        from eigenkit import QiskitAerConfig
        from eigenkit.reservoir import RandomHamiltonian, WeakReadout, record_clicks

        blocks = [
            AngleEncoding(1, "RY", angle="population"),
            RandomHamiltonian.preset("ising", 3, time=3.0).sample(random_state=1),
        ]
        circuit = Circuit(blocks, provider=QiskitAerConfig(shots=1000, seed_simulator=1))
        readout = WeakReadout(np.pi / 2, np.pi / 2, measurement_bases="Z")
        clicks = record_clicks(circuit, np.linspace(0, 1, 5), readout)
        print(clicks.shape)  # (1, 1000, 5, 3)
        ```
    """
    _check_readout(readout)
    measures = "Measure" in circuit.provider.capabilities.supported_gates
    numpy = circuit.provider.name == "numpy" and not _noisy(circuit.provider)
    if not measures and not numpy:
        raise ValueError(
            f"record_clicks needs mid-circuit measurements or trajectories on the "
            f"statevector, and provider {circuit.provider.name!r} has neither. Use "
            "QiskitAerConfig(shots=...), QiskitRuntimeConfig(...), "
            "PennyLaneConfig(shots=...), or 'numpy' without noise."
        )
    if measures and (shots is not None or random_state is not None):
        raise ValueError(
            f"provider {circuit.provider.name!r} sets the shots and the seed; "
            "shots= and random_state= are for 'numpy'"
        )
    if numpy and shots is None:
        raise ValueError("record_clicks on 'numpy' needs shots")
    if numpy:
        shots = _positive_int("shots", shots)
    x, w, _ = _series(circuit, inputs, weights)
    if numpy:
        rng = np.random.default_rng(random_state)
        return _trajectories(circuit, x, readout, w, shots, rng)
    readout._check_ancilla_route()
    m = len(readout.read_qubits(circuit.spec.n_qubits))
    out = []
    by_measure = "Reset" not in circuit.provider.capabilities.supported_gates
    for basis in readout.measurement_bases:
        series = Circuit(
            _series_spec(circuit.spec, readout, basis, len(x), by_measure),
            None,
            circuit.provider,
        )
        bits = series.records(w, x.reshape(-1))[:, : len(x) * m]
        out.append(bits.reshape(len(bits), len(x), m))
    return np.stack(out).astype(np.uint8)


def window_starts(n_steps: int, window: int, overlap: int) -> list[int]:
    """The first steps of the windows that cover a series of `n_steps` steps.

    A device runs a long series in windows of at most `window` steps, each from a
    fresh state. Each window after the first starts `overlap` steps before the end
    of the one before, so that its first `overlap` steps can be discarded as a
    washout. The windows start at `0`, `window - overlap`, `2 (window - overlap)`,
    and so on, until one reaches the end.

    Args:
        n_steps (int): The length of the series.
        window (int): The largest number of steps in one window.
        overlap (int): The number of steps that a window shares with the one
            before.

    Returns:
        The first step of each window, in increasing order.

    Raises:
        TypeError: If `n_steps`, `window` or `overlap` is not an integer.
        ValueError: If `n_steps` or `window` is below 1, or `overlap` is negative
            or not below `window`.
    """
    n_steps = _positive_int("n_steps", n_steps)
    window = _positive_int("window", window)
    if isinstance(overlap, bool) or not isinstance(overlap, numbers.Integral):
        raise TypeError(f"overlap must be an integer, got {overlap!r}")
    if not 0 <= overlap < window:
        raise ValueError(
            f"overlap must be an integer in [0, window) = [0, {window}), got {overlap!r}"
        )
    starts = [0]
    while starts[-1] + window < n_steps:
        starts.append(starts[-1] + window - overlap)
    return starts


def stitch_windows(
    pieces: Sequence[np.ndarray], starts: Sequence[int], n_steps: int, overlap: int
) -> np.ndarray:
    """One series of features from the features of its windows.

    The first window gives all its steps; each later one drops its first `overlap`
    steps, which the window before already covers.

    Args:
        pieces (Sequence[np.ndarray]): The features of each window, of shape
            `(steps, n_features)`, in the order of `starts`.
        starts (Sequence[int]): The first step of each window, as
            [`window_starts()`][eigenkit.reservoir.window_starts] gives them.
        n_steps (int): The length of the series.
        overlap (int): The number of steps that a window shares with the one
            before.

    Returns:
        The features of the series, of shape `(n_steps, n_features)`.

    Raises:
        ValueError: If `pieces` and `starts` differ in length, a window runs past
            the end, the windows differ in their number of features, or a step is
            left uncovered.
    """
    pieces = [np.asarray(p, dtype=np.float64) for p in pieces]
    starts = [int(s) for s in starts]
    if len(pieces) != len(starts) or not pieces:
        raise ValueError(
            f"pieces and starts must have the same nonzero length, got "
            f"{len(pieces)} and {len(starts)}"
        )
    widths = {p.shape[1] if p.ndim == 2 else None for p in pieces}
    if len(widths) != 1 or None in widths:
        raise ValueError("every window must have features of shape (steps, n_features)")
    out = np.full((n_steps, widths.pop()), np.nan)
    for start, piece in zip(starts, pieces):
        if start + len(piece) > n_steps:
            raise ValueError(
                f"the window from step {start} has {len(piece)} steps, past the end "
                f"of the {n_steps} steps"
            )
        first = 0 if start == 0 else overlap
        out[start + first : start + len(piece)] = piece[first:]
    missing = np.flatnonzero(np.isnan(out).all(axis=1))
    if missing.size:
        raise ValueError(f"no window covers step {int(missing[0])}")
    return out
