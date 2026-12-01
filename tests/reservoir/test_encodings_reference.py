"""Encodings, start states, virtual nodes and the closed loop against a
density-matrix reference.

The reference functions run the input-reset reservoir on density matrices: `U` acts
`Nv` times with the features read after each application, then the input qubits are
traced out and the next encoded input is injected. At each step the reference runs on
the inputs of that step's window only; without input reset, each later input is
encoded on the input qubits as they are. Qiskit puts qubit 0 on the least
significant bit and eigenkit on the most significant one, so the reference takes the
unitary with its qubits in reverse order. The same reference checks the default
`Rolling()`, which carries the density matrix in one pass on NumPy and Aer's density
matrix and replays every input so far on Aer's statevector, and the `Reset` that a
finite window uses on NumPy and Aer's density matrix, where Aer's statevector takes
fresh qubits. Every step is compared at `atol=1e-12, rtol=0`.
"""

from __future__ import annotations

import itertools
from typing import NamedTuple

import numpy as np
import pytest
from qrc_reference import reverse_qubits
from scipy.stats import unitary_group

from eigenkit import Circuit, ExponentialEncoding, PauliEncoding, from_string
from eigenkit.core.blocks import QubitUnitary
from eigenkit.qml import QuantumReservoirRegressor
from eigenkit.reservoir import Rolling, measure_reservoir, pauli_strings
from eigenkit.reservoir.driver import _rolling_jobs


pytest.importorskip("qiskit")
from qiskit.quantum_info import SparsePauliOp  # noqa: E402


ENCODINGS = {"pauli": PauliEncoding, "exponential": ExponentialEncoding}


def k_local_observables(n_total, n_measure, k, paulis=("X", "Y", "Z")):
    """All k-local Pauli observables on the first n_measure qubits."""
    obs = []
    for sites in itertools.combinations(range(n_measure), k):
        for pauli_tuple in itertools.product(paulis, repeat=k):
            op = ["I"] * n_total
            for site, pauli in zip(sites, pauli_tuple):
                op[n_total - 1 - site] = pauli
            obs.append(SparsePauliOp("".join(op)))
    return obs


def observable_matrices(n_total, n_measure, observables_type):
    """The matrices of the k-local observables, for each k in `observables_type`."""
    obs = []
    for k in observables_type:
        obs += k_local_observables(n_total, n_measure, k)
    return np.array([o.to_matrix() for o in obs])


def encoding_angles(y_vec, encoding, k_exp, theta_scale):
    """Return [(qubit_index, angle), ...] for the encoding of y_vec."""
    y_vec = np.asarray(y_vec, dtype=float).reshape(-1)
    angles = []
    if encoding == "pauli":
        for j, x in enumerate(y_vec):
            for copy in range(k_exp):
                angles.append((j * k_exp + copy, theta_scale * x))
    elif encoding == "exponential":
        for j, x in enumerate(y_vec):
            for copy in range(k_exp):
                angles.append((j * k_exp + copy, theta_scale * (3**copy) * x))
    return angles


def encode_pure_state(y_vec, n_enc, encoding, k_exp, theta_scale):
    """Return the 2**n_enc pure state from encoding y_vec on |0...0>."""
    angles = encoding_angles(y_vec, encoding, k_exp, theta_scale)
    qstates = [None] * n_enc
    for q, theta in angles:
        qstates[q] = np.array(
            [np.exp(1j * theta / 2), np.exp(-1j * theta / 2)]
        ) / np.sqrt(2)
    state = qstates[-1]
    for q in range(n_enc - 2, -1, -1):
        state = np.kron(state, qstates[q])
    return state


def partial_trace_enc(dm, n_enc, n_hidden):
    """Trace out the n_enc input qubits, return the hidden density matrix."""
    d_enc, d_res = 2**n_enc, 2**n_hidden
    return np.einsum("aibi->ab", dm.reshape(d_res, d_enc, d_res, d_enc))


def inject_encoding(rho_res, y_vec, n_enc, encoding, k_exp, theta_scale):
    """Tensor a fresh encoded pure state with the traced reservoir."""
    psi = encode_pure_state(y_vec, n_enc, encoding, k_exp, theta_scale)
    rho_enc = np.outer(psi, psi.conj())
    return np.kron(rho_res, rho_enc)


def fresh_initial_dm(y_vec, n_enc, n_hidden, encoding, k_exp, theta_scale):
    """|psi(y)>_enc (x) |+>^n_hidden density matrix."""
    d_res = 2**n_hidden
    psi_res = np.ones(d_res) / np.sqrt(d_res)
    return inject_encoding(
        np.outer(psi_res, psi_res.conj()), y_vec, n_enc, encoding, k_exp, theta_scale
    )


def compute_features_dm(
    y_scaled,
    n_enc,
    n_hidden,
    encoding,
    k_exp,
    theta_scale,
    Nv,
    U,
    observables,
    dm_init=None,
    return_dm=False,
):
    """The features of one series, from the density matrix after each application of
    U; with `return_dm`, also the density matrix at the end."""
    T = y_scaled.shape[0]
    n_obs = observables.shape[0]
    X = np.zeros((T, n_obs * Nv))

    if dm_init is None:
        dm = fresh_initial_dm(y_scaled[0], n_enc, n_hidden, encoding, k_exp, theta_scale)
    else:
        dm = dm_init
    U_dag = U.conj().T

    for t in range(T):
        for nv in range(Nv):
            dm = U @ dm @ U_dag
            X[t, nv * n_obs : (nv + 1) * n_obs] = np.tensordot(
                observables, dm, axes=[[2, 1], [0, 1]]
            ).real

        if t + 1 < T:
            dm = inject_encoding(
                partial_trace_enc(dm, n_enc, n_hidden),
                y_scaled[t + 1],
                n_enc,
                encoding,
                k_exp,
                theta_scale,
            )
    return (X, dm) if return_dm else X


def closed_loop_dm(
    dm,
    y_fb,
    n_steps,
    n_enc,
    n_hidden,
    encoding,
    k_exp,
    theta_scale,
    Nv,
    U,
    observables,
    predict,
):
    """Continue from `dm` for `n_steps`, encoding each prediction as the next input;
    the first input is `y_fb`."""
    U_dag = U.conj().T
    n_obs = observables.shape[0]
    y_pred_list = []
    for _ in range(n_steps):
        x_k = y_fb.reshape(-1)
        dm = inject_encoding(
            partial_trace_enc(dm, n_enc, n_hidden),
            x_k,
            n_enc,
            encoding,
            k_exp,
            theta_scale,
        )
        feats = np.zeros(n_obs * Nv)
        for nv in range(Nv):
            dm = U @ dm @ U_dag
            feats[nv * n_obs : (nv + 1) * n_obs] = np.tensordot(
                observables, dm, axes=[[2, 1], [0, 1]]
            ).real
        y_hat = predict(feats.reshape(1, -1)).reshape(1, -1)
        y_pred_list.append(y_hat.flatten())
        y_fb = y_hat.flatten()
    return np.array(y_pred_list)


def features_without_reset(
    y_scaled, n_enc, n_hidden, encoding, k_exp, theta_scale, Nv, U, observables, dm_init
):
    """The features of the last input, with each later input encoded by its gates on
    the input qubits as they are, without a reset."""
    hadamard = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    dm = dm_init
    for t, y_vec in enumerate(y_scaled):
        if t:
            gates = [np.eye(2)] * n_enc
            for q, theta in encoding_angles(y_vec, encoding, k_exp, theta_scale):
                phases = np.diag([np.exp(1j * theta / 2), np.exp(-1j * theta / 2)])
                gates[q] = phases @ hadamard
            E = np.eye(2**n_hidden)
            for gate in reversed(gates):
                E = np.kron(E, gate)
            dm = E @ dm @ E.conj().T
        nodes = []
        for _ in range(Nv):
            dm = U @ dm @ U.conj().T
            nodes.append(np.tensordot(observables, dm, axes=[[2, 1], [0, 1]]).real)
    return np.concatenate(nodes)


class Case(NamedTuple):
    encoding: str
    in_features: int
    copies: int
    n_hidden: int
    steps: int
    scale: float = np.pi
    virtual_nodes: int = 1
    k_local: int = 1
    window: int | None = None  # None: the whole series
    input_reset: bool = True


CASES = {
    "pauli, 1 copy, 2 inputs, 1- and 2-local": Case(
        "pauli", in_features=2, copies=1, n_hidden=2, steps=5, k_local=2
    ),
    "exponential, 2 inputs, 2 copies": Case(
        "exponential", in_features=2, copies=2, n_hidden=1, steps=4
    ),
    "exponential, 3 copies, 2 nodes, scale 0.7": Case(
        "exponential",
        in_features=1,
        copies=3,
        n_hidden=2,
        steps=4,
        scale=0.7,
        virtual_nodes=2,
    ),
}


def reservoir(case):
    """The blocks, Pauli strings and two input series of `case`, and its unitary."""
    n_total = case.in_features * case.copies + case.n_hidden
    rng = np.random.default_rng(0)
    U = unitary_group.rvs(2**n_total, random_state=rng)
    series = rng.uniform(-1, 1, (2, case.steps, case.in_features))
    blocks = [
        ENCODINGS[case.encoding](
            in_features=case.in_features, copies=case.copies, scale=case.scale
        ),
        QubitUnitary(U, wires=tuple(range(n_total))),
    ]
    return blocks, pauli_strings(range(n_total), case.k_local), series, U


def reference_features(case, U, series, start="plus"):
    """The reference features of each series, of shape `(B, T, n_obs * Nv)`: at each
    step, the reference run on the inputs of that step's window from `start` on the
    hidden qubits (`"plus"`, or amplitudes with the first hidden qubit as the most
    significant bit)."""
    window = case.window or case.steps
    n_enc = case.in_features * case.copies
    n_total = n_enc + case.n_hidden
    observables = observable_matrices(
        n_total, n_measure=n_total, observables_type=range(1, case.k_local + 1)
    )
    args = (n_enc, case.n_hidden, case.encoding, case.copies, case.scale)
    run = (case.virtual_nodes, reverse_qubits(U), observables)
    rows = []
    for x in series:
        for t in range(case.steps):
            inputs = x[max(0, t - window + 1) : t + 1]
            if isinstance(start, str):
                dm = fresh_initial_dm(inputs[0], *args)
            else:
                rho = reverse_qubits(np.outer(start, np.conj(start)))
                dm = inject_encoding(rho, inputs[0], n_enc, *args[2:])
            if case.input_reset:
                rows.append(compute_features_dm(inputs, *args, *run, dm_init=dm)[-1])
            else:
                rows.append(features_without_reset(inputs, *args, *run, dm))
    return np.reshape(rows, (len(series), case.steps, -1))


def provider(name):
    """`"numpy"`, or Aer with the statevector or density-matrix method."""
    if name == "numpy":
        return name
    pytest.importorskip("qiskit_aer")
    from eigenkit.configs import QiskitAerConfig

    return QiskitAerConfig(method="density_matrix" if name == "aer-dm" else "statevector")


# NumPy and Aer's density matrix reset the input qubits; Aer's statevector writes on
# fresh qubits.
PROVIDERS = ["numpy", "aer", "aer-dm"]


def assert_features_match(case, start="plus", provider_name="numpy"):
    """Compare two series with the reference."""
    blocks, texts, series, U = reservoir(case)
    circuit = Circuit(
        blocks=blocks,
        observables=[from_string(t) for t in texts],
        provider=provider(provider_name),
    )
    policy = Rolling(
        window=case.window,
        input_reset=case.input_reset,
        virtual_nodes=case.virtual_nodes,
    )
    if case.window and provider_name != "aer":  # a Reset in place of fresh qubits
        jobs = _rolling_jobs(circuit, policy, series, 0)
        assert {job.spec.n_qubits for job, *_ in jobs} == {circuit.spec.n_qubits}
    features, _ = measure_reservoir(
        circuit, policy, series, np.empty(0), start_state=start
    )
    expected = reference_features(case, U, series, start)
    np.testing.assert_allclose(features, expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize("provider_name", ["numpy", "aer-dm"])
@pytest.mark.parametrize("name", CASES)
def test_features_equal_the_density_matrix_reference(name, provider_name):
    assert_features_match(CASES[name], provider_name=provider_name)


@pytest.mark.parametrize("provider_name", PROVIDERS)
@pytest.mark.parametrize("input_reset", [True, False], ids=["input reset", "no reset"])
def test_a_sliding_window_with_virtual_nodes_equals_the_reference_on_each_window(
    input_reset, provider_name
):
    case = Case(
        "pauli",
        in_features=1,
        copies=1,
        n_hidden=2,
        steps=8,
        virtual_nodes=2,
        window=3,
        input_reset=input_reset,
    )
    assert_features_match(case, provider_name=provider_name)


@pytest.mark.filterwarnings("ignore:Rolling\\(window=None\\) cannot carry")
@pytest.mark.parametrize("provider_name", PROVIDERS)
def test_a_complex_start_state_equals_the_reference_started_from_it(provider_name):
    # Complex amplitudes, so that a wrong phase or qubit order shows.
    rng = np.random.default_rng(1)
    start = rng.normal(size=4) + 1j * rng.normal(size=4)
    case = Case("pauli", in_features=1, copies=2, n_hidden=2, steps=5)
    assert_features_match(case, start / np.linalg.norm(start), provider_name)


@pytest.mark.filterwarnings("ignore:Rolling\\(window=None\\) cannot carry")
@pytest.mark.parametrize(
    "provider_name, windowed",
    [(name, False) for name in PROVIDERS] + [("numpy", True)],
    ids=PROVIDERS + ["numpy, a window over every input"],
)
def test_the_closed_loop_equals_the_density_matrix_reference(provider_name, windowed):
    n_hidden, steps, n_steps = 2, 6, 3
    n_total = 1 + n_hidden
    rng = np.random.default_rng(0)
    U = unitary_group.rvs(2**n_total, random_state=rng)
    s = rng.uniform(-1, 1, steps)
    model = QuantumReservoirRegressor(
        [PauliEncoding(in_features=1, copies=1), QubitUnitary(U, tuple(range(n_total)))],
        window=steps + n_steps if windowed else None,
        start_state="plus",
        features=pauli_strings(range(n_total), 1),
        provider=provider(provider_name),
        input_mode="autoregressive",
        feedback="closed_loop",
    ).fit(y=s[None])

    # The reference continues from the state after the inputs of `fit`, 0 and
    # s[:-1], and its first input is the last target s[-1], with the model's readout.
    args = (1, n_hidden, "pauli", 1, np.pi, 1, reverse_qubits(U))
    observables = observable_matrices(n_total, n_measure=n_total, observables_type=[1])
    inputs = np.concatenate([[0.0], s[:-1]])[:, None]
    _, dm = compute_features_dm(inputs, *args, observables, return_dm=True)
    expected = closed_loop_dm(
        dm, s[-1:], n_steps, *args, observables, model._readout.predict
    )
    np.testing.assert_allclose(
        model.predict(n_steps=n_steps)[0], expected[:, 0], atol=1e-12, rtol=0
    )
