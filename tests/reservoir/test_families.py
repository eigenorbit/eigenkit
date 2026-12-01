"""Tests for the random reservoir families: draws, native-gate decompositions and
the exact unitaries, with numpy as the oracle."""

from __future__ import annotations

import itertools
from functools import reduce

import numpy as np
import pytest
from qrc_reference import phase_distance, reverse_qubits, unitary
from scipy.linalg import expm
from scipy.stats import special_ortho_group, unitary_group

from eigenkit.configs import Encoding
from eigenkit.core.blocks import QubitUnitary, assemble
from eigenkit.core.builder import CircuitBuilder
from eigenkit.qml import QuantumReservoirRegressor, load_model
from eigenkit.reservoir import (
    Haar,
    RandomGates,
    RandomGraphPhases,
    RandomHamiltonian,
    RandomPhases,
    RandomRotations,
    RYRing,
    families,
)
from eigenkit.reservoir._decompose import _MAGIC, two_qubit_gates


PAULI = {
    "I": np.eye(2),
    "X": np.array([[0, 1], [1, 0]]),
    "Y": np.array([[0, -1j], [1j, 0]]),
    "Z": np.diag([1.0, -1.0]),
}
HAD = np.array([[1, 1], [1, -1]]) / np.sqrt(2)


def gate_unitary(gates: list, n: int) -> np.ndarray:
    qc = CircuitBuilder(n)
    for name, qubits, angle in gates:
        if name == "CNOT":
            qc.cnot(*qubits)
        else:
            getattr(qc, name.lower())(angle, qubits[0])
    return unitary(qc.to_block())


def kron_all(factors) -> np.ndarray:
    return reduce(np.kron, factors)


def n_cnot(block) -> int:
    return sum(g.name == "CNOT" for g in block.gates)


def names(block) -> set[str]:
    return {g.name for g in block.gates}


# ---- one draw is fixed by random_state ----

FAMILIES = {
    "G1": RandomGates.preset("G1", n_qubits=3, n_gates=12),
    "MG": RandomGates.preset("MG", n_qubits=3, n_gates=4),
    "ising": RandomHamiltonian.preset("ising", n_qubits=3),
    "ising_one_step": RandomHamiltonian.preset("ising_one_step", n_qubits=3),
    "D2": RandomPhases(k=2, n_qubits=3),
    "Dn": RandomPhases(k=3, n_qubits=3),
    "D2,XZY": RandomGraphPhases(n_qubits=3, degree=1.5, bases="YZX"),
    "RYRing": RYRing(n_qubits=3),
    "RandomRotations": RandomRotations(n_qubits=3, n_layers=3),
    "Haar": Haar(n_qubits=3),
}


@pytest.mark.parametrize("name", FAMILIES)
def test_random_state_fixes_the_block(name):
    family = FAMILIES[name]
    same = assemble([family.sample(random_state=1)]) == assemble([family.sample(1)])
    other = assemble([family.sample(random_state=1)]) == assemble([family.sample(2)])
    assert same and not other


def test_families_built_from_equal_arguments_compare_equal():
    U, V = unitary_group.rvs(4, random_state=0), unitary_group.rvs(4, random_state=1)
    gates = lambda matrix: RandomGates(("CNOT", matrix), n_gates=5, n_qubits=3)
    assert gates(U) == gates(U.copy()) == gates(U.tolist())
    assert gates(U) in [gates(V), gates(U.copy())] and gates(U) != gates(V)

    ising = lambda zz: RandomHamiltonian({"ZZ": zz, "X": np.array(0.1)}, 1.0, 3)
    assert ising(np.array([-0.5, 0.5])) == ising((-0.5, 0.5)) == ising([-0.5, 0.5])
    assert ising((-0.5, 0.5)) in [ising((-0.5, 0.6)), ising(np.array([-0.5, 0.5]))]
    assert ising((-0.5, 0.5)) != ising((-0.5, 0.6))
    # Equal families draw the same terms: the order of the terms counts, and frozen
    # distributions compare by name and parameters.
    preset = RandomHamiltonian.preset
    assert preset("ising_one_step", 3) == preset("ising_one_step", 3)
    swapped = RandomHamiltonian({"X": np.array(0.1), "ZZ": (-0.5, 0.5)}, 1.0, 3)
    assert swapped != ising((-0.5, 0.5))


# ---- RandomGates ----


def test_gate_counts_and_names():
    n_gates = 60
    g1 = RandomGates.preset("G1", n_qubits=4, n_gates=n_gates).sample(random_state=0)
    g2 = RandomGates.preset("G2", n_qubits=4, n_gates=n_gates).sample(random_state=0)
    g3 = RandomGates.preset("G3", n_qubits=4, n_gates=n_gates).sample(random_state=0)
    assert len(g1.gates) == len(g2.gates) == len(g3.gates) == n_gates
    assert names(g1) == {"CNOT", "H", "X"}
    assert names(g2) == names(g3) == {"CNOT", "H", "RZ"}
    angles = lambda b: {g.params[0].value for g in b.gates if g.name == "RZ"}
    assert angles(g2) == {np.pi / 2}
    assert angles(g3) == {np.pi / 4}
    assert all(g.qubits[0] != g.qubits[1] for g in g1.gates if g.name == "CNOT")


def test_sampling_is_uniform_over_gates_qubits_and_ordered_pairs(monkeypatch):
    monkeypatch.setattr(families, "_build_gates", lambda n, drawn: drawn)
    n, n_gates = 4, 3000
    drawn = RandomGates(("CNOT", "H", "T"), n_gates, n).sample(random_state=1)
    for gate in ("CNOT", "H", "T"):
        assert abs(sum(d[0] == gate for d in drawn) / n_gates - 1 / 3) < 0.03
    pairs = [d[1] for d in drawn if d[0] == "CNOT"]
    expected = n_gates / 3 / 12
    for pair in itertools.permutations(range(n), 2):
        assert 0.7 * expected < pairs.count(pair) < 1.3 * expected
    singles = [d[1][0] for d in drawn if d[0] != "CNOT"]
    expected = len(singles) / n
    for q in range(n):
        assert 0.8 * expected < singles.count(q) < 1.2 * expected


def test_pool_matrices_act_as_qubit_unitary():
    one, two = unitary_group.rvs(2, random_state=0), unitary_group.rvs(4, random_state=1)
    family = RandomGates(("CNOT", one, two), n_gates=12, n_qubits=3)
    rng = np.random.default_rng(5)
    blocks = []
    for _ in range(12):
        gate = rng.integers(3)
        if gate == 1:
            blocks.append(QubitUnitary(one, wires=(int(rng.integers(3)),)))
            continue
        q1, q2 = (int(q) for q in rng.choice(3, 2, replace=False))
        if gate == 0:
            blocks.append(CircuitBuilder(3).cnot(q1, q2).to_block())
        else:
            blocks.append(QubitUnitary(two, wires=(q1, q2)))
    expected = unitary(*blocks, CircuitBuilder(3).to_block())
    assert phase_distance(unitary(family.sample(5)), expected) < 1e-12


@pytest.mark.parametrize(
    "matrix, accepted",
    [
        (unitary_group.rvs(4, random_state=3).astype(np.complex64), True),
        (np.round(unitary_group.rvs(4, random_state=4), 6).tolist(), True),
        (np.round(unitary_group.rvs(2, random_state=5), 6).tolist(), True),
        (1.000004 * np.eye(2), False),
        (1.000004 * np.eye(4), False),
    ],
    ids=["single precision", "list of 4", "list of 2", "scaled 2", "scaled 4"],
)
def test_a_pool_matrix_passes_the_check_of_qubit_unitary(matrix, accepted):
    n = int(np.log2(len(matrix)))
    wires = tuple(range(n))
    coupling = [wires] if n == 2 else None
    if accepted:
        expected = unitary(QubitUnitary(matrix, wires=wires))
        family = RandomGates((matrix,), n_gates=1, n_qubits=n, coupling=coupling)
        assert phase_distance(unitary(family.sample(0)), expected) < 1e-5
    else:
        with pytest.raises(ValueError):
            QubitUnitary(matrix, wires=wires)
        with pytest.raises(ValueError):
            RandomGates((matrix,), n_gates=1, n_qubits=n, coupling=coupling)


def test_a_pool_matrix_is_decomposed_once_and_a_matchgate_once_per_draw(monkeypatch):
    calls = []

    def counted(decompose):
        def wrapper(U):
            calls.append(len(U))
            return decompose(U)

        return wrapper

    for name in ("one_qubit_gates", "two_qubit_gates"):
        monkeypatch.setattr(families, name, counted(getattr(families, name)))
    pool = (
        "CNOT",
        unitary_group.rvs(2, random_state=0),
        unitary_group.rvs(4, random_state=1),
    )
    family = RandomGates(pool, n_gates=30, n_qubits=3)
    for seed in range(3):
        family.sample(seed)
    assert sorted(calls) == [2, 4]

    calls.clear()
    RandomGates(("MG",), n_gates=7, n_qubits=3).sample()
    assert calls == [4] * 7


# ---- matchgates ----


def _matchgate(seed: int) -> np.ndarray:
    A = unitary_group.rvs(2, random_state=seed)
    B = unitary_group.rvs(2, random_state=1000 + seed)
    B = B / np.sqrt(np.linalg.det(B)) * np.sqrt(np.linalg.det(A))
    G = np.zeros((4, 4), dtype=complex)
    G[np.ix_([0, 3], [0, 3])] = A
    G[np.ix_([1, 2], [1, 2])] = B
    return G


def test_kak_reproduces_matchgates_with_two_cnot():
    for seed in range(50):
        G = _matchgate(seed)
        gates = two_qubit_gates(G)
        assert sum(g[0] == "CNOT" for g in gates) == 2
        assert len(gates) == 16
        assert phase_distance(gate_unitary(gates, 2), G) < 1e-12


def test_kak_reproduces_any_two_qubit_gate_with_three_cnot():
    swap = np.eye(4)[[0, 2, 1, 3]]
    for U in [swap, *(unitary_group.rvs(4, random_state=s) for s in range(50))]:
        gates = two_qubit_gates(U)
        assert sum(g[0] == "CNOT" for g in gates) == 3
        assert phase_distance(gate_unitary(gates, 2), U) < 1e-12


@pytest.mark.parametrize("gap", [0.0, 1e-5, 1e-4])
def test_kak_handles_eigenphases_that_the_first_mix_cannot_tell_apart(gap):
    # Eigenphases p, q of U_B^T U_B have the same cos + c sin when p + q = 2 arctan(c).
    c = 0.6180339887
    phi = np.array([0.3, 2 * np.arctan(c) - 0.3 + gap, 1.9, 0.0])
    phi[3] = -phi[:3].sum()
    for seed in range(3):
        K1 = special_ortho_group.rvs(4, random_state=seed)
        P0 = special_ortho_group.rvs(4, random_state=10 + seed)
        UB = K1 @ np.diag(np.exp(0.5j * phi)) @ P0.T
        U = _MAGIC @ UB @ _MAGIC.conj().T
        assert phase_distance(gate_unitary(two_qubit_gates(U), 2), U) < 1e-12


def test_kak_rejects_a_matrix_that_is_not_unitary():
    U = unitary_group.rvs(4, random_state=0)
    with pytest.raises(ValueError, match="unitary"):
        two_qubit_gates(U + 0.01 * np.eye(4))


def _gate_with_coordinates(c: tuple, seed: int) -> np.ndarray:
    """`(A1 (x) A2) exp(i(c0 XX + c1 YY + c2 ZZ)) (A3 (x) A4)` with Haar-random `A`."""
    A = [unitary_group.rvs(2, random_state=seed + k) for k in range(4)]
    core = expm(1j * sum(x * np.kron(PAULI[p], PAULI[p]) for x, p in zip(c, "XYZ")))
    return np.kron(A[0], A[1]) @ core @ np.kron(A[2], A[3])


@pytest.mark.parametrize(
    "small, n_cnot, error",
    [(1e-6, 3, 1e-12), (2e-9, 3, 1e-12), (5e-10, 2, 1e-9), (1e-12, 2, 1e-11)],
)
def test_a_canonical_coordinate_is_taken_as_zero_only_below_1e_9(small, n_cnot, error):
    for seed in range(3):
        U = _gate_with_coordinates((0.3, 0.2, small), seed)
        gates = two_qubit_gates(U)
        assert sum(g[0] == "CNOT" for g in gates) == n_cnot
        assert phase_distance(gate_unitary(gates, 2), U) < error


def test_a_matchgate_acts_on_its_pair_as_qiskit_applies_unitary_gate():
    for seed in range(3):
        rng = np.random.default_rng(seed)
        A, B = (unitary_group.rvs(2, random_state=rng) for _ in range(2))
        B = B / np.sqrt(np.linalg.det(B)) * np.sqrt(np.linalg.det(A))
        # Qiskit's unitary(G, [0, 1]): B acts on |01> and |10>, qubit 0 the lowest bit.
        G = np.zeros((4, 4), dtype=complex)
        G[np.ix_([0, 3], [0, 3])] = A
        G[np.ix_([1, 2], [1, 2])] = B
        family = RandomGates.preset("MG", n_qubits=2, n_gates=1, coupling=[(0, 1)])
        assert phase_distance(unitary(family.sample(seed)), reverse_qubits(G)) < 1e-12


def test_sampled_matchgate_has_equal_determinants_in_its_two_blocks():
    block = RandomGates(("MG",), n_gates=1, n_qubits=2).sample(random_state=9)
    U = unitary(block)
    off_blocks = U[np.ix_([0, 3], [1, 2])], U[np.ix_([1, 2], [0, 3])]
    assert max(np.abs(b).max() for b in off_blocks) < 1e-12
    det_a = np.linalg.det(U[np.ix_([0, 3], [0, 3])])
    det_b = np.linalg.det(U[np.ix_([1, 2], [1, 2])])
    assert abs(det_a) > 0.5 and abs(det_a - det_b) < 1e-12
    assert n_cnot(block) == 2 and names(block) <= {"CNOT", "RX", "RY", "RZ"}


# ---- RandomPhases ----


@pytest.mark.parametrize("k, expected_cnot", [(2, 12), (3, 24), (4, 14)])
def test_phases_is_h_d_h_with_the_expected_cnot_count(k, expected_cnot):
    n = 4
    block = RandomPhases(k=k, n_qubits=n).sample(random_state=2)
    assert n_cnot(block) == expected_cnot
    Hn = kron_all([HAD] * n)
    D = Hn @ unitary(block) @ Hn
    assert np.abs(D - np.diag(np.diag(D))).max() < 1e-12

    groups = tuple(itertools.combinations(range(n), k))
    assert sum(g.name == "RZ" for g in block.gates) == len(groups) * (2**k - 1)


def test_a_phase_group_reads_its_first_qubit_as_the_lowest_bit_of_its_phase_index():
    n, k = 3, 2
    groups = list(itertools.combinations(range(n), k))
    Hn = kron_all([HAD] * n)
    for seed in range(3):
        phases = np.random.default_rng(seed).uniform(0, 2 * np.pi, (len(groups), 2**k))
        # Qiskit's UnitaryGate(diag) on a group: qubit q is bit q of the basis index
        # and group[0] is the lowest bit of the index into the group's phases.
        total = np.zeros(2**n)
        for x in range(2**n):
            for group, phi in zip(groups, phases):
                total[x] += phi[sum(((x >> q) & 1) << i for i, q in enumerate(group))]
        expected = reverse_qubits(np.diag(np.exp(1j * total)))
        D = Hn @ unitary(RandomPhases(k=k, n_qubits=n).sample(seed)) @ Hn
        assert phase_distance(D, expected) < 1e-12


# ---- RandomGraphPhases ----


def test_graph_phases_uses_every_pair_when_degree_is_large():
    block = RandomGraphPhases(n_qubits=5, degree=4).sample(random_state=1)
    pairs = {g.qubits for g in block.gates if g.name == "CNOT"}
    assert pairs == set(itertools.combinations(range(5), 2))
    coupling = [(1, 0), (0, 1), (2, 3)]
    block = RandomGraphPhases(n_qubits=4, degree=3, coupling=coupling).sample(1)
    assert {g.qubits for g in block.gates if g.name == "CNOT"} == {(0, 1), (2, 3)}


# ---- RYRing and RandomRotations ----


def test_ry_ring_gates_and_angles():
    n = 5
    block = RYRing(n_qubits=n).sample(random_state=4)
    ry = [g for g in block.gates if g.name == "RY"]
    cnot = [g.qubits for g in block.gates if g.name == "CNOT"]
    assert [g.qubits[0] for g in ry] == list(range(n))
    assert cnot == [(i, (i + 1) % n) for i in range(n)]
    assert np.allclose(
        [g.params[0].value for g in ry], np.random.default_rng(4).random(n)
    )


# ---- RandomHamiltonian ----


def _tfim(J: np.ndarray, h: np.ndarray, n: int) -> np.ndarray:
    H = np.zeros((2**n, 2**n), dtype=complex)
    for (i, j), c in zip(itertools.combinations(range(n), 2), J):
        ops = [PAULI["I"]] * n
        ops[i], ops[j] = PAULI["Z"], PAULI["Z"]
        H += c * kron_all(ops)
    for q in range(n):
        ops = [PAULI["I"]] * n
        ops[q] = PAULI["X"]
        H += h[q] * kron_all(ops)
    return H


def test_exact_hamiltonian_equals_expm():
    n = 4
    block = RandomHamiltonian.preset("ising", n_qubits=n).sample(random_state=5)
    J = np.random.default_rng(5).uniform(-0.5, 0.5, size=6)
    expected = expm(-1j * 10.0 * _tfim(J, np.full(n, 0.1), n))
    assert isinstance(block, QubitUnitary)
    assert np.abs(np.asarray(block.unitary) - expected).max() < 1e-12


def test_trotter_steps_of_the_ising_preset_approach_the_exact_evolution():
    # Same draws as the exact preset, as gates; the error falls as the steps grow.
    exact = unitary(RandomHamiltonian.preset("ising", 3).sample(random_state=5))
    errors = []
    for steps in (5, 20, 80):
        block = RandomHamiltonian.preset("ising", 3, steps=steps).sample(random_state=5)
        assert (block.steps, block.order) == (steps, 2)
        errors.append(np.abs(unitary(block) - exact).max())
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] < 1e-2


def test_ising_one_step_takes_no_steps():
    with pytest.raises(ValueError, match="one Trotter step"):
        RandomHamiltonian.preset("ising_one_step", 3, steps=2)


def test_term_layout_coupling_and_default_order():
    block = RandomHamiltonian({"XY": 0.5, "Z": 0.2}, 1.0, 3, steps=2).sample()
    labels = [label for _, label in block.pauli_terms]
    assert labels == ["XYI", "XIY", "IXY", "ZII", "IZI", "IIZ"]
    assert (block.steps, block.order) == (2, 1)
    coupled = RandomHamiltonian(
        {"ZZ": 0.3}, 1.0, 3, steps=1, coupling=[(0, 1), (1, 2)]
    ).sample()
    assert [label for _, label in coupled.pauli_terms] == ["ZZI", "IZZ"]


def test_a_pattern_makes_one_term_for_each_distinct_pauli_string_of_its_pairs():
    pairs = [(0, 1), (1, 0), (1, 2), (0, 1)]
    terms = {"ZZ": (0.0, 1.0), "XZ": 0.2}
    family = RandomHamiltonian(terms, 1.0, 3, steps=1, coupling=pairs)
    block = family.sample(random_state=2)
    # ZZ on (1, 0) and on the second (0, 1) repeats a string; XZ on (1, 0) is another one.
    labels = [label for _, label in block.pauli_terms]
    assert labels == ["ZZI", "IZZ", "XZI", "ZXI", "IXZ"]
    drawn = np.random.default_rng(2).uniform(size=2)
    assert np.allclose([-c for c, _ in block.pauli_terms[:2]], drawn)


def test_pauli_string_keys_and_array_ranges():
    terms = {"ZZ": np.array([-0.5, 0.5]), "XIZY": (0.0, 1.0), "Y": 0.2}
    block = RandomHamiltonian(terms, 1.0, 4, steps=1).sample(random_state=0)
    coefficients = {label: -c for c, label in block.pauli_terms}
    pairs = ["ZZII", "ZIZI", "ZIIZ", "IZZI", "IZIZ", "IIZZ"]
    assert list(coefficients) == [*pairs, "XIZY", "YIII", "IYII", "IIYI", "IIIY"]
    assert all(-0.5 <= coefficients[label] <= 0.5 for label in pairs)
    assert 0.0 <= coefficients["XIZY"] <= 1.0 and coefficients["IIIY"] == 0.2


def test_more_trotter_steps_approach_the_exact_evolution():
    n = 4
    kwargs = dict(terms={"ZZ": (-0.5, 0.5), "X": 0.1}, time=10.0, n_qubits=n)
    exact = unitary(RandomHamiltonian(**kwargs).sample(random_state=0))
    errors = [
        np.abs(unitary(RandomHamiltonian(**kwargs, steps=s).sample(0)) - exact).max()
        for s in (1, 4, 16, 64)
    ]
    assert errors == sorted(errors, reverse=True)
    assert errors[0] > 0.5 and errors[-1] < 0.05


# ---- validation ----


@pytest.mark.parametrize(
    "make",
    [
        lambda: RandomGates(("CNOT", "Q"), 5, 3),
        lambda: RandomGates((), 5, 3),
        lambda: RandomGates(("CNOT",), 5, 1),
        lambda: RandomGates(("H",), 0, 3),
        lambda: RandomGates(("CNOT",), 5, 3, coupling=[(0, 3)]),
        lambda: RandomGates.preset("G4", n_qubits=3, n_gates=5),
        lambda: RandomGates((np.eye(3),), 5, 3),
        lambda: RandomGates((np.ones((2, 2)),), 5, 3),
        lambda: RandomGates((np.full((2, 2), np.nan),), 5, 3),
        lambda: RandomHamiltonian({"ZZ": "a"}, 1.0, 3),
        lambda: RandomHamiltonian({"ZZ": (1.0, 0.0)}, 1.0, 3),
        lambda: RandomHamiltonian({"ZI": 1.0}, 1.0, 3),
        lambda: RandomHamiltonian({"ZZZ": 1.0}, 1.0, 4),
        lambda: RandomHamiltonian({"IIII": 1.0}, 1.0, 4),
        lambda: RandomHamiltonian({"ZZ": np.array([1.0, 0.0])}, 1.0, 3),
        lambda: RandomHamiltonian({"ZZ": float("nan")}, 1.0, 3),
        lambda: RandomHamiltonian({"ZZ": float("inf")}, 1.0, 3),
        lambda: RandomHamiltonian({"ZZ": (-np.inf, np.inf)}, 1.0, 3),
        lambda: RandomHamiltonian({"ZZ": np.array([np.nan, 1.0])}, 1.0, 3),
        lambda: RandomHamiltonian({}, 1.0, 3),
        lambda: RandomHamiltonian({"ZZ": 1.0}, 1.0, 1),
        lambda: RandomHamiltonian({"Z": 1.0}, 1.0, 2, steps=0),
        lambda: RandomHamiltonian({"Z": 1.0}, 1.0, 2, steps=1, order=3),
        lambda: RandomHamiltonian.preset("heisenberg", 3),
        lambda: RandomPhases(k=4, n_qubits=3),
        lambda: RandomGraphPhases(n_qubits=3, degree=1, bases="ZW"),
        lambda: RandomGraphPhases(n_qubits=3, degree=-1),
        lambda: RandomGraphPhases(n_qubits=3, degree=1, coupling=[(0, 3)]),
        lambda: RYRing(n_qubits=1),
        lambda: RandomRotations(n_qubits=2, n_layers=0),
        lambda: Haar(n_qubits=0),
    ],
)
def test_invalid_arguments_raise(make):
    with pytest.raises(ValueError):
        make()


# ---- through the model ----

QUBITS = 3


def _own_circuit():
    qc = CircuitBuilder(QUBITS)
    for q in range(QUBITS):
        qc.rx(0.4 * (q + 1), q)
    qc.cnot(0, 1).cnot(1, 2)
    return qc.to_block()


MODEL_BLOCKS = {
    "Haar": Haar(n_qubits=QUBITS).sample(0),
    "own pool": RandomGates(("H", "T", "CNOT"), 10, QUBITS).sample(0),
    "own Hamiltonian": RandomHamiltonian(
        {"XX": 0.5, "Z": (0.1, 0.3)}, 1.0, QUBITS, steps=4
    ).sample(0),
    "own circuit": _own_circuit(),
}


@pytest.mark.parametrize("name", MODEL_BLOCKS)
def test_runs_through_the_model_and_survives_save_and_load(name, tmp_path):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((6, 5, 1))
    y = X[:, :, 0]
    model = QuantumReservoirRegressor(
        [Encoding(in_features=1, rotation="RY"), MODEL_BLOCKS[name]]
    ).fit(X, y)
    predictions = model.predict(X)
    assert predictions.shape == (6, 5) and np.isfinite(predictions).all()

    model.save(tmp_path / "model")
    loaded = load_model(tmp_path / "model")
    assert np.allclose(loaded.predict(X), predictions, atol=1e-12)
