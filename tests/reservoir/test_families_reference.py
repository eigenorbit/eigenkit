"""The families against reference circuits in Qiskit, drawn with the same seed.

Each reference builder draws from an explicit `np.random.Generator`, in the order
of the family it checks. Qiskit puts qubit 0 on the least significant bit and
eigenkit on the most significant one. Circuits of gates on qubit indices are
compared after reversing the qubit order of the Qiskit matrix. A dense matrix and a
Pauli string read the same in both libraries, so the Haar and Hamiltonian families
are compared as matrices.
"""

from __future__ import annotations

import itertools
from functools import reduce

import numpy as np
import pytest
from qrc_reference import phase_distance, reverse_qubits, unitary
from scipy.stats import unitary_group

from eigenkit.reservoir import (
    Haar,
    RandomGates,
    RandomGraphPhases,
    RandomHamiltonian,
    RandomPhases,
    RandomRotations,
)


qiskit = pytest.importorskip("qiskit")
from qiskit.circuit.library import (  # noqa: E402
    DiagonalGate,
    PauliEvolutionGate,
    UnitaryGate,
)
from qiskit.quantum_info import Operator, SparsePauliOp, random_unitary  # noqa: E402
from qiskit.synthesis import SuzukiTrotter  # noqa: E402


SEEDS = range(3)
LINE = {0: {1}, 1: {0, 2}, 2: {1, 3}, 3: {2}}
HAD = np.array([[1, 1], [1, -1]]) / np.sqrt(2)


def from_qiskit(qc) -> np.ndarray:
    """The matrix of a Qiskit circuit with qubit 0 as the most significant bit."""
    return reverse_qubits(Operator(qc).data)


def block_edges(qubits, adj):
    if adj is None:
        return list(itertools.combinations(qubits, 2))
    return [(a, b) for a in qubits for b in adj.get(a, ()) if b in set(qubits) and a < b]


def circuit_g(nqbits, gate_set_name, depth, rng, adj=None):
    gates = {
        "G1": ["CNOT", "H", "X"],
        "G2": ["CNOT", "H", "S"],
        "G3": ["CNOT", "H", "T"],
    }[gate_set_name]
    qc = qiskit.QuantumCircuit(nqbits)
    qubits = list(range(nqbits))
    edges = block_edges(qubits, adj)
    for _ in range(nqbits * depth):
        g = gates[rng.integers(len(gates))]
        if g == "CNOT":
            a, b = edges[rng.integers(len(edges))]
            qc.cx(int(a), int(b))
        else:
            q = qubits[rng.integers(len(qubits))]
            {"H": qc.h, "X": qc.x, "S": qc.s, "T": qc.t}[g](int(q))
    return qc


def build_random_gates(nq, num_gates, gates_set, rng):
    """Gates on ordered pairs, with one generator for every draw."""
    qc = qiskit.QuantumCircuit(nq)
    gate_fns = {"X": qc.x, "S": qc.s, "H": qc.h, "T": qc.t}
    for _ in range(num_gates):
        gate = gates_set[rng.integers(len(gates_set))]
        if gate == "CNOT":
            q1, q2 = rng.choice(nq, 2, replace=False)
            qc.cx(int(q1), int(q2))
        else:
            gate_fns[gate](int(rng.integers(nq)))
    return qc


def circuit_d2_random(qc, expected_degree, basis, rng, adj=None):
    """One layer; D2 is the layers `"Z"`, D2,XZ `"ZX"` and D2,XZY `"YZX"`."""
    nqbits = qc.num_qubits
    qubits = list(range(nqbits))
    p = expected_degree / (nqbits - 1)
    chosen_edges = [(a, b) for (a, b) in block_edges(qubits, adj) if rng.random() < p]
    phis_1q = rng.uniform(0, 2 * np.pi, size=nqbits)
    phis_2q = rng.uniform(0, 2 * np.pi, size=max(len(chosen_edges), 1))
    rot1, rot2 = {"Z": (qc.rz, qc.rzz), "X": (qc.rx, qc.rxx), "Y": (qc.ry, qc.ryy)}[basis]
    for q in qubits:
        qc.h(q)
    for q, phi in zip(qubits, phis_1q):
        rot1(2 * phi, q)
    for (u, v), phi in zip(chosen_edges, phis_2q):
        rot2(2 * phi, u, v)
    for q in qubits:
        qc.h(q)


def build_mg(nqbits, num_gates, rng):
    qc = qiskit.QuantumCircuit(nqbits)
    for _ in range(num_gates):
        q1, q2 = rng.choice(nqbits, 2, replace=False)
        A = unitary_group.rvs(2, random_state=rng)
        B = unitary_group.rvs(2, random_state=rng)
        B = B / np.sqrt(np.linalg.det(B)) * np.sqrt(np.linalg.det(A))
        G = np.array(
            [
                [A[0, 0], 0, 0, A[0, 1]],
                [0, B[0, 0], B[0, 1], 0],
                [0, B[1, 0], B[1, 1], 0],
                [A[1, 0], 0, 0, A[1, 1]],
            ]
        )
        qc.unitary(G, [int(q1), int(q2)], label="MG")
    return qc


def build_dk(nqbits, k, rng):
    qc = qiskit.QuantumCircuit(nqbits)
    groups = list(itertools.combinations(range(nqbits), k))
    phis = rng.uniform(0, 2 * np.pi, size=(len(groups), 2**k))
    for group, phi in zip(groups, phis):
        qc.append(UnitaryGate(np.diag(np.exp(1j * phi))), list(group))
    return qc


def build_dn(nqbits, rng):
    qc = qiskit.QuantumCircuit(nqbits)
    phis = rng.uniform(0, 2 * np.pi, size=2**nqbits)
    qc.append(DiagonalGate(np.exp(1j * phis).tolist()), list(range(nqbits)))
    return qc


def build_ising(nqbits, t, rng):
    base = "I" * nqbits
    terms = []
    for i, j in itertools.combinations(range(nqbits), 2):
        name = base[:i] + "Z" + base[i + 1 : j] + "Z" + base[j + 1 :]
        terms.append((name, rng.normal(0.75, 0.1)))
    for q in range(nqbits):
        terms.append((base[:q] + "X" + base[q + 1 :], rng.normal(1.0, 0.1)))
    evo = PauliEvolutionGate(
        SparsePauliOp.from_list(terms),
        time=t,
        synthesis=SuzukiTrotter(order=2, reps=1),
    )
    qc = qiskit.QuantumCircuit(nqbits)
    qc.append(evo, range(nqbits))
    return qc.decompose()


def build_haar(nqbits, rng):
    qc = qiskit.QuantumCircuit(nqbits)
    qc.append(UnitaryGate(random_unitary(2**nqbits, seed=rng).data), range(nqbits))
    return qc


def build_random_rotation(nqbits, n_layers, rng):
    qc = qiskit.QuantumCircuit(nqbits)
    for _ in range(n_layers):
        for q in range(nqbits):
            theta = rng.uniform(0, 2 * np.pi)
            phi = rng.uniform(0, 2 * np.pi)
            lam = rng.uniform(0, 2 * np.pi)
            qc.u(theta, phi, lam, q)
        for q in range(nqbits - 1):
            qc.cx(q, q + 1)
    return qc


@pytest.mark.parametrize("adj", [None, LINE], ids=["all pairs", "line"])
@pytest.mark.parametrize("name", ["G1", "G2", "G3"])
def test_g_circuits_draw_the_reference_circuit_on_all_pairs_and_on_a_line(name, adj):
    n, depth = 4, 10
    coupling = block_edges(list(range(n)), adj)
    family = RandomGates.preset(name, n_qubits=n, n_gates=n * depth, coupling=coupling)
    for seed in SEEDS:
        expected = from_qiskit(
            circuit_g(n, name, depth, np.random.default_rng(seed), adj)
        )
        assert phase_distance(unitary(family.sample(seed)), expected) < 1e-12


@pytest.mark.parametrize(
    "name, pool", [("G1", "CNOT H X"), ("G2", "CNOT H S"), ("G3", "CNOT H T")]
)
def test_g_circuits_on_ordered_pairs_draw_the_reference_circuit(name, pool):
    n, n_gates = 4, 40
    family = RandomGates.preset(name, n_qubits=n, n_gates=n_gates)
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        expected = from_qiskit(build_random_gates(n, n_gates, pool.split(), rng))
        assert phase_distance(unitary(family.sample(seed)), expected) < 1e-12


@pytest.mark.parametrize("adj", [None, LINE], ids=["all pairs", "line"])
@pytest.mark.parametrize("degree", [0.0, 1.5])
@pytest.mark.parametrize("bases", ["Z", "ZX" * 2, "YZX" * 2])
def test_graph_phases_draw_the_reference_circuit(bases, degree, adj):
    # Degree 0 leaves every graph empty, which still draws one two-qubit phase.
    n = 4
    coupling = None if adj is None else block_edges(list(range(n)), adj)
    family = RandomGraphPhases(n, degree, bases, coupling=coupling)
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        qc = qiskit.QuantumCircuit(n)
        for basis in bases:
            circuit_d2_random(qc, degree, basis, rng, adj)
        assert phase_distance(unitary(family.sample(seed)), from_qiskit(qc)) < 1e-12


def test_random_graph_phases_keep_the_order_of_the_coupling():
    # From qubit 8 up, a set of qubits is not in sorted order, so neither are the
    # edges it gives; each edge then takes the phase drawn in that order.
    n = 10
    star = {0: {9, 2, 5}, 2: {0}, 5: {0}, 9: {0}}
    edges = block_edges(list(range(n)), star)
    assert edges != sorted(edges)
    family = RandomGraphPhases(n, n - 1, "Z", coupling=edges)
    qc = qiskit.QuantumCircuit(n)
    circuit_d2_random(qc, n - 1, "Z", np.random.default_rng(0), star)
    assert phase_distance(unitary(family.sample(0)), from_qiskit(qc)) < 1e-12


def test_matchgates_draw_the_reference_circuit():
    n, num_gates = 4, 10
    family = RandomGates.preset("MG", n_qubits=n, n_gates=num_gates)
    for seed in SEEDS:
        expected = from_qiskit(build_mg(n, num_gates, np.random.default_rng(seed)))
        assert phase_distance(unitary(family.sample(seed)), expected) < 1e-12


@pytest.mark.parametrize("k", [2, 3, 4])
def test_phases_draw_the_reference_diagonal_between_the_hadamard_layers(k):
    n = 4
    Hn = reduce(np.kron, [HAD] * n)
    build = build_dn if k == n else (lambda n, rng: build_dk(n, k, rng))
    for seed in SEEDS:
        diagonal = Hn @ unitary(RandomPhases(k=k, n_qubits=n).sample(seed)) @ Hn
        expected = from_qiskit(build(n, np.random.default_rng(seed)))
        assert phase_distance(diagonal, expected) < 1e-12


def test_ising_one_step_draws_the_reference_trotter_circuit():
    n = 4
    family = RandomHamiltonian.preset("ising_one_step", n_qubits=n)
    for seed in SEEDS:
        expected = Operator(build_ising(n, 10.0, np.random.default_rng(seed))).data
        assert phase_distance(unitary(family.sample(seed)), expected) < 1e-12


def test_haar_family_draws_the_reference_unitary():
    n = 3
    for seed in SEEDS:
        expected = Operator(build_haar(n, np.random.default_rng(seed))).data
        assert np.abs(unitary(Haar(n_qubits=n).sample(seed)) - expected).max() < 1e-12


def test_random_rotations_draw_the_reference_circuit():
    n, n_layers = 3, 10
    family = RandomRotations(n_qubits=n, n_layers=n_layers)
    for seed in SEEDS:
        expected = from_qiskit(
            build_random_rotation(n, n_layers, np.random.default_rng(seed))
        )
        assert phase_distance(unitary(family.sample(seed)), expected) < 1e-12
