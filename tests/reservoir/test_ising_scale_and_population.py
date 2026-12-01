"""The hierarchical Ising law of `RandomHamiltonian(..., scale=...)`, the first-order
Trotter step, and the population encoding of `AngleEncoding(..., angle="population")`,
against the reference arrays (see `weak_readout_reference.py`; the tests that read
them skip without them) and against formulas.

The hierarchical law draws an instance from `np.random.default_rng(seed)`: a scale
`Js`, then the couplings pair by pair. The population encoding prepares the input
qubit in `sqrt(1 - s)|0> + sqrt(s)|1>`. The parameters must agree with the reference
to 1e-13 (numpy's uniform draws can differ in the last digits from one platform to
another), the unitaries to 1e-12.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from qrc_reference import phase_distance, unitary
from scipy.linalg import expm
from scipy.stats import norm
from weak_readout_reference import CASES, arrays

from eigenkit.configs import Variational
from eigenkit.core.blocks import AngleEncoding, TrotterBlock, assemble
from eigenkit.core.circuit import Circuit
from eigenkit.core.observables import from_string
from eigenkit.core.wire import circuit_spec_from_json, circuit_spec_to_json
from eigenkit.reservoir import RandomHamiltonian, Rolling, measure_reservoir


def chain(n: int) -> list[tuple[int, int]]:
    return [(i, i + 1) for i in range(n - 1)]


def hierarchical_ising(n: int, couplings: str = "all", time: float = 10.0, steps=None):
    """The hierarchical law: Js ~ N(0.75, 0.1), J_ij ~ U[-Js/2, Js/2], h = 0.1 Js."""
    coupling = None if couplings == "all" else chain(n)
    return RandomHamiltonian(
        {"ZZ": (-0.5, 0.5), "X": 0.1},
        time,
        n,
        steps,
        order=1,
        coupling=coupling,
        scale=norm(0.75, 0.1),
    )


def paulis(label: str) -> np.ndarray:
    single = {
        "I": np.eye(2),
        "X": np.array([[0, 1], [1, 0]]),
        "Y": np.array([[0, -1j], [1j, 0]]),
        "Z": np.diag([1, -1]),
    }
    out = np.eye(1)
    for letter in label:  # qubit 0 is the most significant
        out = np.kron(out, single[letter])
    return out


# --------------------------------------------------------------------------- #
# The hierarchical Ising law, with the general constructor
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("case", CASES["ising_params"], ids=lambda c: c["key"])
def test_scale_draws_the_reference_instance(case):
    """Every coupling J_ij in the reference edge order, and h = 0.1 Js, to 1e-13."""
    n, a = case["n"], arrays(case)
    terms = hierarchical_ising(n, case["couplings"]).hamiltonian_terms(case["seed"])
    zz = [(c, label) for c, label in terms if label.count("Z") == 2]
    x = [c for c, label in terms if label.count("X") == 1]
    edges = [tuple(i for i, p in enumerate(label) if p == "Z") for _, label in zz]
    assert edges == [tuple(e) for e in a["edges"].tolist()]
    np.testing.assert_allclose([c for c, _ in zz], a["J"], rtol=0, atol=1e-13)
    np.testing.assert_allclose(x, [float(a["h"])] * n, rtol=0, atol=1e-13)
    assert len(terms) == len(zz) + n


@pytest.mark.parametrize("case", CASES["ising_unitary"], ids=lambda c: c["key"])
def test_scale_gives_the_reference_evolution(case):
    family = hierarchical_ising(case["n"], case["couplings"], time=case["tau"])
    U = unitary(family.sample(random_state=case["seed"]))
    np.testing.assert_allclose(U, arrays(case)["U"], rtol=0, atol=1e-12)


@pytest.mark.parametrize("case", CASES["trotter"], ids=lambda c: c["key"])
def test_scale_gives_the_reference_first_order_trotter(case):
    """[prod CNOT RZ(2 J dt) CNOT . prod RX(2 h dt)]^steps of the same instance."""
    family = hierarchical_ising(
        case["n"], case["couplings"], time=case["tau"], steps=case["steps"]
    )
    U = unitary(family.sample(random_state=case["seed"]))
    np.testing.assert_allclose(U, arrays(case)["U"], rtol=0, atol=1e-12)


def test_trotter_step_is_cnot_rz_cnot_then_rx():
    """One first-order step: CNOT RZ(2 J dt) CNOT on every pair in the drawn order,
    then one RX(2 h dt) on every qubit."""
    n, time, steps = 3, 0.7, 2
    family = hierarchical_ising(n, time=time, steps=steps)
    terms = family.hamiltonian_terms(9)
    dt = time / steps
    expected = []
    for c, label in terms:
        sites = tuple(q for q, p in enumerate(label) if p != "I")
        if len(sites) == 2:
            expected += [
                ("CNOT", sites, None),
                ("RZ", sites[1:], 2 * c * dt),
                ("CNOT", sites, None),
            ]
        else:
            expected += [("RX", sites, 2 * c * dt)]
    gates = assemble([family.sample(9)]).gates
    got = [(g.name, g.qubits, g.params[0].value if g.params else None) for g in gates]
    assert len(got) == steps * len(expected) == steps * (3 * 3 + 3)
    for (name, qubits, angle), (e_name, e_qubits, e_angle) in zip(got, expected * steps):
        assert (name, qubits) == (e_name, e_qubits)
        if e_angle is None:
            assert angle is None
        else:
            assert angle == pytest.approx(e_angle, abs=1e-15)


def test_scale_multiplies_every_coefficient():
    """A range (low, high) is drawn on (s low, s high); a number becomes s c."""
    family = RandomHamiltonian(
        {"ZZ": (-1.0, 1.0), "X": 0.5}, 1.0, 3, scale=norm(2.0, 0.3)
    )
    rng = np.random.default_rng(7)
    s = rng.normal(2.0, 0.3)
    expected = list(rng.uniform(-s, s, size=3)) + [0.5 * s] * 3
    assert [c for c, _ in family.hamiltonian_terms(7)] == expected


def test_a_constant_scale_is_a_plain_factor():
    a = RandomHamiltonian({"ZZ": (-0.5, 0.5), "X": 0.1}, 1.0, 3, scale=2.0)
    b = RandomHamiltonian({"ZZ": (-1.0, 1.0), "X": 0.2}, 1.0, 3)
    assert a.hamiltonian_terms(3) == b.hamiltonian_terms(3)


def test_without_scale_the_couplings_are_drawn_from_the_range():
    family = RandomHamiltonian.preset("ising", 4)
    rng = np.random.default_rng(5)
    expected = list(rng.uniform(-0.5, 0.5, size=6)) + [0.1] * 4
    assert [c for c, _ in family.hamiltonian_terms(5)] == expected


def test_a_negative_scale_reverses_a_range():
    family = RandomHamiltonian({"ZZ": (-0.5, 1.0)}, 1.0, 3, scale=-2.0)
    expected = list(np.random.default_rng(4).uniform(-2.0, 1.0, size=3))
    assert [c for c, _ in family.hamiltonian_terms(4)] == expected


@pytest.mark.parametrize("scale", [np.nan, (1.0, 0.0), "large"])
def test_scale_is_checked(scale):
    with pytest.raises(ValueError, match="scale"):
        RandomHamiltonian({"X": 1.0}, 1.0, 2, scale=scale)


# --------------------------------------------------------------------------- #
# The Ising presets: time, coupling and order
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", ["ising", "ising_one_step"])
def test_time_and_coupling_reach_the_ising_presets(name):
    family = RandomHamiltonian.preset(name, 4, time=2.5, coupling=chain(4))
    assert family.time == 2.5
    assert family.coupling == tuple(chain(4))
    pairs = [label for _, label in family.hamiltonian_terms(1) if label.count("Z") == 2]
    assert pairs == ["ZZII", "IZZI", "IIZZ"]
    default = RandomHamiltonian.preset(name, 4)
    assert default.time == 10.0
    assert default.coupling is None


@pytest.mark.parametrize("name", ["ising", "ising_one_step"])
def test_coupling_by_name(name):
    assert RandomHamiltonian.preset(name, 5, coupling="chain") == (
        RandomHamiltonian.preset(name, 5, coupling=chain(5))
    )
    assert RandomHamiltonian.preset(name, 5, coupling="all") == (
        RandomHamiltonian.preset(name, 5)
    )


@pytest.mark.parametrize("coupling", ["ring", "Chain", ""])
def test_coupling_name_is_checked(coupling):
    with pytest.raises(ValueError, match="coupling"):
        RandomHamiltonian.preset("ising", 4, coupling=coupling)


def test_order_reaches_the_trotter_block():
    second = RandomHamiltonian.preset("ising", 3, steps=4)
    first = RandomHamiltonian.preset("ising", 3, steps=4, order=1)
    assert second.sample(2).order == 2
    assert first.sample(2).order == 1
    one_step = RandomHamiltonian.preset("ising_one_step", 3, order=1)
    assert one_step.sample(2).order == 1
    assert one_step.sample(2).steps == 1
    assert RandomHamiltonian.preset("ising_one_step", 3).sample(2).order == 2


def test_the_exact_ising_preset_is_the_family_written_out():
    """The exact evolution has the default order, so the preset equals the family
    written out."""
    assert RandomHamiltonian.preset("ising", 4) == RandomHamiltonian(
        {"ZZ": (-0.5, 0.5), "X": 0.1}, 10.0, 4
    )


@pytest.mark.parametrize("order", [0, 3])
def test_order_is_checked(order):
    with pytest.raises(ValueError, match="order"):
        RandomHamiltonian.preset("ising", 3, steps=2, order=order)


# --------------------------------------------------------------------------- #
# TrotterBlock: one rotation for a one-qubit term
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("letter", ["X", "Y", "Z"])
def test_a_one_qubit_term_is_one_rotation(letter):
    """exp(i c P t) = R_P(-2 c t), with R_P(theta) = exp(-i theta P / 2)."""
    c, t = 0.37, 0.9
    label = "I" + letter + "I"
    gates = assemble([TrotterBlock(((c, label),), time=t)]).gates
    assert [(g.name, g.qubits) for g in gates] == [("R" + letter, (1,))]
    assert gates[0].params[0].value == pytest.approx(-2 * c * t, abs=1e-15)
    U = unitary(TrotterBlock(((c, label),), time=t))
    np.testing.assert_allclose(U, expm(1j * c * t * paulis(label)), atol=1e-12)


def test_trotter_block_gives_the_evolution_at_first_and_second_order():
    """A mixed Hamiltonian against exp(i H t), first and second order."""
    terms = ((0.3, "XI"), (-0.2, "IY"), (0.5, "ZZ"), (0.1, "XY"), (0.25, "IZ"))
    H = sum(c * paulis(label) for c, label in terms)
    exact = expm(1j * 0.8 * H)
    for order, steps in ((1, 400), (2, 40)):
        U = unitary(TrotterBlock(terms, time=0.8, steps=steps, order=order))
        assert phase_distance(U, exact) < 2e-3


# --------------------------------------------------------------------------- #
# The population encoding
# --------------------------------------------------------------------------- #
def population(n: int = 1, rotation: str = "RY") -> AngleEncoding:
    return AngleEncoding(n, rotation, angle="population")


def angles(s) -> np.ndarray:
    """The formula, written here: theta = 2 arcsin(sqrt(s))."""
    return 2.0 * np.arcsin(np.sqrt(np.asarray(s, dtype=float)))


@pytest.mark.parametrize("s", [0.0, 0.1, 0.5, 0.93, 1.0])
def test_population_prepares_the_input_state(s):
    psi = Circuit(assemble([population()]), None, "numpy").statevector(np.zeros(0), [s])
    np.testing.assert_allclose(np.asarray(psi), [np.sqrt(1 - s), np.sqrt(s)], atol=1e-15)


def test_population_with_rx_sets_the_same_populations():
    s = np.array([[0.2, 0.7]])
    psi = Circuit(assemble([population(2, "RX")]), None, "numpy").statevector(
        np.zeros(0), s
    )
    expected = np.kron([1 - 0.2, 0.2], [1 - 0.7, 0.7])
    np.testing.assert_allclose(np.abs(np.asarray(psi)[0]) ** 2, expected, atol=1e-15)


def test_population_maps_only_its_own_inputs():
    """Between linear blocks, the map sits on the inputs of the population block."""
    spec = assemble([AngleEncoding(2), population(1), AngleEncoding(1, "RX")])
    assert spec.input_maps == (None, None, "population", None)
    assert assemble([AngleEncoding(3)]).input_maps == ()


def test_every_circuit_call_reads_the_angle():
    """The population circuit on s equals the linear circuit on 2 arcsin(sqrt(s)),
    for every way of running it."""
    blocks = lambda enc: [enc, Variational(depth=1)]  # noqa: E731
    obs = [from_string("Z0"), from_string("X1 Z2")]
    mapped = Circuit(assemble(blocks(population(3))), obs, "numpy")
    plain = Circuit(assemble(blocks(AngleEncoding(3))), obs, "numpy")
    w = np.random.default_rng(1).uniform(-1, 1, mapped.spec.n_weights)
    s = np.random.default_rng(2).uniform(0, 1, (4, 3))
    a = angles(s)
    for one, other in [
        (mapped(w, s), plain(w, a)),
        (mapped(w, s[0]), plain(w, a[0])),
        (mapped.statevector(w, s), plain.statevector(w, a)),
        (mapped.density_matrix(w, s), plain.density_matrix(w, a)),
        (mapped.probabilities(w, s[1]), plain.probabilities(w, a[1])),
        (mapped.zero_state_probability(w, s[2]), plain.zero_state_probability(w, a[2])),
        (mapped.zero_state_probabilities(w, s), plain.zero_state_probabilities(w, a)),
        (mapped.jacobian(w, s[3]), plain.jacobian(w, a[3])),
    ]:
        np.testing.assert_allclose(one, other, atol=1e-12)


def test_input_jacobian_is_with_respect_to_the_raw_input():
    """Against central finite differences of the circuit itself."""
    circuit = Circuit(
        assemble([population(2), Variational(depth=1)]), from_string("Z0 Z1"), "numpy"
    )
    w = np.random.default_rng(3).uniform(-1, 1, circuit.spec.n_weights)
    s = np.array([0.3, 0.65])
    _, grad = circuit.jacobian(w, s, input_grad=True)
    eps = 1e-6
    numeric = [
        (circuit(w, s + eps * e) - circuit(w, s - eps * e)) / (2 * eps) for e in np.eye(2)
    ]
    np.testing.assert_allclose(grad, numeric, atol=1e-7)


def test_torch_differentiates_through_the_population_map():
    torch = pytest.importorskip("torch")
    spec = assemble([population(2), Variational(depth=1)])
    circuit = Circuit(spec, from_string("Z0 Z1"), "numpy", interface="torch")
    reference = Circuit(spec, from_string("Z0 Z1"), "numpy")
    w_np = np.random.default_rng(4).uniform(-1, 1, spec.n_weights)
    s_np = np.array([0.3, 0.65])
    w = torch.tensor(w_np, requires_grad=True)
    s = torch.tensor(s_np, requires_grad=True)
    value = circuit(w, s)
    assert value.item() == pytest.approx(reference(w_np, s_np), abs=1e-12)
    value.backward()
    _, expected = reference.jacobian(w_np, s_np, input_grad=True)
    np.testing.assert_allclose(s.grad.numpy(), expected, atol=1e-10)


def test_population_clips_with_a_warning():
    circuit = Circuit(assemble([population()]), None, "numpy")
    with pytest.warns(RuntimeWarning, match="clipped"):
        high = circuit.statevector(np.zeros(0), [1.05])
    with pytest.warns(RuntimeWarning, match="clipped"):
        low = circuit.statevector(np.zeros(0), [-0.2])
    np.testing.assert_allclose(np.abs(high), [0.0, 1.0], atol=1e-15)
    np.testing.assert_allclose(np.abs(low), [1.0, 0.0], atol=1e-15)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        circuit.statevector(np.zeros(0), [1.0])


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_population_rejects_inputs_that_are_not_finite(bad):
    circuit = Circuit(assemble([population()]), None, "numpy")
    with pytest.raises(ValueError, match="finite"):
        circuit.statevector(np.zeros(0), [bad])


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (dict(angle="amplitude"), "angle must be"),
        (dict(rotation="RZ", angle="population"), "'RX' or 'RY'"),
        (dict(scale=2.0, angle="population"), "no scale"),
    ],
)
def test_population_encoding_is_checked(kwargs, match):
    with pytest.raises(ValueError, match=match):
        AngleEncoding(2, **kwargs)


def test_population_is_saved():
    block = population(2, "RX")
    assert AngleEncoding.from_dict(block.to_dict()) == block
    old = AngleEncoding(2).to_dict()
    del old["angle"]  # a model saved before the field existed
    assert AngleEncoding.from_dict(old) == AngleEncoding(2)
    spec = assemble([AngleEncoding(1), population(1)])
    assert circuit_spec_from_json(circuit_spec_to_json(spec)) == spec


def test_input_maps_are_checked():
    from eigenkit.core.ir import CircuitSpec

    with pytest.raises(ValueError, match="one entry per input"):
        CircuitSpec(1, 0, 2, (), input_maps=("population",))
    with pytest.raises(ValueError, match="input map"):
        CircuitSpec(1, 0, 1, (), input_maps=("sqrt",))
    assert CircuitSpec(1, 0, 1, (), input_maps=(None,)).input_maps == ()


def population_recursion(U: np.ndarray, s: np.ndarray, n: int) -> np.ndarray:
    """rho -> U (|psi(s)><psi(s)| (x) Tr_0 rho) U^dag, then <Z_q> for every qubit."""
    Z = [paulis("I" * q + "Z" + "I" * (n - q - 1)) for q in range(n)]

    def psi(x):
        v = np.array([np.sqrt(1 - x), np.sqrt(x)])
        return np.outer(v, v)

    d = 2 ** (n - 1)
    rho = np.kron(psi(s[0]), np.diag([1.0] + [0.0] * (d - 1)))
    out = []
    for t, x in enumerate(s):
        if t > 0:
            rho = np.kron(psi(x), np.einsum("aiaj->ij", rho.reshape(2, d, 2, d)))
        rho = U @ rho @ U.conj().T
        out.append([np.real(np.trace(z @ rho)) for z in Z])
    return np.array(out)


def test_a_reservoir_with_the_population_encoding_is_the_population_recursion():
    n, T = 4, 30
    block = hierarchical_ising(n, time=3.0).sample(random_state=1)
    obs = [from_string(f"Z{q}") for q in range(n)]
    circuit = Circuit(assemble([population(), block]), obs, "numpy")
    s = np.random.default_rng(0).uniform(0, 1, T)
    ours, _ = measure_reservoir(
        circuit, Rolling(input_reset=True), s.reshape(1, T, 1), np.empty(0)
    )
    np.testing.assert_allclose(
        np.asarray(ours)[0], population_recursion(unitary(block), s, n), atol=1e-12
    )


def test_a_windowed_reservoir_reads_the_angle_too():
    """The window path repeats the step circuit over its inputs; every copy keeps
    the map."""
    n, T = 3, 12
    block = hierarchical_ising(n, time=2.0).sample(random_state=4)
    obs = [from_string(f"Z{q}") for q in range(n)]
    s = np.random.default_rng(5).uniform(0, 1, (1, T, 1))
    policy = Rolling(window=3, input_reset=True)
    mapped = Circuit(assemble([population(), block]), obs, "numpy")
    plain = Circuit(assemble([AngleEncoding(1), block]), obs, "numpy")
    ours, _ = measure_reservoir(mapped, policy, s, np.empty(0))
    reference, _ = measure_reservoir(plain, policy, angles(s), np.empty(0))
    np.testing.assert_allclose(ours, reference, atol=1e-12)
