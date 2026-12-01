"""Tests for reservoir_report: the rows for a built-in family and for a user's own
reservoir, and the provider table."""

from __future__ import annotations

import functools
import re
import warnings

import numpy as np
import pytest
from scipy.linalg import block_diag
from scipy.stats import unitary_group
from sklearn.base import clone

from eigenkit import Encoding, Noise, NumpyConfig, QuantumReservoirRegressor, Variational
from eigenkit.core.backends._sampling import plan_measurements
from eigenkit.core.blocks import assemble
from eigenkit.core.builder import CircuitBuilder
from eigenkit.core.circuit import Circuit
from eigenkit.core.ir import Scale
from eigenkit.reservoir import (
    Haar,
    RandomGates,
    RandomHamiltonian,
    effective_rank,
    fourier_energy,
    information_processing_capacity,
    kl_expressibility,
    krylov_complexity,
    level_spacing_ratio,
    majorization,
    order_statistics_score,
    reservoir_report,
)


pytest.importorskip("pandas")

FAMILY_ROWS = [
    "majorization gap",
    "ORS gap, K = 4",
    "ORS gap, K = 8",
    "KL expressibility",
]
MODEL_ROWS = [
    "level spacing ratio",
    "Krylov complexity",
    "effective rank",
    "fading memory",
    "input separability",
    "memory capacity",
    "IPC, degree 2",
    "IPC, degree 3",
    "Fourier energy",
]
SMALL = {"n_instances": 20, "n_steps": 200}


def _series():
    x = np.random.default_rng(0).uniform(size=(1, 60, 1))
    return x, np.roll(x[:, :, 0], 1, axis=1)


def _own_circuit(seed):
    rng = np.random.default_rng(seed)
    qc = CircuitBuilder(3)
    for q in range(3):
        qc.rx(rng.uniform(0, 2 * np.pi), q)
        qc.rz(rng.uniform(0, 2 * np.pi), q)
    qc.cnot(0, 1).cnot(1, 2).cnot(2, 0)
    return qc.to_block()


def _numbers(metrics):
    return [v for v in metrics["value"] if not isinstance(v, (str, tuple))]


def _fit(block, encoding=None, x=None, **kwargs):
    """Fit a rolling model on `x`, with the blocks `block` (a block or a list)."""
    x, y = _series() if x is None else (x, np.roll(x[:, :, 0], 1, axis=1))
    options = {
        "features": ["Z0", "X0", "Z1", "X1", "Z2", "X2"],
        "state_policy": "rolling",
        "window": 4,
        "input_reset": True,
        "washout": 5,
    }
    model = QuantumReservoirRegressor(
        [
            encoding or Encoding(in_features=1, rotation="RY"),
            *(block if isinstance(block, list) else [block]),
        ],
        **{**options, **kwargs},
    )
    return model.fit(x, y), x


def _values(metrics, column="value"):
    return dict(zip(metrics["metric"], metrics[column]))


def test_built_in_family_gives_every_row():
    family = RandomGates.preset("G3", n_qubits=3, n_gates=40)
    model, x = _fit(family.sample(random_state=0))
    metrics, providers = reservoir_report(
        model, x, family=family, providers=["numpy"], **SMALL
    )
    assert list(metrics["metric"]) == FAMILY_ROWS + MODEL_ROWS
    values = _values(metrics)
    references = _values(metrics, "reference")
    assert values["input separability"] == "pass"
    assert "GOE 0.53" in references["level spacing ratio"]
    assert "(bootstrap); Haar " in references["majorization gap"]
    assert "at this size" in references["majorization gap"]
    assert references["KL expressibility"].startswith("sampling floor ")
    assert len(values["Fourier energy"]) == 1
    assert 0 < values["memory capacity"] <= 6
    assert np.isfinite(_numbers(metrics)).all()
    # The rolling window with input reset runs 3 qubits, with a Reset of the input.
    assert providers.loc[0, "gates"] == "pass" and providers.loc[0, "qubits"] == 3
    # The instances are the family's samples 0 to n_instances - 1, from |0…0⟩.
    circuits = [
        Circuit(assemble([family.sample(i)]), None, "numpy")
        for i in range(SMALL["n_instances"])
    ]
    states = np.array([c.statevector(np.zeros(0), np.zeros(0)) for c in circuits])
    probs = np.abs(states) ** 2
    found = majorization(probs, random_state=42)
    error = found.std_error[np.argmax(np.abs(found.std - found.haar_std))]
    assert values["majorization gap"] == pytest.approx(found.gap, abs=1e-12)
    assert references["majorization gap"].startswith(f"± {error:.2g} (bootstrap)")
    for K in (4, 8):
        assert values[f"ORS gap, K = {K}"] == pytest.approx(
            order_statistics_score(probs, K), abs=1e-12
        )
    assert values["KL expressibility"] == pytest.approx(
        kl_expressibility(states), abs=1e-12
    )


def test_haar_references_give_the_mean_and_spread_of_haar_ensembles():
    """Each reference is the mean and spread of the metric over ten Haar ensembles
    of the family's size, or over ten Haar unitaries of the reservoir's size for the
    Krylov complexity; a hundred drawn here give their true values."""
    model, x = _fit(_own_circuit(0))
    metrics, _ = reservoir_report(model, x, family=Haar(4), n_instances=50, n_steps=200)
    references = _values(metrics, "reference")
    rng = np.random.default_rng(5)
    drawn = {name: [] for name in FAMILY_ROWS}
    for _ in range(100):
        z = rng.normal(size=(50, 16)) + 1j * rng.normal(size=(50, 16))
        states = z / np.linalg.norm(z, axis=1, keepdims=True)
        probs = np.abs(states) ** 2
        drawn["majorization gap"].append(majorization(probs, n_bootstrap=2).gap)
        drawn["ORS gap, K = 4"].append(order_statistics_score(probs, 4))
        drawn["ORS gap, K = 8"].append(order_statistics_score(probs, 8))
        drawn["KL expressibility"].append(kl_expressibility(states))
    drawn["Krylov complexity"] = [
        krylov_complexity(unitary_group.rvs(8, random_state=rng)) for _ in range(100)
    ]
    for name in drawn:
        found = re.search(r"(?:Haar|floor) (\S+) ± ([^\s,]+)", references[name])
        mean, spread = float(found[1]), float(found[2])
        true_mean, true_spread = np.mean(drawn[name]), np.std(drawn[name])
        assert abs(mean - true_mean) < 3 * true_spread / np.sqrt(10), name
        assert 0.4 < spread / true_spread < 1.6, name


def test_own_circuit_reports_without_a_family():
    model, x = _fit(_own_circuit(0))
    metrics, providers = reservoir_report(model, x, **SMALL)
    assert list(metrics["metric"]) == MODEL_ROWS
    assert providers.empty


@pytest.mark.parametrize(
    "family",
    [
        RandomGates(("H", "T", "MG"), n_gates=30, n_qubits=3),
        RandomHamiltonian({"ZZ": (-1.0, 1.0), "X": 0.5}, time=2.0, n_qubits=3, steps=2),
        _own_circuit,
    ],
    ids=["own pool", "own Hamiltonian", "own circuit"],
)
def test_own_family_reports_as_the_built_in_families(family):
    model, x = _fit(getattr(family, "sample", family)(0))
    metrics, _ = reservoir_report(model, x, family=family, **SMALL)
    assert list(metrics["metric"]) == FAMILY_ROWS + MODEL_ROWS
    assert np.isfinite(_numbers(metrics)).all()


def test_matchgates_are_compared_on_the_outcomes_they_reach():
    # Matchgates keep the parity of |0000>, so half of the outcomes never occur.
    family = RandomGates.preset("MG", n_qubits=4, n_gates=40)
    model, x = _fit(family.sample(random_state=0))
    metrics, _ = reservoir_report(model, x, family=family, n_instances=50, n_steps=200)
    assert _values(metrics)["KL expressibility"] < 0.1
    references = _values(metrics, "reference")
    for name in ("majorization gap", "ORS gap, K = 4", "KL expressibility"):
        assert references[name].endswith(" on 8 of 16 outcomes")


def test_family_that_stays_at_zero_gives_one_n_a_row():
    family = RandomHamiltonian({"ZZ": (-0.5, 0.5)}, 10.0, 3)
    model, x = _fit(_own_circuit(0))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        metrics, _ = reservoir_report(model, x, family=family, **SMALL)
    assert list(metrics["metric"][:1]) == ["family metrics"]
    assert _values(metrics)["family metrics"] == "n/a"
    assert "ORS gap, K = 4" not in list(metrics["metric"])


def test_a_family_too_large_to_draw_gives_the_size_row():
    def family(seed):
        assert seed == 0
        return _own_circuit(seed)

    model, x = _fit(_own_circuit(0))
    metrics, _ = reservoir_report(model, x, family=family, n_instances=2**14)
    assert "too many" in _values(metrics, "reference")["family metrics"]


def test_a_family_whose_instances_read_inputs_raises():
    model, x = _fit(_own_circuit(0))
    with pytest.raises(ValueError, match="fixed circuit"):
        reservoir_report(model, x, family=lambda seed: _input_gates(1), n_instances=2**14)


def test_a_circuit_too_wide_to_simulate_gives_one_n_a_row(monkeypatch):
    monkeypatch.setattr("eigenkit.reservoir.diagnostics._MAX_EXACT_QUBITS", 2)
    model, x = _fit(_own_circuit(0), input_reset=False)
    metrics, _ = reservoir_report(model, x, **SMALL)
    assert list(metrics["metric"])[-1] == "feature metrics"
    reason = _values(metrics, "reference")["feature metrics"]
    assert reason == "3 qubits are too many to simulate exactly"


DENSITY_LIMIT = (
    "a density matrix of 3 qubits (input reset or noise) is too slow to simulate; "
    "the limit is 2"
)


@pytest.mark.parametrize(
    "options, limit, reason",
    [
        ({"window": None}, 2, DENSITY_LIMIT),
        ({}, 2, DENSITY_LIMIT),
        (
            {"input_reset": False, "provider": NumpyConfig(Noise(amplitude_damping=0.1))},
            2,
            DENSITY_LIMIT,
        ),
        ({}, 3, None),
        ({"window": 1}, 2, None),
        ({"input_reset": False}, 2, None),
    ],
    ids=[
        "every input",
        "window of 4",
        "noise",
        "at the limit",
        "window of 1",
        "statevector",
    ],
)
def test_a_density_matrix_above_the_limit_gives_one_n_a_row(
    monkeypatch, options, limit, reason
):
    # NumPy keeps the 3 qubits of the step circuit, with a Reset of the input qubit
    # between two inputs of a window, which, like noise, needs the density matrix.
    monkeypatch.setattr("eigenkit.reservoir.diagnostics._REPORT_DENSITY_QUBITS", limit)
    model, x = _fit(_own_circuit(0), **options)
    metrics, _ = reservoir_report(model, x, **SMALL)
    references = _values(metrics, "reference")
    assert references.get("feature metrics") == reason
    assert ("effective rank" in references) == (reason is None)


def test_two_qubit_family_skips_the_ors_rows_that_do_not_fit():
    family = RandomGates.preset("G3", n_qubits=2, n_gates=20)
    model, x = _fit(family.sample(random_state=0), features=["Z0", "X0", "Z1", "X1"])
    metrics, _ = reservoir_report(model, x, family=family, **SMALL)
    names = list(metrics["metric"])
    assert "ORS gap, K = 4" in names and "ORS gap, K = 8" not in names


def test_a_series_the_memory_checks_cannot_use_gives_n_a():
    model, x = _fit(_own_circuit(0))
    x = x.copy()
    x[0, :59] = 0.0  # fading_memory then has two equal series
    metrics, _ = reservoir_report(model, x, **SMALL)
    assert _values(metrics)["fading memory"] == "n/a"
    assert _values(metrics)["input separability"] == "pass"


def test_feature_rows_are_exact_for_a_model_with_shots():
    pytest.importorskip("qiskit_aer")
    from eigenkit.configs import QiskitAerConfig

    provider = QiskitAerConfig(shots=100, seed_simulator=1)
    shot_model, x = _fit(_own_circuit(0), provider=provider)
    exact_model, _ = _fit(_own_circuit(0))
    record = shot_model.run_record_
    shot_metrics, _ = reservoir_report(shot_model, x, **SMALL)
    exact_metrics, _ = reservoir_report(exact_model, x, **SMALL)
    assert shot_model.run_record_ is record
    shots, exact = _values(shot_metrics), _values(exact_metrics)
    assert shots.pop("effective rank") <= 6
    exact.pop("effective rank")
    assert shots == exact
    reference = _values(shot_metrics, "reference")["fading memory"]
    assert "exact; the model's 100 shots add about 0.1 per feature" in reference


_PAULI = {
    "I": np.eye(2),
    "X": np.array([[0, 1], [1, 0]]),
    "Y": np.array([[0, -1j], [1j, 0]]),
    "Z": np.diag([1, -1]),
}
# Rows map the computational basis to the eigenbasis of each letter (H S^dagger for Y).
_TO_BASIS = {
    "I": np.eye(2),
    "X": np.array([[1, 1], [1, -1]]) / np.sqrt(2),
    "Y": np.array([[1, -1j], [1, 1j]]) / np.sqrt(2),
    "Z": np.eye(2),
}
SHOT_LABELS = ["Z0", "X1", "Z0 Z2", "Y1 Z2"]


def _features_and_shot_noise(states, observables):
    """The exact features `SHOT_LABELS` of each row of `states`, three qubits with
    qubit 0 the top bit, and the covariance of one shot of them.

    Each measurement group gives a distribution over the outcomes of its basis;
    one shot reads every feature term of the group as a signed product of bits.
    """
    paulis = []
    for label in SHOT_LABELS:
        letters = dict(zip(range(3), "III"))
        letters.update({int(part[1:]): part[0] for part in label.split()})
        paulis.append(functools.reduce(np.kron, [_PAULI[letters[q]] for q in range(3)]))
    F = np.real(np.einsum("ri,kij,rj->rk", states.conj(), np.array(paulis), states))
    bits = (np.arange(8)[:, None] >> np.array([2, 1, 0])) & 1
    noise = np.zeros((4, 4))
    for group in plan_measurements(observables, 3, group_commuting=True):
        rotation = functools.reduce(np.kron, [_TO_BASIS[b] for b in group.basis])
        p = np.abs(states @ rotation.T) ** 2
        shot = np.zeros((8, 4))
        for term in group.terms:
            signs = np.prod(1 - 2 * bits[:, list(term.qubits)], axis=1)
            shot[:, term.observable_index] += np.real(term.coeff) * signs
        mean = p @ shot
        noise += (np.einsum("rb,bi,bj->ij", p, shot, shot) - mean.T @ mean) / len(p)
    return F, noise


def _resolvable_rank(F, noise, shots):
    C = np.cov(F.T, bias=True)
    return np.trace(np.linalg.pinv(C + noise / shots) @ C)


def test_a_model_with_shots_gives_the_resolvable_rank_of_its_features():
    pytest.importorskip("qiskit_aer")
    from eigenkit.configs import QiskitAerConfig

    model, x = _fit(
        _own_circuit(0),
        provider=QiskitAerConfig(shots=100, seed_simulator=1),
        state_policy="stateless",
        window=1,
        input_reset=False,
        start_state="zero",
        washout=20,
        features=SHOT_LABELS,
    )
    metrics, _ = reservoir_report(model, x, **SMALL)
    states = Circuit(model._circuit.spec, None, "numpy").statevector(
        model._weights, x[0, 20:]
    )
    observables = model._circuit.observables
    expected = _resolvable_rank(*_features_and_shot_noise(states, observables), 100)
    assert len(plan_measurements(observables, 3, group_commuting=True)) == 2
    assert _values(metrics)["effective rank"] == pytest.approx(expected, rel=1e-9)
    reference = _values(metrics, "reference")["effective rank"]
    assert reference == "resolvable at the model's 100 shots; at most 4"


def test_a_weak_readout_with_shots_reports_its_exact_rank_and_ancilla_circuit():
    """The click rates of a weak readout come from its ancillas: the rank is that of
    the exact rates, and the provider table checks the circuit with one ancilla per
    read qubit, which the model ran."""
    pytest.importorskip("qiskit_aer")
    from eigenkit import AngleEncoding
    from eigenkit.configs import QiskitAerConfig
    from eigenkit.reservoir import WeakReadout

    provider = QiskitAerConfig(shots=200, seed_simulator=1)
    blocks = [
        AngleEncoding(1, "RY", angle="population"),
        RandomHamiltonian.preset("ising", 3, time=3.0).sample(random_state=1),
    ]
    readout = WeakReadout(1.0, phi=1.0, measurement_bases=("Z",))
    model = QuantumReservoirRegressor(
        blocks, features=readout, washout=5, provider=provider, window=5
    )
    x = np.random.default_rng(0).uniform(size=(1, 30, 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(x, x[..., 0])
        metrics, table = reservoir_report(model, x, providers=[provider], **SMALL)
    assert model.run_record_.bases == ("IIIZZZ",)  # three qubits and three ancillas
    assert table.loc[0, "qubits"] == 6
    rank = _values(metrics)["effective rank"]
    exact = clone(model).set_params(provider="numpy").fit(x, x[..., 0])
    features = exact._features(x)[:, 5:].reshape(-1, 6)
    assert rank == pytest.approx(effective_rank(features), rel=1e-9)
    reference = _values(metrics, "reference")["effective rank"]
    assert reference.startswith("at most 6 (exact click rates")


def test_a_shot_model_whose_noise_erases_the_input_resolves_nothing():
    # Full amplitude damping after every gate leaves |000>, whatever the input.
    pytest.importorskip("qiskit_aer")
    from eigenkit.configs import QiskitAerConfig

    noise = Noise(amplitude_damping=1.0)
    model, x = _fit(
        _own_circuit(0),
        provider=QiskitAerConfig(shots=100, seed_simulator=1, noise=noise),
        state_policy="stateless",
        window=1,
        input_reset=False,
        washout=20,
        features=SHOT_LABELS,
    )
    metrics, _ = reservoir_report(model, x, **SMALL)
    assert _values(metrics)["effective rank"] == pytest.approx(0.0, abs=1e-9)


def test_a_shot_model_with_virtual_nodes_gives_the_resolvable_rank_of_every_node():
    pytest.importorskip("qiskit_aer")
    from eigenkit.configs import QiskitAerConfig
    from eigenkit.reservoir.driver import _window_spec

    model, x = _fit(
        _own_circuit(0),
        provider=QiskitAerConfig(shots=100, seed_simulator=1),
        input_reset=False,
        start_state="zero",
        virtual_nodes=2,
        washout=20,
        features=SHOT_LABELS,
    )
    metrics, _ = reservoir_report(model, x, **SMALL)
    # Each node is read by its own circuits, so its shots are independent of the
    # other node's: the shot covariance has one block per node.
    windows = np.stack([x[0, t - 3 : t + 1, 0] for t in range(20, x.shape[1])])
    features, blocks = [], []
    for node in (1, 2):
        spec = _window_spec(model._circuit.spec, 4, False, 2, node)
        states = Circuit(spec, None, "numpy").statevector(model._weights, windows)
        F, noise = _features_and_shot_noise(states, model._circuit.observables)
        features.append(F)
        blocks.append(noise)
    expected = _resolvable_rank(np.hstack(features), block_diag(*blocks), 100)
    assert _values(metrics)["effective rank"] == pytest.approx(expected, rel=1e-9)
    references = _values(metrics, "reference")
    assert references["effective rank"].endswith("at most 8")
    assert references["memory capacity"].endswith("at most 8")


def test_a_shot_model_reading_nine_qubits_in_one_basis_gets_a_rank():
    pytest.importorskip("qiskit_aer")
    from eigenkit.configs import QiskitAerConfig

    qc = CircuitBuilder(9)
    for q in range(9):
        qc.rx(0.3 + 0.2 * q, q)
    for q in range(8):
        qc.cnot(q, q + 1)
    model, x = _fit(
        qc.to_block(),
        provider=QiskitAerConfig(shots=100, seed_simulator=1),
        state_policy="stateless",
        window=1,
        input_reset=False,
        features=[f"Z{q}" for q in range(9)],
    )
    metrics, _ = reservoir_report(model, x, **SMALL)
    assert 0 < _values(metrics)["effective rank"] <= 9


def test_bad_arguments_raise_before_any_run():
    model, x = _fit(_own_circuit(0))
    drawn = []

    def family(seed):
        drawn.append(seed)
        return _own_circuit(seed)

    for X, kwargs, match in (
        (x, {"n_steps": 15}, "n_steps"),
        (x, {"n_instances": 1}, "n_instances"),
        (x[:, :5], {}, "washout"),
        (x[0], {}, "3-D"),
    ):
        with pytest.raises(ValueError, match=match):
            reservoir_report(model, X, family=family, **kwargs)
    with pytest.raises(KeyError, match="no-such-provider"):
        reservoir_report(model, x, family=family, providers=["no-such-provider"])
    assert drawn == []


def test_a_provider_error_raises_before_any_metric(monkeypatch):
    model, x = _fit(_own_circuit(0))
    drawn = []

    def family(seed):
        drawn.append(seed)
        return _own_circuit(seed)

    def broken(self):
        raise RuntimeError("provider bug")

    monkeypatch.setattr(Circuit, "resources", broken)
    with pytest.raises(RuntimeError, match="provider bug"):
        reservoir_report(model, x, family=family, providers=["numpy"], **SMALL)
    assert drawn == []


def test_a_constant_x_gives_one_n_a_row_for_the_capacities():
    model, x = _fit(_own_circuit(0))
    metrics, _ = reservoir_report(model, np.full_like(x, 0.3), **SMALL)
    names = list(metrics["metric"])
    assert _values(metrics)["memory capacity"] == "n/a"
    assert "X holds one value" in _values(metrics, "reference")["memory capacity"]
    assert not any(name.startswith("IPC") for name in names)


def test_capacities_drive_the_model_with_inputs_from_random_state():
    family = RandomGates.preset("G3", n_qubits=3, n_gates=40)
    model, x = _fit(family.sample(random_state=0))
    ipc = information_processing_capacity(
        model._features,
        input_range=(x.min(), x.max()),
        max_degree=3,
        max_delay=20,
        n_steps=200,
        washout=100,
        random_state=7,
    )
    for n_instances in (5, 20):
        metrics, _ = reservoir_report(
            model, x, family=family, n_instances=n_instances, n_steps=200, random_state=7
        )
        values = _values(metrics)
        found = [
            values["memory capacity"],
            values["IPC, degree 2"],
            values["IPC, degree 3"],
        ]
        assert found == pytest.approx(list(ipc), abs=1e-12)


def test_every_past_input_on_a_short_series_shares_half_of_its_steps():
    model, x = _fit(_own_circuit(0), window=None)
    metrics, _ = reservoir_report(model, x[:, :20], **SMALL)
    assert "after 9 steps" in _values(metrics, "reference")["fading memory"]


@pytest.mark.parametrize(
    "window, expected, reference",
    [(1, "pass", "by 0 after 1 step;"), (3, "fail", "after 1 step;")],
)
def test_a_stateless_model_fades_only_at_the_window_edge(window, expected, reference):
    # Each step encodes the window's inputs directly: none fades before the edge.
    model, x = _fit(
        _own_circuit(0),
        Encoding(in_features=window, rotation="RY"),
        state_policy="stateless",
        window=window,
        input_reset=False,
    )
    metrics, _ = reservoir_report(model, x, **SMALL)
    assert _values(metrics)["fading memory"] == expected
    assert reference in _values(metrics, "reference")["fading memory"]


@pytest.mark.parametrize("input_reset, expected", [(True, "pass"), (False, "fail")])
def test_rolling_memory_is_checked_inside_the_window(input_reset, expected):
    # The block swaps the input into the register. With the reset, the features
    # hold the last two inputs; without it, the inputs of the window add up.
    swap = CircuitBuilder(2).cnot(0, 1).cnot(1, 0).cnot(0, 1).to_block()
    model, x = _fit(
        swap, features=["Z0", "X0", "Z1", "X1"], window=8, input_reset=input_reset
    )
    metrics, _ = reservoir_report(model, x, **SMALL)
    assert _values(metrics)["fading memory"] == expected
    assert "after 4 steps" in _values(metrics, "reference")["fading memory"]


def test_reservoir_unitary_is_the_circuit_at_input_zero():
    # Variational alone takes one qubit; in the model it fills the three of the
    # encoding, with the model's weights. RY(0) leaves the reservoir alone.
    x = np.random.default_rng(0).uniform(size=(1, 30, 3))
    model = QuantumReservoirRegressor(
        [Encoding(in_features=3, rotation="RY"), Variational(depth=2)],
        features=["Z0", "Z1", "Z2"],
        input_reset=False,
    ).fit(x, x[:, :, 0])
    metrics, _ = reservoir_report(model, x, **SMALL)
    spec = model._circuit.spec
    d = 2**spec.n_qubits
    U = Circuit(spec, None, "numpy").statevector(
        model._weights, np.zeros((d, 3)), initial_state=np.eye(d)
    )
    assert _values(metrics)["level spacing ratio"] == pytest.approx(
        level_spacing_ratio(np.asarray(U).T), abs=1e-12
    )


def _input_gates(*scales, controlled=False):
    qc = CircuitBuilder(3)
    (u,) = qc.add_inputs(1)
    for qubit, scale in enumerate(scales):
        angle = u if scale == 1 else Scale(u, scale)
        if controlled:
            qc.cry(angle, 0, 1)
        else:
            qc.ry(angle, qubit)
    return qc.to_block()


def _fourier_row(model, x):
    metrics, _ = reservoir_report(model, x, **SMALL)
    return _values(metrics)["Fourier energy"], _values(metrics, "reference")[
        "Fourier energy"
    ]


def test_fourier_row_is_left_out_for_a_ratio_that_is_not_an_integer():
    model, x = _fit(_own_circuit(0), _input_gates(1, 2.5))
    metrics, _ = reservoir_report(model, x, **SMALL)
    assert "Fourier energy" not in list(metrics["metric"])


def test_fourier_row_of_a_controlled_rotation_counts_in_halves():
    # CRY(u) gives the frequencies u / 2 and u: base 1/2 and top 2.
    model, x = _fit(_own_circuit(0), _input_gates(1, controlled=True), input_reset=False)
    energy, reference = _fourier_row(model, x)
    assert len(energy) == 2 and reference.startswith("frequencies 1 to 2 ")
    assert energy[0] > 0.1


@pytest.mark.parametrize(
    "options",
    [{}, {"window": None}, {"window": None, "input_reset": False}],
    ids=["window", "every input, density matrix", "every input, statevector"],
)
def test_fourier_row_is_the_energy_of_the_features_the_readout_sees(options):
    model, x = _fit(_own_circuit(0), _input_gates(1, 2), **options)
    energy, _ = _fourier_row(model, x)
    m = 2 * 3 + 1
    grid = 2 * np.pi * np.arange(m) / m
    followed = np.concatenate(
        [np.repeat(x[:1], m, axis=0), grid.reshape(m, 1, 1)], axis=1
    )
    by_hand = fourier_energy(model._features(followed)[:, -1])
    assert energy == pytest.approx(tuple(by_hand[1:4]), abs=1e-12)


@pytest.mark.parametrize(
    "input_reset", [True, False], ids=["density matrix", "statevector"]
)
def test_fourier_grid_counts_the_entries_of_each_state(input_reset):
    # 262145 grid points of 3 qubits: their density matrices hold 2**24 + 64
    # entries, too many, and their statevectors an eighth of that.
    model, x = _fit(
        _own_circuit(0), _input_gates(1, 2**17 - 1), window=None, input_reset=input_reset
    )
    energy, reference = _fourier_row(model, x)
    if input_reset:
        assert energy == "n/a"
        assert reference == "a grid of 262145 points on 3 qubits is too large"
    else:
        assert len(energy) == 131072


def test_a_noisy_model_reports_the_features_that_it_computes():
    pytest.importorskip("qiskit_aer")
    from eigenkit.configs import QiskitAerConfig

    noise = Noise(amplitude_damping=0.05, phase_damping=0.02, depolarizing=(0.01, 0.03))
    provider = QiskitAerConfig(method="density_matrix", noise=noise)
    model, x = _fit(_own_circuit(0), _input_gates(1, 2), window=None, provider=provider)
    values = _values(reservoir_report(model, x, **SMALL)[0])
    # The model's own features, on Aer's noisy density matrix.
    F = model._features(x)[0, model.washout :]
    assert values["effective rank"] == pytest.approx(effective_rank(F), abs=1e-12)
    m = 2 * 3 + 1
    grid = 2 * np.pi * np.arange(m) / m
    followed = np.concatenate(
        [np.repeat(x[:1], m, axis=0), grid.reshape(m, 1, 1)], axis=1
    )
    by_hand = fourier_energy(model._features(followed)[:, -1])
    assert values["Fourier energy"] == pytest.approx(tuple(by_hand[1:4]), abs=1e-12)


def test_fourier_row_of_scaled_inputs_equals_that_of_pre_scaled_inputs():
    raw = 10 * _series()[0] + 3
    unit = (raw - raw.min()) / (raw.max() - raw.min())
    rows = []
    for x, scale_inputs in ((raw, True), (unit, False)):
        model, _ = _fit(_own_circuit(0), x=x, scale_inputs=scale_inputs)
        rows.append(_fourier_row(model, x)[0])
    np.testing.assert_allclose(rows[0], rows[1], atol=1e-12)


def test_every_input_without_reset_is_flagged_by_fading_memory():
    block = RandomGates.preset("G3", n_qubits=3, n_gates=40).sample(random_state=0)
    model, x = _fit(block, window=None, input_reset=False)
    metrics, _ = reservoir_report(model, x, **SMALL)
    assert _values(metrics)["fading memory"] == "fail"


@pytest.mark.filterwarnings("ignore:LeakyCarry:FutureWarning")
def test_a_leaky_model_needs_a_statevector():
    pytest.importorskip("qiskit_aer")
    from eigenkit.configs import QiskitAerConfig

    block = RandomGates.preset("G3", n_qubits=3, n_gates=40).sample(random_state=0)
    model, x = _fit(block, state_policy="leaky", leak=0.5)
    _, providers = reservoir_report(
        model, x, providers=["numpy", QiskitAerConfig(shots=10)], **SMALL
    )
    assert providers.loc[0, "gates"] == "pass"
    assert providers.loc[0, "qubits"] == 3
    assert providers.loc[1, "gates"] == "needs a statevector (state_policy='leaky')"
    assert providers.loc[1, ["qubits", "two_qubit_gates", "depth"]].isna().all()


def test_every_past_input_is_checked_on_the_circuit_each_provider_runs():
    pytest.importorskip("qiskit_aer")
    from eigenkit.configs import QiskitAerConfig

    model, x = _fit(_own_circuit(0), window=None)
    x = x[:, :8]
    providers = [
        "numpy",
        QiskitAerConfig(shots=10),
        QiskitAerConfig(),
        QiskitAerConfig(method="density_matrix"),
    ]
    metrics, table = reservoir_report(model, x, providers=providers, **SMALL)
    # The density matrices carry the step circuit; with shots Aer replays the eight
    # inputs with a Reset, and its statevector writes seven of them on fresh qubits.
    assert list(table["gates"]) == ["pass"] * 4
    assert list(table["qubits"]) == [3, 3, 3 + 7, 3]
    assert table.loc[3, "depth"] < table.loc[1, "depth"]
    assert np.isfinite(_numbers(metrics)).all()
    assert "effective rank" in list(metrics["metric"])


def test_a_provider_that_fit_refuses_for_its_width_reads_too_wide(monkeypatch):
    pytest.importorskip("qiskit_aer")
    pytest.importorskip("pennylane")
    from eigenkit.configs import PennyLaneConfig, QiskitAerConfig

    model, x = _fit(_own_circuit(0), window=None)
    x = x[:, :23]
    # 23 inputs, 22 of them on fresh qubits: 25 qubits, above 24 on a statevector
    # and above the limit of a density matrix. NumPy carries a density matrix of 3
    # qubits, above a limit of 2.
    monkeypatch.setattr("eigenkit.reservoir.driver._DENSITY_QUBITS", 2)
    monkeypatch.setattr("eigenkit.reservoir.diagnostics._REPORT_DENSITY_QUBITS", 2)
    providers = [QiskitAerConfig(), PennyLaneConfig(device_name="default.mixed"), "numpy"]
    _, table = reservoir_report(model, x, providers=providers, n_instances=2, n_steps=22)
    for row, provider in enumerate(providers):
        with pytest.raises(ValueError) as refused:
            clone(model).set_params(provider=provider).fit(x, np.zeros(x.shape[:2]))
        assert table.loc[row, "gates"] == f"too wide: {refused.value}"
        assert table.loc[row, ["qubits", "two_qubit_gates", "depth"]].isna().all()


def test_a_window_longer_than_x_is_checked_over_the_inputs_of_x():
    pytest.importorskip("qiskit_aer")
    from eigenkit.configs import QiskitAerConfig

    model, x = _fit(_own_circuit(0), window=10)
    _, table = reservoir_report(
        model, x[:, :8], providers=[QiskitAerConfig()], n_instances=2, n_steps=22
    )
    # Over eight inputs, the window holds eight: seven of them on fresh qubits.
    assert table.loc[0, "qubits"] == 3 + 7


def test_a_device_too_small_for_the_step_circuit_cannot_compile_it():
    pytest.importorskip("iqm.qiskit_iqm")
    from iqm.qiskit_iqm import IQMFakeAdonis

    from eigenkit.configs import IQMConfig

    block = RandomGates.preset("G3", n_qubits=6, n_gates=20).sample(random_state=0)
    model, x = _fit(block, window=1)
    device = IQMConfig(backend_instance=IQMFakeAdonis(), shots=10)
    _, table = reservoir_report(model, x, providers=[device], n_instances=2, n_steps=22)
    # Six qubits on a device of five.
    assert table.loc[0, "gates"].startswith("cannot compile: ")


def test_stateless_model_needs_no_statevector():
    pytest.importorskip("braket")
    pytest.importorskip("qiskit_aer")
    from eigenkit.configs import QiskitAerConfig

    block = RandomGates.preset("G3", n_qubits=3, n_gates=40).sample(random_state=0)
    model, x = _fit(block, state_policy="stateless", window=1, input_reset=False)
    _, providers = reservoir_report(
        model, x, providers=["numpy", "braket", QiskitAerConfig(shots=10)], **SMALL
    )
    assert list(providers["gates"]) == ["pass", "pass", "pass"]


def test_the_circuit_checked_on_the_providers_repeats_the_reservoir_per_node():
    block = _own_circuit(0)
    depths = []
    for blocks, virtual_nodes in (([block], 2), ([block, block], 1)):
        model, x = _fit(blocks, virtual_nodes=virtual_nodes)
        _, providers = reservoir_report(
            model, x, providers=["numpy"], n_instances=2, n_steps=22
        )
        depths.append(providers.loc[0, "depth"])
    assert depths[0] == depths[1]


def test_a_provider_with_a_reset_is_checked_on_the_window_it_runs():
    pytest.importorskip("qiskit_aer")
    from eigenkit.configs import QiskitAerConfig

    model, x = _fit(_own_circuit(0))
    aer = QiskitAerConfig(method="density_matrix")
    _, providers = reservoir_report(
        model, x, providers=[QiskitAerConfig(), "numpy", aer], n_instances=2, n_steps=22
    )
    # Aer's statevector writes the three older inputs on fresh qubits, and the
    # density matrices reset one.
    assert list(providers["qubits"]) == [3 + 3, 3, 3]


def test_the_providers_check_the_gates_of_the_start_state():
    pytest.importorskip("braket")
    model, x = _fit(_own_circuit(0), start_state=[0.0, 0.0, 0.0, 1.0])
    _, providers = reservoir_report(
        model, x, providers=["numpy", "braket"], n_instances=2, n_steps=22
    )
    assert list(providers["gates"]) == ["pass", "missing: AmplitudeEncoding"]


def test_needs_a_fitted_model():
    model = QuantumReservoirRegressor([Encoding(in_features=1)])
    with pytest.raises(ValueError, match="fitted"):
        reservoir_report(model, np.zeros((1, 5, 1)))


def test_fourier_row_is_left_out_for_amplitude_features():
    model, x = _fit(
        _own_circuit(0), features="amplitudes", window=None, input_reset=False
    )
    metrics, _ = reservoir_report(model, x, **SMALL)
    assert "Fourier energy" not in list(metrics["metric"])
