"""Tests for the persistence, echo state and containment kernel regressors."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import kstest, uniform, unitary_group
from sklearn.metrics import r2_score

from eigenkit import (
    AngleEncoding,
    ExponentialEncoding,
    PauliEncoding,
    QuantumReservoirRegressor,
)
from eigenkit.benchmark import (
    ContainmentKernelRegressor,
    EchoStateRegressor,
    PersistenceRegressor,
)
from eigenkit.core.blocks import QubitUnitary
from eigenkit.reservoir import LinearReadout, memory_capacity


def _next_value_data(n_steps: int = 120):
    """A noisy sine `s`, with inputs `s[:-1]` and targets `s[1:]` as one series."""
    rng = np.random.default_rng(0)
    s = np.sin(np.arange(n_steps) / 4) + 0.1 * rng.normal(size=n_steps)
    return s, s[None, :-1, None], s[None, 1:]


# --- echo state network ---------------------------------------------------------


def test_linear_echo_state_network_remembers_as_many_inputs_as_it_has_nodes():
    u = np.random.default_rng(100).uniform(-1, 1, 40_000)
    model = EchoStateRegressor(
        n_nodes=20,
        density=1.0,
        spectral_radius=0.8,
        activation="linear",
        input_scale=1.0,
        random_state=0,
    )
    model.fit(u[None, :, None], u[None])
    states = model._run(u[None, :, None])
    capacity = memory_capacity(states[0, 1_000:], u[1_000:], max_delay=60)
    assert capacity == pytest.approx(20, abs=0.2)


@pytest.mark.parametrize(
    "n_nodes, density, n_nonzero",
    [(40, 0.1, 160), (40, 0.3, 480), (40, 1.0, 1600), (2, 0.1, 1)],
)
def test_echo_state_weights_have_the_density_and_spectral_radius(
    n_nodes, density, n_nonzero
):
    model = EchoStateRegressor(
        n_nodes=n_nodes, density=density, spectral_radius=0.7, washout=0
    )
    model.fit(np.zeros((1, 10, 1)) + 0.5, np.ones((1, 10)))
    # round(density * n**2) entries are drawn, at least 1, and none of them is exactly 0
    assert np.count_nonzero(model.W_) == n_nonzero
    assert np.abs(np.linalg.eigvals(model.W_)).max() == pytest.approx(0.7, abs=1e-12)
    assert model.W_in_.shape == (n_nodes, 1) and np.all(model.W_in_ != 0)


def test_echo_state_weights_are_uniform_on_minus_one_to_one_before_the_scaling():
    model = EchoStateRegressor(n_nodes=40, density=1.0, washout=0).fit(
        np.full((1, 10, 1), 0.5), np.ones((1, 10))
    )
    # p = 0.84 for this draw; a Gaussian draw of the same size gives p below 1e-50
    entries = model.W_.ravel() / np.abs(model.W_).max()
    assert kstest(entries, uniform(-1, 2).cdf).pvalue > 0.01


def test_default_search_space_tunes_the_spectral_radius_from_0_1_to_1_0():
    from eigenkit.benchmark import default_search_space

    space = default_search_space(EchoStateRegressor())
    assert space["spectral_radius"].support() == (0.1, 1.0)
    assert "density" not in space


def test_echo_state_default_density_is_one_tenth():
    assert EchoStateRegressor().density == 0.1


@pytest.mark.parametrize("density", [0.0, 1.5, -0.1])
def test_echo_state_rejects_a_density_outside_zero_to_one(density):
    with pytest.raises(ValueError, match="density must be in"):
        EchoStateRegressor(n_nodes=5, density=density).fit(
            np.zeros((1, 10, 1)), np.zeros((1, 10))
        )


def test_echo_state_redraws_a_weight_matrix_without_spectral_radius():
    # One entry on the diagonal is never nilpotent, so 1 node and 1 entry is fine,
    # while 2 nodes with 1 off-diagonal entry give radius 0 on some draws: the
    # fitted matrix must still have the requested radius for every seed.
    for seed in range(20):
        model = EchoStateRegressor(
            n_nodes=2, density=0.25, spectral_radius=0.5, washout=0, random_state=seed
        ).fit(np.full((1, 10, 1), 0.5), np.ones((1, 10)))
        assert np.abs(np.linalg.eigvals(model.W_)).max() == pytest.approx(0.5, abs=1e-12)


def evolve_trajectories(W, W_in, W_back, u, y_teach, f, C, a, initial_state):
    """The state loop of a reference echo state network with input, output feedback
    and the long-memory update."""
    states = initial_state
    x_prev = initial_state
    y = y_teach
    for n in np.arange(len(u)):
        x = f(W.dot(x_prev) + W_in.dot(u[n]) + W_back.dot(y[n - 1]))
        x = (1.0 - C * a) * x_prev + C * x
        states = np.vstack((states, x))
        x_prev = x
    return states[1:, :]


def test_echo_state_hybrid_equals_the_reference_loop():
    rng = np.random.default_rng(0)
    u = rng.uniform(-1, 1, (300, 2))
    y = np.c_[np.sin(np.arange(300) / 7), np.cos(np.arange(300) / 5)]
    y[-1] = 0.0  # the reference feeds y[-1] back at the first step, eigenkit zero
    model = EchoStateRegressor(
        n_nodes=30, leak=0.6, input_scale=0.5, input_mode="hybrid"
    ).fit(u[None], y[None])
    # W_in reads the drive in its first columns, and the previous outputs after them.
    W_in, W_back = model.W_in_[:, :2], model.W_in_[:, 2:]
    states = evolve_trajectories(
        model.W_, W_in, W_back, u, y, np.tanh, 0.6, 1.0, np.zeros(30)
    )
    # The readout of the reference states, fitted after the 50 washout steps.
    reference = LinearReadout(model.ridge).fit(states[50:], y[50:])
    np.testing.assert_allclose(
        model.predict(u[None], y=y[None])[0],
        reference.predict(states),
        rtol=0,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "options",
    [
        {"activation": "tanh", "leak": 0.6},
        {"activation": "tanh", "scale_inputs": True},
    ],
    ids=["tanh leak", "scaled inputs"],
)
@pytest.mark.parametrize("mode", ["autoregressive", "hybrid"])
def test_echo_state_closed_loop_continues_from_the_teacher_forced_state(mode, options):
    s = _next_value_data()[0]
    T = len(s)
    drive = np.random.default_rng(1).uniform(size=(1, T + 6, 1))
    if mode == "autoregressive":
        drive = None
    model = EchoStateRegressor(
        n_nodes=15, input_mode=mode, feedback="closed_loop", **options
    ).fit(None if drive is None else drive[:, :T], s[None])
    if drive is None:
        closed = model.predict(n_steps=6)
    else:
        closed = model.predict(drive[:, T:])

    # One long series from the zero state, with the predictions fed back.
    model.set_params(feedback="teacher")
    fed = []
    for j in range(6):
        series = np.concatenate([s, fed, [0.0]])[None]  # the last value is not read
        X = None if drive is None else drive[:, : T + j + 1]
        fed.append(model.predict(X, y=series)[0, -1])
    np.testing.assert_allclose(closed[0], fed, rtol=0, atol=1e-12)


def test_echo_state_closed_loop_is_repeatable_and_unchanged_by_predict():
    s = _next_value_data()[0][None]
    model = EchoStateRegressor(n_nodes=15, input_mode="autoregressive").fit(y=s)
    first = model.set_params(feedback="closed_loop").predict(n_steps=5)
    model.set_params(feedback="teacher").predict(y=s[:, :30], continue_series=True)
    s[:] = 0.0  # the model keeps its own last targets
    again = model.set_params(feedback="closed_loop").predict(n_steps=5)
    np.testing.assert_array_equal(again, first)


def test_echo_state_handles_several_series_and_outputs():
    y = np.random.default_rng(0).uniform(size=(3, 40, 2))
    model = EchoStateRegressor(n_nodes=10, washout=2, input_mode="autoregressive")
    model.fit(y=y)
    assert model.W_in_.shape == (10, 2)
    predictions = model.predict(y=y)
    assert predictions.shape == (3, 40, 2)
    for i in range(len(y)):
        np.testing.assert_allclose(
            predictions[i], model.predict(y=y[i : i + 1])[0], atol=1e-12, rtol=0
        )
    closed = model.set_params(feedback="closed_loop").predict(n_steps=4)
    assert closed.shape == (3, 4, 2)
    # The first step reads the last targets of fit, from the end state of fit.
    after = np.concatenate([y, np.zeros((3, 1, 2))], axis=1)
    first = model.set_params(feedback="teacher").predict(y=after)[:, -1]
    np.testing.assert_allclose(closed[:, 0], first, atol=1e-12, rtol=0)


@pytest.mark.parametrize("mode", ["exogenous", "autoregressive", "hybrid"])
def test_echo_state_continues_the_series_of_fit(mode):
    rng = np.random.default_rng(0)
    X, y = rng.uniform(size=(2, 30, 1)), rng.uniform(size=(2, 30))

    def arrays(X, y):
        """The drive and the true previous values that `mode` reads."""
        drive = None if mode == "autoregressive" else X
        return drive, None if mode == "exogenous" else y

    model = EchoStateRegressor(n_nodes=10, washout=5, input_mode=mode)
    model.fit(arrays(X[:, :20], y)[0], y[:, :20])
    long = model.predict(*arrays(X, y))
    later = arrays(X[:, 20:], y[:, 20:])
    continued = model.predict(*later, continue_series=True)
    np.testing.assert_allclose(continued, long[:, 20:], rtol=0, atol=1e-12)
    # A continuation has no start-up steps to leave out.
    score = model.score(later[0], y[:, 20:], continue_series=True)
    expected = r2_score(y[:, 20:].reshape(-1), continued.reshape(-1))
    assert score == pytest.approx(expected, rel=1e-12)


def test_echo_state_input_scaling_uses_the_range_of_fit():
    _, X, y = _next_value_data()
    unit = (X - X.min()) / (X.max() - X.min())
    scaled = EchoStateRegressor(n_nodes=10, scale_inputs=True).fit(X, y)
    reference = EchoStateRegressor(n_nodes=10).fit(unit, y)
    np.testing.assert_allclose(scaled.predict(X), reference.predict(unit), atol=1e-12)


def test_echo_state_scaling_takes_the_range_of_the_series():
    s = np.random.default_rng(4).uniform(1, 3, (3, 40))
    scaled = EchoStateRegressor(
        n_nodes=10, washout=5, input_mode="autoregressive", scale_inputs=True
    ).fit(y=s)
    # The 0 before the first step is mapped like every other value.
    previous = np.concatenate([np.zeros((3, 1)), s[:, :-1]], axis=1)[..., None]
    unit = (previous - s.min()) / (s.max() - s.min())
    manual = EchoStateRegressor(n_nodes=10, washout=5).fit(unit, s)
    np.testing.assert_allclose(
        scaled.predict(y=s), manual.predict(unit), rtol=0, atol=1e-12
    )


@pytest.mark.parametrize(
    "build, call, message",
    [
        ({"leak": 1.5}, "fit", "leak must be in"),
        ({"washout": 40}, "fit", "washout must be below"),
        ({}, "fit with 2-D X", "X must be 3-D"),
        ({}, "predict with another number of features", r"1 feature\(s\) of fit, got 3"),
        ({}, "continue other series", "sequences of fit, got 2"),
        ({"washout": 5}, "score a series of washout steps", "washout must be below"),
    ],
)
def test_echo_state_rejects_invalid_arguments(build, call, message):
    rng = np.random.default_rng(0)
    X, y = rng.uniform(size=(2, 40, 1)), rng.uniform(size=(2, 40))
    model = EchoStateRegressor(**{"n_nodes": 5, "washout": 0, **build})
    with pytest.raises(ValueError, match=message):
        if call == "fit":
            model.fit(X, y)
        elif call == "fit with 2-D X":
            model.fit(X[0], y[0])
        elif call == "predict with another number of features":
            model.fit(X, y).predict(np.zeros((2, 40, 3)))
        elif call == "continue other series":  # one end state would serve both
            model.fit(X[:1], y[:1]).predict(X, continue_series=True)
        else:
            model.fit(X, y).score(X[:, :5], y[:, :5])


# --- persistence ------------------------------------------------------------------


def test_persistence_rejects_invalid_arguments():
    with pytest.raises(ValueError, match="horizon"):
        PersistenceRegressor(horizon=0).fit(np.zeros((3, 1)), np.zeros(3))


# --- containment kernel -----------------------------------------------------------


def test_kernel_reads_the_number_of_frequencies_of_an_exponential_encoding():
    # (3**3 - 1) / 2. The Gram and containment tests below check the Angle and Pauli
    # values.
    x = np.linspace(0, 1, 8)[:, None]
    model = ContainmentKernelRegressor(2, ExponentialEncoding(1, copies=3))
    assert model.fit(x, x[:, 0]).frequencies_ == 13


def test_kernel_ridge_equals_ridge_regression_with_an_intercept_on_the_product_features():
    window, ridge, scale, frequencies = 2, 1e-2, 2.0, 2
    rng = np.random.default_rng(0)
    x = rng.uniform(size=(50, 1))
    y = 3.0 + rng.normal(size=50)
    encoding = PauliEncoding(1, copies=frequencies, scale=scale)
    model = ContainmentKernelRegressor(window, encoding, ridge=ridge).fit(x, y)
    expected_r2 = r2_score(y[window - 1 :], model.predict(x))
    assert model.score(x, y) == pytest.approx(expected_r2)

    def products(values):
        theta = scale * np.lib.stride_tricks.sliding_window_view(values[:, 0], window)
        # Per window entry: 1, then cos f theta and sin f theta for f up to F, over
        # sqrt(F + 1) so that K(x, x) = 1.
        parts = [np.ones_like(theta)[..., None]]
        for f in range(1, frequencies + 1):
            parts.append(np.stack([np.cos(f * theta), np.sin(f * theta)], axis=-1))
        entry = np.concatenate(parts, axis=-1) / np.sqrt(frequencies + 1)
        pair = np.einsum("na,nb->nab", entry[:, 0], entry[:, 1])
        return np.column_stack([pair.reshape(len(theta), -1), np.ones(len(theta))])

    phi = products(x)
    penalty = ridge * np.eye(phi.shape[1])
    penalty[-1, -1] = 0.0  # the intercept column
    weights = np.linalg.solve(phi.T @ phi + penalty, phi.T @ y[1:])
    x_new = rng.uniform(size=(20, 1))
    np.testing.assert_allclose(model.predict(x_new), products(x_new) @ weights, atol=1e-9)


def _rolling_features(encoding, n_hidden, window, x, random_state):
    n_qubits = encoding.required_qubits() + n_hidden
    unitary = unitary_group.rvs(2**n_qubits, random_state=random_state)
    reservoir = QuantumReservoirRegressor(
        [encoding, QubitUnitary(unitary, wires=tuple(range(n_qubits)))],
        state_policy="rolling",
        window=window,
        start_state="zero",
        features="z",
    )
    series = x[None, :, None]
    reservoir.fit(series, x[None])
    return reservoir._features(series)[0]


def _worst_kernel_error(features, kernel_encoding, window, x, n_train):
    errors = []
    for j in range(features.shape[1]):
        kernel = ContainmentKernelRegressor(window, kernel_encoding, ridge=1e-12)
        kernel.fit(x[:n_train, None], features[:n_train, j])
        predicted = kernel.predict(x[n_train - window + 1 :, None])
        errors.append(np.abs(predicted - features[n_train:, j]).max())
    return max(errors)


@pytest.mark.filterwarnings("ignore:An ill-conditioned matrix")
def test_kernel_contains_the_features_of_a_rolling_reservoir():
    # Theorem 2 of Xia et al.: the kernel of the encoding contains the features, and
    # the kernel with one frequency fewer does not.
    window, n_train = 3, 400
    x = np.random.default_rng(0).uniform(size=n_train + 100)
    features = _rolling_features(PauliEncoding(1, copies=2), 2, window, x, 0)
    exact = _worst_kernel_error(features, PauliEncoding(1, copies=2), window, x, n_train)
    fewer = AngleEncoding(1, scale=math.pi)
    assert exact < 1e-8
    assert _worst_kernel_error(features, fewer, window, x, n_train) > 1e-2


@pytest.mark.parametrize(
    "build, call, message",
    [
        ({"window": 0}, "fit", "window must be"),
        ({"encoding": "angle"}, "fit", "encoding must be"),
        ({"encoding": AngleEncoding(2)}, "fit", r"X must have shape \(n_samples, 2\)"),
        ({}, "fit with mismatched y", "same number of rows"),
        ({}, "fit with fewer rows than the window", "at least window"),
        (
            {},
            "predict with another number of features",
            r"X must have shape \(n_samples, 1\)",
        ),
    ],
)
def test_kernel_rejects_invalid_arguments(build, call, message):
    x, y = np.linspace(0, 1, 10)[:, None], np.arange(10.0)
    model = ContainmentKernelRegressor(
        **{"window": 3, "encoding": AngleEncoding(1), **build}
    )
    with pytest.raises(ValueError, match=message):
        if call == "fit":
            model.fit(x, y)
        elif call == "fit with mismatched y":
            model.fit(x, y[:-1])
        elif call == "fit with fewer rows than the window":
            model.fit(x[:2], y[:2])
        else:
            model.fit(x, y).predict(np.zeros((10, 2)))
